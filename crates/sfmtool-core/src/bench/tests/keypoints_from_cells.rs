// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A translation of the patch that places the moved patch's keypoints from a
//! masked-plane fit's cell positions, against where the photographs of
//! synthetic scenes show the place the patch moved to: past a fold in the
//! surface, through poses that are wrong, where the fit has no answer, with
//! a cell matched in the wrong place, with positions that cannot be read for
//! the track, on a track whose observations were reordered or removed, with
//! the place named by another view of the fit than its reference, with no
//! observation that can name the place, and with none.

use std::sync::LazyLock;

use super::masked_plane_normal::{
    distance_px, fit_of, fold, fold_scene, given_with_positions, long_lens_scene, long_lens_track,
    on_the_plane, run, LONG_FOCAL,
};
use super::scene::{Scene, WORLD};
use super::textured_scene::{basis, edited_of, four_views, tilted, track_facing, truth, DISTANCE};
use super::*;
use crate::bench::{
    resize_patch, CellPositionsUse, MaskedPlaneCellPositions, MaskedPlaneFit, NamingObservation,
    TranslateReport,
};

/// A scene, the track of its point as the masked-plane normal left it, and
/// that step's fit with its cell positions.
struct Fitted {
    scene: Scene,
    edited: EditedReconstruction,
    track: EditableTrack,
    fit: MaskedPlaneFit,
}

impl Fitted {
    fn of(scene: Scene, edited: EditedReconstruction, track: &EditableTrack) -> Self {
        let (turned, report) = run(&scene, &edited, track, &given_with_positions());
        let fit = fit_of(&report).clone();
        assert!(fit.outcome.converged(), "{fit}");
        Fitted {
            scene,
            edited,
            track: turned,
            fit,
        }
    }

    fn cells(&self) -> MaskedPlaneCellPositions<'_> {
        self.fit.cell_positions_view().expect("the positions")
    }

    /// The patch moved by `by`, with `cells` and with none.
    fn moved(
        &self,
        by: Vector3<f64>,
        cells: &MaskedPlaneCellPositions<'_>,
    ) -> [(EditableTrack, TranslateReport); 2] {
        let step = |cells| translate_patch(&self.track, &self.edited, by, cells).expect("a move");
        [step(Some(cells)), step(None)]
    }
}

/// The fold of [`fold_scene`] with the fit of the patch at its flat part.
/// One fit serves every test that reads it: each only reads the fit and
/// moves a copy of the track.
static FOLD: LazyLock<Fitted> = LazyLock::new(|| {
    let scene = fold_scene();
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, tilted(truth(), 4.0, 0.0));
    Fitted::of(scene, edited, &track)
});

/// One patch width along the direction the fold lies across, on the patch's
/// own axes: the place a patch laid beside this one on that side has, 0.9
/// half-extents past the fold.
fn past_the_fold(fitted: &Fitted) -> Vector3<f64> {
    let across = fold().across;
    let frame = patch_frame_of(&fitted.track);
    let d = across * (2.0 * frame.half_extent[0]);
    Vector3::new(d.dot(&frame.u_axis), d.dot(&frame.v_axis), 0.0)
}

/// Where a ray meets [`fold`]'s surface.
fn on_the_fold(centre: Vector3<f64>, direction: Vector3<f64>) -> Vector3<f64> {
    fold().meets(centre, direction).0
}

fn keypoint_of(track: &EditableTrack, observation: usize) -> Option<[f64; 2]> {
    let keypoint = track.observations[observation].track.as_ref()?.keypoint?;
    Some(keypoint.map(f64::from))
}

/// How far each observation of `track` in an image of `fit`, other than
/// `naming`, has its keypoint from where its photograph shows the place of
/// the surface that the photograph of observation `naming` shows at that
/// observation's keypoint, px, in the order of the fit's rows. `taken` is
/// the scene as its photographs were taken, whose surface a ray from
/// `centre` along `direction` meets at `surface(centre, direction)`.
fn errors_px(
    fit: &MaskedPlaneFit,
    track: &EditableTrack,
    naming: usize,
    taken: &Scene,
    surface: impl Fn(Vector3<f64>, Vector3<f64>) -> Vector3<f64>,
) -> Vec<f64> {
    let image = |observation: usize| track.observations[observation].image as usize;
    let named = keypoint_of(track, naming).expect("the naming observation has a keypoint");
    let (centre, direction) = taken.ray(image(naming), named);
    let place = Point3::from(surface(centre, direction));
    let images = fit.cell_position_images.as_ref().expect("the rows' images");
    (images.iter())
        .filter_map(|&of| track.observations.iter().position(|o| o.image == of))
        .filter(|&observation| observation != naming)
        .map(|observation| {
            let at = keypoint_of(track, observation).expect("a keypoint");
            distance_px(at, taken.project(image(observation), place))
        })
        .collect()
}

fn worst(errors: &[f64]) -> f64 {
    errors.iter().copied().fold(0.0, f64::max)
}

/// Everything of a track but its observations' keypoints, as text.
fn without_keypoints(track: &EditableTrack) -> String {
    let mut bare = track.clone();
    for observation in &mut bare.observations {
        if let Some(measurement) = &mut observation.track {
            measurement.keypoint = None;
        }
    }
    format!("{bare:?}")
}

/// The bar of the two tests below, px: every keypoint placed from the cells
/// is within it of where its photograph shows the place.
const PLACED_BAR_PX: f64 = 0.5;

/// A patch on the flat part of the fold scene is moved one patch width
/// along the direction the fold lies across, to a place 0.9 half-extents
/// past the fold, where the surface is 8 degrees off the patch's plane and
/// 0.13 half-extents behind it. With the fit's cell positions, every other
/// view of the fit has its keypoint within half a pixel of where its
/// photograph shows the place of the surface that the reference's
/// photograph shows at the reference's keypoint (the worst is 0.07 px where
/// this was written). Carried, with no positions, the worst is over 1.2 px
/// (1.48, and the least 0.99): the carried keypoints are the projections of
/// a point of the plane, which the surface has left. The positions change
/// only keypoints:
/// the reference's, the centre, the frame, the verdicts and every other
/// field of the track are those of the carried move, and the report counts
/// the three keypoints placed.
#[test]
fn a_patch_moved_past_a_fold_has_its_keypoints_where_the_photographs_show_the_place() {
    let fold = &*FOLD;
    let reference = fold.fit.reference.expect("a reference");
    let [(placed, report), (carried, plain)] = fold.moved(past_the_fold(fold), &fold.cells());
    assert_eq!(report.cell_positions, CellPositionsUse::Used);
    assert_eq!(report.from_cells, fold.fit.views.len());
    assert_eq!(report.from_cells, 3);
    assert_eq!(plain.cell_positions, CellPositionsUse::NotGiven);
    assert_eq!(plain.from_cells, 0);
    assert_eq!(report.placed, plain.placed);

    let with = errors_px(&fold.fit, &placed, reference, &fold.scene, on_the_fold);
    let without = errors_px(&fold.fit, &carried, reference, &fold.scene, on_the_fold);
    assert!(worst(&with) < PLACED_BAR_PX, "{with:?} px");
    assert!(worst(&without) > 1.2, "{without:?} px");

    assert_eq!(
        keypoint_of(&placed, reference),
        keypoint_of(&carried, reference)
    );
    assert_eq!(without_keypoints(&placed), without_keypoints(&carried));
    assert_eq!(report.center, plain.center);
}

/// The plane of the wrong-pose scene, whose every keypoint is where its
/// photograph shows the point, read through poses that hold each camera 55
/// to 70 px across its line of sight from where the photograph was taken
/// and 4% nearer or farther along it, in turn. A pose at the wrong distance
/// carries a keypoint by the wrong amount: the patch is moved one patch
/// width, 25 px, and a view whose pose is 4% near beside a reference whose
/// pose is 4% far is carried 2 px from where its photograph shows the place
/// the reference's shows at its own carried keypoint. With the fit's cell
/// positions every other view of the fit is within half a pixel of that
/// place (the worst is 0.11 px where this was written); carried, the worst
/// is over 1.2 px (1.89).
#[test]
fn a_patch_moved_through_wrong_poses_has_its_keypoints_where_the_photographs_show_the_place() {
    let (taken, seen) = long_lens_scene();
    let (mut scene, _) = long_lens_scene();
    for (i, centre) in four_views().iter().enumerate() {
        let sight = (WORLD.coords - Vector3::from(*centre)).normalize();
        let (a, b) = basis(sight);
        let turn = (40.0 + 90.0 * i as f64).to_radians();
        let px = 55.0 + 5.0 * i as f64;
        let across = (a * turn.cos() + b * turn.sin()) * (px * DISTANCE / LONG_FOCAL);
        let along = sight * (if i % 2 == 0 { 0.04 } else { -0.04 } * DISTANCE);
        scene.displace_camera(i, across + along);
    }
    let (edited, track) = long_lens_track(&scene, &seen);
    for (i, &at) in seen.iter().enumerate() {
        let off = distance_px(at, scene.project(i, WORLD));
        assert!(off > 50.0, "view {i} is {off} px off");
    }
    let wrong = Fitted::of(scene, edited, &track);
    let reference = wrong.fit.reference.expect("a reference");
    let width = 2.0 * patch_frame_of(&wrong.track).half_extent[0];
    let [(placed, report), (carried, _)] =
        wrong.moved(Vector3::new(width, 0.0, 0.0), &wrong.cells());
    assert_eq!(report.cell_positions, CellPositionsUse::Used);
    assert_eq!(report.from_cells, 3);

    let with = errors_px(&wrong.fit, &placed, reference, &taken, on_the_plane);
    let without = errors_px(&wrong.fit, &carried, reference, &taken, on_the_plane);
    assert!(worst(&with) < PLACED_BAR_PX, "{with:?} px");
    assert!(worst(&without) > 1.2, "{without:?} px");
}

/// Where the fit has no answer the keypoint is carried, to the bit.
///
/// A place two patch widths from the centre is outside the read square,
/// which reaches one and a half: the positions are used, none is placed
/// from them, and the track is the carried one.
///
/// A view whose cells about the place are not matched (here its row is
/// given no match within 4 cell steps of it) has no answer there, and an
/// observation in an image the positions have no row of has none: each is
/// carried,
/// while the fit's other views are placed as they are with every row, and
/// the report counts two.
#[test]
fn a_view_the_fit_has_no_answer_for_is_carried() {
    let fold = &*FOLD;
    let by = past_the_fold(fold);
    let [(outside, report), (carried, _)] = fold.moved(by * 2.0, &fold.cells());
    assert_eq!(report.cell_positions, CellPositionsUse::Used);
    assert_eq!(report.from_cells, 0);
    assert_eq!(format!("{outside:?}"), format!("{carried:?}"));

    let [(all, _), (carried, _)] = fold.moved(by, &fold.cells());
    let reference = fold.fit.reference.expect("a reference");
    let place = keypoint_of(&all, reference).expect("the reference has a keypoint");
    let (first, rest) = (fold.fit.views[0], &fold.fit.views[1..]);

    // The first view's row with no match about the place.
    let mut rows = fold.fit.cell_positions.clone().expect("the positions");
    let per_side = fold.fit.cells_per_side as usize;
    let nearest = (0..rows[0].len())
        .min_by(|&a, &b| {
            let off = |k: usize| distance_px(rows[0][k].map(f64::from), place);
            off(a).total_cmp(&off(b))
        })
        .expect("a cell");
    let mut cleared = 0;
    for k in 0..rows[1].len() {
        let apart = |a: usize, b: usize| a.abs_diff(b) <= 4;
        if apart(k % per_side, nearest % per_side) && apart(k / per_side, nearest / per_side) {
            rows[1][k] = [f32::NAN; 2];
            cleared += 1;
        }
    }
    assert!(cleared > 40, "{cleared} cells");
    let unmatched = MaskedPlaneCellPositions {
        rows: &rows,
        ..fold.cells()
    };
    // The same fit without its first view.
    let whole = fold.fit.cell_positions.as_ref().expect("the positions");
    let fewer_rows: Vec<Vec<[f32; 2]>> = std::iter::once(whole[0].clone())
        .chain(whole[2..].iter().cloned())
        .collect();
    let whole_images = fold.cells().images;
    let fewer_images = [&whole_images[..1], &whole_images[2..]].concat();
    let not_a_view = MaskedPlaneCellPositions {
        images: &fewer_images,
        rows: &fewer_rows,
        ..fold.cells()
    };
    for cells in [unmatched, not_a_view] {
        let [(placed, report), _] = fold.moved(by, &cells);
        assert_eq!(report.cell_positions, CellPositionsUse::Used);
        assert_eq!(report.from_cells, 2);
        assert_eq!(keypoint_of(&placed, first), keypoint_of(&carried, first));
        assert_ne!(keypoint_of(&all, first), keypoint_of(&carried, first));
        for &view in rest {
            assert_eq!(keypoint_of(&placed, view), keypoint_of(&all, view));
        }
    }
}

/// One cell matched in the wrong place does not move the answer. The cell
/// nearest the place the patch moves to has its position in one view put 3
/// px from where it was, as a cell of repeating texture matched one period
/// off would be. The keypoint that view is given moves by under 0.05 px
/// (0.016 where this was written): the cell lies far from the straight-line
/// fit of the cells about the place and is left out of it. A fit that kept
/// it moves the keypoint by 0.24 px, a share of the 3 px.
#[test]
fn a_cell_matched_in_the_wrong_place_does_not_move_the_keypoint() {
    let fold = &*FOLD;
    let by = past_the_fold(fold);
    let [(clean, _), _] = fold.moved(by, &fold.cells());
    let reference = fold.fit.reference.expect("a reference");
    let place = keypoint_of(&clean, reference).expect("the reference has a keypoint");
    let mut rows = fold.fit.cell_positions.clone().expect("the positions");
    let nearest = (0..rows[0].len())
        .min_by(|&a, &b| {
            let off = |k: usize| distance_px(rows[0][k].map(f64::from), place);
            off(a).total_cmp(&off(b))
        })
        .expect("a cell");
    assert!(rows[1][nearest][0].is_finite(), "the view matched the cell");
    rows[1][nearest][0] += 3.0;
    let wrong = MaskedPlaneCellPositions {
        rows: &rows,
        ..fold.cells()
    };
    let [(placed, report), _] = fold.moved(by, &wrong);
    assert_eq!(report.from_cells, 3);
    let view = fold.fit.views[0];
    let moved = distance_px(
        keypoint_of(&placed, view).expect("a keypoint"),
        keypoint_of(&clean, view).expect("a keypoint"),
    );
    assert!(moved < 0.05, "{moved} px");
    for &other in &fold.fit.views[1..] {
        assert_eq!(keypoint_of(&placed, other), keypoint_of(&clean, other));
    }
}

/// Cell positions that cannot be read for the track place nothing: the move
/// is the carried one, to the bit, and the report says why they were
/// ignored. Each case here changes one thing: a row is missing; two rows
/// are of one image; two `in` observations of the track are in one image of
/// the fit.
/// A fit that reported no positions has none to give.
///
/// The positions hold places in the photographs, so they are used on the
/// track with its patch turned a degree or made a tenth larger about its
/// centre, and with the reference's keypoint a pixel, or another view's 30
/// px, from where the fit read it, as a later fit of the centre leaves
/// them: three keypoints are placed each time. A track can hold a second
/// observation in an image, turned `out`: the row of that image is then of
/// the `in` one, here the later of the two, three keypoints are placed,
/// and the `out` one is carried. With both `out` neither is placed, and a
/// single `out` observation in an image of the fit is placed.
#[test]
fn cell_positions_that_cannot_be_read_for_the_track_are_ignored_and_the_report_says_why() {
    let fold = &*FOLD;
    let by = past_the_fold(fold);
    let cells = fold.cells();
    let reference = fold.fit.reference.expect("a reference");
    let rows = fold.fit.cell_positions.as_ref().expect("the positions");

    let ignored =
        |track: &EditableTrack, cells: &MaskedPlaneCellPositions<'_>, why: &'static str| {
            let (placed, report) =
                translate_patch(track, &fold.edited, by, Some(cells)).expect("a move");
            let (carried, _) = translate_patch(track, &fold.edited, by, None).expect("a move");
            assert_eq!(report.cell_positions, CellPositionsUse::Ignored(why));
            assert_eq!(report.from_cells, 0);
            assert_eq!(format!("{placed:?}"), format!("{carried:?}"));
        };
    let with_keypoint_moved = |observation: usize, by: f32| {
        let mut track = fold.track.clone();
        let measurement = track.observations[observation].track.as_mut();
        let keypoint = measurement.and_then(|m| m.keypoint.as_mut()).expect("one");
        keypoint[0] += by;
        track
    };

    let a_row_short = MaskedPlaneCellPositions {
        rows: &rows[..rows.len() - 1],
        ..cells
    };
    ignored(
        &fold.track,
        &a_row_short,
        "its cell positions are not one row of every cell for each image",
    );
    let mut twice = cells.images.to_vec();
    twice[2] = twice[1];
    let one_image_twice = MaskedPlaneCellPositions {
        images: &twice,
        ..cells
    };
    ignored(
        &fold.track,
        &one_image_twice,
        "two of its rows are of one image",
    );
    let mut two_in_one = fold.track.clone();
    two_in_one.observations[fold.fit.views[0]].image =
        two_in_one.observations[fold.fit.views[1]].image;
    ignored(
        &two_in_one,
        &cells,
        "two `in` observations of this track are in one image of the fit",
    );

    let frame = patch_frame_of(&fold.track);
    let (turned, _) =
        tilt_patch(&fold.track, &fold.edited, tilted(frame.normal(), 1.0, 0.0)).expect("a turn");
    let (resized, _) = resize_patch(&fold.track, &fold.edited, frame.half_extent[0] * 1.1, None)
        .expect("a resize");
    let refitted = [
        with_keypoint_moved(reference, 1.0),
        with_keypoint_moved(fold.fit.views[1], 30.0),
    ];
    for track in [&turned, &resized, &refitted[0], &refitted[1]] {
        assert_ne!(format!("{track:?}"), format!("{:?}", fold.track));
        let (_, report) = translate_patch(track, &fold.edited, by, Some(&cells)).expect("a move");
        assert_eq!(report.cell_positions, CellPositionsUse::Used);
        assert_eq!(report.from_cells, 3);
    }

    // Two observations in the first view's image: the earlier one `out`,
    // the later one `in`.
    let first = fold.fit.views[0];
    let mut doubled = fold.track.clone();
    let second = doubled.observations[first].clone();
    doubled.observations[first].verdict = Verdict::Out;
    doubled.observations[first].pinned = false;
    doubled.observations.push(second);
    let last = doubled.observations.len() - 1;
    let (first, last) = (last, first);
    let (placed, report) =
        translate_patch(&doubled, &fold.edited, by, Some(&cells)).expect("a move");
    let (carried, _) = translate_patch(&doubled, &fold.edited, by, None).expect("a move");
    assert_eq!(report.cell_positions, CellPositionsUse::Used);
    assert_eq!(report.from_cells, 3);
    assert_eq!(keypoint_of(&placed, last), keypoint_of(&carried, last));
    assert_ne!(keypoint_of(&placed, first), keypoint_of(&carried, first));
    // With both `out`, nothing says which the row is of, and neither is
    // placed; a single `out` observation in the image is.
    let mut both_out = doubled.clone();
    both_out.observations[first].verdict = Verdict::Out;
    both_out.observations[first].pinned = false;
    let mut one_out = fold.track.clone();
    one_out.observations[last].verdict = Verdict::Out;
    one_out.observations[last].pinned = false;
    for (track, count) in [(&both_out, 2), (&one_out, 3)] {
        let (_, report) = translate_patch(track, &fold.edited, by, Some(&cells)).expect("a move");
        assert_eq!(report.cell_positions, CellPositionsUse::Used);
        assert_eq!(report.from_cells, count);
    }

    let mut silent = fold.fit.clone();
    silent.cell_positions = None;
    assert!(silent.cell_positions_view().is_none());
}

/// A row of the positions is of its photograph, whatever index the
/// observation in that photograph has when the patch is moved. With two of
/// the fit's views exchanged in the track, the three keypoints placed are
/// within 0.2 px of where their own photographs show the place, as
/// on the track the fit read. With one view turned `out` and dropped, so
/// that every later observation has the index before its own, the two
/// views left are placed within the same bar. Rows read by the index the
/// fit gave put the exchanged views 0.43 and 0.54 px off.
#[test]
fn rows_are_read_by_image_when_the_observations_are_reordered_or_removed() {
    let fold = &*FOLD;
    let by = past_the_fold(fold);
    let cells = fold.cells();
    let image_of = |observation: usize| fold.track.observations[observation].image;
    let reference_image = image_of(fold.fit.reference.expect("a reference"));
    let now = |track: &EditableTrack, image: u32| {
        (track.observations.iter())
            .position(|o| o.image == image)
            .expect("the image is observed")
    };

    let (a, b) = (fold.fit.views[0], fold.fit.views[1]);
    let mut exchanged = fold.track.clone();
    exchanged.observations.swap(a, b);
    let mut marked = fold.track.clone();
    marked.observations[fold.fit.views.iter().copied().min().expect("a view")].verdict =
        Verdict::Out;
    let (dropped, _) = marked.drop_out_observations().expect("one is out");
    // The reference's image is observed at another index than the fit's.
    assert_ne!(
        now(&dropped, reference_image),
        fold.fit.reference.expect("a reference")
    );

    for (track, views) in [(&exchanged, 3), (&dropped, 2)] {
        let (placed, report) =
            translate_patch(track, &fold.edited, by, Some(&cells)).expect("a move");
        assert_eq!(report.cell_positions, CellPositionsUse::Used);
        assert_eq!(report.from_cells, views);
        let naming = now(&placed, reference_image);
        let errors = errors_px(&fold.fit, &placed, naming, &fold.scene, on_the_fold);
        assert_eq!(errors.len(), views);
        assert!(worst(&errors) < 0.2, "{errors:?} px");
    }
}

/// A drag through an `out` observation in an image of the fit, its keypoint
/// 3 px from where the fit read it, reads the place through the fit's
/// reference and not through the dragged observation: the dragged sighting
/// is carried onto the pixel, the reference is carried, and the two other
/// views are within half a pixel of where their photographs show the place
/// the reference's shows at its carried keypoint. Read through the dragged
/// observation, the reference is placed and the report counts three.
#[test]
fn a_drag_through_an_out_observation_reads_the_cells_at_the_reference() {
    let fold = &*FOLD;
    let dragged = fold.fit.views[0];
    let reference = fold.fit.reference.expect("a reference");
    let cells = fold.cells();
    let [(across, _), _] = fold.moved(past_the_fold(fold), &cells);
    let target = keypoint_of(&across, dragged).expect("a keypoint");
    let mut track = fold.track.clone();
    let stale = &mut track.observations[dragged];
    stale.verdict = Verdict::Out;
    stale.pinned = false;
    let measurement = stale.track.as_mut();
    measurement.and_then(|m| m.keypoint.as_mut()).expect("one")[0] += 3.0;

    let through = Viewpoint::Observation(dragged);
    let (placed, report) =
        translate_patch_to_pixel(&track, &fold.edited, through, target, Some(&cells))
            .expect("a drag");
    let (carried, _) =
        translate_patch_to_pixel(&track, &fold.edited, through, target, None).expect("a drag");
    assert_eq!(report.cell_positions, CellPositionsUse::Used);
    assert_eq!(report.from_cells, 2);
    for kept in [dragged, reference] {
        assert_eq!(keypoint_of(&placed, kept), keypoint_of(&carried, kept));
    }
    let mut errors = errors_px(&fold.fit, &placed, reference, &fold.scene, on_the_fold);
    // The dragged observation is carried; the other two are placed.
    errors.remove(0);
    assert_eq!(errors.len(), 2);
    assert!(worst(&errors) < PLACED_BAR_PX, "{errors:?} px");
}

/// Half a patch width toward the fold, 0.1 half-extents short of it, the
/// cells about the place lie on both sides of the crease, and the straight
/// fit through them rounds it: the placed keypoints are farther from where
/// the photographs show the place than the carried ones, which on this
/// side of the fold are projections of a point of the surface (the worst
/// placed is 0.26 px off and the worst carried 0.04 px).
#[test]
fn a_place_beside_the_crease_is_read_less_well_than_it_is_carried() {
    let fold = &*FOLD;
    let reference = fold.fit.reference.expect("a reference");
    let [(placed, report), (carried, _)] = fold.moved(past_the_fold(fold) * 0.5, &fold.cells());
    assert_eq!(report.from_cells, 3);
    let with = errors_px(&fold.fit, &placed, reference, &fold.scene, on_the_fold);
    let without = errors_px(&fold.fit, &carried, reference, &fold.scene, on_the_fold);
    assert!(worst(&without) < 0.1, "{without:?} px");
    assert!(worst(&with) > 0.15 && worst(&with) < 0.4, "{with:?} px");
}

/// The reason a translation gives for ignoring cell positions where no row
/// of them is of an `in` observation of the track.
const NO_IN_OBSERVATION: &str =
    "no `in` observation of this track is in the image of the fit's reference";

/// The reason a translation gives for ignoring cell positions where rows of
/// them are of `in` observations and none has a keypoint that names the
/// place.
const NO_NAMING_KEYPOINT: &str =
    "no `in` observation of this track in an image of the fit has a keypoint that names the place";

/// `track` with the keypoint of `observation` removed, as a sighting never
/// localized is.
fn never_localized(track: &EditableTrack, observation: usize) -> EditableTrack {
    let mut track = track.clone();
    let measurement = track.observations[observation].track.as_mut();
    measurement.expect("a measurement").keypoint = None;
    track
}

/// `track` with `observation` turned `out` and unpinned.
fn turned_out(track: &EditableTrack, observation: usize) -> EditableTrack {
    let mut track = track.clone();
    track.observations[observation].verdict = Verdict::Out;
    track.observations[observation].pinned = false;
    track
}

/// The observations of `track` that can name a place of `cells` besides the
/// one in the image of the fit's reference: `in`, with a keypoint, in an
/// image of another row.
fn other_namers(track: &EditableTrack, cells: &MaskedPlaneCellPositions<'_>) -> Vec<usize> {
    (0..track.observations.len())
        .filter(|&k| {
            let observation = &track.observations[k];
            observation.verdict == Verdict::In
                && keypoint_of(track, k).is_some()
                && cells.images[1..].contains(&observation.image)
        })
        .collect()
}

/// The one of `candidates`, observations of `track`, that the masked fit's
/// rule for its reference picks among them, worked out here from the
/// cameras the scene's photographs were taken with: the one whose direction
/// from the patch's centre to its camera is nearest the mean of the
/// candidates' directions. With it, how much farther from that mean the
/// next nearest candidate is, degrees.
fn nearest_the_mean(scene: &Scene, track: &EditableTrack, candidates: &[usize]) -> (usize, f64) {
    let centre = patch_frame_of(track).center.coords;
    let direction = |k: usize| {
        let (camera, _) = scene.ray(track.observations[k].image as usize, [0.0, 0.0]);
        (camera - centre).normalize()
    };
    let mean = (candidates.iter())
        .fold(Vector3::zeros(), |sum, &k| sum + direction(k))
        .normalize();
    let mut off: Vec<(f64, usize)> = (candidates.iter())
        .map(|&k| {
            (
                direction(k).dot(&mean).clamp(-1.0, 1.0).acos().to_degrees(),
                k,
            )
        })
        .collect();
    off.sort_by(|a, b| a.0.total_cmp(&b.0));
    (off[0].1, off[1].0 - off[0].0)
}

/// `cells` with the rows after the first, and their images, in `order`.
fn rows_in_order(
    cells: &MaskedPlaneCellPositions<'_>,
    order: &[usize],
) -> (Vec<u32>, Vec<Vec<[f32; 2]>>) {
    let rows = std::iter::once(0).chain(order.iter().copied());
    (
        rows.clone().map(|row| cells.images[row]).collect(),
        rows.map(|row| cells.rows[row].clone()).collect(),
    )
}

/// The fold's track with the observation of the view opposite the fit's
/// reference exchanged with the last of the fit's other views in the
/// track's list, so that the view the fit's rule picks with the reference
/// away is after the two others. A row is read by its image, so the
/// positions are read for this track as for the one the fit read.
fn opposite_view_last(fold: &Fitted) -> EditableTrack {
    let (opposite, _) = nearest_the_mean(&fold.scene, &fold.track, &fold.fit.views);
    let last = (fold.fit.views.iter().copied()).max().expect("a view");
    let mut track = fold.track.clone();
    track.observations.swap(opposite, last);
    track
}

/// Where the observation in the image of the fit's reference cannot name
/// the place, another view of the fit does, and it is the one the fit's
/// rule for its reference picks among the views that can: the one whose
/// direction from the patch's centre is nearest the mean of theirs. The
/// fold's four views stand evenly about the patch's normal, so with the
/// reference's away that is the view opposite it, 16 degrees from the mean
/// of the three where the two others are 26.
///
/// Three tracks, each moved one patch width across the fold: the
/// reference's observation dropped; turned `out`, its keypoint 3 px from
/// where the fit read it; and never localized. On each the report names
/// that view and says it is not the reference, the view keeps its carried
/// keypoint, and every other observation in an image of the fit is within
/// half a pixel of where its photograph shows the place the naming view's
/// shows at its carried keypoint (the worst is 0.07 px where this was
/// written), where the worst of the carried ones is over 0.8 px from it
/// (0.91 for the two other views). Those are the two other views, and with them the observation in
/// the reference's image where the track has one: an `out` one and one
/// never localized are placed from the reference's row as any other row's
/// observation is.
///
/// The choice is by that rule and not by the order of the rows or of the
/// observations: it is the same observation with the rows after the first
/// in each of their six orders, in four of which another view's row comes
/// first, and the tracks have that view's observation after the two others
/// ([`opposite_view_last`]), so it is not the earliest of the observations
/// that can name the place.
///
/// With the reference able to name the place it does, and the report says
/// so; with no positions the report names no observation.
#[test]
fn another_view_names_the_place_where_the_reference_cannot() {
    let fold = &*FOLD;
    let by = past_the_fold(fold);
    let cells = fold.cells();
    let reference = fold.fit.reference.expect("a reference");
    let reference_image = fold.track.observations[reference].image;

    let [(_, used), (_, plain)] = fold.moved(by, &cells);
    let by_reference = NamingObservation {
        observation: reference,
        image: reference_image,
        reference: true,
    };
    assert_eq!(used.naming, Some(by_reference));
    assert_eq!(plain.naming, None);

    let base = opposite_view_last(fold);
    let mut dropped = base.clone();
    dropped.observations.remove(reference);
    let mut out = turned_out(&base, reference);
    let stale = out.observations[reference].track.as_mut();
    stale.and_then(|m| m.keypoint.as_mut()).expect("one")[0] += 3.0;
    let unlocalized = never_localized(&base, reference);

    let orders = [
        [1, 2, 3],
        [1, 3, 2],
        [2, 1, 3],
        [2, 3, 1],
        [3, 1, 2],
        [3, 2, 1],
    ];
    for (track, count) in [(&dropped, 2), (&out, 3), (&unlocalized, 3)] {
        let candidates = other_namers(track, &cells);
        assert_eq!(candidates.len(), 3);
        let (chosen, gap) = nearest_the_mean(&fold.scene, track, &candidates);
        assert!(gap > 5.0, "the next nearest is {gap} degrees farther");
        assert_ne!(chosen, candidates[0]);
        let naming = NamingObservation {
            observation: chosen,
            image: track.observations[chosen].image,
            reference: false,
        };
        let (carried, _) = translate_patch(track, &fold.edited, by, None).expect("a move");
        let mut another_row_first = 0;
        for order in orders {
            let (images, rows) = rows_in_order(&cells, &order);
            let reordered = MaskedPlaneCellPositions {
                images: &images,
                rows: &rows,
                ..cells
            };
            another_row_first += usize::from(images[1] != naming.image);
            let (placed, report) =
                translate_patch(track, &fold.edited, by, Some(&reordered)).expect("a move");
            assert_eq!(report.cell_positions, CellPositionsUse::Used);
            assert_eq!(report.naming, Some(naming), "rows in order {order:?}");
            assert_eq!(report.from_cells, count);
            assert_eq!(keypoint_of(&placed, chosen), keypoint_of(&carried, chosen));
            let with = errors_px(&fold.fit, &placed, chosen, &fold.scene, on_the_fold);
            let without = errors_px(&fold.fit, &carried, chosen, &fold.scene, on_the_fold);
            assert_eq!(with.len(), count);
            assert!(worst(&with) < PLACED_BAR_PX, "{with:?} px");
            assert!(worst(&without) > 0.8, "{without:?} px");
        }
        assert_eq!(another_row_first, 4);

        // A move too small to change the track names the same observation.
        let (still, report) =
            translate_patch(track, &fold.edited, Vector3::zeros(), Some(&cells)).expect("a move");
        assert!(!report.changed);
        assert_eq!(report.cell_positions, CellPositionsUse::Used);
        assert_eq!(report.naming, Some(naming));
        assert_eq!(format!("{still:?}"), format!("{track:?}"));
    }
}

/// A patch at infinity has every camera along the reverse of its bearing,
/// so the views that can name the place are all as near the mean of their
/// directions as one another, and the tie goes to the earliest observation.
/// The fold's track, with the view opposite the reference after the two
/// others and the reference's observation dropped, is made a bearing: the
/// earliest of the three observations names the place. As the finite point
/// it was, the same track has the last of them name it.
#[test]
fn the_earliest_view_that_can_names_the_place_of_a_patch_at_infinity() {
    let fold = &*FOLD;
    let cells = fold.cells();
    let reference = fold.fit.reference.expect("a reference");
    let mut finite = opposite_view_last(fold);
    finite.observations.remove(reference);
    let mut bearing = as_bearing(&opposite_view_last(fold), &fold.edited);
    bearing.observations.remove(reference);
    assert_eq!(patch_frame_of(&bearing).w, 0.0);
    let candidates = other_namers(&bearing, &cells);
    assert_eq!(candidates.len(), 3);

    let named_by = |track: &EditableTrack| {
        let by = Vector3::new(0.5 * patch_frame_of(track).half_extent[0], 0.0, 0.0);
        let (_, report) = translate_patch(track, &fold.edited, by, Some(&cells)).expect("a move");
        assert!(report.changed);
        assert_eq!(report.cell_positions, CellPositionsUse::Used);
        let naming = report.naming.expect("a naming observation");
        assert!(!naming.reference);
        assert_eq!(naming.image, track.observations[naming.observation].image);
        naming.observation
    };
    assert_eq!(named_by(&bearing), candidates[0]);
    assert_eq!(named_by(&finite), candidates[2]);
}

/// A view other than the reference has a row with gaps, so the place can
/// have no answer through it where the reference's row has one. With the
/// reference's observation dropped and the row of the view that then names
/// the place given no match within 4 cell steps of it, the positions are
/// used, the report names that view, no keypoint is placed and the track is
/// the carried one, to the bit: the place is not tried through another
/// view, though the two other rows hold it. With the reference's
/// observation there, the same rows place the two other views through the
/// reference's row.
#[test]
fn a_place_the_naming_views_row_does_not_hold_has_no_answer() {
    let fold = &*FOLD;
    let by = past_the_fold(fold);
    let cells = fold.cells();
    let reference = fold.fit.reference.expect("a reference");
    let mut dropped = fold.track.clone();
    dropped.observations.remove(reference);
    let (chosen, _) = nearest_the_mean(&fold.scene, &dropped, &other_namers(&dropped, &cells));
    let image = dropped.observations[chosen].image;
    let row = (cells.images.iter())
        .position(|&of| of == image)
        .expect("a row");
    assert_ne!(row, 0);

    let (carried, _) = translate_patch(&dropped, &fold.edited, by, None).expect("a move");
    let place = keypoint_of(&carried, chosen).expect("a keypoint");
    let mut rows = fold.fit.cell_positions.clone().expect("the positions");
    let per_side = fold.fit.cells_per_side as usize;
    let off = |cell: [f32; 2]| distance_px(cell.map(f64::from), place);
    let nearest = (0..rows[row].len())
        .filter(|&k| off(rows[row][k]).is_finite())
        .min_by(|&a, &b| off(rows[row][a]).total_cmp(&off(rows[row][b])))
        .expect("a matched cell");
    let mut cleared = 0;
    for k in 0..rows[row].len() {
        let apart = |a: usize, b: usize| a.abs_diff(b) <= 4;
        if apart(k % per_side, nearest % per_side) && apart(k / per_side, nearest / per_side) {
            rows[row][k] = [f32::NAN; 2];
            cleared += 1;
        }
    }
    assert!(cleared > 40, "{cleared} cells");
    let unmatched = MaskedPlaneCellPositions {
        rows: &rows,
        ..cells
    };

    let (placed, report) =
        translate_patch(&dropped, &fold.edited, by, Some(&unmatched)).expect("a move");
    assert_eq!(report.cell_positions, CellPositionsUse::Used);
    let naming = report.naming.expect("a naming observation");
    assert_eq!((naming.observation, naming.reference), (chosen, false));
    assert_eq!(report.from_cells, 0);
    assert_eq!(format!("{placed:?}"), format!("{carried:?}"));
    // The whole rows have the answer through that view.
    let (_, whole) = translate_patch(&dropped, &fold.edited, by, Some(&cells)).expect("a move");
    assert_eq!(whole.from_cells, 2);
    // And these rows have it through the reference's.
    let [(_, through_reference), _] = fold.moved(by, &unmatched);
    assert!(through_reference.naming.expect("one").reference);
    assert_eq!(through_reference.from_cells, 2);
}

/// Only an `in` observation's keypoint names the place. Where no
/// observation can name it the positions are ignored with the reason, the
/// report names no observation, and the move is the one with no positions,
/// to the bit; a move too small to change the track reports the same.
///
/// No row is of an `in` observation: every view of the fit is turned
/// `out`, or the positions are of images the track does not observe.
///
/// Rows are of `in` observations and none has a keypoint: every view of
/// the fit was never localized; the reference's observation is `out` and
/// the three others were never localized; the reference's was never
/// localized and the three others are `out`. An observation never localized
/// is given the projection of the moved centre, a pixel from its pose and
/// not from its photograph, and the positions are not read at it: on the
/// first of these tracks every view has that projection, over 0.9 px from
/// the keypoint the positions place on the track the fit read.
#[test]
fn cell_positions_are_ignored_where_no_observation_can_name_the_place() {
    let fold = &*FOLD;
    let reference = fold.fit.reference.expect("a reference");
    let by = past_the_fold(fold);
    let cells = fold.cells();
    let views = &fold.fit.views;
    let every = |change: fn(&EditableTrack, usize) -> EditableTrack, of: &[usize]| {
        (of.iter()).fold(fold.track.clone(), |track, &k| change(&track, k))
    };
    let all: Vec<usize> = std::iter::once(reference)
        .chain(views.iter().copied())
        .collect();

    let all_out = every(turned_out, &all);
    let elsewhere: Vec<u32> = cells.images.iter().map(|image| image + 100).collect();
    let unobserved = MaskedPlaneCellPositions {
        images: &elsewhere,
        ..cells
    };
    let none_localized = every(never_localized, &all);
    let reference_out = turned_out(&every(never_localized, views), reference);
    let others_out = never_localized(&every(turned_out, views), reference);

    for (track, cells, why) in [
        (&all_out, &cells, NO_IN_OBSERVATION),
        (&fold.track, &unobserved, NO_IN_OBSERVATION),
        (&none_localized, &cells, NO_NAMING_KEYPOINT),
        (&reference_out, &cells, NO_NAMING_KEYPOINT),
        (&others_out, &cells, NO_NAMING_KEYPOINT),
    ] {
        let step = |by, cells| translate_patch(track, &fold.edited, by, cells).expect("a move");
        let (placed, report) = step(by, Some(cells));
        let (carried, plain) = step(by, None);
        assert!(report.changed);
        assert_eq!(report.cell_positions, CellPositionsUse::Ignored(why));
        assert_eq!(report.naming, None);
        assert_eq!(report.from_cells, 0);
        assert_eq!(plain.cell_positions, CellPositionsUse::NotGiven);
        assert_eq!(format!("{placed:?}"), format!("{carried:?}"));
        for observation in 0..track.observations.len() {
            let bits = |track: &EditableTrack| {
                let measurement = track.observations[observation].track.as_ref();
                let keypoint = measurement.and_then(|m| m.keypoint).expect("a keypoint");
                keypoint.map(f32::to_bits)
            };
            assert_eq!(bits(&placed), bits(&carried), "observation {observation}");
        }

        let (still, report) = step(Vector3::zeros(), Some(cells));
        assert!(!report.changed);
        assert_eq!(report.cell_positions, CellPositionsUse::Ignored(why));
        assert_eq!(report.naming, None);
        assert_eq!(format!("{still:?}"), format!("{track:?}"));
    }

    // Each view never localized has the projection of the moved centre, and
    // none is placed from the cells, as each is on the track the fit read.
    let (placed, report) =
        translate_patch(&none_localized, &fold.edited, by, Some(&cells)).expect("a move");
    let [(with_keypoints, used), _] = fold.moved(by, &cells);
    assert_eq!(used.cell_positions, CellPositionsUse::Used);
    for &view in &all {
        let at = keypoint_of(&placed, view).expect("a keypoint");
        let image = fold.track.observations[view].image as usize;
        assert!(distance_px(at, fold.scene.project(image, report.center)) < 1e-3);
    }
    for &view in views {
        let apart = distance_px(
            keypoint_of(&placed, view).expect("a keypoint"),
            keypoint_of(&with_keypoints, view).expect("a keypoint"),
        );
        assert!(apart > 0.9, "view {view} is {apart} px from its placed one");
    }
}

/// A drag through an observation that cannot name the place, one turned
/// `out` and one in no image of the positions, leaves the place to be named
/// as a plain translation names it. With the reference never localized,
/// that is the view the fit's rule picks among the views that can name it:
/// the report names it and says it is not the reference, the dragged
/// sighting is carried onto the pixel, and the observations placed, the
/// reference's among them, are within half a pixel of where their
/// photographs show the place the naming view's shows at its carried
/// keypoint. With every other view of the fit never localized as well, no
/// observation can name the place: the positions are ignored with the
/// reason, and the drag is the one with no positions, to the bit. With the
/// reference's keypoint the same drags read the place through the reference
/// (`a_drag_through_an_out_observation_reads_the_cells_at_the_reference`,
/// `a_drag_through_an_observation_the_fit_has_no_row_of_reads_the_cells_at_the_reference`).
#[test]
fn a_drag_through_an_observation_that_cannot_name_the_place_leaves_it_to_the_views_that_can() {
    let fold = &*FOLD;
    let dragged = fold.fit.views[0];
    let reference = fold.fit.reference.expect("a reference");
    let whole = fold.cells();
    let [(across, _), _] = fold.moved(past_the_fold(fold), &whole);
    let target = keypoint_of(&across, dragged).expect("a keypoint");
    let through = Viewpoint::Observation(dragged);

    // The positions without the dragged view's row.
    let rows: Vec<Vec<[f32; 2]>> = [&whole.rows[..1], &whole.rows[2..]].concat();
    let images = [&whole.images[..1], &whole.images[2..]].concat();
    let no_row = MaskedPlaneCellPositions {
        images: &images,
        rows: &rows,
        ..whole
    };
    let unlocalized = never_localized(&fold.track, reference);
    // The dragged observation `out`, and the one in no image of the
    // positions.
    let out = turned_out(&unlocalized, dragged);
    let in_no_image = unlocalized.clone();

    for (track, cells) in [(&out, &whole), (&in_no_image, &no_row)] {
        let drag = |track: &EditableTrack, cells| {
            translate_patch_to_pixel(track, &fold.edited, through, target, cells).expect("a drag")
        };
        // The two views of the fit besides the reference and the dragged one.
        let candidates: Vec<usize> = (other_namers(track, cells).into_iter())
            .filter(|&k| k != dragged)
            .collect();
        assert_eq!(candidates.len(), 2);
        let (placed, report) = drag(track, Some(cells));
        let (carried, plain) = drag(track, None);
        assert_eq!(report.cell_positions, CellPositionsUse::Used);
        let naming = report.naming.expect("a naming observation");
        assert!(candidates.contains(&naming.observation));
        assert_eq!(naming.image, track.observations[naming.observation].image);
        assert!(!naming.reference);
        // The reference, never localized, and the other view are placed.
        assert_eq!(report.from_cells, 2);
        for kept in [dragged, naming.observation] {
            assert_eq!(keypoint_of(&placed, kept), keypoint_of(&carried, kept));
        }
        assert_eq!(report.pixel, plain.pixel);
        assert!(distance_px(report.pixel, target) < 1e-3);
        let named = naming.observation;
        let errors: Vec<f64> = errors_px(&fold.fit, &placed, named, &fold.scene, on_the_fold)
            .into_iter()
            .zip(
                fold.cells()
                    .images
                    .iter()
                    .filter(|&&image| image != naming.image),
            )
            .filter(|&(_, &image)| image != track.observations[dragged].image)
            .map(|(error, _)| error)
            .collect();
        assert_eq!(errors.len(), 2);
        assert!(worst(&errors) < PLACED_BAR_PX, "{errors:?} px");

        // No other view with a keypoint.
        let bare = (candidates.iter()).fold(track.clone(), |track, &k| never_localized(&track, k));
        let (placed, report) = drag(&bare, Some(cells));
        let (carried, plain) = drag(&bare, None);
        assert!(report.changed);
        assert_eq!(
            report.cell_positions,
            CellPositionsUse::Ignored(NO_NAMING_KEYPOINT)
        );
        assert_eq!(report.naming, None);
        assert_eq!(report.from_cells, 0);
        assert_eq!(format!("{placed:?}"), format!("{carried:?}"));
        assert_eq!(report.pixel, plain.pixel);
        assert!(distance_px(report.pixel, target) < 1e-3);
    }
}

/// An observation whose keypoint the move does not carry to a pixel has
/// none after it, and names no place.
///
/// The patch is moved three camera distances along the direction to the
/// reference's camera less the direction to the camera opposite it. The
/// moved centre is behind the reference's camera, which is left with no
/// keypoint, and in front of the three others. A view of the fit whose
/// keypoint the move does carry then names the place, and the report says
/// which. The place is far outside the read square, so it has no answer: no
/// keypoint is placed and the track is the carried one, to the bit.
///
/// Moved to twice the reference camera's distance along the line from the
/// centre to that camera, the centre is behind every camera and no
/// observation is left a keypoint: the positions are ignored with the
/// reason, and the move is the one with no positions, to the bit.
#[test]
fn an_observation_the_move_leaves_no_keypoint_does_not_name_the_place() {
    let fold = &*FOLD;
    let reference = fold.fit.reference.expect("a reference");
    let frame = patch_frame_of(&fold.track);
    let toward = |observation: usize| {
        let image = fold.track.observations[observation].image as usize;
        fold.scene.ray(image, [0.0, 0.0]).0 - frame.center.coords
    };
    let on_axes = |d: Vector3<f64>| {
        Vector3::new(
            d.dot(&frame.u_axis),
            d.dot(&frame.v_axis),
            d.dot(&frame.normal()),
        )
    };
    let (opposite, _) = nearest_the_mean(&fold.scene, &fold.track, &fold.fit.views);
    let d = (toward(reference).normalize() - toward(opposite).normalize()) * (3.0 * DISTANCE);
    let [(placed, report), (carried, _)] = fold.moved(on_axes(d), &fold.cells());
    assert!(report.changed);
    assert_eq!(keypoint_of(&placed, reference), None);
    for &view in &fold.fit.views {
        assert!(keypoint_of(&placed, view).is_some(), "view {view}");
    }
    assert_eq!(report.cell_positions, CellPositionsUse::Used);
    let naming = report.naming.expect("a naming observation");
    assert!(!naming.reference);
    assert!(fold.fit.views.contains(&naming.observation));
    assert_eq!(report.from_cells, 0);
    assert_eq!(format!("{placed:?}"), format!("{carried:?}"));

    let [(placed, report), (carried, _)] =
        fold.moved(on_axes(toward(reference) * 2.0), &fold.cells());
    assert!(report.changed);
    for observation in 0..placed.observations.len() {
        assert_eq!(keypoint_of(&placed, observation), None);
    }
    assert_eq!(
        report.cell_positions,
        CellPositionsUse::Ignored(NO_NAMING_KEYPOINT)
    );
    assert_eq!(report.naming, None);
    assert_eq!(report.from_cells, 0);
    assert_eq!(format!("{placed:?}"), format!("{carried:?}"));
}

/// A drag through an observation in no image of the fit reads the place as
/// a plain translation does, through the fit's reference: the dragged
/// sighting lands on the pixel, carried, and the two other observations in
/// images of the fit are placed within half a pixel of where their
/// photographs show the place the reference's shows at its carried
/// keypoint.
#[test]
fn a_drag_through_an_observation_the_fit_has_no_row_of_reads_the_cells_at_the_reference() {
    let fold = &*FOLD;
    let dragged = fold.fit.views[0];
    let reference = fold.fit.reference.expect("a reference");
    let whole = fold.cells();
    let [(across, _), _] = fold.moved(past_the_fold(fold), &whole);
    let target = keypoint_of(&across, dragged).expect("a keypoint");
    // The positions without the dragged view's row.
    let rows: Vec<Vec<[f32; 2]>> = [&whole.rows[..1], &whole.rows[2..]].concat();
    let images = [&whole.images[..1], &whole.images[2..]].concat();
    let cells = MaskedPlaneCellPositions {
        images: &images,
        rows: &rows,
        ..whole
    };
    let through = Viewpoint::Observation(dragged);
    let (placed, report) =
        translate_patch_to_pixel(&fold.track, &fold.edited, through, target, Some(&cells))
            .expect("a drag");
    let (carried, _) =
        translate_patch_to_pixel(&fold.track, &fold.edited, through, target, None).expect("a drag");
    assert_eq!(report.cell_positions, CellPositionsUse::Used);
    assert_eq!(report.from_cells, 2);
    assert_eq!(
        keypoint_of(&placed, dragged),
        keypoint_of(&carried, dragged)
    );
    assert_eq!(
        keypoint_of(&placed, reference),
        keypoint_of(&carried, reference)
    );
    let mut errors = errors_px(&fold.fit, &placed, reference, &fold.scene, on_the_fold);
    // The dragged observation is carried; the other two are placed.
    errors.remove(0);
    assert_eq!(errors.len(), 2);
    assert!(worst(&errors) < PLACED_BAR_PX, "{errors:?} px");
}

/// With no cell positions a translation carries every keypoint: each is,
/// to the bit, the projection of its slid point carried with the patch,
/// worked out here from the track before the move, and the report says
/// none were given. The keypoints are first put
/// 2 px from the centre's projections, each in another direction, so a
/// carried keypoint is not the projection of the moved centre.
#[test]
fn without_cell_positions_every_keypoint_is_carried_as_before() {
    let fold = &*FOLD;
    let mut track = fold.track.clone();
    for (i, observation) in track.observations.iter_mut().enumerate() {
        let keypoint = observation.track.as_mut().and_then(|m| m.keypoint.as_mut());
        let turn = (25.0 + 90.0 * i as f64).to_radians();
        let keypoint = keypoint.expect("a keypoint");
        keypoint[0] += (2.0 * turn.cos()) as f32;
        keypoint[1] += (2.0 * turn.sin()) as f32;
    }
    let frame = patch_frame_of(&track);
    let by = Vector3::new(0.7, -0.4, 0.0) * frame.half_extent[0];
    let displacement = frame.u_axis * by.x + frame.v_axis * by.y;
    let (moved, report) = translate_patch(&track, &fold.edited, by, None).expect("a move");
    assert_eq!(report.cell_positions, CellPositionsUse::NotGiven);
    assert_eq!(report.from_cells, 0);
    assert_eq!(report.placed, track.observations.len());
    let views = fold.scene.views();
    for (i, observation) in track.observations.iter().enumerate() {
        let view = &views[observation.image as usize];
        let before = keypoint_of(&track, i).expect("a keypoint");
        let carried = frame
            .carried_slide_center(view.camera, view.cam_from_world, before, displacement)
            .and_then(|at| {
                view.camera
                    .project_homogeneous(view.cam_from_world, at.coords, 1.0)
            })
            .expect("the carried point projects");
        let after = moved.observations[i]
            .track
            .as_ref()
            .and_then(|m| m.keypoint);
        let after = after.expect("a keypoint");
        assert_eq!(after[0].to_bits(), (carried[0] as f32).to_bits());
        assert_eq!(after[1].to_bits(), (carried[1] as f32).to_bits());
        let centre = fold
            .scene
            .project(observation.image as usize, report.center);
        assert!(distance_px(carried, centre) > 1.0);
    }
}

/// A drag through an observation still lands that sighting under the
/// pointer when cell positions are given. The dragged observation is a view
/// of the fit other than its reference: its keypoint becomes the pixel, as
/// with no positions, and it names the place, so the reference and the
/// fit's other views are placed from the cells, three keypoints, each
/// within half a pixel of where its photograph shows the place of the
/// surface that the dragged photograph shows at the pixel (0.06 px where
/// this was written), where the carried ones are over a pixel from it
/// (1.23). Through an image
/// named as such the fit's reference names the place and its three other
/// views are placed.
#[test]
fn a_drag_through_a_view_of_the_fit_reads_the_cells_at_that_views_pixel() {
    let fold = &*FOLD;
    let cells = fold.cells();
    let dragged = fold.fit.views[0];
    // Where the dragged view shows the place one patch width across the fold.
    let [(across, _), _] = fold.moved(past_the_fold(fold), &cells);
    let target = keypoint_of(&across, dragged).expect("a keypoint");
    let through = Viewpoint::Observation(dragged);
    let (placed, report) =
        translate_patch_to_pixel(&fold.track, &fold.edited, through, target, Some(&cells))
            .expect("a drag");
    let (carried, plain) =
        translate_patch_to_pixel(&fold.track, &fold.edited, through, target, None).expect("a drag");
    assert_eq!(report.cell_positions, CellPositionsUse::Used);
    assert_eq!(report.from_cells, 3);
    assert_eq!(plain.cell_positions, CellPositionsUse::NotGiven);
    assert_eq!(
        keypoint_of(&placed, dragged),
        keypoint_of(&carried, dragged)
    );
    assert_eq!(report.pixel, plain.pixel);
    assert!(distance_px(report.pixel, target) < 1e-3);
    let with = errors_px(&fold.fit, &placed, dragged, &fold.scene, on_the_fold);
    let without = errors_px(&fold.fit, &carried, dragged, &fold.scene, on_the_fold);
    assert_eq!(with.len(), 3);
    assert!(worst(&with) < PLACED_BAR_PX, "{with:?} px");
    assert!(worst(&without) > 1.0, "{without:?} px");

    let reference_image = fold.track.observations[fold.fit.reference.expect("one")].image;
    let reference = fold.fit.reference.expect("a reference");
    let target = keypoint_of(&across, reference).expect("a keypoint");
    let (placed, report) = translate_patch_to_pixel(
        &fold.track,
        &fold.edited,
        Viewpoint::Image(reference_image),
        target,
        Some(&cells),
    )
    .expect("a drag");
    assert_eq!(report.from_cells, 3);
    let with = errors_px(&fold.fit, &placed, reference, &fold.scene, on_the_fold);
    assert!(worst(&with) < PLACED_BAR_PX, "{with:?} px");
}
