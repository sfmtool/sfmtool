// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where a geometry search puts a candidate: an image whose pose is a few
//! texels wrong is found where its photograph shows the patch, one whose pose
//! is wrong by more than the search looks is refused at the edge, a long move
//! has the stricter bar to clear, and the same holds of a bearing. A track
//! whose photographs each cut the patch off gives nothing to align to, and its
//! candidates are scored at their projections. The search
//! through a measured patch surface is with the other tests of that surface
//! (`masked_plane_surface`), and the whole-reconstruction run that inherits
//! the placement with its own (`expand_track_views`).
//!
//! The scene is a textured plane seen by four cameras that look at the point
//! from 25 degrees off its normal, whose texture varies over 3 to 12 px, so
//! that a photograph read a few px off does not agree with the track. A patch
//! texel is about one source pixel in every view.

use std::f64::consts::SQRT_2;

use super::textured_scene::{camera, centres, plane, texture, DISTANCE};
use super::*;
use crate::camera::CameraModel;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::view_selection::{select_patch_views, CandidatePlacement, ViewSelectParams};
use crate::patch::{PatchInputError, PatchKernelError};

/// The patch's half-extent: 12.5 px in a view facing the plane.
pub(super) const HALF: f64 = 0.25;

/// The image the track does not observe, whose pose the tests turn.
pub(super) const CANDIDATE: usize = 3;

/// The cameras' focal length, which turns an angle into px.
pub(super) const FOCAL: f64 = 200.0;

/// The plane's normal, toward the cameras.
pub(super) fn normal() -> Vector3<f64> {
    Vector3::new(0.0, 0.0, -1.0)
}

/// The plane seen by four cameras, the fourth one's photograph with grain of
/// `noise` grey levels where the others' have 2.
pub(super) fn four_cameras(noise: f64) -> Scene {
    let centers = centres(normal(), 25.0, &[0.0, 90.0, 180.0, 270.0], DISTANCE);
    let clean = plane(normal(), 30.0, 2.0);
    let noisy = plane(normal(), 30.0, noise);
    let last = centers[CANDIDATE];
    Scene::looking_at(&centers, WORLD, camera(), move |c, d| {
        if c == last {
            noisy(c, d)
        } else {
            clean(c, d)
        }
    })
}

/// The track of one point at [`WORLD`] that images 0, 1 and 2 of `scene`
/// observe, on a patch that lies in the plane.
pub(super) fn observed(scene: &Scene) -> (EditedReconstruction, EditableTrack) {
    let patch = OrientedPatch::from_center_normal(
        WORLD,
        normal(),
        Vector3::new(0.0, 1.0, 0.0),
        [HALF, HALF],
    );
    track_on(scene, WORLD, 1.0, &patch)
}

pub(super) fn track_on(
    scene: &Scene,
    coordinate: Point3<f64>,
    w: f64,
    patch: &OrientedPatch,
) -> (EditedReconstruction, EditableTrack) {
    let edited = EditedReconstruction::new(Arc::new(fixture_of(
        scene,
        coordinate,
        w,
        &[0, 1, 2],
        patch,
    )));
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    (edited, track)
}

fn search(
    scene: &Scene,
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> (EditableTrack, GeometrySearchReport) {
    search_geometry(
        track,
        0,
        edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &GeometrySearchOptions::default(),
        &Progress::none(),
    )
    .expect("the search runs")
}

/// The ZNCC of each of `scene`'s images to the track read at the patch's
/// projection, by the selection without placement, and the track's
/// self-agreement.
fn scores_at_projection(scene: &Scene, track: &EditableTrack) -> (Vec<u32>, Vec<f64>, f64) {
    let rows: Vec<u32> = track.observations.iter().map(|o| o.image).collect();
    let keypoints: Vec<_> = track.observations.iter().map(|o| o.site()).collect();
    let selection = select_patch_views(
        track.track().unwrap().patch_frame.as_ref().unwrap(),
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &rows,
        Some(&keypoints),
        |_| None,
        None,
        &ViewSelectParams {
            min_relative_zncc: -10.0,
            ..Default::default()
        },
        &Progress::none(),
    )
    .expect("the selection runs");
    assert!(selection.places.is_empty() && selection.refused_at_edge.is_empty());
    (
        selection.admitted,
        selection.scores,
        selection.self_agreement,
    )
}

pub(super) fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[test]
fn a_view_a_few_texels_off_is_found_where_its_photograph_shows_the_patch() {
    // The fourth camera is turned by about 4 px, a long move at the default
    // reach of 6 texels.
    let mut scene = four_cameras(2.0);
    let shown_at = scene.project(CANDIDATE, WORLD);
    scene.misplace_camera(CANDIDATE, 4.0 / FOCAL / SQRT_2, 4.0 / FOCAL / SQRT_2);
    let projected = scene.project(CANDIDATE, WORLD);
    assert!((3.5..4.5).contains(&distance(projected, shown_at)));
    let (edited, track) = observed(&scene);

    // At its projection the photograph does not agree with the track.
    let (admitted, scores, agreement) = scores_at_projection(&scene, &track);
    assert_eq!(admitted, [0, 1, 2, CANDIDATE as u32]);
    assert!(
        scores[CANDIDATE] < 0.5 * agreement,
        "test setup: {} against {agreement}",
        scores[CANDIDATE]
    );

    let (grown, report) = search(&scene, &edited, &track);
    assert_eq!(report.added(), 1, "{report}");
    assert_eq!(report.refused_at_edge, 0);
    let found = &report.matches[0];
    assert_eq!(found.image, CANDIDATE as u32);
    let off = distance(found.pixel, shown_at);
    assert!(off < 0.5, "found {off} px from where the image shows it");
    assert!(distance(found.projection, projected) < 1e-3);
    assert!(
        (3.0..5.0).contains(&found.moved_px),
        "moved {} texels",
        found.moved_px
    );
    assert!(found.zncc > 0.9 * report.self_agreement, "{}", found.zncc);
    let sentence = report.to_string();
    let expected = format!(
        ": 1 image matched, 1 candidate added, 1 moved {:.1} texels",
        found.moved_px
    );
    assert!(sentence.ends_with(&expected), "{sentence}");

    // It is added at the place found, with the patch's projected shape and
    // no reading, and the observations before it are the ones there were.
    assert_eq!(grown.observations[..3], track.observations[..]);
    let added = &grown.observations[3];
    assert_eq!(
        added.track.as_ref().unwrap().keypoint,
        Some([found.pixel[0] as f32, found.pixel[1] as f32])
    );
    assert!(added.track.as_ref().unwrap().plain_zncc.is_none());
    assert_eq!(added.provenance, Provenance::Sweep);
    assert_eq!((added.verdict, added.pinned), (Verdict::Out, false));
    // The shape is the one the patch projects to, which a turn of the camera
    // hardly changes: that of the same search with the camera as it was.
    let unturned = four_cameras(2.0);
    let (unturned_edited, unturned_track) = observed(&unturned);
    let (as_it_was, _) = search(&unturned, &unturned_edited, &unturned_track);
    let expected = as_it_was.observations[3].shape().unwrap();
    let shape = added.shape().expect("the projected patch's shape");
    let largest = expected
        .iter()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    for (a, b) in shape.iter().flatten().zip(expected.iter().flatten()) {
        assert!(
            (a - b).abs() < 0.05 * largest,
            "{shape:?} beside {expected:?}"
        );
    }
}

#[test]
fn a_view_further_off_than_the_search_looks_is_refused_at_its_edge() {
    // Turned by 6.8 px: the patch is just outside the 6 texels searched, and
    // the best match is at the edge nearest it.
    let mut scene = four_cameras(2.0);
    scene.misplace_camera(CANDIDATE, 6.8 / FOCAL, 0.0);
    let (edited, mut track) = observed(&scene);
    // The bars are out of the way, so the edge alone refuses it.
    track.thresholds.geometry_search_min_relative_zncc = 0.0;
    track.thresholds.geometry_search_min_relative_zncc_long_move = 0.0;
    let (grown, report) = search(&scene, &edited, &track);
    assert_eq!(grown, track);
    assert!(report.matches.is_empty(), "{report}");
    assert_eq!(report.refused_at_edge, 1);
    let text = report.to_string();
    assert!(
        text.ends_with(
            "no new image passed the geometric and photometric gates, 1 refused at the edge \
             of the search"
        ),
        "{text}"
    );

    // An image the track already names, here with an `out` observation, is not
    // one of those counted.
    let seed = ObservationSeed {
        image: CANDIDATE as u32,
        pixel: scene.project(CANDIDATE, WORLD),
        shape: None,
        provenance: Provenance::Pixel,
    };
    let (named, _) = add_observation(&track, &seed).expect("a fourth observation");
    let (after, report) = search(&scene, &edited, &named);
    assert_eq!(after, named);
    assert_eq!(report.refused_at_edge, 0);

    // The reach is the track's own shift bar: at 9 texels the patch is
    // inside it.
    track.thresholds.max_shift_px = 9.0;
    let (_, report) = search(&scene, &edited, &track);
    assert_eq!((report.added(), report.refused_at_edge), (1, 0), "{report}");
    assert!(report.matches[0].moved_px > 6.0);
}

#[test]
fn a_long_move_has_the_stricter_bar_to_clear() {
    // The fourth photograph is grainy, so its match is between the two bars
    // wherever it is found. Turned by 2 px it is a short move and is
    // admitted; turned by 4 px it is a long one and is not.
    let turned = |px: f64| {
        let mut scene = four_cameras(35.0);
        scene.misplace_camera(CANDIDATE, px / FOCAL, 0.0);
        let (edited, track) = observed(&scene);
        assert_eq!(track.thresholds.geometry_search_min_relative_zncc, 0.70);
        assert_eq!(
            track.thresholds.geometry_search_min_relative_zncc_long_move,
            0.85
        );
        let (_, report) = search(&scene, &edited, &track);
        let mut one_bar = track.clone();
        one_bar
            .thresholds
            .geometry_search_min_relative_zncc_long_move = 0.0;
        let (_, with_one_bar) = search(&scene, &edited, &one_bar);
        let found = with_one_bar.matches[0].clone();
        let relative = found.zncc / with_one_bar.self_agreement;
        assert!(
            (0.72..0.83).contains(&relative),
            "test setup: turned {px} px scores {relative} of the self-agreement"
        );
        (report, found.moved_px)
    };
    let (report, moved) = turned(2.0);
    assert!(moved < 3.0, "{moved}");
    assert_eq!(report.added(), 1, "{report}");
    let (report, moved) = turned(4.0);
    assert!(moved > 3.0, "{moved}");
    assert_eq!((report.added(), report.refused_at_edge), (0, 0), "{report}");
}

#[test]
fn a_bearing_s_view_is_placed_as_a_finite_point_s_is() {
    // Four cameras 0.05 apart look at a textured plane 400 away along the
    // bearing the point is, and the fourth is turned by 4 px.
    let far = 400.0;
    let centers: Vec<[f64; 3]> = (0..4).map(|k| [f64::from(k) * 0.05, 0.0, 0.0]).collect();
    let mut scene = Scene::looking_at(
        &centers,
        Point3::new(0.0, 0.0, far),
        camera(),
        |c: [f64; 3], d: [f64; 3]| {
            let t = (far - c[2]) / d[2];
            128.0 + texture(c[0] + d[0] * t, c[1] + d[1] * t, 30.0, far / DISTANCE)
        },
    );
    let direction = Point3::new(0.0, 0.0, 1.0);
    let shown_at = scene.project_homogeneous(CANDIDATE, direction, 0.0);
    scene.misplace_camera(CANDIDATE, 4.0 / FOCAL, 0.0);
    let patch = OrientedPatch::from_infinity_direction(
        direction,
        Vector3::new(0.0, 1.0, 0.0),
        [HALF / DISTANCE, HALF / DISTANCE],
    );
    let (edited, track) = track_on(&scene, direction, 0.0, &patch);
    assert_eq!(track.track().unwrap().patch_frame.as_ref().unwrap().w, 0.0);
    let (_, scores, agreement) = scores_at_projection(&scene, &track);
    assert!(scores[CANDIDATE] < 0.5 * agreement, "test setup");

    let (grown, report) = search(&scene, &edited, &track);
    assert_eq!(report.added(), 1, "{report}");
    let found = &report.matches[0];
    let off = distance(found.pixel, shown_at);
    assert!(off < 0.5, "found {off} px from where the image shows it");
    assert!(found.moved_px > 3.0);
    assert_eq!(grown.observations[..3], track.observations[..]);
}

#[test]
fn a_track_that_gives_nothing_to_align_to_has_its_candidates_at_their_projections() {
    // Every camera's principal point is 7 px from the right edge, so each
    // photograph cuts about 5 px off the 25 px of the patch.
    let mut cut = camera();
    let CameraModel::Pinhole {
        principal_point_x, ..
    } = &mut cut.model
    else {
        panic!("a pinhole");
    };
    *principal_point_x = f64::from(cut.width) - 7.0;
    let centers = centres(normal(), 25.0, &[0.0, 90.0, 180.0, 270.0], DISTANCE);
    let mut scene = Scene::looking_at(&centers, WORLD, cut, plane(normal(), 30.0, 2.0));
    let (edited, mut track) = observed(&scene);
    // The bar on a long move is not asked of a view that was not searched.
    track.thresholds.geometry_search_min_relative_zncc_long_move = 1.0;

    let (admitted, scores, agreement) = scores_at_projection(&scene, &track);
    assert_eq!(admitted, [0, 1, 2, CANDIDATE as u32]);
    let (grown, report) = search(&scene, &edited, &track);
    assert_eq!(report.added(), 1, "{report}");
    let found = &report.matches[0];
    assert_eq!(found.image, CANDIDATE as u32);
    assert_eq!(found.zncc.to_bits(), scores[CANDIDATE].to_bits());
    assert_eq!(report.self_agreement.to_bits(), agreement.to_bits());
    assert!(
        found.zncc < agreement,
        "test setup: the long move bar bites"
    );
    assert_eq!(found.pixel, scene.project(CANDIDATE, WORLD));
    assert_eq!((found.projection, found.moved_px), (found.pixel, 0.0));
    assert_eq!((report.moved(), report.refused_at_edge), (0, 0));
    let sentence = report.to_string();
    assert!(
        sentence.ends_with(": 1 image matched, 1 candidate added"),
        "{sentence}"
    );
    assert_eq!(grown.observations[..3], track.observations[..]);
    assert_eq!(
        grown.observations[3].track.as_ref().unwrap().keypoint,
        Some(found.pixel.map(|x| x as f32))
    );

    // One whose pose is off scores as it does there, under the bar, and is
    // not counted at an edge.
    scene.misplace_camera(CANDIDATE, 4.0 / FOCAL, 0.0);
    let (grown, report) = search(&scene, &edited, &track);
    assert_eq!(grown, track, "{report}");
    assert_eq!(report.refused_at_edge, 0);
}

#[test]
fn a_placement_takes_any_reach_and_refuses_a_reference_outside_the_track() {
    let scene = four_cameras(2.0);
    let (_, track) = observed(&scene);
    let patch = track.track().unwrap().patch_frame.as_ref().unwrap();
    let views: Vec<ProjectedImage<'_>> = scene.views();
    let select = |reference, reach| {
        select_patch_views(
            patch,
            &views,
            &RegionPool::for_kernel_call(),
            // The first image twice: its second observation is dropped.
            &[0, 0, 1],
            None,
            |_| None,
            Some(&CandidatePlacement {
                reference,
                reach,
                min_relative_zncc_long_move: 0.85,
            }),
            &ViewSelectParams::default(),
            &Progress::none(),
        )
    };
    assert_eq!(
        select(Some(3), 6.0).unwrap_err(),
        PatchKernelError::Input(PatchInputError::PositionOutOfRange {
            argument: "placement.reference".into(),
            position: 3,
            of: "track_views".into(),
            len: 3,
        })
    );
    // The reference may be the dropped observation, or the one after it.
    for reference in [None, Some(1), Some(2)] {
        let selection = select(reference, 6.0).unwrap();
        assert_eq!(selection.admitted, [0, 1, 2, 3]);
        assert_eq!(selection.places.len(), 2);
    }
    // At a reach that names no distance, only a match exactly at the
    // projection is inside it.
    for reach in [f64::NAN, -1.0, 0.0] {
        let selection = select(Some(0), reach).unwrap();
        assert_eq!(selection.admitted, [0, 1], "a reach of {reach}");
        assert_eq!(selection.refused_at_edge, [2, 3]);
    }
    // One past the largest searched is searched to that.
    let selection = select(Some(0), f64::INFINITY).unwrap();
    assert_eq!(selection.track_view_count, 2);
    assert!(selection.places.iter().all(|p| p.moved_px < 1.0));
}
