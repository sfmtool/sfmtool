// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The weights a score reads its samples with follow the renders it compares
//! ([`PatchWindow::for_render`]): the round window for renders on the flat
//! square, and every sample that carries data weighted equally for renders
//! through a measured point's surface, through each operation that scores a
//! point: localization, the one-view search references and step,
//! sub-pixel refinement, member coherence and view selection. The stored
//! readings' rule is checked on real photographs in
//! `observation_reading/tests.rs`, and the bench's scores in
//! `bench/tests/masked_plane_surface.rs`.
//!
//! The scene is a flat textured plane seen by four cameras. Views 1 to 3 see
//! the plane as view 0 does except in the corners of the patch square,
//! outside its inscribed disc, where each adds a pattern of its own. The round
//! window gives those corners no weight, so a flat point's scores read the
//! views as matching; a measured point, given a flat surface that every view
//! sees whole, has the same renders through its surface, and their scores
//! read the corners and see the views differ. The integer search reads
//! renders on the flat square whatever the point, so it keeps the round
//! window (`decoy_scene`).

use crate::camera::image::{Gamma, ImageU8Pyramid};
use crate::camera::sampler::ViewRegions;
use crate::camera::sampler::{test_pool, test_regions};
use crate::camera::{CameraIntrinsics, TiledPhotograph};
use crate::geometry::RigidTransform;
use crate::patch::keypoint_localize::resolve_reference;
use crate::patch::keypoint_localize::{
    localize_patch_keypoints, KeypointLocalizeParams, TrackReferences,
};
use crate::patch::keypoint_subpixel::{
    refine_patch_keypoints, refine_view_against_reference, KeypointSubpixelParams,
};
use crate::patch::member_coherence::{member_regions, member_zncc_matrix, MemberCoherenceParams};
use crate::patch::normal_refine::{
    build_render_support, window_weights, PatchWindow, ProjectedImage, TileRender,
};
use crate::patch::reference_view::{ReferenceViewOptions, TrackReading};
use crate::patch::relief_scene::{patch, pinhole, pose, render_plane, truth, HALF};
use crate::patch::stored_bitmap::render_reference;
use crate::patch::stored_bitmap::BitmapSurface;
use crate::patch::view_selection::{select_patch_views, ViewSelectParams};
use crate::progress::Progress;
use crate::reconstruction::PatchSurfaceHeights;

const R: usize = 24;
const DISC: PatchWindow = PatchWindow::GaussianDisk { sigma: 0.6 };

/// The camera centres: one on the axis, three about a tenth of the depth off
/// it.
const CENTRES: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [-0.4, 0.0, 0.0],
    [0.4, 0.05, 0.0],
    [0.05, 0.4, 0.0],
];

/// View `i`'s own pattern at world `(x, y)`: zero but in the corners of the
/// patch square, well outside its inscribed disc.
fn corner_pattern(i: usize, x: f64, y: f64) -> f64 {
    let (s, t) = (x / HALF, -y / HALF);
    if s.abs() > 1.1 || t.abs() > 1.1 || s * s + t * t < 1.2 {
        return 0.0;
    }
    let phase = i as f64 * 2.1;
    110.0 * (41.0 * x + phase).sin() * (29.0 * y - phase).cos()
}

/// A pattern like [`corner_pattern`] over more of each corner, from just
/// outside the inscribed disc, and strong enough to swamp the texture there.
fn strong_corner_pattern(i: usize, x: f64, y: f64) -> f64 {
    let (s, t) = (x / HALF, -y / HALF);
    if s.abs() > 1.1 || t.abs() > 1.1 || s * s + t * t < 1.06 {
        return 0.0;
    }
    let phase = i as f64 * 2.1;
    400.0 * (41.0 * x + phase).sin() * (29.0 * y - phase).cos()
}

struct CornerScene {
    cams: Vec<CameraIntrinsics>,
    poses: Vec<RigidTransform>,
    sources: Vec<TiledPhotograph>,
}

impl CornerScene {
    /// The scene with a corner pattern of its own in each view `patterned`
    /// names.
    fn new(patterned: [bool; 4], pattern: fn(usize, f64, f64) -> f64) -> Self {
        Self {
            cams: CENTRES.iter().map(|_| pinhole()).collect(),
            poses: CENTRES.iter().map(|&c| pose(c)).collect(),
            sources: CENTRES
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    let image =
                        render_plane(c, |x, y| if patterned[i] { pattern(i, x, y) } else { 0.0 });
                    TiledPhotograph::cut(
                        &ImageU8Pyramid::build(&image, 5, Gamma::SRGB)
                            .expect("5 levels is at least 1"),
                        crate::camera::PHOTOGRAPH_TILE_SIZE,
                    )
                })
                .collect(),
        }
    }

    fn views(&self) -> Vec<ProjectedImage<'_>> {
        self.cams
            .iter()
            .zip(&self.poses)
            .zip(&self.sources)
            .map(|((camera, cam_from_world), source)| ProjectedImage {
                camera,
                cam_from_world,
                source,
            })
            .collect()
    }
}

/// Views 1 to 3 each with a corner pattern of its own; view 0 without.
fn scene() -> &'static CornerScene {
    static SCENE: std::sync::LazyLock<CornerScene> =
        std::sync::LazyLock::new(|| CornerScene::new([false, true, true, true], corner_pattern));
    &SCENE
}

/// View 0, the head-on view, alone with a strong corner pattern.
fn lone_corner_scene() -> &'static CornerScene {
    static SCENE: std::sync::LazyLock<CornerScene> = std::sync::LazyLock::new(|| {
        CornerScene::new([true, false, false, false], strong_corner_pattern)
    });
    &SCENE
}

/// A measured surface whose render is the flat render: every texel included
/// at height `0` and seen.
fn flat_measured() -> BitmapSurface {
    BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&[0; R * R], R).expect("a field"),
        visible: vec![true; R * R],
    }
}

fn seeds(views: &[ProjectedImage<'_>]) -> Vec<Option<[f64; 2]>> {
    truth(views).into_iter().map(Some).collect()
}

/// The scores of views 1 to 3, read flat and through the measured surface by
/// `read(surface)`, checked: flat, the corners are out of the window and the
/// views match; measured, every sample counts and the corners lower each
/// score by at least `drop`.
fn check(name: &str, drop: f64, read: impl Fn(Option<&BitmapSurface>) -> Vec<f64>) {
    let flat = read(None);
    let measured = read(Some(&flat_measured()));
    assert_eq!(flat.len(), 3, "{name}: flat {flat:?}");
    assert_eq!(measured.len(), 3, "{name}: measured {measured:?}");
    for (v, (f, m)) in flat.iter().zip(&measured).enumerate() {
        assert!(*f > 0.995, "{name}: view {} flat reads {f}", v + 1);
        assert!(
            *m < f - drop,
            "{name}: view {} measured reads {m}, flat {f}",
            v + 1
        );
    }
}

#[test]
fn the_window_follows_the_render() {
    use TileRender::{FlatSquare, ThroughSurface};
    assert_eq!(DISC.for_render(FlatSquare), DISC);
    assert_eq!(DISC.for_render(ThroughSurface), PatchWindow::Uniform);
    // A score that reads a flat render reads the round window.
    assert_eq!(ThroughSurface.pair(ThroughSurface), ThroughSurface);
    assert_eq!(ThroughSurface.pair(FlatSquare), FlatSquare);
    assert_eq!(FlatSquare.pair(ThroughSurface), FlatSquare);
    assert_eq!(
        TileRender::all([ThroughSurface, ThroughSurface]),
        ThroughSurface
    );
    assert_eq!(TileRender::all([ThroughSurface, FlatSquare]), FlatSquare);
    assert_eq!(TileRender::all([]), FlatSquare);
    let through = window_weights(DISC.for_render(ThroughSurface), R as u32);
    assert!(through.iter().all(|&w| w == 1.0), "{through:?}");
    let flat = window_weights(DISC.for_render(FlatSquare), R as u32);
    let corners = [0, R - 1, R * (R - 1), R * R - 1];
    assert!(corners.iter().all(|&k| flat[k] == 0.0));
    // The sample beside the centre, and the one at the middle of the left
    // edge, of the 24 × 24 grid.
    let (centre, edge) = (flat[12 * R + 12], flat[12 * R]);
    assert!(
        edge > 0.0 && edge < 0.5 * centre,
        "edge {edge}, centre {centre}"
    );
}

#[test]
fn localization_reads_a_measured_point_s_corners() {
    let views = scene().views();
    let seeds = seeds(&views);
    let params = KeypointLocalizeParams {
        min_absolute_zncc: 0.01,
        ..KeypointLocalizeParams::default()
    };
    check("localize", 0.02, |surface| {
        let out = localize_patch_keypoints(
            &patch(),
            &views,
            test_pool(),
            &[0, 1, 2, 3],
            Some(&seeds),
            Some(0),
            |_| surface,
            &params,
            &Progress::none(),
        )
        .expect("localized");
        assert_eq!(out.views, vec![0, 1, 2, 3]);
        out.blur_matched_zncc[1..].to_vec()
    });
}

#[test]
fn sub_pixel_refinement_reads_a_measured_point_s_corners() {
    let views = scene().views();
    let seeds = seeds(&views);
    check("refine", 0.02, |surface| {
        let out = refine_patch_keypoints(
            &patch(),
            &views,
            test_pool(),
            &[0, 1, 2, 3],
            Some(&seeds),
            Some(0),
            |_| surface,
            &KeypointSubpixelParams::default(),
            &Progress::none(),
        )
        .expect("refined");
        assert_eq!(out.views, vec![0, 1, 2, 3]);
        out.scores[1..].to_vec()
    });
}

#[test]
fn member_coherence_reads_a_measured_point_s_corners() {
    let views = scene().views();
    let seeds = seeds(&views);
    check("coherence", 0.02, |surface| {
        let matrix = member_zncc_matrix(
            &patch(),
            &views,
            &mut member_regions(&views, test_pool(), &[0, 1, 2, 3]),
            Some(&seeds),
            |_| surface,
            &MemberCoherenceParams::default(),
            &Progress::none(),
        )
        .expect("read");
        assert_eq!(matrix.members, vec![0, 1, 2, 3]);
        (1..4).map(|j| matrix.get(0, j)).collect()
    });
}

#[test]
fn view_selection_reads_a_measured_point_s_corners() {
    let views = scene().views();
    let seeds = seeds(&views);
    let params = ViewSelectParams {
        min_self_agreement: 0.0,
        ..ViewSelectParams::default()
    };
    check("view selection", 0.01, |surface| {
        let out = select_patch_views(
            &patch(),
            &views,
            test_pool(),
            &[0, 1, 2, 3],
            Some(&seeds),
            |_| surface.cloned(),
            None,
            &params,
            &Progress::none(),
        )
        .expect("selected");
        assert_eq!(out.admitted, vec![0, 1, 2, 3]);
        out.scores[1..].to_vec()
    });
}

#[test]
fn track_references_read_a_measured_point_s_corners() {
    let views = scene().views();
    let truth = truth(&views);
    let params = KeypointLocalizeParams::default();
    check("references", 0.02, |surface| {
        let built = TrackReferences::build(
            &patch(),
            &views,
            &mut [0u32, 1, 2, 3]
                .iter()
                .map(|&v| (v, test_regions(views[v as usize].source)))
                .collect::<Vec<_>>(),
            &truth,
            Some(0),
            None,
            |_| surface,
            &params,
            &Progress::none(),
        )
        .expect("photographs in memory read")
        .expect("textured references");
        built.zncc[1..].to_vec()
    });
}

#[test]
fn one_view_refinement_reads_a_measured_point_s_corners() {
    let views = scene().views();
    let truth = truth(&views);
    let localize = KeypointLocalizeParams::default();
    // `references` is the surface the references are built through, and
    // `target` the one the refined view is read through.
    let refine = |references: Option<&BitmapSurface>, target: Option<&BitmapSurface>| {
        let built = TrackReferences::build(
            &patch(),
            &views,
            &mut [0u32, 1, 2]
                .iter()
                .map(|&v| (v, test_regions(views[v as usize].source)))
                .collect::<Vec<_>>(),
            &truth[..3],
            Some(0),
            None,
            |_| references,
            &localize,
            &Progress::none(),
        )
        .expect("photographs in memory read")
        .expect("textured references");
        refine_view_against_reference(
            &patch(),
            &views,
            &mut test_regions(views[3].source),
            built.refine_template(),
            3,
            truth[3],
            target,
            &KeypointSubpixelParams::default(),
            &Progress::none(),
        )
        .expect("photographs in memory read")
        .expect("the view refines")
        .1
    };
    let surface = flat_measured();
    let flat = refine(None, None);
    assert!(flat > 0.995, "flat reads {flat}");
    // Where the template and the target are both rendered through the
    // surface, every sample counts and the corners lower the score.
    let through = refine(Some(&surface), Some(&surface));
    assert!(
        through < flat - 0.02,
        "through reads {through}, flat {flat}"
    );
    // Where either is rendered on the flat square, the round window applies.
    for (name, paired) in [
        ("template only", refine(Some(&surface), None)),
        ("target only", refine(None, Some(&surface))),
    ] {
        assert!(paired > 0.995, "{name}: reads {paired}, flat {flat}");
    }
}

/// `resolve_reference`'s pick over `views`, each read through `surface`,
/// beside the reading `render_reference` takes with the same surfaces.
fn pick<'s>(
    views: &[ProjectedImage<'_>],
    seeds: &[Option<[f64; 2]>],
    surface: impl Fn(usize) -> Option<&'s BitmapSurface> + Copy,
) -> (Option<usize>, TrackReading) {
    let options = ReferenceViewOptions::default();
    let sampler = KeypointLocalizeParams::default().sampler;
    let mut regions: Vec<(u32, ViewRegions<'_>)> = (0..views.len() as u32)
        .map(|v| (v, test_regions(views[v as usize].source)))
        .collect();
    let picked = resolve_reference(
        &patch(),
        views,
        &mut regions,
        seeds,
        surface,
        None,
        0.1,
        R as u32,
        sampler,
        &options,
        &Progress::none(),
    )
    .expect("photographs in memory read");
    let read = render_reference(
        &patch(),
        views,
        &mut regions,
        seeds,
        surface,
        R as u32,
        sampler,
        &options,
        &Progress::none(),
    )
    .expect("photographs in memory read")
    .reading;
    (picked, read)
}

/// Where the caller names no reference, the reference-view rule the keypoint
/// kernels run (`resolve_reference`) reads a measured point's views through
/// the surface each is given, as the stored bitmap's writer does
/// (`render_reference`): its pick is the writer's, it leaves out the
/// head-on view whose surface it sees too little of, and its pair ZNCCs read
/// the corners the round window hides.
#[test]
fn the_reference_pick_reads_a_measured_point_through_its_surface() {
    let views = lone_corner_scene().views();
    let seeds = seeds(&views);
    let measured = flat_measured();
    // View 0 sees only the leftmost quarter of the measured surface.
    let glimpsed = BitmapSurface {
        visible: (0..R * R).map(|k| k % R < R / 4).collect(),
        ..flat_measured()
    };
    let (flat_pick, flat) = pick(&views, &seeds, |_| None);
    let (through_pick, through) = pick(&views, &seeds, |_| Some(&measured));
    let (glimpsed_pick, glimpsed_read) = pick(&views, &seeds, |k| {
        Some(if k == 0 { &glimpsed } else { &measured })
    });
    assert_eq!(flat_pick, flat.choice.reference);
    assert_eq!(through_pick, through.choice.reference);
    assert_eq!(glimpsed_pick, glimpsed_read.choice.reference);
    assert_eq!(flat_pick, Some(0), "test setup: the head-on view");
    assert_ne!(glimpsed_pick, Some(0), "{:?}", glimpsed_read.choice);
    // View 0's corners differ from every other view's: the round window
    // hides them, a measured point's weights do not.
    let flat_0 = flat.pair_zncc[0].expect("read");
    let through_0 = through.pair_zncc[0].expect("read");
    assert!(flat_0 > 0.99, "flat {flat_0}");
    assert!(
        through_0 < flat_0 - 0.1,
        "through {through_0}, flat {flat_0}"
    );
}

/// The world point the decoy in each corner of a view's patch square is laid
/// about: the patch centre for view 0, and for the others the centre moved
/// [`DECOY_SHIFT`] grid px along `+x`.
fn decoy_centre(i: usize) -> f64 {
    if i == 0 {
        0.0
    } else {
        DECOY_SHIFT * 2.0 * HALF / R as f64
    }
}

/// How far, in grid px, the decoys of views 1 and 2 sit from view 0's.
const DECOY_SHIFT: f64 = 3.0;

/// A strong pattern in the corners of the patch square laid about
/// `(cx, 0)`, outside its inscribed disc: the same pattern in every view,
/// but moved with `cx`.
fn decoy(cx: f64, x: f64, y: f64) -> f64 {
    let (s, t) = ((x - cx) / HALF, -y / HALF);
    if s.abs() > 1.1 || t.abs() > 1.1 || s * s + t * t < 1.06 {
        return 0.0;
    }
    let (x, y) = (x - cx, y);
    400.0 * (41.0 * x).sin() * (29.0 * y).cos()
}

/// Three views of the plane, each with [`decoy`] about its
/// [`decoy_centre`]: the texture puts each view's keypoint at the patch
/// centre's projection, and the decoys, read with every sample weighted
/// equally on the flat square, put views 1 and 2 [`DECOY_SHIFT`] grid px off
/// it.
fn decoy_scene() -> &'static CornerScene {
    static SCENE: std::sync::LazyLock<CornerScene> = std::sync::LazyLock::new(|| {
        let centres = &CENTRES[..3];
        CornerScene {
            cams: centres.iter().map(|_| pinhole()).collect(),
            poses: centres.iter().map(|&c| pose(c)).collect(),
            sources: centres
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    let image = render_plane(c, |x, y| decoy(decoy_centre(i), x, y));
                    TiledPhotograph::cut(
                        &ImageU8Pyramid::build(&image, 5, Gamma::SRGB)
                            .expect("5 levels is at least 1"),
                        crate::camera::PHOTOGRAPH_TILE_SIZE,
                    )
                })
                .collect(),
        }
    });
    &SCENE
}

/// Source px per grid px in the decoy scene, near enough for a bound.
fn grid_px(views: &[ProjectedImage<'_>]) -> f64 {
    let truth = truth(views);
    let half = 2.0 * HALF / R as f64;
    let [x, _] = views[0]
        .camera
        .project_homogeneous(
            views[0].cam_from_world,
            (patch().center + nalgebra::Vector3::new(half, 0.0, 0.0)).coords,
            1.0,
        )
        .expect("in front");
    (x - truth[0][0]).abs()
}

/// The localizer's integer search reads each view's context tile, a render
/// on the flat square, so it reads it with the round window even for a
/// measured point, here one whose surface is flat, which is searched: the
/// decoys in the corners, which agree [`DECOY_SHIFT`] grid px off the true
/// keypoint, do not move its integer peak there. The step through the
/// surface that follows reads the decoys with every sample weighted equally
/// and moves the keypoint within one grid px of that peak, so the bound on a
/// measured point is a grid px and a half; a search read with the same
/// weights would put it near [`DECOY_SHIFT`] grid px off.
#[test]
fn the_integer_search_reads_a_measured_point_on_the_round_window() {
    let views = decoy_scene().views();
    let truth = truth(&views);
    let seeds: Vec<Option<[f64; 2]>> = truth.iter().copied().map(Some).collect();
    let px = grid_px(&views);
    let params = KeypointLocalizeParams {
        max_shift_px: 40.0,
        min_absolute_zncc: 0.0,
        min_relative_zncc: 0.0,
        max_member_zncc_self_similarity_radius: 0.0,
        ..KeypointLocalizeParams::default()
    };
    let measured = flat_measured();
    for (name, surface) in [("flat", None), ("measured", Some(&measured))] {
        let out = localize_patch_keypoints(
            &patch(),
            &views,
            test_pool(),
            &[0, 1, 2],
            Some(&seeds),
            Some(0),
            |_| surface,
            &params,
            &Progress::none(),
        )
        .expect("localized");
        assert_eq!(out.views, vec![0, 1, 2], "{name}");
        let bound = if surface.is_some() { 1.5 } else { 0.5 };
        for (v, ([x, y], t)) in out.keypoints.iter().zip(&truth).enumerate().skip(1) {
            let off = (x - t[0]).hypot(y - t[1]);
            assert!(
                off < bound * px,
                "{name}: view {v} at {off} source px from its true keypoint, {px} a grid px"
            );
        }
    }
}

/// [`the_integer_search_reads_a_measured_point_on_the_round_window`] for the
/// one-view search of the references Add Image to Tracks builds: the template
/// is the reference's render through the surface, but the search reads the
/// new view's context tile on the flat square, so it reads the pair with the
/// round window.
#[test]
fn the_one_view_search_reads_a_measured_point_on_the_round_window() {
    let views = decoy_scene().views();
    let truth = truth(&views);
    let px = grid_px(&views);
    let params = KeypointLocalizeParams::default();
    let measured = flat_measured();
    for (name, surface) in [("flat", None), ("measured", Some(&measured))] {
        let built = TrackReferences::build(
            &patch(),
            &views,
            &mut [0u32, 2]
                .iter()
                .map(|&v| (v, test_regions(views[v as usize].source)))
                .collect::<Vec<_>>(),
            &[truth[0], truth[2]],
            Some(0),
            None,
            |_| surface,
            &params,
            &Progress::none(),
        )
        .expect("photographs in memory read")
        .expect("textured references");
        let found = built
            .search(
                &patch(),
                &views[1],
                &mut test_regions(views[1].source),
                surface,
                Some(truth[1]),
                false,
                &params,
                &Progress::none(),
            )
            .expect("photographs in memory read");
        let [x, y] = found.keypoint.expect("a keypoint");
        let off = (x - truth[1][0]).hypot(y - truth[1][1]);
        // As in the localizer, the step through the surface moves the
        // keypoint within a grid px of the integer peak.
        let bound = if surface.is_some() { 1.5 } else { 0.5 };
        assert!(
            off < bound * px,
            "{name}: view 1 at {off} source px from its true keypoint, {px} a grid px"
        );
    }
}

/// The guard every reader of a render on the flat square runs: a support
/// built for renders through a measured surface fails it, in a debug build.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "scored with the weights of renders through a measured surface")]
fn a_flat_render_scored_with_a_surface_s_weights_fails() {
    build_render_support(DISC, TileRender::ThroughSurface, R as u32).debug_assert_scores_flat();
}

/// A support built for renders on the flat square passes the guard.
#[test]
fn a_flat_render_scored_with_the_round_window_passes() {
    build_render_support(DISC, TileRender::FlatSquare, R as u32).debug_assert_scores_flat();
}

/// The scores of views 1 to 3 where view 1 is rendered on the flat square
/// and the others through a flat measured surface, set beside the scores
/// with every view on the flat square: a set of renders read under one set of
/// weights reads the round window where any of them is flat, so the two
/// agree, where the surface's weights would read the corners of views 2 and
/// 3 and lower their scores by more than 0.02.
fn check_mixed(
    name: &str,
    read: impl Fn(&dyn Fn(usize) -> Option<&'static BitmapSurface>) -> Vec<f64>,
) {
    static MEASURED: std::sync::LazyLock<BitmapSurface> = std::sync::LazyLock::new(flat_measured);
    let flat = read(&|_| None);
    let mixed = read(&|k| (k != 1).then_some(&*MEASURED));
    assert_eq!(flat.len(), 3, "{name}: flat {flat:?}");
    assert_eq!(mixed.len(), 3, "{name}: mixed {mixed:?}");
    for (v, (f, m)) in flat.iter().zip(&mixed).enumerate() {
        assert!(
            (f - m).abs() < 0.005,
            "{name}: view {} mixed reads {m}, flat {f}",
            v + 1
        );
    }
}

#[test]
fn member_coherence_reads_a_mixed_set_with_the_round_window() {
    let views = scene().views();
    let seeds = seeds(&views);
    check_mixed("coherence", |surface| {
        let matrix = member_zncc_matrix(
            &patch(),
            &views,
            &mut member_regions(&views, test_pool(), &[0, 1, 2, 3]),
            Some(&seeds),
            surface,
            &MemberCoherenceParams::default(),
            &Progress::none(),
        )
        .expect("read");
        assert_eq!(matrix.members, vec![0, 1, 2, 3]);
        (1..4).map(|j| matrix.get(0, j)).collect()
    });
}

#[test]
fn view_selection_reads_a_mixed_set_with_the_round_window() {
    let views = scene().views();
    let seeds = seeds(&views);
    let params = ViewSelectParams {
        min_self_agreement: 0.0,
        ..ViewSelectParams::default()
    };
    check_mixed("view selection", |surface| {
        let out = select_patch_views(
            &patch(),
            &views,
            test_pool(),
            &[0, 1, 2, 3],
            Some(&seeds),
            |i| surface(i as usize).cloned(),
            None,
            &params,
            &Progress::none(),
        )
        .expect("selected");
        assert_eq!(out.admitted, vec![0, 1, 2, 3]);
        out.scores[1..].to_vec()
    });
}

#[test]
fn the_localizer_s_gates_read_a_mixed_set_with_the_round_window() {
    let views = scene().views();
    let seeds = seeds(&views);
    let params = KeypointLocalizeParams {
        min_absolute_zncc: 0.01,
        ..KeypointLocalizeParams::default()
    };
    check_mixed("gates", |surface| {
        let out = localize_patch_keypoints(
            &patch(),
            &views,
            test_pool(),
            &[0, 1, 2, 3],
            Some(&seeds),
            Some(0),
            surface,
            &params,
            &Progress::none(),
        )
        .expect("localized");
        assert_eq!(out.views, vec![0, 1, 2, 3]);
        out.blur_matched_zncc[1..].to_vec()
    });
}

/// A scorer built for renders through the surface fails, in a debug build,
/// on a tile rendered on the flat square: the guard the stored readings, the
/// bench's scores, the localizer's gates and Add Image to Tracks read their
/// tiles through ([`BitmapScorer::score_tile`]).
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "scored with the weights of renders through a measured surface")]
fn a_bitmap_scorer_for_surface_renders_fails_on_a_flat_tile() {
    use crate::patch::stored_bitmap::{bitmap_from_tile, bitmap_planes, BitmapScorer};
    let views = scene().views();
    let truth = truth(&views);
    let render = |surface: Option<&BitmapSurface>| {
        crate::patch::stored_bitmap::render_observation_tile(
            &patch(),
            surface,
            &views[0],
            &mut test_regions(views[0].source),
            Some(truth[0]),
            R,
            KeypointLocalizeParams::default().sampler,
            &Progress::none(),
        )
        .expect("photographs in memory read")
    };
    let measured = flat_measured();
    let planes = bitmap_planes(&bitmap_from_tile(&render(Some(&measured))), R).unwrap();
    let mut scorer = BitmapScorer::for_render(&planes, DISC, TileRender::ThroughSurface);
    let _ = scorer.score_tile(&render(Some(&measured)), None).unwrap();
    let _ = scorer.score_tile(&render(None), None).unwrap();
}
