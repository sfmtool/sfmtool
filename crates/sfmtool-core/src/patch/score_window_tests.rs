// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The window a score of a point reads its samples with
//! ([`PatchWindow::for_point`]): the round window for a point read on its flat
//! square, and every sample that carries data weighted equally for a point
//! whose patch surface is measured, through each operation that scores a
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
//! sees whole, has the same renders, and its scores read the corners and see
//! the views differ.

use crate::camera::image::ImageU8Pyramid;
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
use crate::patch::normal_refine::{window_weights, PatchWindow, ProjectedImage};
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
                        &ImageU8Pyramid::build(&image, 5).expect("5 levels is at least 1"),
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
fn a_measured_point_weights_every_sample_equally_and_a_flat_one_by_the_disc() {
    assert_eq!(DISC.for_point(false), DISC);
    assert_eq!(DISC.for_point(true), PatchWindow::Uniform);
    let measured = window_weights(DISC.for_point(true), R as u32);
    assert!(measured.iter().all(|&w| w == 1.0), "{measured:?}");
    let flat = window_weights(DISC.for_point(false), R as u32);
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
    // The point is measured where the target follows its surface, and where
    // only the template does.
    for (name, measured) in [
        (
            "target and template",
            refine(Some(&surface), Some(&surface)),
        ),
        ("template only", refine(Some(&surface), None)),
    ] {
        assert!(
            measured < flat - 0.02,
            "{name}: measured reads {measured}, flat {flat}"
        );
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
