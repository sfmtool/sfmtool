// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench and the editable track: the labels, the verdicts, the split, and
//! what a commit writes.
//!
//! The reconstruction under the commit tests is the synthetic textured-plane
//! scene [`mod@scene`] builds -- pinhole cameras looking down world
//! `+z` at a plane, wrapped in an `embedded_patches` value whose stored
//! keypoints are the exact projections -- so what a commit should have written
//! is known to the pixel. Nothing here decodes a photograph: every step in this
//! slice is decided by what the reconstruction and the person already say.

mod annotation;
mod bulk_budget;
mod colour_residuals;
mod delete_image;
mod descriptor_search_placement;
mod expand_track_views;
mod fill_surface_gaps;
mod geometry_search_placement;
mod grown_plane_normal;
mod keypoints_from_cells;
mod masked_plane_colour;
mod masked_plane_normal;
mod masked_plane_surface;
mod measurement;
mod normal;
mod normal_params;
mod observation_readings;
mod panorama;
mod patch_cover;
mod reference_view;
mod refine_normals;
mod refit_points;
mod region_reads;
pub(super) mod scene;
mod stored_bitmap;
mod textured_scene;

use std::sync::Arc;

use nalgebra::{Point3, Vector3};
use ndarray::Array3;

use crate::camera::sampler::RegionPool;
use crate::camera::warp_map::patch_grid_jacobian;
use crate::camera::CameraIntrinsics;
use crate::geometry::RigidTransform;

use crate::patch::cloud::OrientedPatch;
use crate::patch::cluster_refine::{sample_member_grid, ClusterRefineParams, MemberStatus};
use crate::patch::keypoint_localize::{
    localize_patch_keypoints, KeypointLocalization, KeypointLocalizeParams,
};
use crate::patch::keypoint_subpixel::{refine_patch_keypoints, KeypointRefinement};
use crate::patch::self_similarity::{
    zncc_self_similarity_parts, InterleavedTile, PatchEllipse, PatchTile, SelfSimilarityEllipse,
    SelfSimilarityEllipseUnits, SelfSimilarityParams,
};
use crate::progress::Progress;
use crate::reconstruction::data::Point3D;
use crate::reconstruction::edited::{EditedReconstruction, PointMap, PointRecord};
use crate::reconstruction::SfmrReconstruction;
use crate::StoredLabelError;

use scene::{
    edited as edited_fixture, fixture_of, fixture_with_columns, with_columns, Scene, IMG_H, IMG_W,
    PLANE_Z, WORLD,
};

use super::*;

/// The bitmap edge the column fixture is built with. A track-stage reading
/// runs at the reconstruction's patch resolution, so this is the grid the
/// tests' readings and bars are in: the default 24, the resolution every
/// threshold default is chosen for.
const BITMAP_R: usize = 24;

/// The half-width, in source-image px, the hand-placed cluster tests ask for.
/// Around the size the fixture's own patch projects to (`0.12` world at depth
/// `4.0` through a focal of `160` is `4.8` px), so the template covers a piece
/// of plane the scene's texture actually varies over.
const PIXEL_SEED_RADIUS_PX: f64 = 5.0;

/// Check a measurement's ZNCC self-similarity readings are all present and in
/// range: radii in `0 ..= 3`, each cell's ellipse with its semi-major axis
/// the cell's radius, and a `7 × 7` surface that is `1` at its centre (or all
/// `NaN` for a flat core).
fn assert_self_similarity(
    radius: Option<f64>,
    middle: Option<f64>,
    grid: Option<[[f64; 3]; 3]>,
    ellipses: Option<[[SelfSimilarityEllipse; 3]; 3]>,
    surface: Option<&Vec<f64>>,
) {
    let in_range = |r: f64| (0.0..=3.0).contains(&r);
    assert!(in_range(radius.expect("a self-similarity radius")));
    assert!(in_range(middle.expect("a middle self-similarity radius")));
    let grid = grid.expect("a self-similarity radius grid");
    assert!(grid.iter().flatten().all(|&r| in_range(r)));
    let ellipses = ellipses.expect("a self-similarity ellipse grid");
    for (e, r) in ellipses.iter().flatten().zip(grid.iter().flatten()) {
        assert_eq!(e.axes[0].to_bits(), r.to_bits());
        assert!(e.axes[1] <= e.axes[0]);
    }
    let surface = surface.expect("a self-similarity surface");
    assert_eq!(surface.len(), 49);
    assert!(surface[24] == 1.0 || surface.iter().all(|z| z.is_nan()));
}

/// The fixture wrapped as a version, with the optional columns a full commit
/// has to fill in.
fn edited_with_columns(scene: &Scene, world: Point3<f64>) -> EditedReconstruction {
    EditedReconstruction::new(Arc::new(fixture_with_columns(scene, world, BITMAP_R)))
}

// ---- Geometry-guided candidate search ------------------------------------

#[test]
fn geometry_search_adds_projected_candidate_without_moving_existing_rows() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (_, track) = create_track(&Bench::new(), &edited, 0, &CreateTrackOptions::default())
        .map(|(bench, report)| {
            let track = bench
                .track(&report.label)
                .expect("the created track")
                .clone();
            (bench, track)
        })
        .expect("the point goes on the bench");
    let before = (*track).clone();
    let views = scene.views();

    let (grown, report) = search_geometry(
        &track,
        0,
        &edited,
        &views,
        &RegionPool::for_kernel_call(),
        &GeometrySearchOptions::default(),
        &Progress::none(),
    )
    .expect("the third image shows the same plane patch");

    assert_eq!(report.observation, 0);
    assert_eq!(report.reference_views, 2);
    assert_eq!(report.added(), 1, "{report}");
    assert_eq!(grown.observations.len(), before.observations.len() + 1);
    assert_eq!(
        grown.observations[..before.observations.len()],
        before.observations,
        "a search appends and never edits a row already on the table"
    );
    let added = grown.observations.last().expect("one added observation");
    assert_eq!(added.image, 2);
    assert_eq!(added.verdict, Verdict::Out);
    assert!(!added.pinned);
    assert_eq!(added.provenance, Provenance::Sweep);
    let expected = scene.project(2, WORLD);
    let measured = added
        .track
        .as_ref()
        .expect("the track stage writes a keypoint");
    let found = &report.matches[0];
    assert_eq!(
        measured.keypoint,
        Some([found.pixel[0] as f32, found.pixel[1] as f32]),
        "the place found is the candidate's keypoint"
    );
    assert!(
        measured.plain_zncc.is_none(),
        "the candidate has not been evaluated"
    );
    // The pose is right, so the patch is found at its projection, to a
    // fraction of a pixel, and the report counts no move.
    assert_eq!(found.projection, expected);
    let site = added.site().expect("the place found seeds the candidate");
    let off = (site[0] - expected[0]).hypot(site[1] - expected[1]);
    assert!(off < 0.1, "{site:?} vs {expected:?}");
    assert_eq!(report.moved(), 0);
    assert!(
        report.to_string().ends_with("1 candidate added"),
        "{report}"
    );
    let shape = added
        .shape()
        .expect("the projected patch frame seeds a shape");
    let det = shape[0][0] * shape[1][1] - shape[0][1] * shape[1][0];
    assert!(
        det > 0.0,
        "a cluster/SIFT seed has positive chirality: {shape:?}"
    );
}

#[test]
fn geometry_search_is_idempotent_and_keeps_an_existing_verdict() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, report) = create_track(&Bench::new(), &edited, 0, &CreateTrackOptions::default())
        .expect("the point goes on the bench");
    let track = bench.track(&report.label).expect("the created track");
    let views = scene.views();
    let (once, _) = search_geometry(
        track,
        0,
        &edited,
        &views,
        &RegionPool::for_kernel_call(),
        &GeometrySearchOptions::default(),
        &Progress::none(),
    )
    .expect("first search");
    let mut decided = once.clone();
    let added = decided.observations.len() - 1;
    decided.observations[added].verdict = Verdict::Out;
    decided.observations[added].pinned = true;

    let (twice, second) = search_geometry(
        &decided,
        0,
        &edited,
        &views,
        &RegionPool::for_kernel_call(),
        &GeometrySearchOptions::default(),
        &Progress::none(),
    )
    .expect("second search");
    assert_eq!(twice, decided, "a held image is never added or overwritten");
    assert_eq!(second.added(), 0);
    assert_eq!(second.already_in_track(), 1, "{second}");
}

#[test]
fn geometry_search_uses_the_selected_row_even_when_it_is_out() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, report) = create_track(&Bench::new(), &edited, 0, &CreateTrackOptions::default())
        .expect("the point goes on the bench");
    let mut track = (**bench.track(&report.label).expect("the track")).clone();
    track.observations[0].verdict = Verdict::Out;
    track.observations[1].verdict = Verdict::In;
    let (_, report) = search_geometry(
        &track,
        0,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &GeometrySearchOptions::default(),
        &Progress::none(),
    )
    .expect("the selected out row still identifies the source appearance");
    assert_eq!(
        report.reference_views, 2,
        "selected first, then the other accepted observation"
    );
}

#[test]
fn geometry_search_refuses_the_cluster_stage() {
    let mut track = EditableTrack::empty_cluster();
    track.observations.push(Observation::seeded(
        0,
        Provenance::Pixel,
        [20.0, 30.0],
        [[1.0, 0.0], [0.0, 1.0]],
    ));
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let error = search_geometry(
        &track,
        0,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &GeometrySearchOptions::default(),
        &Progress::none(),
    )
    .expect_err("clusters carry no patch to project");
    assert_eq!(
        error,
        GeometrySearchError::WrongStage {
            is: StageKind::Cluster
        }
    );
}

#[test]
fn geometry_search_reports_phases_and_cancels_without_a_partial_track() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    use crate::progress::Event;

    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, report) = create_track(&Bench::new(), &edited, 0, &CreateTrackOptions::default())
        .expect("the point goes on the bench");
    let track = bench.track(&report.label).expect("the track");
    let phases = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, .. } = event {
            phases.lock().unwrap().push(phase.to_string());
        }
    };
    search_geometry(
        track,
        0,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &GeometrySearchOptions::default(),
        &Progress::to(&sink),
    )
    .expect("the reporting run succeeds");
    let phases = phases.into_inner().unwrap();
    for expected in ["build reference", "score views", "add candidates"] {
        assert!(
            phases.contains(&expected.to_string()),
            "missing {expected:?}: {phases:?}"
        );
    }

    let cancel = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&cancel);
    let error = search_geometry(
        track,
        0,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &GeometrySearchOptions::default(),
        &cancelled,
    )
    .expect_err("the set flag stops before any result is returned");
    assert_eq!(error, GeometrySearchError::Cancelled);
    assert!(cancel.load(Ordering::Relaxed));
}

/// A bench holding the track put on from point `point`, and that track's label.
fn bench_with_point(edited: &EditedReconstruction, point: u32) -> (Bench, String) {
    let (bench, report) =
        create_track(&Bench::new(), edited, point, &CreateTrackOptions::default())
            .expect("the fixture holds this point");
    (bench, report.label)
}

/// The track called `label`, as an owned value to edit.
fn track_of(bench: &Bench, label: &str) -> EditableTrack {
    (**bench.track(label).expect("a track by that label")).clone()
}

/// `track` with every pin cleared, for the tests that check a step does not
/// set one: a point's rows and a cluster's seed arrive pinned.
fn unpinned(mut track: EditableTrack) -> EditableTrack {
    for observation in &mut track.observations {
        observation.pinned = false;
    }
    track
}

/// `bench` with `track` in the place of the item called `label`.
fn install(bench: &Bench, label: &str, track: EditableTrack) -> Bench {
    bench
        .replace(label, BenchItem::Track(Arc::new(track)))
        .expect("a track by that label")
}

/// A cluster seed at a pixel of `image`, named as that image's stem.
fn pixel_seed(image: u32, pixel: [f64; 2]) -> ClusterSeed {
    ClusterSeed::from_pixel(image, format!("IMG_{image:04}"), pixel, 7.5)
}

// ---- Putting a point on the bench ------------------------------------------

#[test]
fn a_point_put_on_the_bench_is_a_track_with_every_observation_in() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = bench.track(&label).expect("just put on");

    assert_eq!(track.stage_kind(), StageKind::Track);
    assert_eq!(track.observations.len(), 2);
    assert_eq!(track.verdict_counts(), (2, 0));
    // The point's observations are ones a reconstruction decided on, so they
    // arrive pinned and no evaluation's repaint moves them.
    assert!(track.observations.iter().all(|o| o.pinned));
    assert!(track
        .observations
        .iter()
        .all(|o| o.provenance == Provenance::Origin));
    assert_eq!(track.origin.map(|o| o.point), Some(0));

    // The keypoints are the stored ones, carried across rather than refitted.
    let view = edited.point(0).expect("a live point");
    for (k, observation) in track.observations.iter().enumerate() {
        assert_eq!(observation.image, view.observations()[k].image_index);
        assert_eq!(
            observation.track.as_ref().expect("a track slot").keypoint,
            view.keypoint_xy(k)
        );
    }
    // The payload stands where the point stands.
    let payload = track.track().expect("the track stage");
    assert_eq!(payload.position, Some(view.point().position));
    assert!(
        payload.patch_frame.is_some(),
        "the fixture stores a patch frame"
    );
}

/// `observation_confidence` is the blur-matched score against the stored
/// bitmap, so putting a point on the bench carries it into
/// `blur_matched_zncc`, with no plain score beside it. The bars judge that
/// score before the first evaluation, and with no localizer reading the shift
/// bar does not judge the row.
#[test]
fn the_stored_confidence_is_carried_as_the_score_against_the_bitmap() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = bench.track(&label).expect("just put on");
    for observation in &track.observations {
        let m = observation.track.as_ref().expect("a track slot");
        let zncc = m.blur_matched_zncc.expect("the column is carried");
        assert!((zncc - 200.0 / 255.0).abs() < 1e-9);
        assert_eq!(m.plain_zncc, None);
        assert_eq!(m.seed_shift_px, None);
        let checks =
            bar_checks(observation, StageKind::Track, &track.thresholds).expect("a stored score");
        assert_eq!(checks.min_zncc, BarCheck::Pass);
        assert_eq!(checks.max_shift_px, BarCheck::NotJudged);
    }
}

#[test]
fn a_sift_files_point_is_put_on_the_bench_for_inspection() {
    // Inspecting a track is allowed everywhere; it is the commit that refuses.
    let edited = EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(4)));
    let (bench, label) = bench_with_point(&edited, 0);
    let track = bench.track(&label).expect("just put on");
    assert_eq!(track.stage_kind(), StageKind::Track);
    assert_eq!(track.verdict_counts(), (2, 0));
}

#[test]
fn a_point_that_is_not_live_is_refused() {
    let scene = Scene::new();
    let mut edited = edited_fixture(&scene, WORLD);
    edited.delete_point(0).expect("a live point");
    let err = create_track(&Bench::new(), &edited, 0, &CreateTrackOptions::default())
        .expect_err("point 0 was deleted");
    assert_eq!(err, CreateTrackError::NoSuchPoint(0));
}

// ---- Labels ----------------------------------------------------------------

#[test]
fn a_track_from_a_point_is_labelled_as_the_caller_asks() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (_, report) = create_track(
        &Bench::new(),
        &edited,
        0,
        &CreateTrackOptions {
            version: 3,
            label: Some("pt3d_a1b2c3d4_1207".to_string()),
        },
    )
    .expect("a live point");
    assert_eq!(report.label, "pt3d_a1b2c3d4_1207");
}

#[test]
fn a_point_with_no_id_named_is_labelled_by_the_content_it_is_a_row_of() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (_, label) = bench_with_point(&edited, 0);
    let hash = &edited
        .base_content_hash()
        .expect("an in-memory base hashes")
        .content_xxh128;
    assert_eq!(label, format!("pt3d_{}_0", &hash[..8]));
}

#[test]
fn a_cluster_from_a_pixel_is_labelled_by_its_image_and_pixel() {
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(42, [142.0, 197.5])).expect("a usable seed");
    assert_eq!(report.label, "IMG_0042@142,198");
    assert_eq!(report.observation_count, 1);
    let track = bench.track(&report.label).expect("just put on");
    assert_eq!(track.stage_kind(), StageKind::Cluster);
    assert_eq!(track.verdict_counts(), (1, 0));
    assert_eq!(track.cluster().expect("a cluster").reference, 0);
    assert!(
        track.cluster().expect("a cluster").template.is_none(),
        "cutting the template reads pixels, which this step does not"
    );
    assert!(track.origin.is_none());
}

#[test]
fn a_cluster_from_a_feature_is_labelled_by_its_feature_index() {
    let seed = ClusterSeed::from_feature(
        42,
        "IMG_0042",
        847,
        [142.0, 197.5],
        [[6.0, 0.0], [0.0, 6.0]],
    );
    let (bench, report) = create_cluster(&Bench::new(), &seed).expect("a usable seed");
    assert_eq!(report.label, "IMG_0042#847");
    let track = bench.track(&report.label).expect("just put on");
    assert_eq!(
        track.observations[0].provenance,
        Provenance::Descriptor { feature: 847 }
    );
}

#[test]
fn a_second_cluster_from_the_same_pixel_takes_a_suffix() {
    let seed = pixel_seed(42, [142.0, 197.5]);
    let (bench, first) = create_cluster(&Bench::new(), &seed).expect("a usable seed");
    let (bench, second) = create_cluster(&bench, &seed).expect("a usable seed");
    let (bench, third) = create_cluster(&bench, &seed).expect("a usable seed");
    assert_eq!(first.label, "IMG_0042@142,198");
    assert_eq!(second.label, "IMG_0042@142,198 (2)");
    assert_eq!(third.label, "IMG_0042@142,198 (3)");
    assert_eq!(bench.len(), 3);
    assert_eq!(
        bench.labels().last(),
        Some(third.label.as_str()),
        "the newest item is last"
    );
}

#[test]
fn a_degenerate_seed_shape_is_refused() {
    let mut seed = pixel_seed(0, [10.0, 10.0]);
    seed.shape = [[1.0, 2.0], [2.0, 4.0]];
    let err = create_cluster(&Bench::new(), &seed).expect_err("the columns are parallel");
    assert!(matches!(err, CreateClusterError::DegenerateShape(_)));
}

#[test]
fn a_rename_frees_the_old_label() {
    let seed = pixel_seed(42, [142.0, 197.5]);
    let (bench, report) = create_cluster(&Bench::new(), &seed).expect("a usable seed");
    let bench = bench
        .rename(&report.label, "bull-nose")
        .expect("a live item");
    assert!(bench.get(&report.label).is_none());
    assert!(bench.track("bull-nose").is_some());
    // The old label names nothing now, so it mints again without a suffix.
    let (bench, again) = create_cluster(&bench, &seed).expect("a usable seed");
    assert_eq!(again.label, report.label);
    assert_eq!(bench.len(), 2);
}

#[test]
fn a_seed_that_names_a_label_is_put_on_under_it_with_the_collision_suffix() {
    let seed = ClusterSeed {
        label: Some("bull-nose".to_string()),
        ..pixel_seed(42, [142.0, 197.5])
    };
    let (bench, first) = create_cluster(&Bench::new(), &seed).expect("a usable seed");
    assert_eq!(first.label, "bull-nose");
    let (bench, second) = create_cluster(&bench, &seed).expect("a usable seed");
    assert_eq!(second.label, "bull-nose (2)");
    assert!(bench.track("bull-nose (2)").is_some());
}

#[test]
fn a_rename_onto_a_taken_label_is_refused() {
    let (bench, first) =
        create_cluster(&Bench::new(), &pixel_seed(1, [10.0, 10.0])).expect("a usable seed");
    let (bench, second) =
        create_cluster(&bench, &pixel_seed(2, [20.0, 20.0])).expect("a usable seed");
    let err = bench
        .rename(&second.label, &first.label)
        .expect_err("the first holds that label");
    assert_eq!(err, BenchError::LabelTaken(first.label));
}

#[test]
fn a_label_with_a_control_character_is_refused() {
    assert_eq!(check_label("bull-nose (2)"), Ok(()));
    assert_eq!(check_label("caf\u{e9} \u{2014} left"), Ok(()));
    assert_eq!(check_label(""), Err(BenchError::EmptyLabel));
    assert_eq!(check_label(" \t "), Err(BenchError::EmptyLabel));
    for (label, c) in [
        ("line1\nline2", '\n'),
        ("a\tb", '\t'),
        ("nul\u{0}", '\u{0}'),
        ("cr\r", '\r'),
        ("del\u{7f}", '\u{7f}'),
        ("c1\u{85}", '\u{85}'),
    ] {
        assert_eq!(
            check_label(label),
            Err(BenchError::ControlCharacter(c)),
            "{label:?}"
        );
    }
    assert_eq!(
        BenchError::ControlCharacter('\n').to_string(),
        "a label cannot hold a control character, and this one holds '\\n'"
    );
}

#[test]
fn a_rename_to_a_label_with_a_control_character_is_refused() {
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(1, [10.0, 10.0])).expect("a usable seed");
    let err = bench
        .rename(&report.label, "line1\nline2\ttab \u{0}nul")
        .expect_err("a newline is not part of a label");
    assert_eq!(err, BenchError::ControlCharacter('\n'));
    let err = bench
        .rename(&report.label, "   ")
        .expect_err("whitespace is not a label");
    assert_eq!(err, BenchError::EmptyLabel);
}

#[test]
fn a_create_step_refuses_a_caller_label_with_a_control_character() {
    let seed = ClusterSeed {
        label: Some("bull\tnose".to_string()),
        ..pixel_seed(42, [142.0, 197.5])
    };
    let err = create_cluster(&Bench::new(), &seed).expect_err("a tab is not part of a label");
    assert_eq!(
        err,
        CreateClusterError::Label(BenchError::ControlCharacter('\t'))
    );

    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let options = CreateTrackOptions {
        label: Some("bull\nnose".to_string()),
        ..CreateTrackOptions::default()
    };
    let err = create_track(&Bench::new(), &edited, 0, &options)
        .expect_err("a newline is not part of a label");
    assert_eq!(
        err,
        CreateTrackError::Label(BenchError::ControlCharacter('\n'))
    );
    let options = CreateTrackOptions {
        label: Some(" ".to_string()),
        ..CreateTrackOptions::default()
    };
    let err =
        create_track(&Bench::new(), &edited, 0, &options).expect_err("whitespace is not a label");
    assert_eq!(err, CreateTrackError::Label(BenchError::EmptyLabel));
}

#[test]
fn a_label_that_names_nothing_is_refused_by_name() {
    let err = Bench::new()
        .discard("bull-nose")
        .expect_err("an empty bench holds nothing");
    assert_eq!(err, BenchError::NoSuchItem("bull-nose".to_string()));
    assert_eq!(
        err.to_string(),
        "nothing on the bench is called `bull-nose`"
    );
}

// ---- Item IDs --------------------------------------------------------------

#[test]
fn each_put_gives_its_item_a_distinct_id() {
    let (bench, first) =
        create_cluster(&Bench::new(), &pixel_seed(1, [10.0, 10.0])).expect("a usable seed");
    let (bench, second) =
        create_cluster(&bench, &pixel_seed(2, [20.0, 20.0])).expect("a usable seed");
    let a = bench.id(&first.label).expect("on the bench");
    let b = bench.id(&second.label).expect("on the bench");
    assert_ne!(a, b);
    // A put on a bench built separately still gets an ID of its own.
    let (other, third) =
        create_cluster(&Bench::new(), &pixel_seed(1, [10.0, 10.0])).expect("a usable seed");
    let c = other.id(&third.label).expect("on the bench");
    assert_ne!(c, a);
    assert_ne!(c, b);
    assert_eq!(
        bench.entries().iter().map(|e| e.id).collect::<Vec<_>>(),
        [a, b]
    );
}

#[test]
fn replace_and_rename_keep_the_id() {
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(1, [10.0, 10.0])).expect("a usable seed");
    let id = bench.id(&report.label).expect("on the bench");

    let track = track_of(&bench, &report.label);
    let bench = install(&bench, &report.label, track);
    assert_eq!(bench.id(&report.label), Some(id));

    let bench = bench
        .rename(&report.label, "bull-nose")
        .expect("a live item");
    assert_eq!(bench.id("bull-nose"), Some(id));
    assert_eq!(bench.id(&report.label), None);
    assert_eq!(bench.label_of(id), Some("bull-nose"));
}

#[test]
fn a_put_after_a_discard_of_the_same_label_gets_a_new_id() {
    let seed = pixel_seed(1, [10.0, 10.0]);
    let (bench, report) = create_cluster(&Bench::new(), &seed).expect("a usable seed");
    let id = bench.id(&report.label).expect("on the bench");

    let bench = bench.discard(&report.label).expect("a live item");
    assert_eq!(bench.label_of(id), None);

    let (bench, again) = create_cluster(&bench, &seed).expect("a usable seed");
    assert_eq!(again.label, report.label, "the label is free again");
    let new_id = bench.id(&again.label).expect("on the bench");
    assert_ne!(new_id, id);
    assert_eq!(bench.label_of(id), None);
}

#[test]
fn a_duplicate_and_a_split_give_the_new_item_a_new_id_and_leave_the_original() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = four_observation_cluster();
    let id = bench.id(&label).expect("on the bench");

    let (bench, copied) = duplicate(&bench, &label).expect("the label is on the bench");
    assert_eq!(bench.id(&label), Some(id));
    let copy_id = bench.id(&copied.label).expect("just put on");
    assert_ne!(copy_id, id);

    let (bench, halved) = split(&bench, &edited, &label, &[1, 3]).expect("two of four");
    assert_eq!(bench.id(&label), Some(id), "the first half is the original");
    let split_id = bench.id(&halved.label).expect("just put on");
    assert_ne!(split_id, id);
    assert_ne!(split_id, copy_id);
}

#[test]
fn id_and_label_of_round_trip_and_name_nothing_unknown() {
    let (bench, first) =
        create_cluster(&Bench::new(), &pixel_seed(1, [10.0, 10.0])).expect("a usable seed");
    let (bench, second) =
        create_cluster(&bench, &pixel_seed(2, [20.0, 20.0])).expect("a usable seed");
    for label in [&first.label, &second.label] {
        let id = bench.id(label).expect("on the bench");
        assert_eq!(bench.label_of(id), Some(label.as_str()));
        assert_eq!(id.to_string(), format!("#{}", id.get()));
    }
    assert_eq!(bench.id("nothing at all"), None);

    // An ID from another bench names nothing on this one.
    let (other, third) =
        create_cluster(&Bench::new(), &pixel_seed(3, [30.0, 30.0])).expect("a usable seed");
    let foreign = other.id(&third.label).expect("on the other bench");
    assert_eq!(bench.label_of(foreign), None);
}

// ---- The list and the sharing ---------------------------------------------

#[test]
fn a_step_on_one_item_leaves_every_other_the_same_arc() {
    let (bench, first) =
        create_cluster(&Bench::new(), &pixel_seed(1, [10.0, 10.0])).expect("a usable seed");
    let held = Arc::clone(bench.track(&first.label).expect("just put on"));

    let (bench, second) =
        create_cluster(&bench, &pixel_seed(2, [20.0, 20.0])).expect("a usable seed");
    assert!(Arc::ptr_eq(
        &held,
        bench.track(&first.label).expect("still on")
    ));

    let bench = bench.discard(&second.label).expect("a live item");
    assert!(Arc::ptr_eq(
        &held,
        bench.track(&first.label).expect("still on")
    ));
    assert_eq!(bench.len(), 1);
}

#[test]
fn put_discard_and_rename_change_nothing_but_the_list() {
    let (bench, first) =
        create_cluster(&Bench::new(), &pixel_seed(1, [10.0, 10.0])).expect("a usable seed");
    let (bench, second) =
        create_cluster(&bench, &pixel_seed(2, [20.0, 20.0])).expect("a usable seed");

    // A put adds exactly one entry at the end and leaves the others as they
    // were.
    let item = bench.get(&first.label).expect("on the bench").clone();
    let (put, label) = bench.put("extra", item);
    assert_eq!(put.len(), bench.len() + 1);
    assert_eq!(&put.entries()[..bench.len()], bench.entries());
    assert_eq!(
        put.entries().last().map(|e| e.label.as_str()),
        Some(label.as_str())
    );

    // A put and its discard give back an equal bench, because the bench holds
    // nothing but its list.
    let back = put.discard(&label).expect("a live item");
    assert_eq!(back, bench);

    // A rename and its reverse give back an equal bench too.
    let renamed = bench
        .rename(&second.label, "bull-nose")
        .expect("a live item");
    assert_ne!(renamed, bench);
    let restored = renamed
        .rename("bull-nose", &second.label)
        .expect("a live item");
    assert_eq!(restored, bench);
}

// ---- Verdicts --------------------------------------------------------------

#[test]
fn an_added_observation_joins_as_an_unruled_candidate() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let (track, report) = add_observation(
        &track_of(&bench, &label),
        &ObservationSeed::at_pixel(2, [64.0, 64.0]),
    )
    .expect("a finite pixel");

    assert_eq!(report.observation, 2);
    assert_eq!(track.observations.len(), 3);
    let added = &track.observations[2];
    assert_eq!(added.verdict, Verdict::Out);
    assert!(!added.pinned);
    assert_eq!(added.provenance, Provenance::Pixel);
    assert_eq!(
        added.cluster.as_ref().expect("a seed").seed_position,
        [64.0, 64.0]
    );
}

/// At the track stage the pixel a person adds is the sighting's keypoint, so
/// the reading measures from it and a commit can write it without a fit.
#[test]
fn an_observation_added_at_the_track_stage_is_a_keypoint_a_commit_can_write() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let pixel = scene.project(2, WORLD);
    let (track, report) = add_observation(
        &track_of(&bench, &label),
        &ObservationSeed::at_pixel(2, pixel),
    )
    .expect("a finite pixel");

    let added = &track.observations[report.observation];
    assert_eq!(added.verdict, Verdict::Out);
    assert!(!added.pinned);
    let measured = added.track.as_ref().expect("a track slot");
    assert_eq!(
        measured.keypoint,
        Some([pixel[0] as f32, pixel[1] as f32]),
        "the pixel is the keypoint"
    );
    assert_eq!(
        measured,
        &TrackMeasurement {
            keypoint: measured.keypoint,
            ..TrackMeasurement::default()
        },
        "nothing else is measured yet"
    );
    let seeded = added.cluster.as_ref().expect("a seed");
    assert_eq!(seeded.seed_position, pixel);
    assert_eq!(seeded.seed_shape, [[1.0, 0.0], [0.0, 1.0]]);

    let (track, _) = set_verdict(&track, report.observation, Verdict::In).expect("image 2 is free");
    let (next, committed) = commit(&edited, &track).expect("every in sighting has a keypoint");
    assert_eq!(committed.observation_count, 3);
    let written = next.point(committed.point).expect("just written");
    let slot = written
        .observations()
        .iter()
        .position(|o| o.image_index == 2)
        .expect("the added image is written");
    assert_eq!(
        written.keypoint_xy(slot),
        Some([pixel[0] as f32, pixel[1] as f32])
    );
}

/// At the cluster stage a click is a seed and nothing more.
#[test]
fn an_observation_added_at_the_cluster_stage_is_a_seed_only() {
    let (bench, created) =
        create_cluster(&Bench::new(), &pixel_seed(0, [40.0, 40.0])).expect("a usable seed");
    let (track, report) = add_observation(
        &track_of(&bench, &created.label),
        &ObservationSeed::at_pixel(1, [50.0, 60.0]),
    )
    .expect("a finite pixel");
    let added = &track.observations[report.observation];
    assert!(added.track.is_none(), "a cluster has no keypoints");
    assert_eq!(
        added.cluster.as_ref().expect("a seed").seed_position,
        [50.0, 60.0]
    );
}

#[test]
fn two_observations_in_one_image_cannot_both_be_in() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    // A second sighting in image 0, which observation 0 already holds.
    let (track, _) = add_observation(
        &track_of(&bench, &label),
        &ObservationSeed::at_pixel(0, [50.0, 50.0]),
    )
    .expect("a finite pixel");

    let err = set_verdict(&track, 2, Verdict::In).expect_err("image 0 is spoken for");
    assert_eq!(
        err,
        TrackEditError::ImageAlreadyIn {
            image: 0,
            observation: 0
        }
    );

    // Turning the first one out frees the image.
    let (track, _) = set_verdict(&track, 0, Verdict::Out).expect("a live observation");
    let (track, report) = set_verdict(&track, 2, Verdict::In).expect("image 0 is free now");
    assert!(report.changed);
    assert_eq!(track.in_observation_of_image(0), Some(2));
    assert_eq!(track.verdict_counts(), (2, 1));
}

#[test]
fn a_verdict_set_by_hand_is_pinned_and_reports_what_it_moved() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let (track, report) =
        set_verdict(&track_of(&bench, &label), 1, Verdict::Out).expect("a live observation");
    assert_eq!(report.was, Verdict::In);
    assert_eq!(report.is, Verdict::Out);
    assert!(report.changed);
    assert!(track.observations[1].pinned);

    // Setting the verdict it already has changes nothing but pins it.
    let (again, report) = set_verdict(&track, 1, Verdict::Out).expect("a live observation");
    assert!(!report.changed);
    assert!(again.observations[1].pinned);
}

#[test]
fn an_observation_past_the_end_is_refused() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let err = set_verdict(&track_of(&bench, &label), 9, Verdict::Out)
        .expect_err("the track holds two observations");
    assert_eq!(
        err,
        TrackEditError::NoSuchObservation {
            observation: 9,
            observation_count: 2
        }
    );
}

// ---- The threshold painting ------------------------------------------------

/// The fixture's track with the two stored observations turned `out`,
/// unpinned, carrying track-stage scores.
fn scored_track(zncc: [f64; 2]) -> EditableTrack {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    for (observation, score) in track.observations.iter_mut().zip(zncc) {
        observation.verdict = Verdict::Out;
        observation.pinned = false;
        let measurement = observation.track.as_mut().expect("a track slot");
        measurement.blur_matched_zncc = Some(score);
        measurement.seed_shift_px = Some(0.5);
        measurement.zncc_self_similarity_radius = Some(0.5);
    }
    track
}

/// A row the keypoint localizer refused carries no shift to its correlation
/// peak, but a score against the bitmap and a projection error are readings
/// all the same: the bars that have readings judge it, and the shift bar,
/// with nothing to read, does not.
#[test]
fn a_row_the_localizer_refused_is_judged_by_the_readings_it_has() {
    let refused = |zncc: f64, error: f64| {
        let mut track = scored_track([0.95, zncc]);
        let m = slot(&mut track, 1);
        m.seed_shift_px = None;
        m.reason = Some(Unmeasured::NoReference);
        m.reprojection_error = Some(error);
        track
    };
    let stage = StageKind::Track;

    // Every bar that has a reading passes: the row is turned `in`.
    let track = refused(0.95, 10.0);
    let checks = bar_checks(&track.observations[1], stage, &track.thresholds).expect("measured");
    assert_eq!(checks.min_zncc, BarCheck::Pass);
    assert_eq!(checks.max_shift_px, BarCheck::NotJudged);
    assert_eq!(checks.max_projection_error_px, BarCheck::Pass);
    let (painted, report) = apply_thresholds(&track);
    assert_eq!(painted.observations[1].verdict, Verdict::In);
    assert_eq!((report.turned_in, report.unmeasured), (2, 0));

    // A ZNCC under its bar turns it `out`.
    let track = refused(0.27, 10.0);
    let checks = bar_checks(&track.observations[1], stage, &track.thresholds).expect("measured");
    assert_eq!(checks.min_zncc, BarCheck::Fail);
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(painted.observations[1].verdict, Verdict::Out);

    // So does a projection error past its bar.
    let track = refused(0.95, 55.8);
    let checks = bar_checks(&track.observations[1], stage, &track.thresholds).expect("measured");
    assert_eq!(checks.max_projection_error_px, BarCheck::Fail);
    let mut was_in = track.clone();
    was_in.observations[1].verdict = Verdict::In;
    let (painted, report) = apply_thresholds(&was_in);
    assert_eq!(painted.observations[1].verdict, Verdict::Out);
    assert_eq!(report.turned_out, 1);

    // And a `NaN` score is a reading that fails, not a missing one.
    let track = refused(f64::NAN, 10.0);
    let checks = bar_checks(&track.observations[1], stage, &track.thresholds).expect("measured");
    assert_eq!(checks.min_zncc, BarCheck::Fail);

    // Without a score there is nothing to judge, and the row is left alone.
    let mut track = refused(0.95, 10.0);
    slot(&mut track, 1).blur_matched_zncc = None;
    assert!(bar_checks(&track.observations[1], stage, &track.thresholds).is_none());
    let (painted, report) = apply_thresholds(&track);
    assert_eq!(painted.observations[1].verdict, Verdict::Out);
    assert_eq!(report.unmeasured, 1);
}

/// A row whose ray grazes the patch plane is proposed `out` even where every
/// bar that has a reading passes it, since its view cannot read the patch. A
/// pin on it holds, as every pin does, and handing it back to the bars turns
/// it `out`.
#[test]
fn a_row_whose_ray_grazes_the_patch_is_proposed_out() {
    let mut track = scored_track([0.95, 0.95]);
    track.observations[1].verdict = Verdict::In;
    let m = slot(&mut track, 1);
    m.seed_shift_px = None;
    m.reason = Some(Unmeasured::Grazing { cosine: 0.099 });
    m.reprojection_error = Some(10.0);
    let stage = StageKind::Track;
    let checks = bar_checks(&track.observations[1], stage, &track.thresholds).expect("measured");
    assert!(checks.clears_every_bar());
    let (painted, report) = apply_thresholds(&track);
    assert_eq!(painted.observations[0].verdict, Verdict::In);
    assert_eq!(painted.observations[1].verdict, Verdict::Out);
    assert_eq!(report.turned_out, 1);

    // Pinned `in`, it stays `in` and pinned; the bars say `out`.
    track.observations[1].pinned = true;
    let (painted, report) = apply_thresholds(&track);
    assert_eq!(painted.observations[1].verdict, Verdict::In);
    assert!(painted.observations[1].pinned);
    assert_eq!((report.pinned, report.turned_out), (1, 0));
    assert_eq!(verdicts_if_unpinned(&track)[1], Some(Verdict::Out));

    // The observed case: pinned `in`, grazing, with a score and a projection
    // error that both fail and no shift. Unpinning every row turns it `out`.
    track.observations[0].pinned = true;
    track.observations[0].verdict = Verdict::In;
    let m = slot(&mut track, 1);
    m.blur_matched_zncc = Some(0.27);
    m.reprojection_error = Some(55.8);
    let (unpinned, report) = unpin_verdicts(&track, &[0, 1]).expect("live observations");
    assert_eq!(unpinned.observations[0].verdict, Verdict::In);
    assert_eq!(unpinned.observations[1].verdict, Verdict::Out);
    assert_eq!(report.turned_out, 1);
}

/// A row the evaluation found off its photograph has no reading for the bars
/// to judge, and they turn it out rather than leave its `in` standing, pinned
/// or not: a commit would write a keypoint no photograph holds.
#[test]
fn a_row_found_off_its_photograph_is_unpinned_and_painted_out() {
    let mut track = scored_track([0.95, 0.95]);
    track.observations[1].verdict = Verdict::In;
    *slot(&mut track, 1) = TrackMeasurement {
        keypoint: slot(&mut track, 1).keypoint,
        reason: Some(Unmeasured::OffSensor),
        ..TrackMeasurement::default()
    };
    let (painted, report) = apply_thresholds(&track);
    assert_eq!(painted.observations[0].verdict, Verdict::In);
    assert_eq!(painted.observations[1].verdict, Verdict::Out);
    assert_eq!((report.turned_out, report.unmeasured), (1, 0));

    // A pin set while the row was on the photograph does not keep it in.
    track.observations[1].pinned = true;
    let (painted, report) = apply_thresholds(&track);
    assert_eq!(painted.observations[1].verdict, Verdict::Out);
    assert!(!painted.observations[1].pinned);
    assert_eq!(report.turned_out, 1);
    assert_eq!(verdicts_if_unpinned(&track)[1], Some(Verdict::Out));

    // Already out, a pinned row loses only its pin, and that is a change.
    track.observations[1].verdict = Verdict::Out;
    let (painted, report) = apply_thresholds(&track);
    assert!(!painted.observations[1].pinned);
    assert_eq!(report.turned_out, 0);
    assert!(report.changed);
}

/// A render for [`settle`](super::evaluate::settle) that installs a blank
/// bitmap naming `from` and scores the row rendered from `1` and every other
/// row `0.1`, as the render of one view against another reads where the two
/// differ.
fn render_alternating(
    track: &EditableTrack,
    from: Option<usize>,
    renders: &std::cell::Cell<usize>,
) -> Result<EditableTrack, super::evaluate::EvaluateError> {
    renders.set(renders.get() + 1);
    let mut next = track.clone();
    let payload = payload_of(&mut next);
    payload.bitmap = Some(Array3::zeros((4, 4, 4)));
    payload.bitmap_for_judging = false;
    payload.reference = from;
    for (i, observation) in next.observations.iter_mut().enumerate() {
        let m = observation.track.as_mut().expect("a track slot");
        m.blur_matched_zncc = Some(if Some(i) == from { 1.0 } else { 0.1 });
    }
    Ok(next)
}

/// A target that always moves the bitmap to the other of rows 0 and 1, as a
/// reference-view rule whose pick flips with the `in` set would.
fn alternating_target(track: &EditableTrack) -> Option<Option<usize>> {
    match track.track()?.reference {
        Some(0) => Some(Some(1)),
        _ => Some(Some(0)),
    }
}

/// Where the rule's pick alternates between two rows, the loop renders from
/// each once and stops when the pick returns to a row already rendered from:
/// the bitmap stays on the second row, the pick names the first, and every
/// verdict is the bars' on the scores against the bitmap returned.
#[test]
fn the_rendering_loop_stops_when_the_pick_returns_to_a_row_it_rendered_from() {
    let track = scored_track([0.95, 0.95]);
    let renders = std::cell::Cell::new(0);
    let settled = super::evaluate::settle(track, Vec::new(), true, alternating_target, |t, f| {
        render_alternating(t, f, &renders)
    })
    .expect("no render fails");
    assert_eq!(renders.get(), 2, "one render from each row");
    assert_eq!(settled.rendered_from, vec![Some(0), Some(1)]);
    assert!(settled.repainted);
    let track = &settled.track;
    assert_eq!(track.track().unwrap().reference, Some(1));
    assert_eq!(
        alternating_target(track),
        Some(Some(0)),
        "the pick is another row than the reference"
    );
    assert_eq!(track.observations[1].verdict, Verdict::In);
    assert!(!apply_thresholds(track).1.changed, "judged on this bitmap");

    // A marked evaluation of it carries both rows: the pick names one
    // rendered from already, so nothing is rendered and nothing judged.
    let mark = super::track::RepaintMark::after_renders(track, settled.rendered_from.clone());
    assert_eq!(mark.rendered_from(), &[Some(0), Some(1)]);
    let again = super::evaluate::settle(
        track.clone(),
        mark.rendered_from().to_vec(),
        false,
        alternating_target,
        |t, f| render_alternating(t, f, &renders),
    )
    .expect("no render fails");
    assert_eq!(renders.get(), 2, "the carried rows stop the render");
    assert!(!again.repainted);
    assert_eq!(again.track.track().unwrap().reference, Some(1));
}

/// A marked evaluation whose pick moves to a row not rendered from since the
/// step renders from it and judges, and the rows it hands on to the next mark
/// are the carried ones followed by its own.
#[test]
fn a_marked_evaluation_that_renders_carries_its_row_into_the_mark() {
    let renders = std::cell::Cell::new(0);
    let first = render_alternating(&scored_track([0.95, 0.95]), Some(0), &renders)
        .expect("no render fails");
    let (first, _) = apply_thresholds(&first);
    assert_eq!(first.observations[0].verdict, Verdict::In);
    let settled =
        super::evaluate::settle(first, vec![Some(0)], false, alternating_target, |t, f| {
            render_alternating(t, f, &renders)
        })
        .expect("no render fails");
    assert_eq!(renders.get(), 2);
    assert_eq!(settled.rendered_from, vec![Some(0), Some(1)]);
    assert!(settled.repainted, "the new scores were judged");
    assert_eq!(settled.track.observations[1].verdict, Verdict::In);
    assert_eq!(settled.track.observations[0].verdict, Verdict::Out);
}

/// A bitmap for judging rendered again by a pass that finds rows `in` stands
/// while the `in` set is the one it was rendered with: where the render from
/// the `in` rows gives no bitmap, the loop renders once and stops rather than
/// rendering the same bitmap for judging over and over.
#[test]
fn a_bitmap_for_judging_stands_while_the_in_rows_it_was_rendered_with_stand() {
    let mut track = scored_track([0.95, 0.95]);
    for observation in &mut track.observations {
        observation.verdict = Verdict::In;
        observation.pinned = true;
    }
    {
        let payload = payload_of(&mut track);
        payload.bitmap = Some(Array3::zeros((4, 4, 4)));
        payload.bitmap_for_judging = true;
        payload.reference = None;
    }
    let renders = std::cell::Cell::new(0);
    // Render while the bitmap is one for judging, as `bitmap_target` asks
    // once two `in` rows carry a keypoint; the render gives one for judging
    // again, as it does where the render from the `in` rows fails.
    let target = |t: &EditableTrack| t.track()?.bitmap_for_judging.then_some(None);
    let settled = super::evaluate::settle(track, Vec::new(), true, target, |t, _| {
        renders.set(renders.get() + 1);
        let mut next = t.clone();
        payload_of(&mut next).bitmap_for_judging = true;
        Ok(next)
    })
    .expect("no render fails");
    assert_eq!(renders.get(), 1, "rendered once for these `in` rows");
    assert!(settled.track.track().unwrap().bitmap_for_judging);
    assert_eq!(settled.rendered_from, vec![None]);
}

/// A bitmap for judging is never committed: into a reconstruction that stores
/// a bitmap per point the commit is refused, and into one that stores none it
/// writes the point with no reference observation.
#[test]
fn a_bitmap_for_judging_is_not_committed() {
    let scene = Scene::new();
    let judging = |edited: &EditedReconstruction| {
        let (bench, label) = bench_with_point(edited, 0);
        let mut track = track_of(&bench, &label);
        let payload = payload_of(&mut track);
        payload.bitmap = Some(Array3::zeros((BITMAP_R, BITMAP_R, 4)));
        payload.bitmap_for_judging = true;
        payload.reference = None;
        track
    };
    let carried = edited_with_columns(&scene, WORLD);
    assert_eq!(
        commit(&carried, &judging(&carried)).expect_err("the base stores a bitmap per point"),
        CommitError::NoBitmap
    );
    let plain = edited_fixture(&scene, WORLD);
    assert!(!plain.has_patch_bitmaps());
    let track = judging(&plain);
    assert!(track.in_observations().len() >= 2);
    let (next, report) = commit(&plain, &track).expect("no bitmap column to fill");
    let written = next.point(report.point).expect("just written");
    assert_eq!(written.reference_observation(), None);
}

/// The cluster stage judges its own ZNCC bars, not the track stage's.
#[test]
fn the_cluster_stage_judges_its_own_zncc_bars() {
    let bars = Thresholds {
        min_zncc: 0.1,
        cluster_min_zncc: 0.9,
        ..Thresholds::default()
    };
    assert_eq!(
        bars.zncc_bars(StageKind::Track),
        (0.1, bars.min_zncc_middle)
    );
    assert_eq!(
        bars.zncc_bars(StageKind::Cluster),
        (0.9, bars.cluster_min_zncc_middle)
    );
}
#[test]
fn the_painting_proposes_verdicts_from_the_stored_measurements() {
    let track = scored_track([0.95, 0.40]);
    let (painted, report) = apply_thresholds(&track);
    assert_eq!(painted.observations[0].verdict, Verdict::In);
    assert_eq!(painted.observations[1].verdict, Verdict::Out);
    // The second was `out` already, so only the first moved.
    assert_eq!((report.turned_in, report.turned_out), (1, 0));
    assert!(report.changed);
    // Painting is not deciding: nothing it touched is pinned.
    assert!(painted.observations.iter().all(|o| !o.pinned));
}

/// The bars judge the blur-matched score against the bitmap: a row whose
/// plain score is under `min_zncc` and whose blur-matched score clears it, as
/// a view out of focus reads, is kept.
#[test]
fn the_bars_judge_the_blur_matched_score_against_the_bitmap() {
    let mut track = scored_track([0.95, 0.92]);
    let m = track.observations[1].track.as_mut().expect("a slot");
    m.plain_zncc = Some(0.55);
    m.plain_zncc_middle = Some(0.2);
    m.blur_matched_zncc_middle = Some(0.8);
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(painted.observations[0].verdict, Verdict::In);
    assert_eq!(
        painted.observations[1].verdict,
        Verdict::In,
        "the blur-matched score clears the bar whatever the plain one reads"
    );
    let checks = bar_checks(&track.observations[1], StageKind::Track, &track.thresholds)
        .expect("a scored row");
    assert_eq!(checks.min_zncc, BarCheck::Pass);
    assert_eq!(checks.min_zncc_middle, BarCheck::Pass);
}

/// The reverse: a row whose plain score clears `min_zncc` and whose
/// blur-matched score does not is turned out, and so is one whose plain
/// middle score clears `min_zncc_middle` and whose blur-matched middle does
/// not.
#[test]
fn a_plain_score_over_the_bar_does_not_keep_a_row_the_blur_matched_one_fails() {
    let mut track = scored_track([0.95, 0.6]);
    let m = track.observations[1].track.as_mut().expect("a slot");
    m.plain_zncc = Some(0.9);
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(painted.observations[1].verdict, Verdict::Out);
    let checks = bar_checks(&track.observations[1], StageKind::Track, &track.thresholds)
        .expect("a scored row");
    assert_eq!(checks.min_zncc, BarCheck::Fail);

    let mut track = scored_track([0.95, 0.9]);
    let m = track.observations[1].track.as_mut().expect("a slot");
    m.plain_zncc_middle = Some(0.9);
    m.blur_matched_zncc_middle = Some(0.4);
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(painted.observations[1].verdict, Verdict::Out);
    let checks = bar_checks(&track.observations[1], StageKind::Track, &track.thresholds)
        .expect("a scored row");
    assert_eq!(checks.min_zncc, BarCheck::Pass);
    assert_eq!(checks.min_zncc_middle, BarCheck::Fail);
}

/// The track stage's default bars are the measured ones: `0.70` whole and
/// `0.50` middle, on the blur-matched score.
#[test]
fn the_track_stage_bars_default_to_the_measured_values() {
    let t = Thresholds::default();
    assert_eq!(t.min_zncc, 0.70);
    assert_eq!(t.min_zncc_middle, 0.50);
    assert_eq!(t.zncc_bars(StageKind::Track), (0.70, 0.50));
}

/// A row with no bitmap to read against has no score, says so, and the bars
/// leave its verdict where it is, though the localizer read it.
#[test]
fn a_row_with_no_bitmap_to_read_against_is_unscored_and_left_alone() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (mut track, added) = three_rows_the_bars_decide(&scene);
    payload_of(&mut track).drop_bitmap();

    let (read, report) = evaluate_over(&scene, &edited, &track).expect("two observations in");
    assert_eq!((report.turned_in, report.turned_out), (0, 0));
    for (i, observation) in read.observations.iter().enumerate() {
        let m = observation.track.as_ref().expect("a track slot");
        assert_eq!(m.plain_zncc, None, "row {i}");
        assert_eq!(m.plain_zncc_middle, None, "row {i}");
        assert_eq!(m.plain_zncc_grid, None, "row {i}");
        assert_eq!(m.blur_matched_zncc, None, "row {i}");
        assert_eq!(m.blur_matched_zncc_middle, None, "row {i}");
        assert_eq!(m.blur_matched_zncc_grid, None, "row {i}");
        assert!(m.seed_shift_px.is_some(), "row {i}: the localizer read it");
        assert_eq!(m.reason, Some(Unmeasured::NoBitmap), "row {i}");
        assert!(bar_checks(observation, StageKind::Track, &read.thresholds).is_none());
    }
    assert_eq!(
        read.observations[added].verdict,
        Verdict::Out,
        "the added row stays where it was"
    );
    assert_eq!(
        Unmeasured::NoBitmap.to_string(),
        "there is no bitmap to score it against"
    );
}

/// The middle-ZNCC bar turns out a row whose middle disagrees, is off at `0`,
/// and has nothing to judge on a row with no middle reading.
#[test]
fn the_painting_judges_the_middle_zncc_against_its_own_bar() {
    let mut track = scored_track([0.95, 0.96]);
    track.observations[0]
        .track
        .as_mut()
        .expect("a slot")
        .blur_matched_zncc_middle = Some(0.9);
    track.observations[1]
        .track
        .as_mut()
        .expect("a slot")
        .blur_matched_zncc_middle = Some(0.3);
    track.thresholds.min_zncc_middle = 0.0;
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(painted.verdict_counts().0, 2, "a bar of 0 is off");

    track.thresholds.min_zncc_middle = 0.6;
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(painted.observations[0].verdict, Verdict::In);
    assert_eq!(
        painted.observations[1].verdict,
        Verdict::Out,
        "a whole-patch match the middle does not share is turned out"
    );

    track.observations[1]
        .track
        .as_mut()
        .expect("a slot")
        .blur_matched_zncc_middle = None;
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(painted.observations[1].verdict, Verdict::In);
}

/// The self-similarity bar turns out a row whose tile slides over itself
/// further than the bar, turns out nothing at the largest radius searched, and
/// has nothing to judge on a row with no reading.
#[test]
fn the_painting_judges_the_self_similarity_radius_against_its_bar() {
    let mut track = scored_track([0.95, 0.96]);
    track.observations[1]
        .track
        .as_mut()
        .expect("a slot")
        .zncc_self_similarity_radius = Some(3.0);
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(painted.observations[0].verdict, Verdict::In);
    assert_eq!(
        painted.observations[1].verdict,
        Verdict::Out,
        "a patch that still matches itself 3 px away is turned out"
    );

    track.thresholds.max_zncc_self_similarity_radius = 3.0;
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(
        painted.verdict_counts().0,
        2,
        "a bar at the largest radius is off"
    );

    track.thresholds = Thresholds::default();
    track.observations[1]
        .track
        .as_mut()
        .expect("a slot")
        .zncc_self_similarity_radius = None;
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(painted.observations[1].verdict, Verdict::In);
}

#[test]
fn the_painting_leaves_a_pinned_verdict_alone() {
    let track = scored_track([0.95, 0.40]);
    // The person says the low-scoring one belongs, and the high-scoring one
    // does not.
    let (track, _) = set_verdict(&track, 1, Verdict::In).expect("a live observation");
    let (track, _) = set_verdict(&track, 0, Verdict::Out).expect("a live observation");
    let (painted, report) = apply_thresholds(&track);
    assert_eq!(painted.observations[0].verdict, Verdict::Out);
    assert_eq!(painted.observations[1].verdict, Verdict::In);
    assert_eq!(report.pinned, 2);
    assert_eq!((report.turned_in, report.turned_out), (0, 0));
}

/// Unpinning hands a verdict back to the thresholds: the pin goes, and the
/// observation takes what the bars propose, keeping one `in` per image.
#[test]
fn unpinning_gives_the_verdict_back_to_the_thresholds() {
    let track = scored_track([0.95, 0.40]);
    let (track, _) = set_verdict(&track, 1, Verdict::In).expect("a live observation");
    let (unpinned, report) = unpin_verdicts(&track, &[1]).expect("a live observation");
    assert_eq!(
        unpinned.observations[1].verdict,
        Verdict::Out,
        "0.40 clears no bar"
    );
    assert!(!unpinned.observations[1].pinned);
    assert_eq!(
        report,
        UnpinReport {
            unpinned: 1,
            turned_in: 1,
            turned_out: 1,
            bitmap_pending: false,
            changed: true,
        },
        "the unpinned row goes out, and the unpinned 0.95 the bars take comes in"
    );

    // Unpinning a verdict the bars agree with still clears the pin.
    let (track, _) = set_verdict(&unpinned, 0, Verdict::In).expect("a live observation");
    let (unpinned, report) = unpin_verdicts(&track, &[0]).expect("a live observation");
    assert_eq!(unpinned.observations[0].verdict, Verdict::In);
    assert!(report.changed && !unpinned.observations[0].pinned);
    assert_eq!(
        (report.unpinned, report.turned_in, report.turned_out),
        (1, 0, 0)
    );

    // An image another `in` observation holds takes no second `in`.
    let mut shared = scored_track([0.95, 0.99]);
    shared.observations[1].image = 0;
    let (shared, _) = set_verdict(&shared, 0, Verdict::In).expect("a free image");
    let (shared, _) = set_verdict(&shared, 1, Verdict::Out).expect("a live observation");
    let (unpinned, _) = unpin_verdicts(&shared, &[1]).expect("a live observation");
    assert_eq!(unpinned.observations[1].verdict, Verdict::Out);

    assert_eq!(
        unpin_verdicts(&shared, &[1, 9]),
        Err(TrackEditError::NoSuchObservation {
            observation: 9,
            observation_count: 2,
        })
    );
}

/// An unpin of rows none of which is pinned changes nothing: the track comes
/// back as it was and the report says so, which a caller pushes no version
/// for.
#[test]
fn unpinning_rows_that_are_not_pinned_changes_nothing() {
    let track = scored_track([0.95, 0.40]);
    // Out of step with the bars, as a row can be after a reading that
    // followed a repaint: the unpin of nothing pinned still leaves it.
    let (unpinned, report) = unpin_verdicts(&track, &[0, 1]).expect("live observations");
    assert_eq!(
        report,
        UnpinReport {
            unpinned: 0,
            turned_in: 0,
            turned_out: 0,
            bitmap_pending: false,
            changed: false,
        }
    );
    assert_eq!(unpinned, track);
    assert_eq!(unpinned.observations[0].verdict, Verdict::Out);
    let (_, report) = unpin_verdicts(&track, &[]).expect("nothing named");
    assert!(!report.changed);
}

/// Pinning fixes the verdicts as they stand: an `in` row and an `out` row are
/// both pinned and neither moves, whatever the bars say about them.
#[test]
fn pinning_keeps_each_verdict_as_it_stands() {
    // Out of step with the bars both ways: 0.95 clears every bar and is `out`,
    // 0.40 clears none and is `in`.
    let mut track = scored_track([0.95, 0.40]);
    track.observations[1].verdict = Verdict::In;
    let (pinned, report) = pin_verdicts(&track, &[0, 1, 1]).expect("live observations");
    assert_eq!(
        report,
        PinReport {
            pinned: 2,
            changed: true,
        },
        "a repeated index counts once"
    );
    assert!(pinned.observations.iter().all(|o| o.pinned));
    assert_eq!(pinned.observations[0].verdict, Verdict::Out);
    assert_eq!(pinned.observations[1].verdict, Verdict::In);
    // The painting now leaves both where they are.
    let (painted, report) = apply_thresholds(&pinned);
    assert_eq!(painted, pinned);
    assert_eq!(report.pinned, 2);

    // Pinning one row leaves the other unpinned.
    let (one, report) = pin_verdicts(&track, &[1]).expect("a live observation");
    assert_eq!(report.pinned, 1);
    assert!(!one.observations[0].pinned && one.observations[1].pinned);
}

/// A pin of rows that are all pinned already changes nothing, and an index
/// past the end is refused.
#[test]
fn pinning_rows_that_are_pinned_changes_nothing() {
    let track = scored_track([0.95, 0.40]);
    let (track, _) = set_verdict(&track, 0, Verdict::In).expect("a live observation");
    let (same, report) = pin_verdicts(&track, &[0]).expect("a live observation");
    assert_eq!(
        report,
        PinReport {
            pinned: 0,
            changed: false,
        }
    );
    assert_eq!(same, track);
    let (_, report) = pin_verdicts(&track, &[]).expect("nothing named");
    assert!(!report.changed);

    assert_eq!(
        pin_verdicts(&track, &[1, 9]),
        Err(TrackEditError::NoSuchObservation {
            observation: 9,
            observation_count: 2,
        })
    );
}

/// Rows unpinned together are decided together: of two rows of one image
/// that both clear every bar, the one that scores better takes the image,
/// whichever of them is named first.
#[test]
fn rows_unpinned_together_are_judged_together() {
    let mut shared = scored_track([0.90, 0.99]);
    shared.observations[1].image = 0;
    let (shared, _) = set_verdict(&shared, 0, Verdict::In).expect("image 0 is free");
    let (shared, _) = set_verdict(&shared, 1, Verdict::Out).expect("a live observation");

    for order in [[0, 1], [1, 0]] {
        let (together, report) = unpin_verdicts(&shared, &order).expect("live observations");
        assert_eq!(
            (
                together.observations[0].verdict,
                together.observations[1].verdict
            ),
            (Verdict::Out, Verdict::In),
            "the 0.99 sighting takes image 0, named in the order {order:?}"
        );
        assert!(together.observations.iter().all(|o| !o.pinned));
        assert_eq!(
            (report.unpinned, report.turned_in, report.turned_out),
            (2, 1, 1)
        );
    }

    // One at a time, the first is decided while the other is still pinned
    // `out`, so the worse sighting keeps the image.
    let (first, _) = unpin_verdicts(&shared, &[0]).expect("a live observation");
    assert_eq!(
        (first.observations[0].verdict, first.observations[1].verdict),
        (Verdict::In, Verdict::Out)
    );
}

#[test]
fn the_painting_leaves_an_unmeasured_observation_where_it_is() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let (track, _) = add_observation(
        &track_of(&bench, &label),
        &ObservationSeed::at_pixel(2, [64.0, 64.0]),
    )
    .expect("a finite pixel");
    let (painted, report) = apply_thresholds(&track);
    assert_eq!(painted.observations[2].verdict, Verdict::Out);
    assert_eq!(report.unmeasured, 1, "the added row carries no score yet");
    assert_eq!(report.pinned, 2, "the point's rows arrive pinned");
    assert!(!report.changed);
}

#[test]
fn the_painting_gives_one_image_one_in() {
    let mut track = scored_track([0.95, 0.99]);
    // Both sightings are now of image 0, and both clear the bar.
    track.observations[1].image = 0;
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(
        painted.observations[1].verdict,
        Verdict::In,
        "the better-scoring sighting takes the image"
    );
    assert_eq!(
        painted.observations[0].verdict,
        Verdict::Out,
        "the image is spoken for"
    );
    assert_eq!(painted.verdict_counts(), (1, 1));
}

/// The track-stage measurement of `track`'s observation `i`, to set readings on.
fn slot(track: &mut EditableTrack, i: usize) -> &mut TrackMeasurement {
    track.observations[i].track.as_mut().expect("a track slot")
}

/// Each bar passes a reading that clears it and fails one that does not, and a
/// `NaN` reading fails its bar.
#[test]
fn bar_checks_pass_a_reading_that_clears_its_bar_and_fail_one_that_does_not() {
    let mut track = scored_track([0.95, 0.40]);
    track.thresholds.min_zncc_middle = 0.6;
    slot(&mut track, 0).blur_matched_zncc_middle = Some(0.9);
    slot(&mut track, 1).blur_matched_zncc_middle = Some(0.3);
    slot(&mut track, 1).seed_shift_px = Some(track.thresholds.max_shift_px + 1.0);
    slot(&mut track, 1).zncc_self_similarity_radius = Some(3.0);
    slot(&mut track, 0).reprojection_error = Some(0.5);
    slot(&mut track, 1).reprojection_error = None;
    slot(&mut track, 1).projection_offset_px = Some(track.thresholds.max_projection_error_px + 1.0);
    let stage = track.stage_kind();

    let passes = bar_checks(&track.observations[0], stage, &track.thresholds).expect("measured");
    assert_eq!(
        passes,
        BarChecks {
            min_zncc: BarCheck::Pass,
            min_zncc_middle: BarCheck::Pass,
            max_shift_px: BarCheck::Pass,
            max_zncc_self_similarity_radius: BarCheck::Pass,
            max_projection_error_px: BarCheck::Pass,
        }
    );
    assert!(passes.clears_every_bar());
    assert_eq!(passes.failed(), 0);

    let fails = bar_checks(&track.observations[1], stage, &track.thresholds).expect("measured");
    assert_eq!(
        fails,
        BarChecks {
            min_zncc: BarCheck::Fail,
            min_zncc_middle: BarCheck::Fail,
            max_shift_px: BarCheck::Fail,
            max_zncc_self_similarity_radius: BarCheck::Fail,
            max_projection_error_px: BarCheck::Fail,
        }
    );
    assert!(!fails.clears_every_bar());
    assert_eq!(fails.failed(), 5);

    // A reading no round produced fails its bar, whichever bar it is.
    for set in [
        |m: &mut TrackMeasurement| m.blur_matched_zncc_middle = Some(f64::NAN),
        |m: &mut TrackMeasurement| m.seed_shift_px = Some(f64::NAN),
        |m: &mut TrackMeasurement| m.zncc_self_similarity_radius = Some(f64::NAN),
        |m: &mut TrackMeasurement| m.reprojection_error = Some(f64::NAN),
    ] {
        let mut nan = track.clone();
        set(slot(&mut nan, 0));
        let checks = bar_checks(&nan.observations[0], stage, &nan.thresholds).expect("measured");
        assert!(!checks.clears_every_bar(), "{checks:?}");
    }
    slot(&mut track, 0).blur_matched_zncc = Some(f64::NAN);
    let checks = bar_checks(&track.observations[0], stage, &track.thresholds).expect("measured");
    assert_eq!(checks.min_zncc, BarCheck::Fail);
}

/// The projection bar judges the reprojection error where the track carries
/// one, and the offset to the patch centre's projection only before it does,
/// the reading Track View's *Proj. err* cell prints.
#[test]
fn projection_bar_judges_the_reprojection_error_before_the_projection_offset() {
    let mut track = scored_track([0.95, 0.90]);
    let bar = track.thresholds.max_projection_error_px;
    let stage = track.stage_kind();
    let check = |track: &EditableTrack| {
        bar_checks(&track.observations[0], stage, &track.thresholds)
            .expect("measured")
            .max_projection_error_px
    };
    slot(&mut track, 0).reprojection_error = None;
    slot(&mut track, 0).projection_offset_px = Some(bar + 1.0);
    assert_eq!(check(&track), BarCheck::Fail);
    slot(&mut track, 0).reprojection_error = Some(bar - 1.0);
    assert_eq!(check(&track), BarCheck::Pass);
    slot(&mut track, 0).reprojection_error = Some(bar + 1.0);
    slot(&mut track, 0).projection_offset_px = Some(0.0);
    assert_eq!(check(&track), BarCheck::Fail);

    // At 0 the bar is off, and judges even a large error not at all.
    track.thresholds.max_projection_error_px = 0.0;
    assert_eq!(check(&track), BarCheck::NotJudged);
}

/// A missing reading is not judged and clears its bar, the middle bar at `0`
/// judges nothing, and a row with no whole-patch ZNCC, or with no shift to
/// its correlation peak (one the localizer could not read), has no checks at
/// all.
#[test]
fn bar_checks_judge_no_missing_reading_and_no_bar_that_is_off() {
    let mut track = scored_track([0.95, 0.40]);
    track.thresholds.min_zncc_middle = 0.6;
    slot(&mut track, 0).blur_matched_zncc_middle = None;
    slot(&mut track, 0).zncc_self_similarity_radius = None;
    slot(&mut track, 0).reprojection_error = None;
    slot(&mut track, 0).projection_offset_px = None;
    let stage = track.stage_kind();
    let checks = bar_checks(&track.observations[0], stage, &track.thresholds).expect("measured");
    assert_eq!(
        checks,
        BarChecks {
            min_zncc: BarCheck::Pass,
            min_zncc_middle: BarCheck::NotJudged,
            max_shift_px: BarCheck::Pass,
            max_zncc_self_similarity_radius: BarCheck::NotJudged,
            max_projection_error_px: BarCheck::NotJudged,
        }
    );
    assert!(
        checks.clears_every_bar(),
        "a missing reading clears its bar"
    );

    // The middle bar at 0 is off, even over a reading that would fail it.
    slot(&mut track, 0).blur_matched_zncc_middle = Some(0.1);
    track.thresholds.min_zncc_middle = 0.0;
    let checks = bar_checks(&track.observations[0], stage, &track.thresholds).expect("measured");
    assert_eq!(checks.min_zncc_middle, BarCheck::NotJudged);

    let mut unread = track.clone();
    slot(&mut unread, 0).seed_shift_px = None;
    let checks = bar_checks(&unread.observations[0], stage, &unread.thresholds)
        .expect("a row the localizer could not read is judged on its score");
    assert_eq!(
        checks.max_shift_px,
        BarCheck::NotJudged,
        "and its missing shift is not judged"
    );

    slot(&mut track, 0).blur_matched_zncc = None;
    assert_eq!(
        bar_checks(&track.observations[0], stage, &track.thresholds),
        None,
        "a row with no ZNCC is one nothing has measured"
    );
}

/// For every observation, pinned or not, what [`verdicts_if_unpinned`] says
/// is what unpinning it and then applying the thresholds makes it.
fn assert_verdicts_if_unpinned_match_an_unpin(track: &EditableTrack) {
    let proposals = verdicts_if_unpinned(track);
    for (i, proposal) in proposals.iter().enumerate() {
        let (unpinned, _) = unpin_verdicts(track, &[i]).expect("a live observation");
        let (painted, _) = apply_thresholds(&unpinned);
        assert_eq!(
            *proposal,
            Some(painted.observations[i].verdict),
            "observation {i} of {:?}",
            track
                .observations
                .iter()
                .map(|o| (o.image, o.verdict, o.pinned))
                .collect::<Vec<_>>()
        );
    }
}

/// A pinned row's proposal is what it becomes when unpinned: its bars, and
/// whether another sighting of its image keeps the image's one `in`.
#[test]
fn verdicts_if_unpinned_give_a_pinned_row_what_unpinning_it_would() {
    // Pinned in and out, against the bars and with them, in two images.
    let track = scored_track([0.95, 0.40]);
    for (a, b) in [
        (Verdict::In, Verdict::In),
        (Verdict::Out, Verdict::In),
        (Verdict::Out, Verdict::Out),
        (Verdict::In, Verdict::Out),
    ] {
        let (pinned, _) = set_verdict(&track, 0, a).expect("a live observation");
        let (pinned, _) = set_verdict(&pinned, 1, b).expect("a free image");
        assert_eq!(
            verdicts_if_unpinned(&pinned),
            [Some(Verdict::In), Some(Verdict::Out)],
            "the bars alone decide two rows in two images"
        );
        assert_verdicts_if_unpinned_match_an_unpin(&pinned);
    }

    // Three rows, two of them in image 0, all clearing every bar: the
    // competing sighting holds the image when it is pinned `in`, and when it
    // is unpinned and scores better.
    let mut shared = scored_track([0.95, 0.99]);
    let mut third = shared.observations[0].clone();
    third.image = 0;
    third.track.as_mut().expect("a slot").blur_matched_zncc = Some(0.90);
    shared.observations.push(third);
    shared.observations[1].image = 0;
    // Observation 2 (0.90) is pinned `in`, and holds image 0 against the two
    // unpinned rows; unpinned, it would lose the image to observation 1
    // (0.99), which scores better.
    let (pinned, _) = set_verdict(&shared, 2, Verdict::In).expect("image 0 is free");
    assert_eq!(
        verdicts_if_unpinned(&pinned),
        [Some(Verdict::Out), Some(Verdict::Out), Some(Verdict::Out)]
    );
    assert_verdicts_if_unpinned_match_an_unpin(&pinned);
    // With the other two pinned `out`, nothing competes with it for the
    // image, and observation 1 still loses the image to it.
    let (pinned, _) = set_verdict(&pinned, 0, Verdict::Out).expect("a live observation");
    let (pinned, _) = set_verdict(&pinned, 1, Verdict::Out).expect("a live observation");
    assert_eq!(
        verdicts_if_unpinned(&pinned),
        [Some(Verdict::Out), Some(Verdict::Out), Some(Verdict::In)]
    );
    assert_verdicts_if_unpinned_match_an_unpin(&pinned);
    // Every row pinned out: each alone would take the image.
    let mut all_out = pinned.clone();
    for i in 0..3 {
        (all_out, _) = set_verdict(&all_out, i, Verdict::Out).expect("a live observation");
    }
    assert_eq!(
        verdicts_if_unpinned(&all_out),
        [Some(Verdict::In), Some(Verdict::In), Some(Verdict::In)]
    );
    assert_verdicts_if_unpinned_match_an_unpin(&all_out);
}

/// Unpinned rows get exactly what [`apply_thresholds`] gives them, and an
/// unmeasured row gets no proposal.
#[test]
fn verdicts_if_unpinned_give_an_unpinned_row_the_painting() {
    let mut track = scored_track([0.95, 0.99]);
    track.observations[1].image = 0;
    let (painted, _) = apply_thresholds(&track);
    assert_eq!(
        verdicts_if_unpinned(&track),
        painted
            .observations
            .iter()
            .map(|o| Some(o.verdict))
            .collect::<Vec<_>>()
    );
    slot(&mut track, 0).blur_matched_zncc = None;
    assert_eq!(verdicts_if_unpinned(&track)[0], None);
}

// ---- Splitting -------------------------------------------------------------

/// A four-observation cluster on a fresh bench, and its label.
fn four_observation_cluster() -> (Bench, String) {
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(0, [10.0, 10.0])).expect("a usable seed");
    let mut track = track_of(&bench, &report.label);
    for image in 1..4u32 {
        let (next, _) = add_observation(
            &track,
            &ObservationSeed::at_pixel(image, [10.0 * f64::from(image), 20.0]),
        )
        .expect("a finite pixel");
        track = next;
    }
    (install(&bench, &report.label, track), report.label)
}

#[test]
fn a_split_takes_exactly_the_named_observations() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = four_observation_cluster();
    let images: Vec<u32> = bench
        .track(&label)
        .expect("just built")
        .observations
        .iter()
        .map(|o| o.image)
        .collect();
    assert_eq!(images, [0, 1, 2, 3]);

    let (bench, report) = split(&bench, &edited, &label, &[1, 3]).expect("two of four");
    assert_eq!(report.label, format!("{label}-split"));
    assert_eq!((report.moved, report.kept), (2, 2));

    let first: Vec<u32> = bench
        .track(&label)
        .expect("still on")
        .observations
        .iter()
        .map(|o| o.image)
        .collect();
    let second: Vec<u32> = bench
        .track(&report.label)
        .expect("just put on")
        .observations
        .iter()
        .map(|o| o.image)
        .collect();
    assert_eq!(first, [0, 2]);
    assert_eq!(second, [1, 3]);
    // The second half is a point of its own, so a commit of it creates.
    assert!(bench
        .track(&report.label)
        .expect("just put on")
        .origin
        .is_none());
}

#[test]
fn a_split_whose_reference_moved_reseats_both_halves() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = four_observation_cluster();
    // Observation 0 is the reference; move it to the second half.
    let (bench, report) = split(&bench, &edited, &label, &[0]).expect("one of four");
    let first = bench.track(&label).expect("still on");
    let second = bench.track(&report.label).expect("just put on");
    assert_eq!(first.cluster().expect("a cluster").reference, 0);
    assert_eq!(first.observations[0].image, 1);
    assert_eq!(second.cluster().expect("a cluster").reference, 0);
    assert_eq!(second.observations[0].image, 0);
}

/// The row a track-stage bitmap is the tile of follows its observation through
/// a split and an image delete, and the bitmap goes with its reference when
/// that observation leaves the track.
#[test]
fn the_bitmap_s_row_follows_its_observation_or_goes_with_it() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    let n = track.observations.len();
    assert!(n >= 2, "{n} observations");
    payload_of(&mut track).reference = Some(n - 1);
    payload_of(&mut track).bitmap = Some(Array3::zeros((4, 4, 4)));
    let last_image = track.observations[n - 1].image;
    let bench = install(&bench, &label, track.clone());

    // Splitting off the first row moves the bitmap's row up by one.
    let (after, _) = split(&bench, &edited, &label, &[0]).expect("one row off");
    let first = after.track(&label).expect("still on");
    let row = first
        .track()
        .and_then(|p| p.reference)
        .expect("still named");
    assert_eq!(row, n - 2);
    assert_eq!(first.observations[row].image, last_image);
    assert!(first.track().unwrap().bitmap.is_some());
    // Splitting off the bitmap's own row drops the bitmap with it.
    let (after, _) = split(&bench, &edited, &label, &[n - 1]).expect("one row off");
    let payload = after.track(&label).unwrap().track().unwrap();
    assert_eq!(payload.reference, None);
    assert!(payload.bitmap.is_none());

    // Deleting an earlier image renumbers the row; deleting its own drops it.
    let earlier = track.observations[0].image;
    if earlier != last_image {
        let (moved, map) = track.delete_image(earlier).expect("the track sees it");
        let row = moved
            .track()
            .and_then(|p| p.reference)
            .expect("still named");
        assert_eq!(Some(row), map[n - 1]);
        assert!(moved.track().unwrap().bitmap.is_some());
    }
    let (gone, _) = track.delete_image(last_image).expect("the track sees it");
    assert_eq!(gone.track().unwrap().reference, None);
    assert!(gone.track().unwrap().bitmap.is_none());
}

/// Sighting a track's reference observation at another keypoint drops the
/// bitmap, since it was rendered at the old keypoint, and keeps the reference,
/// since the observation is still on the track; sighting any other
/// observation keeps both.
#[test]
fn sighting_the_reference_observation_drops_the_bitmap_and_keeps_the_reference() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    let n = track.observations.len();
    assert!(n >= 2, "{n} observations");
    payload_of(&mut track).reference = Some(0);
    payload_of(&mut track).bitmap = Some(Array3::zeros((4, 4, 4)));
    let pixel_of = |track: &EditableTrack, i: usize| {
        let [x, y] = track.observations[i].site().expect("a sighting");
        [x + 8.0, y + 8.0]
    };

    let (other, _) = sight_observation(&track, &edited, 1, pixel_of(&track, 1)).expect("sighted");
    assert_eq!(other.track().unwrap().reference, Some(0));
    assert!(other.track().unwrap().bitmap.is_some());

    let (own, _) = sight_observation(&track, &edited, 0, pixel_of(&track, 0)).expect("sighted");
    assert_eq!(own.track().unwrap().reference, Some(0));
    assert!(own.track().unwrap().bitmap.is_none());
    // The reconstruction stores a bitmap per point, so a commit waits for the
    // render that sets the bitmap and its reference together.
    assert!(matches!(
        commit(&edited, &own),
        Err(crate::bench::CommitError::NoBitmap)
    ));
}

/// A patch step makes the bitmap stale and keeps the reference observation,
/// which is still on the track: the next render renders a new bitmap.
#[test]
fn a_patch_step_drops_the_bitmap_and_keeps_the_reference() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    payload_of(&mut track).reference = Some(1);
    payload_of(&mut track).bitmap = Some(Array3::zeros((4, 4, 4)));
    let (spun, report) = spin_patch(&track, &edited, 0.3).expect("a finite angle");
    assert!(report.changed);
    assert_eq!(spun.track().unwrap().reference, Some(1));
    assert!(spun.track().unwrap().bitmap.is_none());
}

/// Turning out the observation a track-stage bitmap is the render of drops
/// the bitmap with its reference, by hand or by the thresholds; turning out
/// another keeps both.
#[test]
fn turning_out_the_bitmap_s_observation_drops_the_bitmap() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    let n = track.observations.len();
    assert!(n >= 2, "{n} observations");
    for observation in &mut track.observations {
        observation.verdict = Verdict::In;
    }
    payload_of(&mut track).reference = Some(0);
    payload_of(&mut track).bitmap = Some(Array3::zeros((4, 4, 4)));

    let (other, _) = set_verdict(&track, 1, Verdict::Out).expect("a verdict");
    assert_eq!(other.track().unwrap().reference, Some(0));
    assert!(other.track().unwrap().bitmap.is_some());

    let (own, _) = set_verdict(&track, 0, Verdict::Out).expect("a verdict");
    assert_eq!(own.track().unwrap().reference, None);
    assert!(own.track().unwrap().bitmap.is_none());
}

/// The rows a person splits off are usually the ones the thresholds just turned
/// out, so a half with no `in` observation in it is the ordinary case rather
/// than a refusal.
///
/// The half is put down to the cluster stage, and a cluster needs an
/// observation to cut its template around. That reference is a seed and not a
/// judgement: it falls back past the verdicts to whichever of the split rows
/// shows the patch largest, and only a half carrying no seed at all is refused.
#[test]
fn a_split_of_rows_the_thresholds_turned_out_still_splits() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (track, _) = set_verdict(&track, 1, Verdict::Out).expect("a live row");
    assert!(
        track.observations[1].verdict == Verdict::Out && track.in_observations() == vec![0],
        "the row being split off is the rejected one"
    );
    let bench = install(&bench, &label, track);

    let (bench, report) = split(&bench, &edited, &label, &[1]).expect("the out row splits off");
    let second = bench.track(&report.label).expect("just put on");
    assert_eq!(second.stage_kind(), StageKind::Cluster);
    assert_eq!(
        second.cluster().expect("a cluster").reference,
        0,
        "the one row it has is what its template is cut around"
    );
    assert_eq!(
        second.observations[0].verdict,
        Verdict::Out,
        "the verdicts travel with the rows"
    );
    assert!(
        second.observations[0].cluster.is_some(),
        "and the row carries the seed the reference names"
    );
}

#[test]
fn a_split_of_nothing_or_of_everything_is_refused() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = four_observation_cluster();
    assert_eq!(
        split(&bench, &edited, &label, &[]).expect_err("nothing named"),
        SplitError::NoObservations
    );
    assert_eq!(
        split(&bench, &edited, &label, &[0, 1, 2, 3]).expect_err("all four named"),
        SplitError::EveryObservation(4)
    );
    assert_eq!(
        split(&bench, &edited, &label, &[0, 9]).expect_err("there is no observation 9"),
        SplitError::NoSuchObservation {
            observation: 9,
            observation_count: 4
        }
    );
    assert_eq!(bench.len(), 1, "a refused split puts nothing on");
}

// ---- The commit ------------------------------------------------------------

#[test]
fn a_commit_with_no_origin_appends_the_in_observations_keypoints() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    // A track started from a search rather than from the point has no origin.
    track.origin = None;

    let (next, report) = commit(&edited, &track).expect("two observations in, with a position");
    assert_eq!(report.replaced, None, "a track with no origin creates");
    let created = report.point;
    assert_eq!(created, edited.base_point_count() as u32);
    assert_eq!(report.map, PointMap::Created(vec![created]));
    assert_eq!(report.observation_count, 2);
    assert!(report.absorbed().is_empty());
    assert_eq!(next.point_count(), edited.point_count() + 1);
    assert!(
        next.point(0).is_some(),
        "a creation leaves the point it was read from alone"
    );

    let written = next.point(created).expect("just written");
    assert_eq!(written.point().position, WORLD);
    let stored = edited.point(0).expect("a live point");
    for k in 0..2 {
        assert_eq!(written.observations()[k].image_index, k as u32);
        assert_eq!(written.keypoint_xy(k), stored.keypoint_xy(k));
    }
    // The confidence column round-trips through the score against the bitmap.
    assert_eq!(
        written.observation_confidence().expect("the column"),
        [200, 200]
    );
    assert_eq!(
        report.label("bull"),
        "Committed track: 2 observations in bull"
    );
}

/// A commit fills `observation_confidence` from each row's blur-matched score
/// against the stored bitmap, clamped and scaled to a byte: `255` for the
/// reference observation, whose render the bitmap is, and the plain score
/// plays no part.
#[test]
fn a_commit_writes_the_blur_matched_score_against_the_bitmap_as_the_confidence() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let (read, _) = evaluate_over(&scene, &edited, &track_of(&bench, &label)).expect("two in");
    let reference = read.track().and_then(|p| p.reference).expect("a reference");
    let mut track = read.clone();
    let other = 1 - reference;
    let m = track.observations[other].track.as_mut().expect("a slot");
    m.blur_matched_zncc = Some(0.6);
    m.plain_zncc = Some(0.9);
    let (next, report) = commit(&edited, &track).expect("two in, with a position");
    let written = next.point(report.point).expect("just written");
    let confidence = written.observation_confidence().expect("the column");
    // The stored track is in image order, and here row k sees image k.
    assert_eq!(confidence[reference], u8::MAX);
    assert_eq!(confidence[other], (0.6f64 * 255.0).round() as u8);

    // A measured score that rounds to 0, or is negative, is still a
    // measurement, so it is stored as 1: 0 is reserved for "unmeasured". A
    // row with no score is stored as 0.
    for (zncc, byte) in [
        (Some(0.001), 1),
        (Some(-0.4), 1),
        (None, 0),
        (Some(f64::NAN), 0),
    ] {
        let mut track = read.clone();
        track.observations[other]
            .track
            .as_mut()
            .expect("a slot")
            .blur_matched_zncc = zncc;
        let (next, report) = commit(&edited, &track).expect("two in, with a position");
        let written = next.point(report.point).expect("just written");
        let confidence = written.observation_confidence().expect("the column");
        assert_eq!(confidence[other], byte, "{zncc:?}");
    }
}

/// A `0` confidence byte is no measurement: putting the point on the bench
/// carries no score for that row, rather than a measured `0`.
#[test]
fn a_zero_confidence_byte_is_carried_as_no_score() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let read = track_of(&bench, &label);
    let mut track = read.clone();
    track.observations[1]
        .track
        .as_mut()
        .expect("a slot")
        .blur_matched_zncc = None;
    let (next, report) = commit(&edited, &track).expect("two in, with a position");
    let (bench, label) = bench_with_point(&next, report.point);
    let carried = bench.track(&label).expect("just put on");
    let zncc: Vec<Option<f64>> = carried
        .observations
        .iter()
        .map(|o| o.track.as_ref().expect("a track slot").blur_matched_zncc)
        .collect();
    assert_eq!(zncc[1], None, "{zncc:?}");
    assert!(zncc[0].is_some(), "{zncc:?}");
}

#[test]
fn a_commit_with_an_origin_replaces_the_point() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let (next, report) = commit(&edited, &track).expect("two observations in, with a position");
    assert_eq!(report.point, edited.base_point_count() as u32);
    assert_eq!(report.replaced, Some(0));
    // The map is what carries a selection on the origin onto what was written.
    assert_eq!(report.map, PointMap::Replaced(vec![(0, report.point)]));
    assert_eq!(report.map.forward(0), Some(report.point));
    assert_eq!(report.map.inverse(report.point), Some(0));
    assert!(next.point(0).is_none(), "the origin's index is spent");
    assert_eq!(next.point_count(), edited.point_count());
    assert_eq!(
        report.label("bull"),
        "Committed track: 2 observations in bull, replacing point 0"
    );

    // Re-seating the track on what was written makes a second commit a
    // replacement of the first, once the track says something else.
    let mut moved = track.with_origin(1, report.point);
    if let Stage::Track(payload) = &mut moved.stage {
        payload.position = Some(WORLD + Vector3::new(0.0, 0.0, 0.01));
    }
    let (after, second) = commit(&next, &moved).expect("still two in");
    assert!(second.changed);
    assert_eq!(second.replaced, Some(report.point));
    assert_eq!(after.point_count(), edited.point_count());
}

/// The bug a repeated press of *Commit* is: a track already seated on the point
/// it would write has nothing to write, and a commit that deleted the point and
/// re-added an identical one would mint a version and an index per press.
#[test]
fn a_commit_onto_the_point_that_already_holds_the_track_writes_nothing() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let (next, first) = commit(&edited, &track).expect("two observations in, with a position");
    assert!(first.changed);
    let settled = track.with_origin(1, first.point);

    // Ten presses of the button after the one that wrote the point leave the
    // value, the indexes and the point count exactly where the first left them.
    let mut value = next.clone();
    for _ in 0..10 {
        let (after, report) = commit(&value, &settled).expect("still two in");
        assert!(!report.changed, "a second commit wrote something");
        assert_eq!(report.point, first.point, "it named another point");
        assert_eq!(report.replaced, None, "nothing was replaced");
        assert_eq!(report.map, PointMap::Chain(Vec::new()));
        assert_eq!(report.map.forward(first.point), Some(first.point));
        assert_eq!(report.observation_count, 2);
        assert_eq!(
            report.label("bull"),
            "Committed track: no effect, point 1 of bull already holds it"
        );
        assert_eq!(after, value, "the version is not the one it was");
        value = after;
    }
    assert_eq!(value.point_count(), edited.point_count());
    assert_eq!(
        value.index_bound(),
        next.index_bound(),
        "an index was minted"
    );
}

/// What the **first** commit of an untouched point rewrites, which is why it is
/// a change and the ones after it are not: the colour, which the commit reads
/// from the patch bitmap's centre rather than carrying the stored byte, and
/// the error, which is the mean of what an evaluation measured and so zero for
/// a track nothing has read. Every other column round-trips exactly, and after
/// the first write the two agree as well.
#[test]
fn an_untouched_point_committed_back_rewrites_its_colour_and_its_error() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let (next, report) = commit(&edited, &track).expect("two observations in, with a position");
    assert!(report.changed);
    let was = edited.point(0).expect("a live point").to_record();
    let now = next.point(report.point).expect("just written").to_record();
    // The fixture's colour was not read from its bitmap, so the two differ
    // here; a point whose stored colour came from its own bitmap agrees.
    let bitmap = track
        .track()
        .and_then(|p| p.bitmap.as_ref())
        .expect("the fixture stores a bitmap");
    let c = BITMAP_R / 2;
    assert_eq!(was.point.color, [120, 130, 140]);
    assert_eq!(
        now.point.color,
        [bitmap[[c, c, 0]], bitmap[[c, c, 1]], bitmap[[c, c, 2]]]
    );
    assert_eq!(was.point.rms_reprojection_error, 0.5);
    assert_eq!(now.point.rms_reprojection_error, 0.0);
    // Everything else, column for column.
    let restated = PointRecord {
        point: Point3D {
            color: now.point.color,
            rms_reprojection_error: now.point.rms_reprojection_error,
            ..was.point.clone()
        },
        ..was
    };
    assert!(restated.agrees_with(&now));
}

/// The commit sorts its observations into image order, so a bench that holds
/// them in another order is still the track the point already carries.
#[test]
fn observations_in_another_order_are_the_same_track() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (next, first) = commit(&edited, &track).expect("two observations in, with a position");

    let mut shuffled = track.with_origin(1, first.point);
    shuffled.observations.reverse();
    // The reference follows its row, as every step that reorders rows keeps it.
    let last = shuffled.observations.len() - 1;
    let payload = payload_of(&mut shuffled);
    payload.reference = payload.reference.map(|r| last - r);
    let (_, report) = commit(&next, &shuffled).expect("still two in");
    assert!(
        !report.changed,
        "the rows were the same two sightings in the other order"
    );
}

/// A sighting turned out is a track the point no longer holds, so the commit
/// has something to write again.
#[test]
fn a_sighting_turned_out_after_a_commit_is_a_change() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    // Three sightings, so that turning one out still leaves two in.
    let (bench, _) = add_observation(
        &track_of(&bench, &label),
        &ObservationSeed::at_pixel(2, scene.project(2, WORLD)),
    )
    .map(|(track, report)| (install(&bench, &label, track), report))
    .expect("a finite pixel");
    let (mut track, _) = set_verdict(&track_of(&bench, &label), 2, Verdict::In)
        .expect("a live observation in an image the track does not hold");
    track.observations[2]
        .track
        .get_or_insert_with(Default::default)
        .keypoint = Some([64.0, 64.0]);

    let (next, first) = commit(&edited, &track).expect("three observations in");
    assert!(first.changed);
    let settled = track.with_origin(1, first.point);
    let (_, unchanged) = commit(&next, &settled).expect("still three in");
    assert!(!unchanged.changed, "nothing moved between the two");

    let (fewer, _) = set_verdict(&settled, 2, Verdict::Out).expect("a live observation");
    let (after, report) = commit(&next, &fewer).expect("still two in");
    assert!(report.changed, "the track lost a sighting");
    assert_eq!(report.replaced, Some(first.point));
    assert_eq!(
        after
            .point(report.point)
            .expect("just written")
            .observations()
            .len(),
        2
    );
}

/// A track with no origin creates whatever the value already holds: the same
/// landmark duplicated onto the bench commits as a second point, because the
/// question the commit asks is about *this* track's origin and not about
/// whether some row somewhere says the same thing.
#[test]
fn a_track_with_no_origin_always_writes() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut copy = track_of(&bench, &label);
    copy.origin = None;

    let (next, report) = commit(&edited, &copy).expect("two observations in, with a position");
    assert!(report.changed);
    assert_eq!(next.point_count(), edited.point_count() + 1);
    // And again: two presses of a track with no origin are two points.
    let (after, second) = commit(&next, &copy).expect("still two in");
    assert!(second.changed);
    assert_eq!(after.point_count(), edited.point_count() + 2);
}

/// An origin whose point has gone -- deleted under the track, or taken back by
/// an undo of the commit that wrote it -- names nothing, so the commit creates.
#[test]
fn a_commit_after_the_point_is_taken_back_writes_again() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (next, first) = commit(&edited, &track).expect("two observations in, with a position");
    let settled = track.with_origin(1, first.point);

    // The undo is the value before the commit, which no longer holds that
    // point at all.
    let (after, report) = commit(&edited, &settled).expect("still two in");
    assert!(report.changed, "the point the track is seated on is gone");
    assert_eq!(report.replaced, None, "there was nothing to replace");
    assert_eq!(after.point_count(), edited.point_count() + 1);
    // And a point deleted out from under a seated track is the same story.
    let mut deleted = next.clone();
    deleted.delete_point(first.point).expect("a live point");
    let (_, report) = commit(&deleted, &settled).expect("still two in");
    assert!(report.changed);
    assert_eq!(report.replaced, None);
}

/// A sighting pulled from another point is an edit even where the record is the
/// one the origin already holds: the point it was pulled from is still there to
/// absorb.
#[test]
fn a_commit_with_something_left_to_absorb_is_a_change() {
    let scene = Scene::new();
    let mut edited = edited_with_columns(&scene, WORLD);
    let other = edited
        .add_point(edited.point(0).expect("a live point").to_record())
        .expect("a well-formed record");
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (next, first) = commit(&edited, &track).expect("two observations in, with a position");

    let mut pulled = track.with_origin(1, first.point);
    pulled.observations[1].provenance = Provenance::Point { point: other };
    let (after, report) = commit(&next, &pulled).expect("still two in");
    assert!(report.changed, "the pulled-from point was still live");
    assert_eq!(report.absorbed(), [other]);
    assert!(after.point(other).is_none());

    // Once it is absorbed there is nothing left to do, and the same track
    // commits as the no-effect it now is.
    let settled = pulled.with_origin(2, report.point);
    let (_, again) = commit(&after, &settled).expect("still two in");
    assert!(!again.changed);
}

/// Which columns the comparison reads: every one the commit writes. Each of
/// these is a record the point does not hold, and each has to be written.
#[test]
fn a_column_the_commit_writes_is_a_column_it_compares() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (next, first) = commit(&edited, &track).expect("two observations in, with a position");
    let settled = track.with_origin(1, first.point);

    let moved = |column: &str, change: &dyn Fn(&mut EditableTrack)| {
        let mut track = settled.clone();
        change(&mut track);
        let (_, report) = commit(&next, &track).expect("still two in");
        assert!(
            report.changed,
            "{column} moved and the commit wrote nothing"
        );
        assert_eq!(report.replaced, Some(first.point), "{column}");
    };

    moved("the position", &|t| {
        payload_of(t).position = Some(WORLD + Vector3::new(0.0, 0.0, 1e-9));
    });
    moved("the bearing flag", &|t| payload_of(t).at_infinity = true);
    moved("the bitmap centre, which is the colour", &|t| {
        let mut bitmap = Array3::<u8>::zeros((BITMAP_R, BITMAP_R, 4));
        bitmap[[BITMAP_R / 2, BITMAP_R / 2, 1]] = 9;
        payload_of(t).bitmap = Some(bitmap);
    });
    moved("the normal confidence", &|t| {
        payload_of(t).normal_confidence = Some(7)
    });
    moved("the frame", &|t| {
        payload_of(t)
            .patch_frame
            .as_mut()
            .expect("a patch")
            .half_extent[0] *= 2.0;
    });
    moved("the bitmap", &|t| {
        let mut bitmap = Array3::<u8>::zeros((BITMAP_R, BITMAP_R, 4));
        bitmap[[0, 0, 0]] = 1;
        payload_of(t).bitmap = Some(bitmap);
    });
    moved("a keypoint", &|t| {
        let measurement = t.observations[0].track.as_mut().expect("a track slot");
        let keypoint = measurement.keypoint.expect("a stored keypoint");
        measurement.keypoint = Some([keypoint[0] + 0.001, keypoint[1]]);
    });
    moved("an observation's confidence", &|t| {
        t.observations[0]
            .track
            .as_mut()
            .expect("a track slot")
            .blur_matched_zncc = Some(0.5);
    });
    moved("the error", &|t| {
        t.observations[0]
            .track
            .as_mut()
            .expect("a track slot")
            .reprojection_error = Some(0.25);
    });
}

/// The track payload of a track-stage track, for a test that moves one column.
fn payload_of(track: &mut EditableTrack) -> &mut TrackPayload {
    match &mut track.stage {
        Stage::Track(payload) => payload,
        Stage::Cluster(_) => panic!("the track stage"),
    }
}

#[test]
fn an_origin_that_names_a_deleted_point_creates_instead() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let mut deleted = edited.clone();
    deleted.delete_point(0).expect("a live point");
    let (next, report) = commit(&deleted, &track).expect("the track still stands on its own");
    assert_eq!(report.replaced, None);
    assert_eq!(report.map, PointMap::Created(vec![report.point]));
    assert_eq!(next.point_count(), 1);
}

#[test]
fn a_commit_deletes_the_points_the_kept_observations_were_pulled_from() {
    use crate::reconstruction::data::test_support::with_test_view_direction_terms;
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let mut edited =
        EditedReconstruction::new(Arc::new(with_test_view_direction_terms(&edited.base)));
    let term = |e: &EditedReconstruction, i: u32| e.point(i).unwrap().view_direction_term();
    assert!(term(&edited, 0).is_some());
    // A second point, whose sighting is then pulled into the first's track.
    let other = edited
        .add_point(edited.point(0).expect("a live point").to_record())
        .expect("a well-formed record");
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    track.observations[1].provenance = Provenance::Point { point: other };

    let (next, report) = commit(&edited, &track).expect("two observations in, with a position");
    assert_eq!(report.absorbed(), [other]);
    // A merge's map is the write and then the absorbed point's removal, so an
    // index on the absorbed point stops resolving while the origin's follows.
    assert_eq!(
        report.map,
        PointMap::Chain(vec![
            PointMap::Replaced(vec![(0, report.point)]),
            PointMap::Removed(vec![other]),
        ])
    );
    assert_eq!(report.map.forward(0), Some(report.point));
    assert_eq!(report.map.forward(other), None);
    assert!(next.point(other).is_none(), "the absorbed point is gone");
    // The merged track is neither point's patch alone, so it has no
    // view-direction term, where the same track with nothing absorbed keeps
    // its point's.
    assert_eq!(term(&next, report.point), None);
    let (alone, report_alone) =
        commit(&edited, &track_of(&bench, &label)).expect("two observations in");
    assert_eq!(term(&alone, report_alone.point), term(&edited, 0));
    let before = |track: &EditableTrack| committed_view_direction_term(&edited, track);
    assert_eq!(before(&track), None);
    assert_eq!(before(&track_of(&bench, &label)), term(&edited, 0));
    // A sighting that is out absorbs nothing, so the term stays; a track
    // whose point is gone is committed as a new point, which has none.
    track.observations[1].verdict = Verdict::Out;
    assert_eq!(before(&track), term(&edited, 0));
    let mut deleted = edited.clone();
    deleted.delete_point(0).expect("a live point");
    assert_eq!(
        committed_view_direction_term(&deleted, &track_of(&bench, &label)),
        None
    );
    assert_eq!(
        report.label("bull"),
        "Committed track: 2 observations in bull, replacing point 0, absorbing 1 points"
    );
}

/// A commit that absorbs a point gives the patches inside that point's patch to
/// the one it writes, which keeps the origin's parent; a commit whose origin is
/// gone writes a patch with no parent.
#[test]
fn a_commit_moves_the_patch_parents_of_the_points_it_writes_and_absorbs() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let record = edited.point(0).expect("a live point").to_record();
    let mut edited = edited;
    for _ in 0..3 {
        edited.add_point(record.clone()).expect("a live record");
    }
    // 1 is the parent of 0, and 2 of 3.
    let none = sfmtool_sfmr_format::NO_PATCH_PARENT;
    let mut base = edited.materialize().0;
    base.point_set.patch_parent_point_indexes = Some(vec![1, none, none, 2]);
    let edited = EditedReconstruction::new(Arc::new(base));
    let parents = |edited: &EditedReconstruction| {
        let set = edited.materialize().0.point_set;
        set.patch_parent_point_indexes.expect("a patch frame")
    };
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    track.observations[1].provenance = Provenance::Point { point: 2 };
    let (next, report) = commit(&edited, &track).expect("two observations in");
    assert_eq!(report.absorbed(), [2]);
    assert_eq!(parents(&next), [1, none, 0]);

    let mut deleted = edited.clone();
    deleted.delete_point(0).expect("a live point");
    let (next, _) = commit(&deleted, &track).expect("two observations in");
    assert_eq!(parents(&next), [none, 2, none]);
}

#[test]
fn an_out_observation_pulled_from_a_point_leaves_that_point_alone() {
    let scene = Scene::new();
    let mut edited = edited_with_columns(&scene, WORLD);
    let other = edited
        .add_point(edited.point(0).expect("a live point").to_record())
        .expect("a well-formed record");
    let (bench, label) = bench_with_point(&edited, 0);
    // A third sighting, pulled from `other` and then refused.
    let (mut track, _) = add_observation(
        &track_of(&bench, &label),
        &ObservationSeed::at_pixel(2, [64.0, 64.0]),
    )
    .expect("a finite pixel");
    track.observations[2].provenance = Provenance::Point { point: other };
    track.observations[2].verdict = Verdict::Out;

    let (next, report) = commit(&edited, &track).expect("two observations in, with a position");
    assert!(report.absorbed().is_empty());
    assert!(
        next.point(other).is_some(),
        "a refused sighting absorbs nothing"
    );
}

#[test]
fn a_cluster_stage_track_refuses_to_commit() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(0, [64.0, 64.0])).expect("a usable seed");
    let track = track_of(&bench, &report.label);
    let err = commit(&edited, &track).expect_err("a cluster is not a point");
    assert_eq!(err, CommitError::ClusterStage);
    assert_eq!(
        err.to_string(),
        "the track is at the cluster stage; upgrade it before committing"
    );
}

#[test]
fn a_sift_files_reconstruction_refuses_a_commit() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let sift_files = EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(4)));
    let err = commit(&sift_files, &track).expect_err("a keypoint is not a feature index");
    assert_eq!(err, CommitError::NotEmbeddedPatches);
}

#[test]
fn a_track_with_one_observation_in_refuses_to_commit() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let (track, _) =
        set_verdict(&track_of(&bench, &label), 1, Verdict::Out).expect("a live observation");
    let err = commit(&edited, &track).expect_err("one sighting fixes a bearing and no point");
    assert_eq!(err, CommitError::TooFewObservations(1));
    assert_eq!(
        err.to_string(),
        "1 observations are in, and a point needs two or more"
    );
}

#[test]
fn a_track_with_no_position_refuses_and_names_the_fit() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    if let Stage::Track(payload) = &mut track.stage {
        payload.position = None;
    }
    let err = commit(&edited, &track).expect_err("nothing has triangulated it");
    assert_eq!(err, CommitError::NoPosition);
    assert_eq!(
        err.to_string(),
        "the track has no position; fit it before committing"
    );
}

#[test]
fn a_track_with_no_bitmap_refuses_when_the_column_is_carried() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    if let Stage::Track(payload) = &mut track.stage {
        payload.bitmap = None;
    }
    assert_eq!(
        commit(&edited, &track).expect_err("the base stores a bitmap per point"),
        CommitError::NoBitmap
    );
}

#[test]
fn a_kept_observation_with_no_keypoint_refuses_by_name() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    track.observations[1]
        .track
        .as_mut()
        .expect("a track slot")
        .keypoint = None;
    assert_eq!(
        commit(&edited, &track).expect_err("there is no pixel to store"),
        CommitError::NoKeypoint {
            observation: 1,
            image: 1
        }
    );
}

/// The committed `rms_reprojection_error` is the root mean square of what the
/// last evaluation measured, not their mean and not a zero standing in for "a
/// bench track has no error": errors of 1 and 3 px store sqrt(5) px, not 2.
#[test]
fn the_committed_error_is_the_rms_of_the_measured_reprojections() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    for (i, expected) in track.in_observations().into_iter().zip([1.0, 3.0]) {
        track.observations[i]
            .track
            .as_mut()
            .expect("a track-stage slot")
            .reprojection_error = Some(expected);
    }
    let (next, report) = commit(&edited, &track).expect("two observations in, with a position");
    let written = next.point(report.point).expect("just written");
    assert!(
        (written.point().rms_reprojection_error - 5f32.sqrt()).abs() < 1e-6,
        "wrote {}",
        written.point().rms_reprojection_error
    );
}

#[test]
fn the_committed_colour_is_the_stored_bitmap_centre() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    let mut bitmap = Array3::<u8>::zeros((BITMAP_R, BITMAP_R, 4));
    bitmap[[BITMAP_R / 2, BITMAP_R / 2, 0]] = 10;
    bitmap[[BITMAP_R / 2, BITMAP_R / 2, 1]] = 20;
    bitmap[[BITMAP_R / 2, BITMAP_R / 2, 2]] = 30;
    bitmap[[BITMAP_R / 2, BITMAP_R / 2, 3]] = 255;
    if let Stage::Track(payload) = &mut track.stage {
        payload.bitmap = Some(bitmap);
        payload.color = [99, 99, 99];
    }
    let (next, report) = commit(&edited, &track).expect("two observations in, with a position");
    let written = next.point(report.point).expect("just written");
    assert_eq!(written.point().color, [10, 20, 30]);
}

// ---- The evaluation --------------------------------------------------------

/// The track's own patch, which is what an evaluation registers against.
fn patch_frame_of(track: &EditableTrack) -> OrientedPatch {
    track
        .track()
        .expect("the track stage")
        .patch_frame
        .clone()
        .expect("the fixture stores a patch")
}

/// The two kernels an evaluation chains at the track stage, called directly on
/// `scene` seeded at `seeds`: what the bench has to agree with.
fn fit_directly(
    scene: &Scene,
    patch_frame: &OrientedPatch,
    patch_views: &[u32],
    seeds: &[Option<[f64; 2]>],
) -> (KeypointLocalization, KeypointRefinement) {
    let views = scene.views();
    let options = FitOptions::default();
    let localized = localize_patch_keypoints(
        patch_frame,
        &views,
        crate::camera::sampler::test_pool(),
        patch_views,
        Some(seeds),
        None,
        |_| None,
        &options.localize,
        &Progress::none(),
    )
    .unwrap();
    let refined = refine_patch_keypoints(
        patch_frame,
        &views,
        crate::camera::sampler::test_pool(),
        &localized.views,
        Some(
            &localized
                .keypoints
                .iter()
                .map(|&k| Some(k))
                .collect::<Vec<_>>(),
        ),
        None,
        |_| None,
        &options.refine,
        &Progress::none(),
    )
    .unwrap();
    (localized, refined)
}

/// Evaluate `track` over `scene` with the default kernel parameters.
fn evaluate_over(
    scene: &Scene,
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Result<(EditableTrack, EvaluateReport), EvaluateError> {
    evaluate(
        track,
        edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &EvaluateOptions::default(),
        &Progress::none(),
    )
}

/// The per-axis pixel noise the fits and stage changes below classify at.
///
/// The fixtures store their keypoints at the exact projections, so the noise
/// level a reconstruction measures from them is `f32` round-off, a few
/// hundred-thousandths of a pixel, at which every track with any parallax at
/// all asks for a depth. What a fit's own sightings carry is the localizer's
/// noise on the rendered photographs, a fraction of a pixel, and that is the
/// level the tests state.
const TEST_SIGMA_PX: f64 = 0.5;

/// The default fit options, at [`TEST_SIGMA_PX`].
fn test_fit_options() -> FitOptions {
    FitOptions {
        sigma_px: Some(TEST_SIGMA_PX),
        ..FitOptions::default()
    }
}

/// Fit `track` over `scene` with the default kernel parameters, at
/// [`TEST_SIGMA_PX`].
fn fit_over(
    scene: &Scene,
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Result<(EditableTrack, FitReport), FitError> {
    fit(
        track,
        edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &test_fit_options(),
        &Progress::none(),
    )
}

#[test]
fn a_fit_squares_a_rectangular_frame_keeping_its_area() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    let half = patch_frame_of(&track).half_extent[0];
    // A patch frame written before the upgrade framed square: twice as tall as wide,
    // with the area of the square it should be.
    let Stage::Track(payload) = &mut track.stage else {
        panic!("the fixture is at the track stage")
    };
    payload
        .patch_frame
        .as_mut()
        .expect("a patch frame")
        .half_extent = [half / 2.0, half * 2.0];

    let (fitted, _) = fit_over(&scene, &edited, &track).expect("a fit");
    let patch_frame = patch_frame_of(&fitted);
    assert_eq!(
        patch_frame.half_extent[0], patch_frame.half_extent[1],
        "the fit squared it"
    );
    assert!(
        (patch_frame.half_extent[0] / half - 1.0).abs() < 0.05,
        "the square keeps the area: {} against {half}",
        patch_frame.half_extent[0]
    );
}

/// Put `track` into `stage` over `scene` with the default kernel parameters,
/// at [`TEST_SIGMA_PX`].
fn stage_over(
    scene: &Scene,
    edited: &EditedReconstruction,
    track: &EditableTrack,
    stage: StageKind,
) -> Result<(EditableTrack, StageReport), StageError> {
    set_stage(
        track,
        edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        stage,
        &test_fit_options(),
        &Progress::none(),
    )
}

#[test]
fn a_track_from_a_point_fits_to_the_kernels_own_numbers() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let patch_frame = patch_frame_of(&track);
    let seeds: Vec<Option<[f64; 2]>> = (0..2)
        .map(|k| {
            track.observations[k]
                .track
                .as_ref()
                .and_then(|m| m.keypoint)
                .map(|p| [f64::from(p[0]), f64::from(p[1])])
        })
        .collect();

    let (measured, report) = fit_over(&scene, &edited, &track).expect("two observations in");
    assert_eq!(report.evaluate.stage, StageKind::Track);
    assert_eq!(report.placed, 2);
    assert_eq!(
        (report.evaluate.measured, report.evaluate.unmeasured),
        (2, 0)
    );

    // The same two kernels, called straight on the same patch frame and seeds.
    let (localized, refined) = fit_directly(&scene, &patch_frame, &[0, 1], &seeds);
    for &image in &localized.views {
        let at = refined
            .views
            .iter()
            .position(|&v| v == image)
            .expect("the refinement kept both views");
        let expected = refined.keypoints[at];
        let m = measured.observations[image as usize]
            .track
            .as_ref()
            .expect("a track slot");
        assert_eq!(
            m.keypoint,
            Some([expected[0] as f32, expected[1] as f32]),
            "image {image}"
        );
        // The numbers beside the pixel are the reading the fit ends with, not
        // the fit's own working values: pressing Fit and then Evaluate gives
        // one account of the track and not two.
        assert!(m.plain_zncc.expect("a score") > 0.5, "image {image}");
        assert_eq!(m.reason, None);
        assert!(m.seed_shift_px.expect("a peak") < 1.0);
        assert!(m.reprojection_error.expect("a residual") < 1.0);
        // The parts of the same readings come with them.
        let grid = m.plain_zncc_grid.expect("a ZNCC grid beside the ZNCC");
        assert!(grid
            .iter()
            .flatten()
            .all(|z| z.is_nan() || z.abs() <= 1.0 + 1e-9));
        assert!(grid.iter().flatten().any(|z| z.is_finite()));
        // The self-similarity is read with them.
        assert_self_similarity(
            m.zncc_self_similarity_radius,
            m.zncc_self_similarity_radius_middle,
            m.zncc_self_similarity_radius_grid,
            m.zncc_self_similarity_ellipse_grid,
            m.zncc_self_similarity_surface.as_ref(),
        );
        // And its ellipse, in each unit, read through the patch frame the tile
        // was rendered through: the patch anchored on this sighting's
        // keypoint, at the localizer's resolution.
        let view = &scene.views()[image as usize];
        let fitted = patch_frame_of(&measured);
        let keypoint = m.keypoint.map(|p| [f64::from(p[0]), f64::from(p[1])]);
        let anchored = keypoint
            .and_then(|kp| fitted.anchored_at_keypoint(view.camera, view.cam_from_world, kp))
            .unwrap_or_else(|| fitted.clone());
        let resolution = test_fit_options().localize.resolution.max(2) as usize;
        let jacobian = patch_grid_jacobian(&anchored, view.camera, view.cam_from_world, resolution)
            .expect("the tile's centre projects");
        for (units, radius) in [
            (
                m.zncc_self_similarity_ellipse,
                m.zncc_self_similarity_radius,
            ),
            (
                m.zncc_self_similarity_ellipse_middle,
                m.zncc_self_similarity_radius_middle,
            ),
        ] {
            let units = units.expect("an ellipse beside the radius");
            assert_eq!(Some(units.grid_px.axes[0]), radius);
            assert_eq!(units.image_px, units.grid_px.mapped(jacobian));
            // One grid px along x is 2·half_extent[0] / R along u, and along y
            // is 2·half_extent[1] / R along −v.
            let Some(PatchEllipse::Length(on_patch)) = units.patch else {
                panic!("a finite patch reads lengths: {:?}", units.patch);
            };
            let scale = |k: usize| 2.0 * anchored.half_extent[k] / resolution as f64;
            assert_eq!(
                Some(on_patch),
                units.grid_px.mapped([[scale(0), 0.0], [0.0, -scale(1)]])
            );
        }
        // The readings are the overlap readings of the `R×R` tile rendered
        // through the anchored patch frame, the grid a stored patch bitmap is
        // rendered on, so no pixel from outside that tile enters them.
        let mut map = crate::camera::WarpMap::from_patch(
            &anchored,
            view.camera,
            view.cam_from_world,
            resolution as u32,
        );
        map.compute_svd();
        let rendered =
            crate::camera::remap::remap_bilinear_mip(scene.pyramid(image as usize), &map).unwrap();
        let colour = (rendered.channels() as usize).min(3);
        let mut planes = Vec::with_capacity(colour * resolution * resolution);
        for c in 0..colour {
            for row in 0..resolution {
                for col in 0..resolution {
                    planes.push(f32::from(
                        rendered
                            .get_pixel(col as u32, row as u32, c as u32)
                            .unwrap(),
                    ));
                }
            }
        }
        let parts = zncc_self_similarity_parts(
            &PatchTile {
                values: &planes,
                channels: colour,
                width: resolution,
                height: resolution,
            },
            None,
            &SelfSimilarityParams::default(),
        )
        .unwrap();
        assert_eq!(m.zncc_self_similarity_radius, Some(parts.whole.radius));
        assert_eq!(
            m.zncc_self_similarity_radius_middle,
            Some(parts.middle.radius)
        );
        assert_eq!(
            m.zncc_self_similarity_radius_grid,
            Some(
                parts
                    .grid
                    .each_ref()
                    .map(|row| row.each_ref().map(|c| c.radius))
            )
        );
        assert_eq!(
            m.zncc_self_similarity_surface.as_ref(),
            Some(&parts.whole.surface)
        );
        // Its ellipses are the parts' ellipses, the whole one read through the
        // anchored patch frame's Jacobian and half-extents.
        assert_eq!(
            m.zncc_self_similarity_ellipse,
            SelfSimilarityEllipseUnits::read(
                &parts.whole,
                Some(jacobian),
                Some(&anchored),
                resolution
            ),
            "image {image}"
        );
        assert_eq!(
            m.zncc_self_similarity_ellipse_grid,
            Some(
                parts
                    .grid
                    .each_ref()
                    .map(|row| row.each_ref().map(|c| c.ellipse))
            )
        );
    }

    // The track's own point is where its sightings say it is, and the patch frame
    // stands there.
    let position = report.position.expect("a triangulation");
    assert!(
        (position - WORLD).norm() < 0.02,
        "the re-triangulation moved to {position}"
    );
    let payload = measured.track().expect("the track stage");
    assert_eq!(payload.position, Some(position));
    assert_eq!(
        payload.patch_frame.as_ref().expect("a patch frame").center,
        position,
        "the frame follows the position"
    );
    let bitmap = payload.bitmap.as_ref().expect("a stored bitmap");
    assert_eq!(bitmap.shape(), [BITMAP_R, BITMAP_R, 4]);
    assert!(
        bitmap.iter().any(|&v| v > 0),
        "the stored tile shows the plane"
    );
}

#[test]
fn an_evaluation_leaves_a_pinned_verdict_alone() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    // A third sighting, refused by hand: an evaluation scores it like any
    // other and does not move it.
    let (track, added) = add_observation(
        &track,
        &ObservationSeed::at_pixel(2, scene.project(2, WORLD)),
    )
    .expect("a finite pixel");
    let (track, _) = set_verdict(&track, added.observation, Verdict::Out).expect("a live row");

    let (measured, report) = evaluate_over(&scene, &edited, &track).expect("two observations in");
    assert_eq!((report.measured, report.unmeasured), (3, 0));
    assert_eq!(measured.verdict_counts(), (2, 1));
    assert!(measured.observations[2].pinned);
    assert_eq!(measured.observations[2].verdict, Verdict::Out);
    let scored = measured.observations[2]
        .track
        .as_ref()
        .expect("an out observation is scored like a candidate");
    assert!(
        scored.plain_zncc.is_some(),
        "and the refusal stands beside its number"
    );
}

#[test]
fn a_candidate_on_the_plane_scores_and_one_nowhere_is_not_evaluated() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let (on_plane, added) = add_observation(
        &track,
        &ObservationSeed::at_pixel(2, scene.project(2, WORLD)),
    )
    .expect("a finite pixel");
    let at = added.observation;
    let (on_plane, _) = evaluate_over(&scene, &edited, &on_plane).expect("two observations in");
    let scored = on_plane.observations[at]
        .track
        .as_ref()
        .expect("a track slot");
    assert!(
        scored.plain_zncc.expect("a score") > on_plane.thresholds.min_zncc,
        "the third camera sees the same patch: {:?}",
        scored.plain_zncc
    );
    assert!(scored.seed_shift_px.expect("a drift") < 3.0);

    // The same gesture, pointed at nothing: the pixel is off the sensor, so no
    // round reads it -- and the row says which refusal that was rather than
    // coming back blank.
    let (nowhere, added) =
        add_observation(&track, &ObservationSeed::at_pixel(2, [10_000.0, 10_000.0]))
            .expect("a finite pixel");
    let at = added.observation;
    let (nowhere, report) = evaluate_over(&scene, &edited, &nowhere).expect("two observations in");
    assert_eq!((report.measured, report.unmeasured), (2, 1));
    let unscored = nowhere.observations[at]
        .track
        .as_ref()
        .expect("every row is written, measured or not");
    assert!(unscored.plain_zncc.is_none(), "nothing registered there");
    assert_eq!(unscored.reason, Some(Unmeasured::OffSensor));
    assert_eq!(
        unscored.reason.expect("a reason").to_string(),
        "it sits off the photograph"
    );
}

/// An evaluation is a reading: the position, the patch frame and every keypoint come
/// back exactly as they went in, and what changes is what each row says about
/// itself.
#[test]
fn an_evaluation_moves_nothing_it_reads() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let (read, report) = evaluate_over(&scene, &edited, &track).expect("a framed track");
    assert_eq!((report.measured, report.unmeasured), (2, 0));
    assert_eq!(report.position, track.track().expect("the stage").position);
    assert_eq!(read.stage_kind(), StageKind::Track);
    let before = track.track().expect("the track stage");
    let after = read.track().expect("the track stage");
    assert_eq!(after.position, before.position);
    assert_eq!(after.patch_frame, before.patch_frame);
    assert_eq!(after.bitmap, before.bitmap);
    assert_eq!(after.condition_number, before.condition_number);
    for (was, now) in track.observations.iter().zip(&read.observations) {
        let (was, now) = (
            was.track.as_ref().expect("a track slot"),
            now.track.as_ref().expect("a track slot"),
        );
        assert_eq!(now.keypoint, was.keypoint, "a reading moves no keypoint");
        assert!(now.seed_shift_px.expect("a peak") < 1.5);
        assert!(now.projection_offset_px.expect("an offset") < 1.5);
        assert_eq!(now.reason, None);
    }
    assert_eq!(read.verdict_counts(), track.verdict_counts());
}

/// The fixture's point on the bench with its two rows handed to the bars, and
/// a third sighting added where the plane is in image 2, unmeasured, `out` and
/// unpinned. The scene's plane is smooth over a tile, so its patches read the
/// largest self-similarity radius; that bar is set where it turns nothing out,
/// so the ZNCC and shift bars decide.
fn three_rows_the_bars_decide(scene: &Scene) -> (EditableTrack, usize) {
    let edited = edited_with_columns(scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut on_the_bench = track_of(&bench, &label);
    on_the_bench.thresholds.max_zncc_self_similarity_radius = 3.0;
    let (track, _) = unpin_verdicts(&on_the_bench, &[0, 1]).expect("live rows");
    // Unpinning the reference's row hands the bitmap to the rule's pick; the
    // evaluation that follows the unpin renders it and scores the rows.
    let (track, _) = evaluate_rendering_bitmap(
        &track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &EvaluateOptions::default(),
        &FitOptions::default(),
        &Progress::none(),
    )
    .expect("a framed track");
    let (track, added) = add_observation(
        &track,
        &ObservationSeed::at_pixel(2, scene.project(2, WORLD)),
    )
    .expect("a finite pixel");
    assert_eq!(track.observations[added.observation].verdict, Verdict::Out);
    (track, added.observation)
}

/// An observation added unmeasured joins `out`, and the evaluation that first
/// measures it takes it in when it clears the bars, through the repaint every
/// evaluation makes of the unpinned rows.
#[test]
fn an_evaluation_takes_in_an_added_row_that_clears_the_bars() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (track, added) = three_rows_the_bars_decide(&scene);

    let (read, report) = evaluate_over(&scene, &edited, &track).expect("two observations in");
    let observation = &read.observations[added];
    assert_eq!(observation.verdict, Verdict::In, "it clears every bar");
    assert!(
        !observation.pinned,
        "the thresholds proposed it; nobody pinned it"
    );
    assert_eq!((report.turned_in, report.turned_out), (1, 0));
    assert!(report
        .to_string()
        .ends_with("; the bars turned 1 in and 0 out"));
    // The readings were taken with it `out`, so the track says its verdicts
    // were set after them.
    assert!(read.repainted());
}

/// A row a step moves past a bar is turned out by the evaluation that
/// follows, and a fit that moves it back within the bars turns it in again:
/// an unpinned verdict is always what the bars say about the latest reading.
#[test]
fn an_evaluation_turns_an_unpinned_row_out_past_a_bar_and_in_after_a_fit_brings_it_back() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (track, added) = three_rows_the_bars_decide(&scene);
    let (mut read, _) = evaluate_over(&scene, &edited, &track).expect("two observations in");
    assert_eq!(read.verdict_counts(), (3, 0));
    // The plane's texture is smooth: two pixels off still scores 0.75 against
    // the bitmap, so the ZNCC bar is raised to where that is a miss.
    read.thresholds.min_zncc = 0.9;

    // Moved two pixels off the plane's sighting, and handed back to the bars:
    // its tile there no longer matches the bitmap. The move stays inside the
    // shift bar, which also bounds how far a fit may walk a sighting: a row
    // moved past it reads past the bar and is one the fit keeps at its seed.
    let was = read.observations[added].site().expect("a sighting");
    let (moved, _) = sight_observation(&read, &edited, added, [was[0] + 2.0, was[1]])
        .expect("a pixel on the sensor");
    let (moved, _) = unpin_verdicts(&moved, &[added]).expect("a live row");
    let (off, report) = evaluate_over(&scene, &edited, &moved).expect("a framed track");
    let row = &off.observations[added];
    let m = row.track.as_ref().expect("a track slot");
    assert!(
        m.plain_zncc.is_some_and(|z| z < off.thresholds.min_zncc),
        "the row reads under the ZNCC bar: {:?}",
        m.plain_zncc
    );
    assert!(
        m.seed_shift_px
            .is_some_and(|s| s > 1.0 && s <= off.thresholds.max_shift_px),
        "the correlation peak sits back on the plane, within the shift bar: {:?}",
        m.seed_shift_px
    );
    assert_eq!(row.verdict, Verdict::Out, "the bars turned it out");
    assert!(!row.pinned);
    assert_eq!((report.turned_in, report.turned_out), (0, 1));

    // The fit walks it back onto the plane, and the evaluation that ends the
    // fit takes it in again.
    let (fitted, report) = fit_over(&scene, &edited, &off).expect("two rows in");
    let row = &fitted.observations[added];
    let m = row.track.as_ref().expect("a track slot");
    assert_eq!(m.walked_px, None, "a walk inside the bar is taken");
    assert!(
        m.seed_shift_px.is_some_and(|s| s < 0.5),
        "the fit put it back on the plane: {:?}",
        m.seed_shift_px
    );
    assert!(
        m.plain_zncc
            .is_some_and(|z| z >= fitted.thresholds.min_zncc),
        "{:?}",
        m.plain_zncc
    );
    assert_eq!(row.verdict, Verdict::In);
    assert_eq!(
        (report.evaluate.turned_in, report.evaluate.turned_out),
        (1, 0)
    );
    // The evaluation that follows reads it under the new `in` set and keeps it.
    let (after, report) = evaluate_over(&scene, &edited, &fitted).expect("a framed track");
    assert_eq!(after.observations[added].verdict, Verdict::In);
    assert_eq!((report.turned_in, report.turned_out), (0, 0));
    assert!(!after.repainted());
}

/// An evaluation of a track whose verdicts were set by the previous
/// evaluation's repaint reads it without repainting, so a repaint can start at
/// most one more reading. Any step on the track makes a new value, which does
/// not carry the mark, and its evaluation repaints as usual.
#[test]
fn an_evaluation_that_follows_a_repaint_does_not_repaint() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (track, _) = three_rows_the_bars_decide(&scene);
    let (mut read, _) = evaluate_over(&scene, &edited, &track).expect("two observations in");
    assert!(read.repainted());

    // Bars no reading clears, set on the marked value itself rather than by a
    // step: every verdict still stands where the repaint left it, so the mark
    // holds, and the next evaluation reads without repainting even though the
    // bars now disagree with every row.
    read.thresholds.min_zncc = 1.1;
    assert!(read.repainted());
    let (again, report) = evaluate_over(&scene, &edited, &read).expect("a framed track");
    assert_eq!(again.verdict_counts(), (3, 0));
    assert_eq!((report.turned_in, report.turned_out), (0, 0));
    assert!(
        !again.repainted(),
        "that reading moved nothing, so it leaves no mark"
    );
    assert!(verdicts_if_unpinned(&again)
        .iter()
        .all(|v| *v == Some(Verdict::Out)));

    // The rows out of step are the next evaluation's to settle.
    let (settled, report) = evaluate_over(&scene, &edited, &again).expect("a framed track");
    assert_eq!(settled.verdict_counts(), (0, 3));
    assert_eq!((report.turned_in, report.turned_out), (0, 3));

    // A copy is what every step starts from, and it does not carry the mark.
    assert!(!read.clone().repainted());
    assert_eq!(read.clone(), read, "equality ignores the mark");
    // Nor does a verdict changed in place leave it standing.
    read.observations[0].verdict = Verdict::Out;
    assert!(!read.repainted());
}

/// The observation the reference-view rule picked, if any.
fn reference_row(track: &EditableTrack) -> Option<usize> {
    let picked: Vec<usize> = (0..track.observations.len())
        .filter(|&i| {
            track.observations[i]
                .track
                .as_ref()
                .and_then(|m| m.reference_view)
                .is_some_and(|s| s.is_reference())
        })
        .collect();
    assert!(picked.len() <= 1, "at most one reference view: {picked:?}");
    picked.first().copied()
}

/// The reference view is always an `in` row. The rule decides over the rows
/// that are `in` when the track is read, and a repaint that then turns a row
/// `out` takes the row's standing and pair readings with it and runs the rule
/// again over the rows still `in`.
#[test]
fn a_repaint_that_turns_rows_out_leaves_no_out_row_named_the_reference_view() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (track, _) = three_rows_the_bars_decide(&scene);
    let (read, _) = evaluate_over(&scene, &edited, &track).expect("two observations in");
    // Read again under the `in` set the repaint left: three rows in, one
    // picked.
    let (settled, report) = evaluate_over(&scene, &edited, &read).expect("a framed track");
    assert_eq!(settled.verdict_counts(), (3, 0));
    assert_eq!((report.turned_in, report.turned_out), (0, 0));
    let picked = reference_row(&settled).expect("the rule picks one of the three");

    // The bars turn only the picked row out: the painting, which is the
    // evaluation's repaint, clears its standing and the rule picks another.
    let mut failing = settled.clone();
    failing.observations[picked]
        .track
        .as_mut()
        .expect("a track slot")
        .blur_matched_zncc = Some(0.0);
    let (painted, report) = apply_thresholds(&failing);
    assert_eq!((report.turned_in, report.turned_out), (0, 1));
    assert_eq!(painted.observations[picked].verdict, Verdict::Out);
    let m = painted.observations[picked].track.as_ref().unwrap();
    assert_eq!(m.reference_view, None);
    assert_eq!(
        (m.pair_zncc, m.pair_zncc_grid, m.cell_deficit),
        (None, None, None)
    );
    assert!(m.coverage.is_some(), "its own readings stay");
    let again = reference_row(&painted).expect("the rule picks among the two left");
    assert_ne!(again, picked);
    assert_eq!(painted.observations[again].verdict, Verdict::In);
    for (i, observation) in painted.observations.iter().enumerate() {
        if observation.verdict == Verdict::In {
            assert!(
                observation.track.as_ref().unwrap().reference_view.is_some(),
                "row {i} keeps a standing"
            );
        }
    }

    // A verdict set by hand does the same.
    let (by_hand, _) = set_verdict(&settled, picked, Verdict::Out).expect("a live row");
    let m = by_hand.observations[picked].track.as_ref().unwrap();
    assert_eq!(m.reference_view, None);
    assert_eq!(m.pair_zncc, None);
    assert!(reference_row(&by_hand).is_some_and(|i| i != picked));

    // Bars no reading clears: the evaluation reads all three `in`, decides
    // among them, and its repaint turns every one out, standing and all.
    let mut strict = settled.clone();
    strict.thresholds.min_zncc = 1.1;
    let (out, report) = evaluate_over(&scene, &edited, &strict).expect("a framed track");
    assert_eq!((report.turned_in, report.turned_out), (0, 3));
    assert!(out.repainted());
    assert_eq!(reference_row(&out), None);
    for observation in &out.observations {
        let m = observation.track.as_ref().unwrap();
        assert_eq!(m.reference_view, None);
        assert_eq!(m.pair_zncc_grid, None);
    }
}

/// A track put on the bench from a point arrives with every row pinned `in`,
/// and keeps those verdicts through evaluations whatever the bars say.
#[test]
fn a_point_on_the_bench_keeps_its_pinned_rows_through_evaluations() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = EditableTrack {
        thresholds: Thresholds {
            min_zncc: 1.1,
            ..Thresholds::default()
        },
        ..track_of(&bench, &label)
    };
    let (read, report) = evaluate_over(&scene, &edited, &track).expect("a framed track");
    assert_eq!(read.verdict_counts(), (2, 0));
    assert!(read.observations.iter().all(|o| o.pinned));
    assert_eq!((report.turned_in, report.turned_out), (0, 0));
    let (again, _) = evaluate_over(&scene, &edited, &read).expect("a framed track");
    assert_eq!(again.verdict_counts(), (2, 0));
}

/// Rows the bars decided and a person then pinned as they stood keep those
/// verdicts through later evaluations, even under bars no reading clears.
#[test]
fn an_evaluation_leaves_rows_pinned_as_they_stood_alone() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (track, _) = three_rows_the_bars_decide(&scene);
    let (read, _) = evaluate_over(&scene, &edited, &track).expect("two observations in");
    assert_eq!(read.verdict_counts(), (3, 0));

    let (pinned, report) = pin_verdicts(&read, &[0, 1, 2]).expect("live rows");
    assert_eq!(report.pinned, 3);
    let pinned = EditableTrack {
        thresholds: Thresholds {
            min_zncc: 1.1,
            ..Thresholds::default()
        },
        ..pinned
    };
    for _ in 0..2 {
        let (again, report) = evaluate_over(&scene, &edited, &pinned).expect("a framed track");
        assert_eq!(again.verdict_counts(), (3, 0));
        assert!(again.observations.iter().all(|o| o.pinned));
        assert_eq!((report.turned_in, report.turned_out), (0, 0));
    }
}

/// A reading has no minimum: one sighting alone is read as one sighting with
/// nothing to align it to, which is a measurement rather than a refusal.
#[test]
fn an_evaluation_of_one_sighting_reports_it_rather_than_refusing() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let (track, _) = set_verdict(&track_of(&bench, &label), 1, Verdict::Out).expect("a live row");

    assert_eq!(evaluate_preconditions(&track), Ok(()));
    let (read, report) = evaluate_over(&scene, &edited, &track).expect("a framed track");
    // The `out` row sits in an image of its own, so the two are read together
    // and both come back scored: what one sighting alone cannot do is *fit*.
    assert_eq!(report.measured + report.unmeasured, 2);
    let (alone, _) = set_verdict(&read, 1, Verdict::Out).expect("a live row");
    let mut alone = alone;
    alone.observations.truncate(1);
    let (alone, report) = evaluate_over(&scene, &edited, &alone).expect("a framed track");
    assert_eq!((report.measured, report.unmeasured), (0, 1));
    assert_eq!(
        alone.observations[0]
            .track
            .as_ref()
            .expect("a track slot")
            .reason,
        Some(Unmeasured::NoReference)
    );
}

#[test]
fn a_downgrade_then_an_upgrade_triangulates_back() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let (cluster, report) =
        stage_over(&scene, &edited, &track, StageKind::Cluster).expect("a patch frame to project");
    assert_eq!(cluster.stage_kind(), StageKind::Cluster);
    assert!(report.changed);
    assert_eq!(
        report.reference,
        Some(cluster.cluster().expect("a cluster").reference)
    );
    // Every observation is seeded where its keypoint was, with the shape the
    // patch frame projects to there.
    for (k, observation) in cluster.observations.iter().enumerate() {
        let seed = observation.cluster.as_ref().expect("a cluster slot");
        let keypoint = track.observations[k]
            .track
            .as_ref()
            .and_then(|m| m.keypoint)
            .expect("a stored keypoint");
        assert!((seed.seed_position[0] - f64::from(keypoint[0])).abs() < 1e-6);
        assert!((seed.seed_position[1] - f64::from(keypoint[1])).abs() < 1e-6);
        let det = seed.seed_shape[0][0] * seed.seed_shape[1][1]
            - seed.seed_shape[0][1] * seed.seed_shape[1][0];
        assert!(det.abs() > 0.0, "the projected shape spans an area");
        // And it is the right way round: a cluster seed is a keypoint-frame
        // shape, whose determinant is positive, where the patch-frame shape it
        // came from is negative. Sizes cannot tell the two apart, which is how
        // a mirrored seed went unnoticed.
        assert!(
            det > 0.0,
            "the seed is the patch mirrored: {:?}",
            seed.seed_shape,
        );
        // And it spans what the patch really covers there: the format's rule
        // states the patch's half-axes in pixels, and the seed states the same
        // footprint per keypoint-frame unit over the cluster's own radius.
        let projected = edited
            .base
            .observation_affine_shape(0, observation.image as usize, keypoint)
            .expect("the fixture's patch frame projects into every image");
        let expected = [
            f64::from(projected[0][0]).hypot(f64::from(projected[1][0])),
            f64::from(projected[0][1]).hypot(f64::from(projected[1][1])),
        ];
        let extents = column_extents_px(
            seed.seed_shape,
            cluster.cluster().expect("a cluster").radius,
        );
        for (got, want) in extents.iter().zip(&expected) {
            assert!(
                (got - want).abs() < 1e-6,
                "the seed spans {got} px where the frame projects to {want}",
            );
        }
        // The 3D is gone, and so is what was measured against it.
        assert!(observation.track.is_none());
    }
    assert!(cluster.track().is_none());

    let (again, report) =
        stage_over(&scene, &edited, &cluster, StageKind::Track).expect("two observations in");
    assert_eq!(again.stage_kind(), StageKind::Track);
    let position = report
        .fit
        .expect("an upgrade fits")
        .position
        .expect("a triangulation");
    assert!(
        (position - WORLD).norm() < 0.05,
        "the round trip landed at {position}"
    );
}

/// The two stages hold a shape in two chiralities, and the conversion between
/// them is one negation applied in each direction -- so a patch that goes down
/// to the cluster stage and back up is the patch it started as, the way round
/// it started.
///
/// A patch-frame shape has a **negative** determinant where it faces the
/// camera, because `v` points image-up and pixel rows count down; a
/// keypoint-frame shape, which is what a descriptor search seeds and what the
/// cluster stage rasters its template with, has a **positive** one. Seeding the
/// cluster straight from the projection handed it the patch mirrored.
#[test]
fn a_stage_round_trip_keeps_the_patch_the_same_way_round() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let before = track
        .track()
        .expect("a track")
        .patch_frame
        .clone()
        .expect("a patch");

    let (cluster, _) =
        stage_over(&scene, &edited, &track, StageKind::Cluster).expect("a downgrade");
    let (again, _) =
        stage_over(&scene, &edited, &cluster, StageKind::Track).expect("two observations in");
    let after = again
        .track()
        .expect("a track")
        .patch_frame
        .clone()
        .expect("a patch");

    assert!(
        before.u_axis.dot(&after.u_axis) > 0.0,
        "the u axis came back reversed: {:?} then {:?}",
        before.u_axis,
        after.u_axis,
    );
    assert!(
        before.v_axis.dot(&after.v_axis) > 0.0,
        "the v axis came back reversed, which is the patch upside down: {:?} then {:?}",
        before.v_axis,
        after.v_axis,
    );

    // And the other direction closes too: the cluster the round trip passed
    // through is the one a second downgrade produces, sign included.
    let (down_again, _) =
        stage_over(&scene, &edited, &again, StageKind::Cluster).expect("a downgrade");
    for (k, observation) in down_again.observations.iter().enumerate() {
        let (Some(first), Some(second)) = (
            cluster.observations[k].cluster.as_ref(),
            observation.cluster.as_ref(),
        ) else {
            continue;
        };
        for r in 0..2 {
            for c in 0..2 {
                // Loose, because the upgrade re-triangulates and re-centres
                // before it reframes: what is under test is that the shape
                // comes back as itself rather than as its mirror, and a
                // percent of drift in the geometry is not that.
                let (a, b) = (first.seed_shape[r][c], second.seed_shape[r][c]);
                assert!(
                    (a - b).abs() < 0.02 * a.abs().max(1.0),
                    "observation {k} shape[{r}][{c}]: {a} then {b}",
                );
            }
        }
    }
}

/// A stage change's sentence states the stage once, whether it is read whole
/// or composed by a caller that has written the stage phrase itself.
#[test]
fn a_stage_report_states_the_stage_once() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (_, report) = stage_over(&scene, &edited, &track, StageKind::Cluster).expect("a downgrade");

    let whole = report.to_string();
    assert_eq!(whole.matches("stage").count(), 1, "{whole}");
    assert!(whole.starts_with("set to the cluster stage"), "{whole}");
    // What a caller writing its own stage phrase adds: the clause and nothing
    // that names the stage again.
    let detail = report.detail();
    assert!(!detail.contains("stage"), "{detail:?}");
    assert_eq!(format!("set to the cluster stage{detail}"), whole);
}

#[test]
fn setting_the_stage_a_track_is_already_at_changes_nothing() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (same, report) =
        stage_over(&scene, &edited, &track, StageKind::Track).expect("the stage it is at");
    assert!(!report.changed);
    assert_eq!(report.from, StageKind::Track);
    assert_eq!(report.to, StageKind::Track);
    assert_eq!(same, track);
}

/// How far each column of a cluster shape reaches, in that image's pixels: the
/// patch is `[-radius, radius]` keypoint-frame units, so a column's pixel
/// half-width is `radius` times its norm. This is the arithmetic the overlay,
/// the tile and the kernel's sampler all do.
fn column_extents_px(shape: [[f64; 2]; 2], radius: f64) -> [f64; 2] {
    [
        radius * (shape[0][0].powi(2) + shape[1][0].powi(2)).sqrt(),
        radius * (shape[0][1].powi(2) + shape[1][1].powi(2)).sqrt(),
    ]
}

/// A cluster started from a pixel is the size the gesture asked for, and stays
/// it: the seed's square spans the named half-width in pixels before anything
/// has read a photograph, the grid the kernel samples is that square, and a
/// refinement that finds the same piece of plane hands back a shape of the same
/// scale rather than one several times larger.
#[test]
fn a_pixel_cluster_spans_the_radius_it_was_asked_for() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let radius_px = PIXEL_SEED_RADIUS_PX;
    let seed = ClusterSeed::from_pixel(0, "image_0", scene.project(0, WORLD), radius_px);
    let (bench, created) = create_cluster(&Bench::new(), &seed).expect("a usable seed");
    let track = track_of(&bench, &created.label);

    let payload = track.cluster().expect("the cluster stage");
    let measurement = track.observations[0]
        .cluster
        .as_ref()
        .expect("the seed is the one observation");
    for extent in column_extents_px(measurement.seed_shape, payload.radius) {
        assert!(
            (extent - radius_px).abs() < 1e-9,
            "the seed spans {extent} px where {radius_px} was asked for",
        );
    }

    // The grid the kernel reads is that square: its samples are centred in
    // cells of `2 * radius / resolution`, so the outermost centre sits half a
    // cell inside the edge and no sample is outside it.
    let params = ClusterRefineParams {
        radius: payload.radius,
        ..ClusterRefineParams::default()
    };
    let half_cell = radius_px / f64::from(params.resolution.max(2));
    let outermost = radius_px - half_cell;
    assert!(
        sample_member_grid(
            scene.pyramid(0),
            measurement.seed_position,
            measurement.seed_shape,
            &params,
        )
        .is_some(),
        "the seed's own square is inside the photograph",
    );
    assert!(
        outermost > 0.0 && outermost < radius_px,
        "the sampled grid spans up to {outermost} px, inside the {radius_px} px square",
    );

    // A second sighting of the same surface, and the round that registers them.
    let (track, added) = add_observation(
        &track,
        &ObservationSeed::at_pixel(1, scene.project(1, WORLD)),
    )
    .expect("a finite pixel");
    let (track, _) = set_verdict(&track, added.observation, Verdict::In).expect("a live row");
    let (refined, report) = evaluate_over(&scene, &edited, &track).expect("a cluster of two");
    let payload = refined.cluster().expect("the cluster stage");
    assert_eq!(payload.radius, ClusterPayload::default().radius);
    let reference = report.reference.expect("a reference was cut");
    let fitted = refined.observations[reference]
        .cluster
        .as_ref()
        .expect("a cluster slot")
        .shape
        .expect("the reference is always fitted");
    for extent in column_extents_px(fitted, payload.radius) {
        assert!(
            (extent - radius_px).abs() < 0.05 * radius_px,
            "the refined reference spans {extent} px where the seed spans {radius_px}",
        );
    }
}

#[test]
fn a_cluster_from_a_pixel_refines_upgrades_and_commits_onto_the_plane() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);

    // Two sightings of the same piece of plane, both pointed at by hand.
    let seed = ClusterSeed::from_pixel(0, "image_0", scene.project(0, WORLD), PIXEL_SEED_RADIUS_PX);
    let (bench, created) = create_cluster(&Bench::new(), &seed).expect("a usable seed");
    let track = track_of(&bench, &created.label);
    let (track, added) = add_observation(
        &track,
        &ObservationSeed::at_pixel(1, scene.project(1, WORLD)),
    )
    .expect("a finite pixel");
    let (track, _) = set_verdict(&track, added.observation, Verdict::In).expect("a live row");

    let (refined, report) = evaluate_over(&scene, &edited, &track).expect("a cluster of two");
    assert_eq!(report.stage, StageKind::Cluster);
    assert_eq!(report.measured, 2);
    assert_eq!(report.elongated, 0);
    let reference = report.reference.expect("a reference was cut");
    let payload = refined.cluster().expect("the cluster stage");
    assert_eq!(payload.reference, reference);
    let template = payload.template.as_ref().expect("a template was cut");
    assert_eq!(payload.radius, ClusterPayload::default().radius);
    assert!(template.samples.iter().any(|&v| v > 0.0));
    for observation in &refined.observations {
        let m = observation.cluster.as_ref().expect("a cluster slot");
        assert!(m.status.is_some());
        assert!(m.position.is_some(), "both members were fitted");
        // The parts of the same readings come with them.
        assert!(m.zncc_grid.is_some(), "a ZNCC grid beside the ZNCC");
        assert_self_similarity(
            m.zncc_self_similarity_radius,
            m.zncc_self_similarity_radius_middle,
            m.zncc_self_similarity_radius_grid,
            m.zncc_self_similarity_ellipse_grid,
            m.zncc_self_similarity_surface.as_ref(),
        );
        // A member has a grid and a photograph but no patch, so its ellipse
        // reads in grid px and image px only. The grid is the seed shape's
        // affine map: one grid px is `2·radius / R` keypoint-frame units,
        // which the shape carries to image px.
        let units = m
            .zncc_self_similarity_ellipse
            .expect("an ellipse beside the radius");
        assert_eq!(Some(units.grid_px.axes[0]), m.zncc_self_similarity_radius);
        assert_eq!(units.patch, None);
        let resolution = EvaluateOptions::default().cluster.resolution.max(2) as usize;
        let step = 2.0 * payload.radius / resolution as f64;
        let jacobian = m.seed_shape.map(|row| row.map(|v| v * step));
        assert!(units.image_px.is_some(), "the seed shape maps the grid");
        assert_eq!(units.image_px, units.grid_px.mapped(jacobian));
        let middle = m
            .zncc_self_similarity_ellipse_middle
            .expect("a middle ellipse");
        assert_eq!(middle.patch, None);
        assert!(middle.image_px.is_some());
        // The radius is the overlap reading of the member's own `R×R` grid at
        // its seed: the number cluster refinement's member gate judges.
        let params = ClusterRefineParams {
            radius: payload.radius,
            ..EvaluateOptions::default().cluster
        };
        let samples = sample_member_grid(
            scene.pyramid(observation.image as usize),
            m.seed_position,
            m.seed_shape,
            &params,
        )
        .expect("the member's grid");
        let channels = samples.len() / (resolution * resolution);
        let tile = InterleavedTile::new(&samples, resolution, resolution, channels, None).unwrap();
        let parts =
            zncc_self_similarity_parts(&tile.tile(), tile.data(), &SelfSimilarityParams::default())
                .unwrap();
        assert_eq!(
            Some(units),
            SelfSimilarityEllipseUnits::read(&parts.whole, Some(jacobian), None, resolution)
        );
        assert_eq!(
            m.zncc_self_similarity_radius,
            crate::patch::cluster_refine::member_zncc_self_similarity_radius(
                scene.pyramid(observation.image as usize),
                m.seed_position,
                m.seed_shape,
                &params,
            )
        );
    }
    assert_eq!(
        refined.observations[reference]
            .cluster
            .as_ref()
            .expect("a cluster slot")
            .status,
        Some(MemberStatus::Reference)
    );

    let (upgraded, _) =
        stage_over(&scene, &edited, &refined, StageKind::Track).expect("two observations in");
    let position = upgraded
        .track()
        .expect("the track stage")
        .position
        .expect("a triangulation");
    assert!(
        (position - WORLD).norm() < 0.1,
        "the hand-placed cluster landed at {position}"
    );
    let patch_frame = patch_frame_of(&upgraded);
    assert_eq!(
        patch_frame.half_extent[0], patch_frame.half_extent[1],
        "an upgrade frames a square patch"
    );
    // Only the track stage's measurements are on the observations now.
    assert!(upgraded
        .observations
        .iter()
        .all(|o| o.cluster.is_none() && o.track.is_some()));

    let (next, report) = commit(&edited, &upgraded).expect("a track with a position");
    assert_eq!(report.observation_count, 2);
    let written = next.point(report.point).expect("just written");
    assert!((written.point().position - WORLD).norm() < 0.1);
    assert_eq!(written.observations().len(), 2);
}

/// A sighting whose seed shape is elongated past the cluster refinement's
/// limit is not evaluated, and the evaluation's report counts it and says so.
#[test]
fn a_cluster_evaluation_reports_a_sighting_elongated_past_the_limit() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let seed = ClusterSeed::from_pixel(0, "image_0", scene.project(0, WORLD), PIXEL_SEED_RADIUS_PX);
    let (bench, created) = create_cluster(&Bench::new(), &seed).expect("a usable seed");
    let track = track_of(&bench, &created.label);
    let (track, added) = add_observation(
        &track,
        &ObservationSeed::at_pixel(1, scene.project(1, WORLD)),
    )
    .expect("a finite pixel");
    let (track, _) =
        shape_observation(&track, added.observation, [[1.0, 0.0], [0.0, 20.0]]).expect("an area");
    let (track, _) = set_verdict(&track, added.observation, Verdict::In).expect("a live row");

    let (refined, report) = evaluate_over(&scene, &edited, &track).expect("a cluster of two");
    assert_eq!(report.elongated, 1);
    // One member is left to refine, so nothing is measured.
    assert_eq!(report.measured, 0);
    let m = refined.observations[added.observation]
        .cluster
        .as_ref()
        .expect("a cluster slot");
    assert_eq!(m.status, Some(MemberStatus::NotEvaluated));
    assert!(
        report
            .to_string()
            .ends_with("; 1 not evaluated for an affine shape elongated past 16"),
        "{report}"
    );
}

#[test]
fn a_split_of_a_track_stage_track_hands_back_a_cluster() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let keypoint = track_of(&bench, &label).observations[1]
        .track
        .as_ref()
        .and_then(|m| m.keypoint)
        .expect("a stored keypoint");

    let (bench, report) = split(&bench, &edited, &label, &[1]).expect("one of two");
    let first = bench.track(&label).expect("still on");
    let second = bench.track(&report.label).expect("just put on");
    assert_eq!(first.stage_kind(), StageKind::Track);
    assert_eq!(
        second.stage_kind(),
        StageKind::Cluster,
        "the half taken off is a set of patches again"
    );
    assert_eq!(second.cluster().expect("a cluster").reference, 0);
    let seed = second.observations[0]
        .cluster
        .as_ref()
        .expect("the downgrade seeded it");
    assert!((seed.seed_position[0] - f64::from(keypoint[0])).abs() < 1e-6);
    assert!(
        second.observations[0].track.is_none(),
        "the track stage's measurements went with the stage"
    );
}

// ---- The refusals ----------------------------------------------------------

#[test]
fn an_evaluation_with_fewer_views_than_images_is_refused() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let views = scene.views();
    assert_eq!(
        evaluate(
            &track,
            &edited,
            &views[..1],
            &RegionPool::for_kernel_call(),
            &EvaluateOptions::default(),
            &Progress::none(),
        )
        .expect_err("the reconstruction has three images"),
        EvaluateError::ViewsMissing {
            got: 1,
            expected: 3
        }
    );
}

#[test]
fn a_track_stage_fit_of_one_sighting_is_refused() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let (track, _) = set_verdict(&track_of(&bench, &label), 1, Verdict::Out).expect("a live row");
    assert_eq!(
        fit_over(&scene, &edited, &track).expect_err("one sighting fixes no point"),
        FitError::TooFewObservations(1)
    );
}

/// The photograph-free half of each step's validation, asked on its own: it
/// gives the step's own answer, so a caller that asks before decoding refuses
/// in the same words the step would have.
#[test]
fn the_preconditions_are_the_steps_own_refusals() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let whole = track_of(&bench, &label);
    let (one_in, _) = set_verdict(&whole, 1, Verdict::Out).expect("a live row");

    // One sighting: neither the track-stage fit nor the upgrade to it has a
    // second view to align to the reference. A *reading* of the same track is not
    // refused -- it reports the sighting -- which is the whole difference
    // between the two steps.
    assert_eq!(
        fit_preconditions(&one_in).expect_err("one sighting fixes no point"),
        FitError::TooFewObservations(1)
    );
    assert_eq!(
        fit_over(&scene, &edited, &one_in).expect_err("the step agrees"),
        FitError::TooFewObservations(1)
    );
    assert_eq!(evaluate_preconditions(&one_in), Ok(()));
    let (cluster, _) =
        stage_over(&scene, &edited, &whole, StageKind::Cluster).expect("a framed track goes down");
    let (one_in_cluster, _) = set_verdict(&cluster, 1, Verdict::Out).expect("a live row");
    assert_eq!(
        set_stage_preconditions(&one_in_cluster, StageKind::Track)
            .expect_err("one sighting triangulates nothing"),
        StageError::Fit(FitError::TooFewObservations(1))
    );
    assert_eq!(
        stage_over(&scene, &edited, &one_in_cluster, StageKind::Track)
            .expect_err("the step agrees"),
        StageError::Fit(FitError::TooFewObservations(1))
    );

    // A whole track at the stage it is asked for is the change that does
    // nothing, which is not a refusal.
    assert_eq!(set_stage_preconditions(&whole, StageKind::Track), Ok(()));
    assert_eq!(evaluate_preconditions(&whole), Ok(()));
    assert_eq!(fit_preconditions(&whole), Ok(()));

    // A downgrade wants the patch frame it projects and the position it stands at.
    let mut without_patch_frame = whole.clone();
    if let Stage::Track(payload) = &mut without_patch_frame.stage {
        payload.patch_frame = None;
    }
    assert_eq!(
        set_stage_preconditions(&without_patch_frame, StageKind::Cluster),
        Err(StageError::NoPatchFrame)
    );
    let mut placeless = whole.clone();
    if let Stage::Track(payload) = &mut placeless.stage {
        payload.position = None;
    }
    assert_eq!(
        set_stage_preconditions(&placeless, StageKind::Cluster),
        Err(StageError::NoPosition)
    );
}

/// The evaluation and the in-place render both refuse an observation naming
/// an image the views do not hold, rather than index past their end.
#[test]
fn an_observation_naming_an_image_with_no_view_is_refused() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let (track, _) = add_observation(
        &track_of(&bench, &label),
        &ObservationSeed::at_pixel(9, [10.0, 10.0]),
    )
    .expect("a finite pixel");
    assert_eq!(
        evaluate_over(&scene, &edited, &track).expect_err("there is no image 9"),
        EvaluateError::NoView { image: 9 }
    );
    // The render reads only the `in` rows that carry a keypoint, so point one
    // of those at the missing image; an added observation carries none.
    let mut stray = track_of(&bench, &label);
    stray.observations[1].image = 9;
    assert_eq!(stray.observations[1].verdict, Verdict::In);
    assert!(stray.observations[1]
        .track
        .as_ref()
        .is_some_and(|m| m.keypoint.is_some()));
    assert_eq!(
        render_bitmap_in_place(
            &stray,
            &edited,
            &scene.views(),
            crate::camera::sampler::test_pool(),
            &test_fit_options(),
            &Progress::none()
        )
        .err(),
        Some(EvaluateError::NoView { image: 9 })
    );
}

/// An evaluation and a fit whose observations name a grey photograph and a
/// colour one are refused before reading anything, naming both images, rather
/// than panicking where the kernels compare the views' renders.
#[test]
fn photographs_of_different_channel_counts_are_refused() {
    use crate::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
    use crate::camera::{TiledPhotograph, PHOTOGRAPH_TILE_SIZE};

    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let first = track.observations[0].image;
    // An `in` observation's photograph, its grey level in all three channels:
    // the same pixels, so only the channel count differs.
    let colour = track
        .observations
        .iter()
        .find(|o| o.verdict == Verdict::In && o.image != first)
        .expect("an in observation of another image")
        .image;
    let sources: Vec<Arc<TiledPhotograph>> = (0..scene.views().len())
        .map(|i| {
            if i as u32 != colour {
                return Arc::new(TiledPhotograph::cut(scene.pyramid(i), PHOTOGRAPH_TILE_SIZE));
            }
            let level = scene.pyramid(i).level(0);
            assert_eq!(level.channels(), 1, "the scene's photographs are grey");
            let rgb: Vec<u8> = level.data().iter().flat_map(|&v| [v, v, v]).collect();
            let image = ImageU8::new(level.width(), level.height(), 3, rgb).unwrap();
            let pyramid = ImageU8Pyramid::build(&image, 4, Gamma::SRGB).unwrap();
            Arc::new(TiledPhotograph::cut(&pyramid, PHOTOGRAPH_TILE_SIZE))
        })
        .collect();
    let views = scene.views_of(&sources);
    let refused = EvaluateError::ChannelCountsDiffer {
        image: colour,
        channels: 3,
        first_image: first,
        first_channels: 1,
    };
    assert_eq!(
        evaluate(
            &track,
            &edited,
            &views,
            &RegionPool::for_kernel_call(),
            &EvaluateOptions::default(),
            &Progress::none(),
        )
        .expect_err("a grey and a colour photograph"),
        refused
    );
    assert_eq!(
        fit(
            &track,
            &edited,
            &views,
            &RegionPool::for_kernel_call(),
            &test_fit_options(),
            &Progress::none(),
        )
        .expect_err("a grey and a colour photograph"),
        FitError::ChannelCountsDiffer {
            image: colour,
            channels: 3,
            first_image: first,
            first_channels: 1,
        }
    );
}

/// The shape of the fatal case: an observation seeded a long way from the
/// point's projection.
///
/// The reading widens its window to reach the furthest seed and each view's
/// tile is `resolution + 4 · window` on a side, so an unbounded widening asks
/// for a tile whose cost is that distance **squared**, per view -- gigabytes
/// from one careless pixel. The bound turns that into a sentence on the row:
/// the far sighting is named and left out, and every other row is read as it
/// always was.
///
/// The fixture's images are 128 px across and its patch is about 4.8 px wide at
/// `resolution` 24, so one source-image px is about 2.5 patch-grid px: a seed 60
/// px from the projection is past the 64 grid-px bound while staying on the
/// sensor, where `OffSensor` would otherwise answer first.
#[test]
fn a_seed_far_from_the_projection_is_named_rather_than_searched_for() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    // A corner of image 2, with the point projecting near its centre.
    let projection = scene.project(2, WORLD);
    let seed = [2.0, 2.0];
    let offset = (projection[0] - seed[0]).hypot(projection[1] - seed[1]);
    assert!(
        offset > 40.0,
        "the fixture puts the projection away from the corner: {offset}"
    );
    let (track, added) =
        add_observation(&track, &ObservationSeed::at_pixel(2, seed)).expect("a finite pixel");
    let at = added.observation;

    let (read, report) = evaluate_over(&scene, &edited, &track).expect("two observations in");
    assert_eq!(
        (report.measured, report.unmeasured),
        (2, 1),
        "the far row is left out and the others are read as they were"
    );
    let row = read.observations[at]
        .track
        .as_ref()
        .expect("every row is written, measured or not");
    assert!(row.seed_shift_px.is_none(), "nothing was searched for it");
    let Some(Unmeasured::SeedTooFar {
        offset_px,
        bound_px,
    }) = row.reason
    else {
        panic!("the row names the bound it passed: {:?}", row.reason);
    };
    assert_eq!(bound_px, DEFAULT_MAX_SEED_OFFSET_PX);
    assert!(
        offset_px > bound_px,
        "the offset it names is the one that passed the bound: {offset_px}"
    );
    assert!(
        row.reason
            .expect("a reason")
            .to_string()
            .contains("beyond the 64 px bound"),
        "{}",
        row.reason.expect("a reason")
    );
    // And the row still carries what the geometry says about it, which is the
    // half of the reading that does not need a correlation.
    assert!(row.projection_offset_px.expect("a distance") > 40.0);

    // Raising the bound past the offset puts the row back in the round: the
    // bound is what decides, and nothing else about the row changed.
    let options = EvaluateOptions {
        max_seed_offset_px: offset_px * 2.0,
        ..EvaluateOptions::default()
    };
    let (wider, report) = evaluate(
        &track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &options,
        &Progress::none(),
    )
    .expect("the round is small enough to run");
    assert_eq!(report.measured + report.unmeasured, 3);
    assert_ne!(
        wider.observations[at].track.as_ref().expect("a row").reason,
        row.reason,
        "past the bound is the only thing that was wrong with it"
    );
}

/// The budget is the round's, and it is checked before a byte is asked for.
#[test]
fn a_round_past_the_cache_budget_is_refused_rather_than_attempted() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let options = EvaluateOptions {
        max_cache_bytes: 1024,
        ..EvaluateOptions::default()
    };
    let refused = evaluate(
        &track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &options,
        &Progress::none(),
    )
    .expect_err("two 48 px tiles do not fit in a kilobyte");
    let EvaluateError::TooLarge { bytes, budget } = refused else {
        panic!("the refusal names the budget: {refused}");
    };
    assert_eq!(budget, 1024);
    assert!(bytes > budget, "{bytes} against {budget}");
    assert!(
        refused.to_string().contains("1 KB"),
        "the sentence says both numbers in units a person holds: {refused}"
    );
    // The same track reads at the default budget, so what was refused is the
    // budget and not the track.
    assert!(evaluate_over(&scene, &edited, &track).is_ok());
}

/// The patch resolution is the reconstruction's where it stores patch
/// bitmaps, and the localizer's otherwise.
#[test]
fn the_patch_resolution_is_the_stored_bitmaps_edge_else_the_localizers() {
    let scene = Scene::new();
    let options = EvaluateOptions::default();
    assert_eq!(options.localize.resolution, 24);

    let bare = edited_fixture(&scene, WORLD);
    assert_eq!(stored_patch_resolution(&bare.base), None);
    assert_eq!(options.patch_resolution(&bare.base), 24);
    let other = EvaluateOptions {
        localize: KeypointLocalizeParams {
            resolution: 20,
            ..options.localize.clone()
        },
        ..options.clone()
    };
    assert_eq!(other.patch_resolution(&bare.base), 20);

    let at_16 = fixture_with_columns(&scene, WORLD, 16);
    assert_eq!(stored_patch_resolution(&at_16), Some(16));
    assert_eq!(options.patch_resolution(&at_16), 16);
    assert_eq!(other.patch_resolution(&at_16), 16, "the file's own wins");
}

/// A track-stage reading of a reconstruction whose patch bitmaps are 16 px a
/// side is stated in a 16 px grid: the shift, the self-similarity radius and
/// its reach are exactly the reading of the same track with the localizer
/// asked for 16 on a reconstruction that stores no bitmaps, and not the
/// reading at the default 24.
#[test]
fn a_track_stage_reading_is_in_the_grid_of_the_stored_patch_bitmaps() {
    let scene = Scene::new();
    let at_16 = EditedReconstruction::new(Arc::new(fixture_with_columns(&scene, WORLD, 16)));
    let bare = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&at_16, 0);
    let track = track_of(&bench, &label);

    let (stored, _) = evaluate_over(&scene, &at_16, &track).expect("two observations in");
    let asked_16 = EvaluateOptions {
        localize: KeypointLocalizeParams {
            resolution: 16,
            ..EvaluateOptions::default().localize
        },
        ..EvaluateOptions::default()
    };
    let (asked, _) = evaluate(
        &track,
        &bare,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &asked_16,
        &Progress::none(),
    )
    .expect("two observations in");
    let (at_24, _) = evaluate_over(&scene, &bare, &track).expect("two observations in");

    let mut differs = false;
    for (i, observation) in stored.observations.iter().enumerate() {
        let got = observation.track.as_ref().expect("a row");
        assert!(got.zncc_self_similarity_ellipse.is_some(), "row {i}");
        assert_eq!(Some(got), asked.observations[i].track.as_ref(), "row {i}");
        let default = at_24.observations[i].track.as_ref().expect("a row");
        differs |= got.zncc_self_similarity_ellipse != default.zncc_self_similarity_ellipse;
    }
    assert!(differs, "16 and 24 read the same, so this proves less");
}

/// A fit runs its kernels in the same grid as the reading it ends with: on a
/// reconstruction whose patch bitmaps are 16 px a side it places every
/// sighting where a fit asked for 16 on a bare reconstruction does.
#[test]
fn a_fit_runs_in_the_grid_of_the_stored_patch_bitmaps() {
    let scene = Scene::new();
    let at_16 = EditedReconstruction::new(Arc::new(fixture_with_columns(&scene, WORLD, 16)));
    let bare = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&at_16, 0);
    let track = track_of(&bench, &label);

    let (stored, _) = fit_over(&scene, &at_16, &track).expect("a fit");
    let mut asked_16 = test_fit_options();
    asked_16.localize.resolution = 16;
    asked_16.refine.resolution = 16;
    asked_16.evaluate.localize.resolution = 16;
    let (asked, _) = fit(
        &track,
        &bare,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &asked_16,
        &Progress::none(),
    )
    .expect("a fit");
    for (i, observation) in stored.observations.iter().enumerate() {
        assert_eq!(observation.track, asked.observations[i].track, "row {i}");
    }
}

/// A track says whether its point stores a view-direction term, and a fit,
/// which builds the payload again, keeps it.
#[test]
fn a_fitted_track_keeps_whether_its_point_has_a_view_direction_term() {
    use crate::reconstruction::data::test_support::with_test_view_direction_terms;
    let scene = Scene::new();
    let without = edited_with_columns(&scene, WORLD);
    let with_term =
        EditedReconstruction::new(Arc::new(with_test_view_direction_terms(&without.base)));
    for (edited, has_term) in [(&with_term, true), (&without, false)] {
        let (bench, label) = bench_with_point(edited, 0);
        let track = track_of(&bench, &label);
        let (fitted, _) = fit_over(&scene, edited, &track).expect("a fit");
        for track in [&track, &fitted] {
            let payload = track.track().expect("the track stage");
            assert_eq!(payload.has_view_direction_term, has_term);
        }
    }
}

#[test]
fn a_track_with_no_patch_frame_has_nothing_to_register_against() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    if let Stage::Track(payload) = &mut track.stage {
        payload.patch_frame = None;
    }
    assert_eq!(
        evaluate_over(&scene, &edited, &track).expect_err("there is no patch"),
        EvaluateError::NoPatchFrame
    );
    assert_eq!(
        fit_over(&scene, &edited, &track).expect_err("there is no patch"),
        FitError::NoPatchFrame
    );
    assert_eq!(
        stage_over(&scene, &edited, &track, StageKind::Cluster)
            .expect_err("there is no patch frame to project"),
        StageError::NoPatchFrame
    );
}

// ---- Duplicating -----------------------------------------------------------

#[test]
fn a_duplicate_is_the_same_patch_with_no_origin_under_the_label_it_reports() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    // Something measured and something ruled on, so the copy can be checked to
    // carry both: they were read against this geometry and still describe it.
    let mut track = track_of(&bench, &label);
    track.observations[0].verdict = Verdict::Out;
    track.observations[0].pinned = true;
    track.observations[1]
        .track
        .as_mut()
        .expect("a track slot")
        .seed_shift_px = Some(0.4);
    track.thresholds.min_zncc = 0.77;
    let bench = install(&bench, &label, track.clone());

    let (bench, report) = duplicate(&bench, &label).expect("the label is on the bench");
    assert_eq!(report.label, format!("{label} copy"));
    assert_eq!(report.from, label);
    assert_eq!(report.observation_count, track.observations.len());
    assert_eq!(bench.len(), 2);
    assert_eq!(
        bench.labels().last(),
        Some(report.label.as_str()),
        "the copy goes on after the original"
    );

    let copy = bench.track(&report.label).expect("just put on");
    assert_eq!(copy.observations, track.observations, "every sighting came");
    assert_eq!(copy.stage, track.stage, "the patch and the bitmap came");
    assert_eq!(copy.thresholds, track.thresholds);
    assert_eq!(
        copy.origin, None,
        "a copy is a new patch, so its commit has to create rather than replace"
    );
    // And the original is exactly what it was, origin included.
    let original = bench.track(&label).expect("still on the bench");
    assert_eq!(**original, track);
    assert_eq!(original.origin.map(|o| o.point), Some(0));

    // A second duplicate of the same track takes the collision suffix.
    let (bench, again) = duplicate(&bench, &label).expect("the label is on the bench");
    assert_eq!(again.label, format!("{label} copy (2)"));
    assert_eq!(bench.len(), 3);

    assert!(matches!(
        duplicate(&bench, "nothing at all"),
        Err(DuplicateError::NoSuchTrack(_))
    ));
}

#[test]
fn a_commit_of_a_duplicate_creates_a_point_rather_than_replacing_one() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let (bench, report) = duplicate(&bench, &label).expect("the label is on the bench");
    let copy = bench.track(&report.label).expect("just put on");

    let (next, committed) =
        commit(&edited, copy).expect("a track with a position and a patch frame");
    assert_eq!(committed.replaced, None, "a copy creates");
    assert_eq!(
        committed.point as usize,
        edited.point_count(),
        "it took the index after the ones that were there"
    );
    assert!(next.point(committed.point).is_some());
    // The point it was copied from is still there, which is the whole reason
    // the origin is dropped.
    assert!(next.point(0).is_some(), "the original's point was deleted");
}

// ---- Placing a sighting, and sizing and turning the patch ------------------

/// The fixture's camera swapped for one with real radial distortion, so every
/// assertion below about an edge landing under a pixel is made through a lens
/// whose forward and inverse maps are not the identity in disguise.
///
/// A straight patch edge projects to a *curve* here, which is exactly what the
/// resize has to survive: the arithmetic is in the patch's own plane, so the
/// only thing the lens is asked for is the ray under the pointer and the pixel
/// under a corner.
fn distorted(edited: &EditedReconstruction) -> EditedReconstruction {
    let mut recon = (*edited.base).clone();
    let (focal, cx, cy) = match recon.image_set.cameras[0].model {
        crate::camera::CameraModel::Pinhole {
            focal_length_x,
            principal_point_x,
            principal_point_y,
            ..
        } => (focal_length_x, principal_point_x, principal_point_y),
        _ => panic!("the fixture's camera is a pinhole"),
    };
    recon.image_set.cameras[0].model = crate::camera::CameraModel::SimpleRadial {
        focal_length: focal,
        principal_point_x: cx,
        principal_point_y: cy,
        radial_distortion_k1: 0.18,
    };
    EditedReconstruction::new(Arc::new(recon))
}

/// The camera and the pose of image `image`, as the steps read them.
fn view(edited: &EditedReconstruction, image: usize) -> (CameraIntrinsics, RigidTransform) {
    let image_set = &edited.base.image_set;
    let row = &image_set.images[image];
    let camera = image_set.cameras[row.camera_index as usize].clone();
    let q = row.quaternion_wxyz.quaternion();
    let pose = RigidTransform::from_wxyz_translation(
        [q.w, q.i, q.j, q.k],
        [
            row.translation_xyz.x,
            row.translation_xyz.y,
            row.translation_xyz.z,
        ],
    );
    (camera, pose)
}

/// Where a patch's `(s, t)` corner lands in a view, in that image's px.
fn corner_pixel(
    patch: &OrientedPatch,
    camera: &CameraIntrinsics,
    pose: &RigidTransform,
    s: f64,
    t: f64,
) -> [f64; 2] {
    let (xyz, w) = patch.corner_homogeneous(s, t);
    let pc = pose.transform_point_homogeneous(xyz, w);
    let (u, v) = camera
        .ray_to_pixel([pc.x, pc.y, pc.z])
        .expect("the fixture's patch is in front of every camera");
    [u, v]
}

/// Each sighting's offset from where the centre projects, in its own image's
/// pixels: the gap between where that photograph sees the patch's centre and
/// where the geometry puts it.
///
/// A tilt, a spin and a resize about the centre keep every keypoint, and so
/// every gap; a translation carries each sighting's slid point in 3D, which
/// keeps a gap of nothing at nothing.
fn projection_offsets(track: &EditableTrack, edited: &EditedReconstruction) -> Vec<[f64; 2]> {
    track
        .observations
        .iter()
        .map(|observation| {
            let (camera, pose) = view(edited, observation.image as usize);
            let patch_frame = track
                .track()
                .and_then(|payload| payload.patch_frame.as_ref())
                .expect("a patch frame");
            let centre = corner_pixel(patch_frame, &camera, &pose, 0.0, 0.0);
            let site = observation.site().expect("a sighting");
            [site[0] - centre[0], site[1] - centre[1]]
        })
        .collect()
}

/// Move every keypoint off the centre's projection, each by a gap of its own.
///
/// The fixture's keypoints are each point's exact projection, so every gap is
/// zero and a step that reset them all to the centre's projection would pass,
/// as would one that kept an offset on the patch's plane. A gap of a few pixels
/// tells the three rules apart.
fn off_centre(track: &mut EditableTrack) {
    for (k, observation) in track.observations.iter_mut().enumerate() {
        let site = observation.site().expect("a sighting");
        observation.track.as_mut().expect("a track slot").keypoint = Some([
            (site[0] + 2.0 + k as f64) as f32,
            (site[1] - 3.0 + 2.0 * k as f64) as f32,
        ]);
    }
}

/// The patch frame whose projection is the outline a person sees at
/// `observation`, for a sighting with no gap.
///
/// The viewer draws the patch slid onto the sighting's
/// keypoint's ray ([`slid_of`]). The callers' keypoints are the centre's exact
/// projection, so the slid patch is the patch itself; this checks that rather
/// than assuming it.
fn outline_of(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    observation: usize,
) -> OrientedPatch {
    let gap = projection_offsets(track, edited)[observation];
    assert!(
        gap[0].hypot(gap[1]) < 1e-3,
        "the fixture's keypoint is meant to be the exact projection: gap {gap:?}",
    );
    patch_frame_of(track)
}

/// The patch as observation `observation`'s photograph sees it: slid
/// until its centre sits on that sighting's keypoint's ray, at `q_i`. The
/// square the tile is cut through, the viewer draws there and a pointer there is
/// read against.
fn slid_of(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    observation: usize,
) -> OrientedPatch {
    let row = &track.observations[observation];
    let (camera, pose) = view(edited, row.image as usize);
    patch_frame_of(track)
        .anchored_at_keypoint(&camera, &pose, row.site().expect("a sighting"))
        .expect("the keypoint's ray meets the plane in front of the camera")
}

/// Where each sighting's slid point lands once the patch moves by
/// `displacement`, worked out from the track before the step rather than from
/// anything the step did: the slide's move `o = q_i − c` carried with the
/// centre, less its part along the new line of sight `v'`, so
/// `P_i(c + d + o − v'·(o·v'))`.
fn carried_pixels(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    displacement: Vector3<f64>,
) -> Vec<[f64; 2]> {
    let patch = patch_frame_of(track);
    (0..track.observations.len())
        .map(|k| {
            let (camera, pose) = view(edited, track.observations[k].image as usize);
            let slide = slid_of(track, edited, k).center - patch.center;
            let mut moved = slid_of(track, edited, k);
            moved.center = patch.center + displacement;
            let sight = (moved.center - pose.inverse_translation_origin()).normalize();
            moved.center += slide - sight * slide.dot(&sight);
            corner_pixel(&moved, &camera, &pose, 0.0, 0.0)
        })
        .collect()
}

/// Turn the track's patch `degrees` about its own `u` axis, keeping its centre
/// and every keypoint, so the photographs see it at a slant and a gap between a
/// keypoint and the centre's projection is a slide of a foreshortened square.
fn oblique(track: &mut EditableTrack, degrees: f64) {
    let Stage::Track(payload) = &mut track.stage else {
        panic!("a track-stage track");
    };
    let patch = payload.patch_frame.as_mut().expect("a patch frame");
    let turn = nalgebra::Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(patch.u_axis),
        degrees.to_radians(),
    );
    patch.v_axis = turn * patch.v_axis;
}

#[test]
fn moving_a_sighting_writes_its_keypoint_pins_it_and_drops_what_was_read_at_the_old_one() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    // A measurement that was read at the old keypoint, which the move must not
    // keep: it says nothing about a pixel three across.
    track.observations[1]
        .track
        .as_mut()
        .expect("a track slot")
        .seed_shift_px = Some(0.2);

    let was = track.observations[1].site().expect("a sighting");
    let pixel = [was[0] + 3.0, was[1] - 4.0];
    let (next, report) =
        sight_observation(&track, &edited, 1, pixel).expect("a pixel on the sensor");

    assert!(report.changed);
    assert_eq!(report.observation, 1);
    assert_eq!(report.pixel, pixel);
    assert_eq!(report.was, Some(was));
    assert!((report.moved_px.expect("it moved") - 5.0).abs() < 1e-9);

    let moved = &next.observations[1];
    assert_eq!(moved.site(), Some(pixel));
    assert!(
        moved.pinned,
        "a sighting a person placed is one they ruled on"
    );
    let measurement = moved.track.as_ref().expect("a track slot");
    assert_eq!(measurement.plain_zncc, None);
    assert_eq!(measurement.seed_shift_px, None);
    // The bitmap was this row's render at its old keypoint, so it goes, and
    // with it every score read against it.
    if track
        .track()
        .is_some_and(|p| p.reference == Some(1) && p.bitmap.is_some())
    {
        assert!(next.track().unwrap().bitmap.is_none());
        assert_eq!(
            next.observations[0].track.as_ref().unwrap().plain_zncc,
            None
        );
    }
    // Nothing else moved: the other sighting, its verdict, the patch and the
    // position stand.
    assert_eq!(next.observations[0].site(), track.observations[0].site());
    assert_eq!(next.observations[0].verdict, track.observations[0].verdict);
    assert_eq!(
        next.track().map(|p| p.position),
        track.track().map(|p| p.position)
    );
    assert_eq!(
        next.track().and_then(|p| p.patch_frame.clone()),
        track.track().and_then(|p| p.patch_frame.clone())
    );

    // Put back exactly where it was, nothing changed -- but the pin stands,
    // which is what a hand placement is.
    let (again, report) = sight_observation(&next, &edited, 1, pixel).expect("the same pixel");
    assert!(!report.changed);
    assert!(again.observations[1].pinned);
}

#[test]
fn moving_a_cluster_sighting_moves_its_seed_and_keeps_the_shape_it_is_read_at() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let where_at = scene.project(0, WORLD);
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(0, where_at)).expect("a usable seed");
    let mut track = track_of(&bench, &report.label);
    // A refinement to be dropped, and a refined shape to be kept.
    let refined = [[9.0, 1.0], [-1.0, 9.0]];
    let measurement = track.observations[0].cluster.as_mut().expect("a seed");
    measurement.shape = Some(refined);
    measurement.zncc = Some(0.91);
    measurement.shift_px = Some(0.3);

    let pixel = [where_at[0] + 2.5, where_at[1] + 1.5];
    let (next, report) =
        sight_observation(&track, &edited, 0, pixel).expect("a pixel on the sensor");

    assert!(report.changed);
    let cluster = next.observations[0].cluster.as_ref().expect("a seed");
    assert_eq!(cluster.seed_position, pixel);
    assert_eq!(
        cluster.seed_shape, refined,
        "the shape it is read at is kept"
    );
    assert_eq!(cluster.shape, None);
    assert_eq!(cluster.zncc, None);
    assert_eq!(cluster.shift_px, None);
    assert!(next.observations[0].pinned);
}

/// Exact under a pinhole, and within the lens's own inverse-map tolerance under
/// distortion.
///
/// The resize itself is arithmetic in the patch's plane and has no error of its
/// own; what the second bound admits is the iteration `pixel_to_ray` runs to
/// invert the radial term, which is why the two are run with different
/// tolerances rather than with one loose enough for both.
///
/// The square the dragged photograph shows is the patch slid
/// onto that sighting's keypoint's ray. The exact assertions are about that
/// slid square moved by the step's own displacement; the redrawn outline, read
/// back through the `f32` keypoint the step wrote, is held to a thousandth of a
/// pixel.
#[test]
fn a_resize_from_an_edge_lands_that_edge_under_the_pixel_and_leaves_the_far_one_alone() {
    let scene = Scene::new();
    let pinhole = edited_fixture(&scene, WORLD);
    resize_edge_case(&pinhole, 1e-9);
    resize_edge_case(&distorted(&pinhole), 1e-5);
}

fn resize_edge_case(edited: &EditedReconstruction, tolerance: f64) {
    let (bench, label) = bench_with_point(edited, 0);
    let mut track = unpinned(track_of(&bench, &label));
    oblique(&mut track, 50.0);
    off_centre(&mut track);

    let sighting = track.observations[1].image as usize;
    let (camera, pose) = view(edited, sighting);
    let unanchored = patch_frame_of(&track);
    let before = slid_of(&track, edited, 1);
    // The far edge's midpoint, which the resize promises not to move.
    let far_before = corner_pixel(&before, &camera, &pose, -1.0, 0.0);
    // Aim well outside the outline, along the `+u` edge's own direction.
    let out = corner_pixel(&before, &camera, &pose, 2.3, 0.0);

    let (next, report) =
        resize_patch_to_pixel(&track, edited, Viewpoint::Observation(1), Edge::PlusU, out)
            .expect("a pixel the ray reaches");
    assert!(report.changed);
    assert_eq!(report.observation, Some(1));

    let after = patch_frame_of(&next);
    assert_eq!(
        after.half_extent[0], after.half_extent[1],
        "a patch frame is square, so a resize is one scale"
    );
    // The patch moved along the dragged axis alone, by the amount that holds
    // the far edge: `h' - h`.
    let moved = after.center - unanchored.center;
    assert!(
        (moved - unanchored.u_axis * (report.half - report.was)).norm() < 1e-12,
        "the patch moved by {moved:?} rather than along +u by {}",
        report.half - report.was,
    );

    // The claim, on the exact square the step's own numbers describe: the slid
    // square carried by the same displacement (the slide's move kept with the
    // patch, less its part along the new line of sight), its dragged edge on
    // the pointer. Its far edge stays where it was to within that change of the
    // line of sight, which moves the carried centre by a part of the slide's
    // move along the old line of sight's change.
    let slide = before.center - unanchored.center;
    let moved_centre = unanchored.center + moved;
    let sight = (moved_centre - pose.inverse_translation_origin()).normalize();
    let drawn = OrientedPatch {
        center: moved_centre + slide - sight * slide.dot(&sight),
        half_extent: after.half_extent,
        ..before.clone()
    };
    // Along the dragged axis to `tolerance`, which is all a size can set: the
    // pointer read against the carried square meets its plane at the edge's
    // distance along `+u`. Across it, the change of the line of sight moves
    // the carried square by a few ten-thousandths of a pixel here.
    let dragged = corner_pixel(&drawn, &camera, &pose, 1.0, 0.0);
    let reach = drawn
        .keypoint_plane_offset(&camera, &pose, out)
        .expect("the pointer meets the square's plane")
        .dot(&drawn.u_axis);
    assert!(
        (reach - drawn.half_extent[0]).abs() < tolerance.max(1e-9) * drawn.half_extent[0]
            && (dragged[0] - out[0]).hypot(dragged[1] - out[1]) < 1e-3,
        "the dragged edge should land on {out:?}, it landed on {dragged:?}",
    );
    let far_after = corner_pixel(&drawn, &camera, &pose, -1.0, 0.0);
    assert!(
        (far_after[0] - far_before[0]).abs() < 1e-2 && (far_after[1] - far_before[1]).abs() < 1e-2,
        "the far edge moved from {far_before:?} to {far_after:?}",
    );
    // And on the outline as it is really redrawn, the patch slid onto the
    // keypoint the step wrote: the carried square itself, to the `f32`
    // keypoint's rounding.
    let redrawn = slid_of(&next, edited, 1);
    for s in [1.0, -1.0] {
        let want = corner_pixel(&drawn, &camera, &pose, s, 0.0);
        let got = corner_pixel(&redrawn, &camera, &pose, s, 0.0);
        assert!(
            (got[0] - want[0]).abs() < 1e-3 && (got[1] - want[1]).abs() < 1e-3,
            "the redrawn edge {s} should be at {want:?}, it is at {got:?}",
        );
    }

    // **Every slid point was carried by the centre's displacement in 3D**
    // (`carried_pixels`). And nothing is pinned, because where the patch is
    // says nothing about whether a sighting belongs to it.
    let want = carried_pixels(&track, edited, moved);
    for (k, now) in next.observations.iter().enumerate() {
        let got = now.site().expect("a sighting");
        assert!(
            (got[0] - want[k][0]).abs() < 1e-3 && (got[1] - want[k][1]).abs() < 1e-3,
            "image {} should sight the resized patch at {:?}, it sights {got:?}",
            now.image,
            want[k],
        );
    }
    assert!(next.observations.iter().all(|o| !o.pinned));
    assert_eq!(next.track().and_then(|p| p.bitmap.clone()), None);
}

/// Sliding the patch is exact in the image it was dragged in, in-plane, and
/// felt by every sighting.
///
/// Run under a pinhole and under a distorting lens, because "the dot lands
/// under the pointer" is a claim about the projection: the arithmetic is in the
/// patch's own plane, so the only error there is is the iteration the lens
/// inverts its radial term with.
#[test]
fn sliding_the_patch_lands_the_dot_under_the_pointer_and_moves_every_sighting() {
    let scene = Scene::new();
    let pinhole = edited_fixture(&scene, WORLD);
    translate_case(&pinhole, 1e-9);
    translate_case(&distorted(&pinhole), 1e-5);
}

fn translate_case(edited: &EditedReconstruction, tolerance: f64) {
    let (bench, label) = bench_with_point(edited, 0);
    let mut track = unpinned(track_of(&bench, &label));
    oblique(&mut track, 50.0);
    off_centre(&mut track);
    // A measurement to be dropped, and a pin the slide must not invent.
    track.observations[1]
        .track
        .as_mut()
        .expect("a track slot")
        .blur_matched_zncc = Some(0.9);

    let dragged = 1;
    let image = track.observations[dragged].image as usize;
    let (camera, pose) = view(edited, image);
    let was = patch_frame_of(&track);
    let seen = slid_of(&track, edited, dragged);
    // Aim at a place on the square this photograph shows that is not its
    // centre, so the slide is a real move: the `(0.7, 0.4)` point of the
    // patch slid onto the sighting's keypoint's ray.
    let target = corner_pixel(&seen, &camera, &pose, 0.7, 0.4);

    let (next, report) = translate_patch_to_pixel(
        &track,
        edited,
        Viewpoint::Observation(dragged),
        target,
        None,
    )
    .expect("a pixel the ray reaches");
    assert!(report.changed);
    assert_eq!(report.observation, Some(dragged));
    assert_eq!(report.image, track.observations[dragged].image);
    assert_eq!(report.placed, next.observations.len());

    let patch_frame = patch_frame_of(&next);
    // In-plane only: the normal, the axes and the size are untouched, and the
    // offset lies in the plane it moved across.
    assert!((patch_frame.normal() - was.normal()).norm() < 1e-12);
    assert_eq!(patch_frame.half_extent, was.half_extent);
    assert_eq!(patch_frame.u_axis, was.u_axis);
    assert_eq!(patch_frame.v_axis, was.v_axis);
    let offset = patch_frame.center - was.center;
    assert!(
        offset.dot(&was.normal()).abs() < 1e-12,
        "the patch left its own plane: {offset:?}"
    );
    assert!((report.moved - offset.norm()).abs() < 1e-12);
    assert_eq!(offset, displacement_of(&track, &next));
    assert_eq!(
        next.track().and_then(|p| p.position),
        Some(patch_frame.center)
    );
    assert_eq!(next.track().and_then(|p| p.bitmap.clone()), None);

    // **The dot the drag came through lands under the pointer.** Its slid
    // point was carried onto the pointer's ray.
    let landed = next.observations[dragged].site().expect("a sighting");
    assert!(
        (landed[0] - target[0]).abs() < 1e-3 && (landed[1] - target[1]).abs() < 1e-3,
        "the dot should land on {target:?}, it landed on {landed:?}",
    );
    assert_eq!(report.pixel, landed);
    // Exactly, before the `f32` keypoint slot rounds it: the slid square
    // carried by the move (the slide's move kept with the patch, less its
    // part along the new line of sight) is centred on the pointer.
    let exact = {
        let slide = seen.center - was.center;
        let mut moved = seen.clone();
        moved.center = was.center + offset;
        let sight = (moved.center - pose.inverse_translation_origin()).normalize();
        moved.center += slide - sight * slide.dot(&sight);
        corner_pixel(&moved, &camera, &pose, 0.0, 0.0)
    };
    assert!(
        (exact[0] - target[0]).abs() < tolerance && (exact[1] - target[1]).abs() < tolerance,
        "the carried slid centre should be at {target:?}, it is at {exact:?}",
    );

    // **Every sighting's slid point is carried by the slide in 3D**
    // (`carried_pixels`).
    let want = carried_pixels(&track, edited, offset);
    for (k, now) in next.observations.iter().enumerate() {
        let got = now.site().expect("a sighting");
        assert!(
            (got[0] - want[k][0]).abs() < 1e-3 && (got[1] - want[k][1]).abs() < 1e-3,
            "image {} should sight the slid patch at {:?}, it sights {got:?}",
            now.image,
            want[k],
        );
    }
    for observation in &next.observations {
        assert!(!observation.pinned, "a translation is not a verdict");
        let measurement = observation.track.as_ref().expect("a track slot");
        assert_eq!(measurement.plain_zncc, None);
        assert_eq!(measurement.reason, None);
    }

    // A slide to where the dragged sighting already sits changes nothing.
    let (again, report) =
        translate_patch_to_pixel(&next, edited, Viewpoint::Observation(dragged), landed, None)
            .expect("the same place");
    assert!(report.moved < 1e-3, "a slide to where it is moved it");
    let _ = again;

    // And it is the track stage's step.
    let where_at = scene_pixel(edited);
    let (bench, made) =
        create_cluster(&Bench::new(), &pixel_seed(0, where_at)).expect("a usable seed");
    assert!(matches!(
        translate_patch_to_pixel(
            &track_of(&bench, &made.label),
            edited,
            Viewpoint::Observation(0),
            where_at,
            None
        ),
        Err(TrackEditError::WrongStage { .. })
    ));
}

/// A pixel named in an image rather than through an observation is read
/// against the patch **as it stands**: the slide lands the patch's own centre
/// under the pointer and the resize puts the patch's own edge there, whatever
/// the image's keypoint says. A cluster has no such square and refuses it.
#[test]
fn a_pixel_named_in_an_image_reads_the_patch_as_it_stands() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let image = track.observations[1].image;
    let (camera, pose) = view(&edited, image as usize);
    // Move this image's keypoint off the centre's projection, so a reading
    // anchored on it would be told apart from one of the patch itself.
    let patch = track
        .track()
        .and_then(|payload| payload.patch_frame.clone())
        .expect("a patch frame");
    let off = corner_pixel(&patch, &camera, &pose, 0.3, -0.2);
    let (track, _) = sight_observation(&track, &edited, 1, off).expect("a usable pixel");

    let target = corner_pixel(&patch, &camera, &pose, 0.7, 0.4);
    let (slid, report) =
        translate_patch_to_pixel(&track, &edited, Viewpoint::Image(image), target, None)
            .expect("a pixel the ray reaches");
    assert!(report.changed);
    assert_eq!(report.observation, None);
    assert_eq!(report.image, image);
    assert_eq!(report.pixel, target);
    let moved = slid
        .track()
        .and_then(|payload| payload.patch_frame.clone())
        .expect("a patch frame");
    let centre = corner_pixel(&moved, &camera, &pose, 0.0, 0.0);
    assert!(
        (centre[0] - target[0]).abs() < 1e-9 && (centre[1] - target[1]).abs() < 1e-9,
        "the patch's centre should land on {target:?}, it landed on {centre:?}",
    );

    let edge = corner_pixel(&patch, &camera, &pose, 2.0, 0.0);
    let far = corner_pixel(&patch, &camera, &pose, -1.0, 0.0);
    let (resized, report) =
        resize_patch_to_pixel(&track, &edited, Viewpoint::Image(image), Edge::PlusU, edge)
            .expect("a pixel the ray reaches");
    assert_eq!(report.observation, None);
    assert_eq!(report.image, Some(image));
    let grown = resized
        .track()
        .and_then(|payload| payload.patch_frame.clone())
        .expect("a patch frame");
    let landed = corner_pixel(&grown, &camera, &pose, 1.0, 0.0);
    let held = corner_pixel(&grown, &camera, &pose, -1.0, 0.0);
    assert!(
        (landed[0] - edge[0]).abs() < 1e-9 && (landed[1] - edge[1]).abs() < 1e-9,
        "the dragged edge should land on {edge:?}, it landed on {landed:?}",
    );
    assert!(
        (held[0] - far[0]).abs() < 1e-9 && (held[1] - far[1]).abs() < 1e-9,
        "the far edge moved from {far:?} to {held:?}",
    );

    assert!(matches!(
        translate_patch_to_pixel(&track, &edited, Viewpoint::Image(u32::MAX), target, None),
        Err(TrackEditError::NoSuchImage { .. })
    ));
    let where_at = scene_pixel(&edited);
    let (bench, made) =
        create_cluster(&Bench::new(), &pixel_seed(0, where_at)).expect("a usable seed");
    assert!(matches!(
        resize_patch_to_pixel(
            &track_of(&bench, &made.label),
            &edited,
            Viewpoint::Image(0),
            Edge::PlusU,
            where_at,
        ),
        Err(TrackEditError::WrongStage { .. })
    ));
}

/// How far the patch moved between two versions of a track.
fn displacement_of(before: &EditableTrack, after: &EditableTrack) -> Vector3<f64> {
    let centre = |track: &EditableTrack| {
        track
            .track()
            .and_then(|payload| payload.patch_frame.as_ref())
            .expect("a patch frame")
            .center
    };
    centre(after) - centre(before)
}

/// Somewhere on the sensor of image 0, for a step that has to be refused rather
/// than measured.
fn scene_pixel(edited: &EditedReconstruction) -> [f64; 2] {
    let camera = &edited.base.image_set.cameras[0];
    [camera.width as f64 / 2.0, camera.height as f64 / 2.0]
}

#[test]
fn a_resize_from_an_edge_holds_the_far_edge_of_a_direction_patch_too() {
    let scene = Scene::new();
    let edited = distorted(&edited_fixture(&scene, WORLD));
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);

    // A bearing rather than a position: the centre is a unit direction, the
    // corners are directions too, and the arithmetic has to renormalize without
    // moving any of them.
    let sighting = track.observations[0].image as usize;
    let (camera, pose) = view(&edited, sighting);
    {
        let payload = match &mut track.stage {
            Stage::Track(payload) => payload,
            Stage::Cluster(_) => unreachable!("a track from a point is at the track stage"),
        };
        let patch_frame = payload.patch_frame.as_mut().expect("a stored patch");
        let direction = patch_frame.center.coords.normalize();
        *patch_frame = OrientedPatch::from_infinity_direction(
            Point3::from(direction),
            Vector3::new(0.0, 1.0, 0.0),
            [0.02, 0.02],
        );
        payload.position = None;
    }
    // The keypoint has to be the bearing's own projection for the outline to be
    // the patch frame; put it there.
    let centre = corner_pixel(
        track
            .track()
            .and_then(|p| p.patch_frame.as_ref())
            .expect("a patch frame"),
        &camera,
        &pose,
        0.0,
        0.0,
    );
    track.observations[0]
        .track
        .as_mut()
        .expect("a track slot")
        .keypoint = Some([centre[0] as f32, centre[1] as f32]);

    let before = outline_of(&track, &edited, 0);
    let far_before = corner_pixel(&before, &camera, &pose, 0.0, -1.0);
    let out = corner_pixel(&before, &camera, &pose, 0.0, 1.8);

    let (next, _) =
        resize_patch_to_pixel(&track, &edited, Viewpoint::Observation(0), Edge::PlusV, out)
            .expect("a pixel the ray reaches");
    let after = next
        .track()
        .and_then(|p| p.patch_frame.clone())
        .expect("a patch frame");
    assert_eq!(after.w, 0.0, "a bearing stays a bearing");
    assert!(
        (after.center.coords.norm() - 1.0).abs() < 1e-12,
        "a bearing's centre is a unit direction"
    );
    assert_eq!(after.half_extent[0], after.half_extent[1]);
    let dragged = corner_pixel(&after, &camera, &pose, 0.0, 1.0);
    assert!(
        (dragged[0] - out[0]).abs() < 1e-6 && (dragged[1] - out[1]).abs() < 1e-6,
        "the dragged edge should land on {out:?}, it landed on {dragged:?}",
    );
    let far_after = corner_pixel(&after, &camera, &pose, 0.0, -1.0);
    assert!(
        (far_after[0] - far_before[0]).abs() < 1e-6 && (far_after[1] - far_before[1]).abs() < 1e-6,
        "the far edge moved from {far_before:?} to {far_after:?}",
    );
}

// ---- The scene-unit forms the 3D viewer names -----------------------------

/// The same track with its patch turned into a bearing along its own
/// direction, and every sighting's keypoint put back on the bearing's own
/// projection so the outline is the patch frame.
///
/// What the three handles of a track at infinity are driven against: the centre
/// is a unit direction, the corners are directions too, and every step has to
/// renormalize without moving any of them.
fn as_bearing(track: &EditableTrack, edited: &EditedReconstruction) -> EditableTrack {
    let mut track = track.clone();
    {
        let payload = match &mut track.stage {
            Stage::Track(payload) => payload,
            Stage::Cluster(_) => unreachable!("a track from a point is at the track stage"),
        };
        let patch_frame = payload.patch_frame.as_mut().expect("a stored patch");
        let direction = patch_frame.center.coords.normalize();
        *patch_frame = OrientedPatch::from_infinity_direction(
            Point3::from(direction),
            Vector3::new(0.0, 1.0, 0.0),
            [0.02, 0.02],
        );
        payload.position = None;
    }
    let patch_frame = patch_frame_of(&track);
    for observation in &mut track.observations {
        let (camera, pose) = view(edited, observation.image as usize);
        let centre = corner_pixel(&patch_frame, &camera, &pose, 0.0, 0.0);
        observation.track.as_mut().expect("a track slot").keypoint =
            Some([centre[0] as f32, centre[1] as f32]);
    }
    track
}

/// A `by` with no normal part moves the centre by exactly that much along `u`
/// and `v`, keeps the plane it is in, and carries every sighting with it.
#[test]
fn a_translation_across_the_plane_moves_the_centre_and_every_sighting() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = unpinned(track_of(&bench, &label));
    let was = patch_frame_of(&track);
    let offsets = projection_offsets(&track, &edited);

    // Tangential alone: `by` is read on the patch's own orthonormal axes, so
    // this is the whole of the displacement.
    let wanted = was.u_axis * 0.05 + was.v_axis * (-0.03);

    let (next, report) = translate_patch(&track, &edited, Vector3::new(0.05, -0.03, 0.0), None)
        .expect("a finite displacement");
    assert!(report.changed);
    let patch_frame = patch_frame_of(&next);
    assert_eq!(patch_frame.u_axis, was.u_axis);
    assert_eq!(patch_frame.v_axis, was.v_axis);
    assert_eq!(patch_frame.half_extent, was.half_extent);
    let moved = patch_frame.center - was.center;
    assert!(
        (moved - wanted).norm() < 1e-12,
        "the centre should have moved by the in-plane part alone, it moved by {moved:?}",
    );
    assert!((report.moved - wanted.norm()).abs() < 1e-12);
    assert_eq!(report.center, patch_frame.center);
    assert_eq!(report.placed, next.observations.len());
    assert_eq!(
        next.track().and_then(|p| p.position),
        Some(patch_frame.center)
    );
    assert_eq!(next.track().and_then(|p| p.bitmap.clone()), None);
    // Every keypoint was the centre's exact projection, so its slid point is
    // the centre, carried with it: each is still the centre's projection, and
    // none of them was ruled on.
    for (offset, now) in offsets.iter().zip(projection_offsets(&next, &edited)) {
        assert!(
            (now[0] - offset[0]).abs() < 1e-3 && (now[1] - offset[1]).abs() < 1e-3,
            "a slide scrambled a sighting's offset: {offset:?} became {now:?}",
        );
    }
    assert!(next.observations.iter().all(|o| !o.pinned));

    // A displacement of nothing is not a move.
    let (again, report) =
        translate_patch(&next, &edited, Vector3::zeros(), None).expect("no displacement at all");
    assert!(!report.changed);
    assert_eq!(patch_frame_of(&again).center, patch_frame.center);
}

/// **A mixed `by` is allowed rather than refused.** The carry takes an arbitrary
/// displacement, so one call can move the centre across the plane *and* along
/// the normal, and the answer is the sum of the two -- which is what makes the
/// slide and the offset one step rather than two that would have to name each
/// other.
#[test]
fn a_translation_with_both_parts_moves_the_centre_by_their_sum() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let was = patch_frame_of(&track);
    let by = Vector3::new(0.05, -0.03, 0.02);

    let (mixed, report) =
        translate_patch(&track, &edited, by, None).expect("a finite displacement");
    assert!(report.changed);
    assert_eq!(report.by, by);
    let wanted = was.u_axis * by.x + was.v_axis * by.y + was.normal() * by.z;
    let moved = patch_frame_of(&mixed).center - was.center;
    assert!(
        (moved - wanted).norm() < 1e-12,
        "a mixed displacement should move the centre by the sum of its parts, it moved by {moved:?}",
    );
    assert!((report.moved - by.norm()).abs() < 1e-12);

    // And the same two parts taken one at a time land the patch in the same
    // place, which is what says the step is one addition and not two rules.
    let (across, _) = translate_patch(&track, &edited, Vector3::new(by.x, by.y, 0.0), None)
        .expect("a finite displacement");
    let (both, _) = translate_patch(&across, &edited, Vector3::new(0.0, 0.0, by.z), None)
        .expect("a finite displacement");
    assert!((patch_frame_of(&both).center - patch_frame_of(&mixed).center).norm() < 1e-12);
    // The axes do not turn, so the second call reads the same `n` the first did.
    assert_eq!(patch_frame_of(&both).u_axis, was.u_axis);
    assert_eq!(patch_frame_of(&both).v_axis, was.v_axis);
}

/// A move that carries a sighting off its photograph turns it out and lifts
/// its pin, keeping the keypoint so the row still says where the patch went;
/// a sighting the move leaves on its photograph keeps its verdict and its pin.
#[test]
fn a_move_that_carries_a_sighting_off_its_photograph_turns_it_out_and_unpins_it() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    assert!(track
        .observations
        .iter()
        .all(|o| o.pinned && o.verdict == Verdict::In));

    let mut went_off = 0;
    let mut stayed_on = 0;
    for step in [0.05, 0.2, 0.5, 1.0, 2.0, 5.0] {
        let (next, _) =
            translate_patch(&track, &edited, Vector3::new(step, 0.0, 0.0), None).expect("a move");
        for (was, now) in track.observations.iter().zip(&next.observations) {
            let (camera, _) = view(&edited, now.image as usize);
            let on = now
                .track
                .as_ref()
                .and_then(|m| m.keypoint)
                .is_some_and(|k| {
                    let [x, y] = [f64::from(k[0]), f64::from(k[1])];
                    x >= 0.0 && y >= 0.0 && x < camera.width as f64 && y < camera.height as f64
                });
            if on {
                stayed_on += 1;
                assert_eq!((now.verdict, now.pinned), (was.verdict, was.pinned));
            } else {
                went_off += 1;
                assert_eq!((now.verdict, now.pinned), (Verdict::Out, false), "{now:?}");
            }
        }
    }
    assert!(
        went_off > 0 && stayed_on > 0,
        "{went_off} off, {stayed_on} on"
    );
}

/// A spin, a tilt and a resize about the centre move no keypoint, so they leave
/// every row's verdict and pin as they were -- even an `in` a person pinned on
/// a sighting whose keypoint is already off its photograph, and even an
/// observation whose image the reconstruction cannot name, which keeps its
/// keypoint rather than losing it to `NoProjection`.
#[test]
fn a_step_that_moves_no_keypoint_keeps_a_pinned_in_row_off_its_photograph() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    let was = patch_frame_of(&track);

    let off = [-40.0_f32, -25.0];
    track.observations[0]
        .track
        .as_mut()
        .expect("a track slot")
        .keypoint = Some(off);
    assert!(track.observations[0].pinned);
    assert_eq!(track.observations[0].verdict, Verdict::In);

    let (sin, cos) = 10.0_f64.to_radians().sin_cos();
    let steps: [(&str, EditableTrack); 3] = [
        (
            "spin",
            spin_patch(&track, &edited, 0.4).expect("an angle").0,
        ),
        (
            "tilt",
            tilt_patch(&track, &edited, was.normal() * cos - was.u_axis * sin)
                .expect("a direction")
                .0,
        ),
        (
            "resize",
            resize_patch(&track, &edited, was.half_extent[0] * 1.5, None)
                .expect("a size")
                .0,
        ),
    ];
    for (name, next) in steps {
        for (before, now) in track.observations.iter().zip(&next.observations) {
            assert_eq!(
                (now.verdict, now.pinned),
                (before.verdict, before.pinned),
                "the {name} changed a row it did not move: {now:?}",
            );
            assert_eq!(
                now.track.as_ref().and_then(|m| m.keypoint),
                before.track.as_ref().and_then(|m| m.keypoint),
                "the {name} moved a keypoint",
            );
        }
    }

    // An image index the reconstruction has no row for: a still centre does
    // not read the image, so the keypoint stays and nothing changes.
    let mut unnamed = track.clone();
    unnamed.observations[1].image = u32::MAX;
    let kept = unnamed.observations[1]
        .track
        .as_ref()
        .and_then(|m| m.keypoint);
    assert!(kept.is_some());
    let (spun, _) = spin_patch(&unnamed, &edited, 0.4).expect("an angle");
    let (resized, _) =
        resize_patch(&unnamed, &edited, was.half_extent[0] * 1.5, None).expect("a size");
    for (name, next) in [("spin", spun), ("resize", resized)] {
        let row = &next.observations[1];
        let measurement = row.track.as_ref().expect("a track slot");
        assert_eq!(
            measurement.keypoint, kept,
            "the {name} dropped the keypoint"
        );
        assert_eq!(measurement.reason, None);
        assert_eq!((row.verdict, row.pinned), (Verdict::In, true), "{name}");
    }
}

/// A translate that carries a pinned `in` keypoint from on its photograph to
/// off it turns that row `out` and lifts its pin.
#[test]
fn a_translate_that_carries_a_keypoint_off_its_photograph_turns_it_out() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    let was = patch_frame_of(&track);

    // How far image 0 sees the centre move under this translate.
    let by = Vector3::new(0.2, 0.0, 0.0);
    let moved_to = was.center + was.u_axis * by.x;
    let (camera, pose) = view(&edited, track.observations[0].image as usize);
    let from = camera
        .project_homogeneous(&pose, was.center.coords, was.w)
        .expect("the centre projects");
    let to = camera
        .project_homogeneous(&pose, moved_to.coords, was.w)
        .expect("the moved centre projects");
    let dx = to[0] - from[0];
    assert!(dx.abs() > 2.0 && dx.abs() < f64::from(camera.width), "{dx}");
    // A keypoint on the photograph that the move's shift carries past the
    // edge it moves toward.
    let x = if dx < 0.0 {
        -dx / 2.0
    } else {
        f64::from(camera.width) - dx / 2.0
    };
    let y = f64::from(camera.height) / 2.0;
    track.observations[0]
        .track
        .as_mut()
        .expect("a track slot")
        .keypoint = Some([x as f32, y as f32]);
    assert_eq!(
        (track.observations[0].verdict, track.observations[0].pinned),
        (Verdict::In, true)
    );

    let (next, _) = translate_patch(&track, &edited, by, None).expect("a move");
    let row = &next.observations[0];
    let k = row
        .track
        .as_ref()
        .and_then(|m| m.keypoint)
        .expect("the keypoint is kept");
    assert!(
        f64::from(k[0]) < 0.0 || f64::from(k[0]) >= f64::from(camera.width),
        "{k:?}"
    );
    assert_eq!((row.verdict, row.pinned), (Verdict::Out, false));
}

/// **One implementation of each edit.** The pixel form is the unprojection in
/// front of the step itself, so a pointer and the displacement it names have to
/// leave the patch in the same position -- the pixel form acting on the outline
/// drawn at one sighting, and the step on the patch itself.
#[test]
fn a_pixel_gesture_is_the_step_the_pointer_named() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let patch_frame = patch_frame_of(&track);

    let dragged = 1;
    let (camera, pose) = view(&edited, track.observations[dragged].image as usize);
    let outline = outline_of(&track, &edited, dragged);
    let target = corner_pixel(&outline, &camera, &pose, 0.7, 0.4);
    // The displacement that pixel names, read from the outline's centre and
    // carried to the patch's: the one reduction both steps make.
    let offset = outline
        .keypoint_plane_offset(&camera, &pose, target)
        .expect("the fixture's ray meets the plane");
    let by = Vector3::new(
        offset.dot(&patch_frame.u_axis),
        offset.dot(&patch_frame.v_axis),
        0.0,
    );

    let (by_pixel, _) = translate_patch_to_pixel(
        &track,
        &edited,
        Viewpoint::Observation(dragged),
        target,
        None,
    )
    .expect("a usable drag");
    let (by_axes, _) = translate_patch(&track, &edited, by, None).expect("a finite displacement");
    assert!(
        (patch_frame_of(&by_pixel).center - patch_frame_of(&by_axes).center).norm() < 1e-12,
        "the pixel and the displacement it names slid the patch to two different centres",
    );

    let edge = corner_pixel(&outline, &camera, &pose, 2.3, 0.0);
    let offset = outline
        .keypoint_plane_offset(&camera, &pose, edge)
        .expect("the fixture's ray meets the plane");
    let half_length = (offset.dot(&patch_frame.u_axis) + patch_frame.half_extent[0]) / 2.0;
    let (by_pixel, pixel_report) = resize_patch_to_pixel(
        &track,
        &edited,
        Viewpoint::Observation(dragged),
        Edge::PlusU,
        edge,
    )
    .expect("a usable drag");
    let (by_length, length_report) =
        resize_patch(&track, &edited, half_length, Some(Edge::PlusU)).expect("a usable length");
    assert!((pixel_report.half - length_report.half).abs() < 1e-12);
    assert!(
        (patch_frame_of(&by_pixel).center - patch_frame_of(&by_length).center).norm() < 1e-12,
        "the pixel and the length it names resized the patch about two different centres",
    );
    // The gesture's report says which sighting it was named in; the length's has
    // no photograph to name.
    assert_eq!(pixel_report.observation, Some(dragged));
    assert_eq!(length_report.observation, None);
    assert_eq!(length_report.pixel, None);
}

/// `moved_edge` is what tells the two forms of the one resize apart: `Some(e)`
/// holds the far edge, so the centre moves by `h' - h` along that axis and every
/// sighting is carried with it, while `None` holds the centre and touches no
/// sighting at all.
#[test]
fn a_resize_holds_the_far_edge_with_an_edge_named_and_the_centre_without_one() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = unpinned(track_of(&bench, &label));
    let was = patch_frame_of(&track);
    let far_before = was.to_world(-1.0, 0.0);
    let sightings_before = sightings_of(&track);
    // Two and a bit half-lengths out along `+u`: the half-length that puts the
    // dragged edge there with the far one held is `(2.3 + 1) / 2` of it.
    let half_length = (2.3 + 1.0) / 2.0 * was.half_extent[0];

    let (next, report) =
        resize_patch(&track, &edited, half_length, Some(Edge::PlusU)).expect("a usable length");
    assert!(report.changed);
    assert_eq!(report.observation, None);
    assert_eq!(report.image, None);
    let after = patch_frame_of(&next);
    assert_eq!(
        after.half_extent[0], after.half_extent[1],
        "a patch is square, so a resize is one scale"
    );
    assert!((report.half - half_length).abs() < 1e-12);
    let moved = after.center - was.center;
    assert!((moved - was.u_axis * (report.half - report.was)).norm() < 1e-12);
    assert!(
        (after.to_world(1.0, 0.0) - (was.center + was.u_axis * (2.3 * was.half_extent[0]))).norm()
            < 1e-12,
        "the dragged edge did not land on the length it was given",
    );
    assert!(
        (after.to_world(-1.0, 0.0) - far_before).norm() < 1e-12,
        "the far edge moved",
    );
    assert_eq!(next.track().and_then(|p| p.bitmap.clone()), None);
    assert!(next.observations.iter().all(|o| !o.pinned));
    // The centre moved, so every sighting was carried with it.
    assert!(
        sightings_of(&next) != sightings_before,
        "an edge resize moves the centre, so the sightings follow it",
    );

    // The centred form: the same size, no edge named, and no sighting touched.
    let (centred, report) = resize_patch(&track, &edited, half_length, None).expect("a size");
    assert!(report.changed);
    let after = patch_frame_of(&centred);
    assert_eq!(after.center, was.center, "the centre is held");
    assert_eq!(after.half_extent, [half_length, half_length]);
    assert_eq!(
        sightings_of(&centred),
        sightings_before,
        "a resize about the centre moves no point of the plane, so no keypoint moves",
    );
    assert!(centred.observations.iter().all(|o| !o.pinned));

    // The size it already has is not a resize, whichever form asks.
    let (_, report) = resize_patch(&next, &edited, report.half, Some(Edge::PlusU))
        .expect("the edge's own length");
    assert!(!report.changed);
    let (_, report) = resize_patch(&centred, &edited, half_length, None).expect("its own size");
    assert!(!report.changed);
}

/// Every observation's keypoint, for a test that asks whether a step moved any
/// of them.
fn sightings_of(track: &EditableTrack) -> Vec<Option<[f32; 2]>> {
    track
        .observations
        .iter()
        .map(|observation| observation.track.as_ref().and_then(|m| m.keypoint))
        .collect()
}

/// A bearing's centre is a unit direction and its half-extents are stated
/// against one, so a tangential translation and an edge resize both renormalize
/// and the corners stay the directions they were. The **normal** part of a
/// translation is the one thing a bearing refuses, its normal being its own
/// bearing.
#[test]
fn a_bearing_takes_a_tangential_translation_and_refuses_a_normal_one() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = as_bearing(&track_of(&bench, &label), &edited);
    let was = patch_frame_of(&track);
    let (camera, pose) = view(&edited, track.observations[0].image as usize);

    // The slide: a tangential displacement, which the step takes back onto the
    // sphere.
    let along = 0.7 * was.half_extent[0];
    let point = was.center + was.u_axis * along;
    let (slid, report) = translate_patch(&track, &edited, Vector3::new(along, 0.0, 0.0), None)
        .expect("a tangent step");
    assert!(report.changed);
    let patch_frame = patch_frame_of(&slid);
    assert_eq!(patch_frame.w, 0.0, "a bearing stays a bearing");
    assert!((patch_frame.center.coords.norm() - 1.0).abs() < 1e-12);
    assert!(
        (patch_frame.center.coords.normalize() - point.coords.normalize()).norm() < 1e-12,
        "the bearing did not move onto the tangent place that was named",
    );

    // The normal part is the refusal, and it is the part that earns it: the same
    // call with a zero `z` is the one above.
    assert!(matches!(
        translate_patch(&track, &edited, Vector3::new(along, 0.0, 0.01), None),
        Err(TrackEditError::AtInfinity)
    ));
    assert!(matches!(
        translate_patch(&track, &edited, Vector3::new(0.0, 0.0, 0.01), None),
        Err(TrackEditError::AtInfinity)
    ));

    // The resize: the far edge is held on the sky too, which is what the
    // renormalization has to leave alone.
    let far_before = corner_pixel(&was, &camera, &pose, -1.0, 0.0);
    let (bigger, report) = resize_patch(
        &track,
        &edited,
        (1.8 + 1.0) / 2.0 * was.half_extent[0],
        Some(Edge::PlusU),
    )
    .expect("a tangent length");
    assert!(report.changed);
    let patch_frame = patch_frame_of(&bigger);
    assert_eq!(patch_frame.w, 0.0);
    assert!((patch_frame.center.coords.norm() - 1.0).abs() < 1e-12);
    assert_eq!(patch_frame.half_extent[0], patch_frame.half_extent[1]);
    let far_after = corner_pixel(&patch_frame, &camera, &pose, -1.0, 0.0);
    assert!(
        (far_after[0] - far_before[0]).abs() < 1e-6 && (far_after[1] - far_before[1]).abs() < 1e-6,
        "the far edge moved from {far_before:?} to {far_after:?}",
    );
    let dragged = corner_pixel(&patch_frame, &camera, &pose, 1.0, 0.0);
    let wanted = corner_pixel(&was, &camera, &pose, 1.8, 0.0);
    assert!(
        (dragged[0] - wanted[0]).abs() < 1e-6 && (dragged[1] - wanted[1]).abs() < 1e-6,
        "the dragged edge should land on {wanted:?}, it landed on {dragged:?}",
    );
}

/// The two refusals a scene-unit step can earn: a number that is not one, and a
/// track with no world geometry to state a displacement or a length against.
#[test]
fn a_displacement_that_is_not_one_and_a_cluster_are_both_refused() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let nowhere = Vector3::new(0.0, f64::NAN, 0.0);

    assert!(matches!(
        translate_patch(&track, &edited, nowhere, None),
        Err(TrackEditError::BadDisplacement(_))
    ));
    assert!(matches!(
        resize_patch(&track, &edited, f64::NAN, Some(Edge::PlusU)),
        Err(TrackEditError::BadSize(_))
    ));
    assert!(matches!(
        resize_patch(&track, &edited, 0.0, None),
        Err(TrackEditError::BadSize(_))
    ));

    let (bench, made) =
        create_cluster(&Bench::new(), &pixel_seed(0, scene_pixel(&edited))).expect("a usable seed");
    let cluster = track_of(&bench, &made.label);
    let somewhere = Vector3::new(0.01, 0.0, 0.0);
    assert!(matches!(
        translate_patch(&cluster, &edited, somewhere, None),
        Err(TrackEditError::WrongStage { .. })
    ));
    assert!(matches!(
        resize_patch(&cluster, &edited, 0.01, Some(Edge::PlusU)),
        Err(TrackEditError::WrongStage { .. })
    ));
    assert!(matches!(
        resize_patch(&cluster, &edited, 0.01, None),
        Err(TrackEditError::WrongStage { .. })
    ));
}

/// Where each observation's photograph sees the centre of `patch_frame`, in that
/// image's pixels: the projection every keypoint is moved with.
fn centre_pixels(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    patch_frame: &OrientedPatch,
) -> Vec<[f64; 2]> {
    track
        .observations
        .iter()
        .map(|observation| {
            let (camera, pose) = view(edited, observation.image as usize);
            corner_pixel(patch_frame, &camera, &pose, 0.0, 0.0)
        })
        .collect()
}

/// The one edit no photograph can name: the patch's depth. The centre travels
/// the distance asked for along the outward normal, and each sighting's slid
/// point travels with it: on a patch seen at a slant, with every keypoint a few
/// pixels off the centre's projection, each keypoint comes back as
/// `P_i(q_i')` (`carried_pixels`), which is not the 2D rule `k + P_i(c + d) - P_i(c)`.
#[test]
fn a_translation_along_the_normal_carries_each_slid_point_in_3d() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = unpinned(track_of(&bench, &label));
    // A measurement read over the square where it stood, which the move must
    // not keep: it says nothing about a patch a third of a unit away.
    track.observations[0]
        .track
        .as_mut()
        .expect("a track slot")
        .blur_matched_zncc = Some(0.91);
    assert!(
        track.track().and_then(|p| p.bitmap.as_ref()).is_some(),
        "the column fixture should carry a patch bitmap to drop"
    );
    oblique(&mut track, 55.0);
    off_centre(&mut track);
    let was = patch_frame_of(&track);
    let from = centre_pixels(&track, &edited, &was);
    let carried = carried_pixels(&track, &edited, was.normal() * -0.37);

    let distance = -0.37;
    let (next, report) = translate_patch(&track, &edited, Vector3::new(0.0, 0.0, distance), None)
        .expect("a finite displacement");
    assert!(report.changed);
    assert_eq!(report.by.z, distance);
    assert_eq!(report.placed, next.observations.len());

    // The patch frame moved along its normal and nowhere else, and nothing about its
    // shape or its orientation moved at all.
    let patch_frame = patch_frame_of(&next);
    assert_eq!(patch_frame.u_axis, was.u_axis);
    assert_eq!(patch_frame.v_axis, was.v_axis);
    assert_eq!(patch_frame.half_extent, was.half_extent);
    let moved = patch_frame.center - was.center;
    assert!(
        (moved - was.normal() * distance).norm() < 1e-12,
        "the centre should have moved {distance} along the normal, it moved by {moved:?}",
    );
    assert_eq!(report.center, patch_frame.center);
    assert_eq!(
        next.track().and_then(|p| p.position),
        Some(patch_frame.center)
    );
    assert_eq!(next.track().and_then(|p| p.bitmap.clone()), None);

    // Every keypoint is its slid point carried by the displacement,
    // `P_i(q_i')` (`carried_pixels`), worked out from the track before the step. The 2D rule,
    // the keypoint moved by its photograph's displacement of the centre's
    // projection, is a different pixel on this oblique patch: by more than a
    // tenth of a pixel in some photograph.
    let to = centre_pixels(&next, &edited, &patch_frame);
    let mut largest_parting: f64 = 0.0;
    for (k, (before, after)) in track
        .observations
        .iter()
        .zip(&next.observations)
        .enumerate()
    {
        let want = carried[k];
        let got = after.site().expect("a sighting");
        assert!(
            (got[0] - want[0]).abs() < 1e-3 && (got[1] - want[1]).abs() < 1e-3,
            "image {} should sight the moved patch at {want:?}, it sights {got:?}",
            after.image,
        );
        let site = before.site().expect("a sighting");
        let in_2d = [
            site[0] + to[k][0] - from[k][0],
            site[1] + to[k][1] - from[k][1],
        ];
        largest_parting = largest_parting.max((got[0] - in_2d[0]).hypot(got[1] - in_2d[1]));
        assert!(!after.pinned, "an offset is not a verdict");
        let measurement = after.track.as_ref().expect("a track slot");
        assert_eq!(measurement.plain_zncc, None);
        assert_eq!(measurement.reason, None);
    }

    assert!(
        largest_parting > 0.1,
        "the 3D carry and the 2D rule agree to {largest_parting} px, so this fixture \
         does not tell them apart",
    );

    // **The sightings moved by different amounts**, which is the whole of the
    // gesture: the spread is the parallax the old depth was wrong by, and a
    // slide would have moved them all alike.
    let shifts: Vec<f64> = track
        .observations
        .iter()
        .zip(&next.observations)
        .map(|(before, after)| {
            let (was, now) = (
                before.site().expect("a sighting"),
                after.site().expect("a sighting"),
            );
            (now[0] - was[0]).hypot(now[1] - was[1])
        })
        .collect();
    assert!(
        shifts
            .windows(2)
            .any(|pair| (pair[0] - pair[1]).abs() > 1e-3),
        "every sighting moved by the same amount: {shifts:?}",
    );

    // An offset inside the patch's own tolerance is not an offset.
    let (again, report) = translate_patch(
        &next,
        &edited,
        Vector3::new(0.0, 0.0, patch_frame.half_extent[0] * 1e-9),
        None,
    )
    .expect("a finite displacement");
    assert!(!report.changed);
    assert_eq!(report.center, patch_frame.center);
    assert_eq!(report.placed, 0);
    assert_eq!(patch_frame_of(&again).center, patch_frame.center);
}

/// A patch pushed past the cameras is in none of the photographs, and every
/// sighting says so rather than keeping the keypoint it had where the patch was.
#[test]
fn a_translation_that_takes_the_patch_out_of_every_photograph_leaves_no_keypoint() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = unpinned(track_of(&bench, &label));

    // The outward normal faces the cameras, which stand a plane's depth in
    // front of the patch, so this offset takes it out behind them.
    let (next, report) =
        translate_patch(&track, &edited, Vector3::new(0.0, 0.0, WORLD.z + 1.0), None)
            .expect("a finite displacement");
    assert!(report.changed);
    assert_eq!(report.placed, 0, "nothing should still hold the patch");
    for observation in &next.observations {
        let measurement = observation.track.as_ref().expect("a track slot");
        assert_eq!(measurement.keypoint, None);
        assert_eq!(measurement.reason, Some(Unmeasured::NoProjection));
        assert!(!observation.pinned);
    }
}

/// The refusals a displacement along the normal earns: one that is not a
/// number, and a track at infinity, whose normal is its own bearing and so has
/// no line to move along.
#[test]
fn a_translation_refuses_a_displacement_that_is_not_one_and_a_bearing_along_its_normal() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    for distance in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            translate_patch(&track, &edited, Vector3::new(0.0, 0.0, distance), None),
            Err(TrackEditError::BadDisplacement(_))
        ));
    }
    // Finite components whose length is not: the move would carry the patch
    // past every distance the bench measures. The refusal stays short.
    let Err(error) = translate_patch(&track, &edited, Vector3::new(1e300, 0.0, 0.0), None) else {
        panic!("a displacement of 1e300 was taken");
    };
    assert!(matches!(error, TrackEditError::BadDisplacement(_)));
    assert_eq!(error.to_string(), "(1e300, 0, 0) is not a displacement");
    assert!(matches!(
        translate_patch(
            &as_bearing(&track, &edited),
            &edited,
            Vector3::new(0.0, 0.0, 0.01),
            None
        ),
        Err(TrackEditError::AtInfinity)
    ));

    let (bench, made) =
        create_cluster(&Bench::new(), &pixel_seed(0, scene_pixel(&edited))).expect("a usable seed");
    assert!(matches!(
        translate_patch(
            &track_of(&bench, &made.label),
            &edited,
            Vector3::new(0.0, 0.0, 0.01),
            None
        ),
        Err(TrackEditError::WrongStage { .. })
    ));
}

/// The unit vector from `at` to image `image`'s camera centre, which is the
/// line of sight [`MAX_TILT_DEG`] is measured from.
fn line_of_sight(edited: &EditedReconstruction, image: usize, at: Point3<f64>) -> Vector3<f64> {
    let (_, pose) = view(edited, image);
    (pose.inverse_translation_origin() - at).normalize()
}

/// The angle between two unit vectors, in degrees.
fn between(a: Vector3<f64>, b: Vector3<f64>) -> f64 {
    a.dot(&b).clamp(-1.0, 1.0).acos().to_degrees()
}

/// The same track with its patch turned by hand to face `normal`, every
/// sighting left where it is.
///
/// What a tilt is driven from when the **starting** direction is the claim:
/// `tilt_patch` will not put a normal past an observation's cap, so a track
/// that starts past one has to be built rather than turned there.
fn facing(track: &EditableTrack, normal: Vector3<f64>) -> EditableTrack {
    let mut next = track.clone();
    let Stage::Track(payload) = &mut next.stage else {
        unreachable!("a track from a point is at the track stage");
    };
    let patch_frame = payload.patch_frame.as_mut().expect("a stored patch");
    let turn = nalgebra::Rotation3::rotation_between(&patch_frame.normal(), &normal.normalize())
        .expect("the direction asked for is not the reverse of the fixture's normal");
    patch_frame.u_axis = turn * patch_frame.u_axis;
    patch_frame.v_axis = turn * patch_frame.v_axis;
    next
}

/// The other edit no photograph can name: which way the surface under the
/// sightings faces. The patch turns about its centre by the least rotation, so
/// no spin comes with the tilt, and since the centre does not move no keypoint
/// does: a keypoint marks where its photograph sees the centre.
#[test]
fn a_tilt_is_the_least_rotation_and_moves_no_keypoint() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = unpinned(track_of(&bench, &label));
    // A measurement read over the square as it stood, which the turn must not
    // keep: it says nothing about a square facing somewhere else.
    track.observations[0]
        .track
        .as_mut()
        .expect("a track slot")
        .blur_matched_zncc = Some(0.91);
    assert!(
        track.track().and_then(|p| p.bitmap.as_ref()).is_some(),
        "the column fixture should carry a patch bitmap to drop"
    );
    // Off the centre's projection, so a step that rebuilt each sighting on the
    // turned axes, or reset it to the centre, would move it.
    off_centre(&mut track);
    let was = patch_frame_of(&track);

    // Twenty degrees off the normal toward `+u`, which is well inside every
    // observation's cap and so is reached whole.
    let (sin, cos) = 20.0_f64.to_radians().sin_cos();
    let asked = was.normal() * cos + was.u_axis * sin;
    let (next, report) = tilt_patch(&track, &edited, asked * 3.0).expect("a finite direction");
    assert!(report.changed);
    assert_eq!(report.stopped, None, "nothing should have capped this turn");
    assert!(
        (report.asked - asked).norm() < 1e-12,
        "the normal asked for should be reported as the unit vector it names",
    );
    assert!((report.degrees - 20.0).abs() < 1e-9, "{}", report.degrees);
    assert_eq!(report.placed, next.observations.len());

    let patch_frame = patch_frame_of(&next);
    assert!((patch_frame.normal() - asked).norm() < 1e-12);
    assert!((report.normal - patch_frame.normal()).norm() < 1e-12);
    // The centre and the size stay exactly where they were: a tilt is a turn
    // about the centre and nothing else.
    assert_eq!(patch_frame.center, was.center);
    assert_eq!(patch_frame.half_extent, was.half_extent);
    assert_eq!(next.track().and_then(|p| p.position), Some(was.center));
    assert_eq!(next.track().and_then(|p| p.bitmap.clone()), None);

    // **The least rotation**: its axis is perpendicular to both normals, so `u`
    // and `v` keep their own components along it and no spin about the normal
    // comes with the turn.
    let axis = was.normal().cross(&patch_frame.normal()).normalize();
    assert!(
        (patch_frame.u_axis.dot(&axis) - was.u_axis.dot(&axis)).abs() < 1e-12
            && (patch_frame.v_axis.dot(&axis) - was.v_axis.dot(&axis)).abs() < 1e-12,
        "the turn spun the square about its own normal",
    );
    assert!(patch_frame.normal().dot(&axis).abs() < 1e-12);

    // **Every keypoint is exactly where it was**, and only the measurements
    // read over the old square are gone.
    for (before, after) in track.observations.iter().zip(&next.observations) {
        assert_eq!(
            after.track.as_ref().and_then(|m| m.keypoint),
            before.track.as_ref().and_then(|m| m.keypoint),
            "a tilt moved the keypoint in image {}",
            after.image,
        );
        assert!(!after.pinned, "a tilt is not a verdict");
        let measurement = after.track.as_ref().expect("a track slot");
        assert_eq!(measurement.plain_zncc, None);
        assert_eq!(measurement.blur_matched_zncc, None);
        assert_eq!(measurement.reason, None);
    }

    // A turn inside the tolerance is no turn, on the bar a spin is held to.
    let (again, report) =
        tilt_patch(&next, &edited, patch_frame.normal()).expect("a finite direction");
    assert!(!report.changed);
    assert_eq!(report.placed, 0);
    assert_eq!(report.normal, patch_frame.normal());
    assert_eq!(patch_frame_of(&again).u_axis, patch_frame.u_axis);
}

/// A turn just over the nanoradian bar is still a turn, and the patch it leaves
/// is a patch: its axes are finite and its normal is the one asked for. The
/// cosine of such a turn is `1.0` to the last bit or nearly so, so a rotation
/// that reads its angle as `acos` of the dot of the two normals turns by
/// nothing where that dot rounds to one, by `NaN` where it rounds a bit over,
/// and by the wrong amount where it rounds just under.
#[test]
fn a_tilt_of_a_few_nanoradians_leaves_a_finite_patch() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let fixture = track_of(&bench, &label);
    let base = patch_frame_of(&fixture);

    // The fixture's patch leaned by hand `lean_deg` degrees off its normal,
    // toward the heading `lean_heading` (radians from its `u` axis).
    let leaned = |lean_deg: f64, lean_heading: f64| {
        let (sin, cos) = lean_deg.to_radians().sin_cos();
        let lean = base.u_axis.normalize() * lean_heading.cos()
            + base.v_axis.normalize() * lean_heading.sin();
        facing(&fixture, base.normal() * cos + lean * sin)
    };
    // Tilts `track` by `nanoradians` toward `heading` (radians from its `u`
    // axis) and checks the patch that comes back.
    let check = |track: &EditableTrack, heading: f64, nanoradians: f64, case: &str| {
        let was = patch_frame_of(track);
        let n = was.normal();
        let u = was.u_axis.normalize();
        let toward = u * heading.cos() + n.cross(&u) * heading.sin();
        let angle = nanoradians * 1e-9;
        let asked = n * angle.cos() + toward * angle.sin();
        let (next, report) = tilt_patch(track, &edited, asked).expect("a finite direction");
        assert!(report.changed, "{case} was no turn");
        let turned = patch_frame_of(&next);
        assert!(
            turned
                .u_axis
                .iter()
                .chain(turned.v_axis.iter())
                .all(|c| c.is_finite()),
            "{case} left the axes {:?}, {:?}",
            turned.u_axis,
            turned.v_axis,
        );
        assert!(
            (turned.normal() - asked.normalize()).norm() < 1e-12,
            "{case} faces {:?}, not {:?}",
            turned.normal(),
            asked.normalize(),
        );
    };

    // The dot of the two normals rounds to exactly `1.0` here, so a rotation
    // read from it leaves the patch facing where it was.
    check(&fixture, 0.0, 2.0, "2 nrad toward u on the fixture's patch");

    // The dot rounds a bit over `1.0` here, so a rotation read from it has a
    // `NaN` angle and gives the patch `NaN` axes.
    check(
        &leaned(11.0, 4.0),
        0.0,
        2.0,
        "2 nrad toward u on a patch leaned 11 degrees",
    );

    // Both cases above hang on how one dot rounds. These hang on no single
    // rounding: at 20 nrad the dot rounds one or two steps under `1.0`, and
    // its `acos` lands 1 to 5 nanoradians off the turn asked for, in every
    // direction.
    let track = leaned(7.0, 2.1);
    for step in 0..8 {
        let heading = f64::from(step) * std::f64::consts::TAU / 8.0;
        let case = format!("20 nrad toward {heading} on a patch leaned 7 degrees");
        check(&track, heading, 20.0, &case);
    }
}

/// A keypoint far off the centre's projection is a sighting's own error, and a
/// tilt leaves it there however far the square turns: the centre the keypoint
/// marks has not moved.
#[test]
fn a_tilt_leaves_a_keypoint_far_off_the_centre_where_it_is() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = unpinned(track_of(&bench, &label));
    let was = patch_frame_of(&track);

    // Image 0 sees the patch far out along `+u`, many half-lengths from the
    // centre's projection. Under a rule that kept the offset on the patch's
    // plane, a steep turn toward `-u` would swing that piece of plane behind the
    // camera and lose the sighting.
    let (camera, pose) = view(&edited, 0);
    let far = corner_pixel(&was, &camera, &pose, 100.0, 0.0);
    let far = [far[0] as f32, far[1] as f32];
    track.observations[0]
        .track
        .as_mut()
        .expect("a track slot")
        .keypoint = Some(far);
    let kept = track.observations[1]
        .track
        .as_ref()
        .and_then(|m| m.keypoint);

    let (sin, cos) = 89.0_f64.to_radians().sin_cos();
    let (next, report) = tilt_patch(&track, &edited, was.normal() * cos - was.u_axis * sin)
        .expect("a finite direction");
    assert!(report.changed);
    assert_eq!(
        report.placed,
        track.observations.len(),
        "every sighting should keep its keypoint"
    );

    let measurement = next.observations[0].track.as_ref().expect("a track slot");
    assert_eq!(measurement.keypoint, Some(far));
    assert_eq!(measurement.reason, None);
    assert_eq!(
        next.observations[1].track.as_ref().and_then(|m| m.keypoint),
        kept
    );
}

/// A perspective sighting whose keypoint's ray meets the patch's plane behind
/// its camera is slid all the same: the slide follows the ray to the plane
/// through the centre facing the camera, which it meets in front. Its tile and
/// outline are that slid square (`OrientedPatch::seen_at_keypoint`), and a drag
/// through it is read against it.
#[test]
fn a_drag_through_a_perspective_sighting_whose_ray_meets_the_plane_behind_its_camera_is_read_against_its_slid_square(
) {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = unpinned(track_of(&bench, &label));
    let was = patch_frame_of(&track);

    // Turn the patch nearly edge on to image 0, so part of that photograph
    // looks at its plane behind the camera. A tilt keeps every keypoint.
    let (sin, cos) = 89.0_f64.to_radians().sin_cos();
    let (mut track, _) = tilt_patch(&track, &edited, was.normal() * cos - was.u_axis * sin)
        .expect("a finite direction");
    let patch = patch_frame_of(&track);
    let image = track.observations[0].image as usize;
    let (camera, pose) = view(&edited, image);
    assert!(
        !camera.model.needs_ray_path(),
        "the fixture's camera is a perspective one"
    );

    // A pixel of image 0 whose ray meets the plane behind the camera.
    let eye = pose.inverse_translation_origin();
    let n = patch.normal();
    let behind = (0..IMG_H)
        .flat_map(|y| (0..IMG_W).map(move |x| [f64::from(x) + 0.5, f64::from(y) + 0.5]))
        .find(|px| {
            let r = camera.pixel_to_ray(px[0], px[1]).unwrap();
            let dir = pose.to_rotation_matrix().transpose() * Vector3::new(r[0], r[1], r[2]);
            (patch.center - eye).dot(&n) / dir.dot(&n) < 0.0
        })
        .expect("the tilted plane is behind the camera somewhere in image 0");
    track.observations[0]
        .track
        .as_mut()
        .expect("a track slot")
        .keypoint = Some([behind[0] as f32, behind[1] as f32]);

    let slid = patch
        .anchored_at_keypoint(&camera, &pose, behind)
        .expect("the slide follows a ray in front of the camera");
    assert_eq!(patch.seen_at_keypoint(&camera, &pose, Some(behind)), slid);

    // A pixel inside the slid square and on the photograph, whose ray meets
    // the square's plane in front.
    let target = [0.3, -0.3, 0.1, -0.1]
        .into_iter()
        .flat_map(|s| [(s, 0.0), (0.0, s)])
        .map(|(s, t)| corner_pixel(&slid, &camera, &pose, s, t))
        .find(|p| {
            p[0] >= 1.0
                && p[1] >= 1.0
                && p[0] < f64::from(IMG_W) - 1.0
                && p[1] < f64::from(IMG_H) - 1.0
        })
        .expect("part of the slid square is on the photograph");
    let (moved, report) =
        translate_patch_to_pixel(&track, &edited, Viewpoint::Observation(0), target, None)
            .expect("the drag is read against the slid square");
    assert!(report.changed);
    let landed = moved.observations[0].site().expect("a keypoint");
    assert!(
        (landed[0] - target[0]).abs() < 1e-3 && (landed[1] - target[1]).abs() < 1e-3,
        "the dragged sighting's keypoint is {landed:?}, the pointer {target:?}"
    );
    resize_patch_to_pixel(
        &track,
        &edited,
        Viewpoint::Observation(0),
        Edge::PlusU,
        target,
    )
    .expect("the resize is read against the slid square");
}

/// A sighting never localized has no slid point to carry, so every patch step puts it
/// at the projection of the centre as the step leaves it: a translation along
/// the normal and a resize from an edge at the moved centre's, and a tilt, a
/// spin and a resize about the centre at the centre's own.
#[test]
fn a_sighting_never_localized_takes_the_projection_of_the_new_centre() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = unpinned(track_of(&bench, &label));
    off_centre(&mut track);
    track.observations[1]
        .track
        .as_mut()
        .expect("a track slot")
        .keypoint = None;
    let was = patch_frame_of(&track);
    let localized = track.observations[0].site().expect("a sighting");

    let (moved, report) = translate_patch(&track, &edited, Vector3::new(0.0, 0.0, -0.37), None)
        .expect("a finite displacement");
    assert_eq!(report.placed, track.observations.len());
    let centre = patch_frame_of(&moved);
    let (camera, pose) = view(&edited, moved.observations[1].image as usize);
    let want = corner_pixel(&centre, &camera, &pose, 0.0, 0.0);
    let got = moved.observations[1].site().expect("placed at the centre");
    assert!(
        (got[0] - want[0]).abs() < 1e-3 && (got[1] - want[1]).abs() < 1e-3,
        "the sighting never localized should be at {want:?}, it is at {got:?}",
    );

    let (sin, cos) = 20.0_f64.to_radians().sin_cos();
    let (turned, report) =
        tilt_patch(&track, &edited, was.normal() * cos + was.u_axis * sin).expect("a direction");
    assert_eq!(report.placed, track.observations.len());
    let want = corner_pixel(&was, &camera, &pose, 0.0, 0.0);
    let got = turned.observations[1].site().expect("placed at the centre");
    assert!(
        (got[0] - want[0]).abs() < 1e-3 && (got[1] - want[1]).abs() < 1e-3,
        "the sighting never localized should be at {want:?}, it is at {got:?}",
    );
    // The localized one beside it stays where it was.
    assert_eq!(turned.observations[0].site(), Some(localized));

    // A spin and a resize about the centre leave the centre where it was, so
    // they place it at the centre's own projection too, and move the localized
    // one nowhere.
    assert_eq!(
        track.observations[1].site(),
        None,
        "the fixture's row is unplaced"
    );
    let (spun, report) = spin_patch(&track, &edited, 0.4).expect("a finite angle");
    assert!(report.changed);
    let (sized, report) =
        resize_patch(&track, &edited, was.half_extent[0] * 1.5, None).expect("a positive half");
    assert!(report.changed);
    for (step, next) in [("spin", &spun), ("resize about the centre", &sized)] {
        let got = next.observations[1]
            .site()
            .unwrap_or_else(|| panic!("the {step} left the sighting never localized unplaced"));
        assert!(
            (got[0] - want[0]).abs() < 1e-3 && (got[1] - want[1]).abs() < 1e-3,
            "after the {step} the sighting never localized should be at {want:?}, it is at {got:?}",
        );
        assert_eq!(next.observations[0].site(), Some(localized), "the {step}");
        let measurement = next.observations[1].track.as_ref().expect("a track slot");
        assert_eq!(measurement.reason, None, "the {step}");
    }

    // A resize from an edge moves the centre, so it places it at the moved
    // centre's projection.
    let (grown, _) = resize_patch(&track, &edited, was.half_extent[0] * 1.5, Some(Edge::PlusU))
        .expect("a positive half");
    let centre = patch_frame_of(&grown);
    let (camera, pose) = view(&edited, grown.observations[1].image as usize);
    let want = corner_pixel(&centre, &camera, &pose, 0.0, 0.0);
    let got = grown.observations[1].site().expect("placed at the centre");
    assert!(
        (got[0] - want[0]).abs() < 1e-3 && (got[1] - want[1]).abs() < 1e-3,
        "after an edge resize the sighting never localized should be at {want:?}, it is at {got:?}",
    );
}

/// The cap is the whole point of the gesture: the normal can be swung until a
/// photograph would be looking along the surface, and no further. An
/// observation already past the cap constrains nothing, or a track that starts
/// outside the region could never be turned back into it.
#[test]
fn a_tilt_stops_eighty_degrees_from_an_observation_and_names_which() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let was = patch_frame_of(&track);
    let sight = |image: usize| line_of_sight(&edited, image, was.center);

    // Asked for a normal 89 degrees over, which is past what either camera can
    // still see the patch at.
    let (sin, cos) = 89.0_f64.to_radians().sin_cos();
    let asked = was.normal() * cos + was.u_axis * sin;
    let (next, report) = tilt_patch(&track, &edited, asked).expect("a finite direction");
    assert!(report.changed);
    let stop = report
        .stopped
        .expect("the cap should have cut the turn short");
    assert!(
        report.degrees < 89.0 - 1.0,
        "the turn should have stopped short of what was asked: {}",
        report.degrees,
    );
    assert!((report.asked - asked).norm() < 1e-12, "the ask is reported");

    // It stopped exactly on the cap of the observation it names, and no
    // observation is past the cap.
    let reached = patch_frame_of(&next).normal();
    assert!(
        (between(reached, sight(stop.observation)) - MAX_TILT_DEG).abs() < 1e-6,
        "the normal stands {} degrees off the observation that stopped it",
        between(reached, sight(stop.observation)),
    );
    assert_eq!(
        stop.image, next.observations[stop.observation].image,
        "the stop names the image its observation is in",
    );
    for observation in 0..next.observations.len() {
        assert!(
            between(reached, sight(observation)) <= MAX_TILT_DEG + 1e-6,
            "observation {observation} is past the cap at {} degrees",
            between(reached, sight(observation)),
        );
    }

    // A track whose normal is **already** past one observation's cap: built
    // 85 degrees off image 0's line of sight, leaning toward image 1's, which
    // is close enough to it to still hold the patch.
    let (e0, e1) = (sight(0), sight(1));
    let past = nalgebra::Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(e0.cross(&e1)),
        85.0_f64.to_radians(),
    ) * e0;
    let outside = facing(&track, past);
    assert!(between(patch_frame_of(&outside).normal(), e0) > MAX_TILT_DEG);
    assert!(between(patch_frame_of(&outside).normal(), e1) < MAX_TILT_DEG);

    // Turned back toward where it started, which is inside both caps: the
    // observation it is already past says nothing, so the turn is made whole.
    let (back, report) = tilt_patch(&outside, &edited, was.normal()).expect("a finite direction");
    assert_eq!(
        report.stopped, None,
        "an observation already past the cap constrained a turn back inside it",
    );
    assert!((patch_frame_of(&back).normal() - was.normal()).norm() < 1e-9);
}

/// The three refusals: a direction that is not one, a track at infinity, whose
/// normal is its own bearing, and a cluster, which has no patch to turn.
#[test]
fn a_tilt_refuses_a_normal_that_is_not_one_a_bearing_and_a_cluster() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    for normal in [
        Vector3::new(f64::NAN, 0.0, 1.0),
        Vector3::new(0.0, f64::INFINITY, 1.0),
        Vector3::zeros(),
        Vector3::new(1e-14, 0.0, 0.0),
    ] {
        assert!(
            matches!(
                tilt_patch(&track, &edited, normal),
                Err(TrackEditError::BadNormal(_))
            ),
            "{normal:?} was taken for a direction",
        );
    }
    // The refusal echoes the numbers in exponent notation where `{}` would
    // spell out three hundred zeros.
    let Err(error) = tilt_patch(&track, &edited, Vector3::new(1e-300, 0.0, 0.0)) else {
        panic!("a normal of length 1e-300 was taken for a direction");
    };
    assert_eq!(error.to_string(), "(1e-300, 0, 0) is not a direction");
    assert!(matches!(
        tilt_patch(
            &as_bearing(&track, &edited),
            &edited,
            Vector3::new(0.0, 0.0, 1.0)
        ),
        Err(TrackEditError::AtInfinity)
    ));

    let (bench, made) =
        create_cluster(&Bench::new(), &pixel_seed(0, scene_pixel(&edited))).expect("a usable seed");
    assert!(matches!(
        tilt_patch(
            &track_of(&bench, &made.label),
            &edited,
            Vector3::new(0.0, 0.0, 1.0)
        ),
        Err(TrackEditError::WrongStage { .. })
    ));
}

#[test]
fn a_resize_about_the_centre_moves_both_edges_and_drops_what_was_read_over_the_old_square() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    track.observations[0]
        .track
        .as_mut()
        .expect("a track slot")
        .blur_matched_zncc = Some(0.88);
    let centre = track
        .track()
        .and_then(|p| p.patch_frame.as_ref())
        .expect("a patch frame")
        .center;
    let keypoints: Vec<_> = track
        .observations
        .iter()
        .map(|o| o.track.as_ref().and_then(|m| m.keypoint))
        .collect();

    let (next, report) = resize_patch(&track, &edited, 0.5, None).expect("a positive half-length");
    assert!(report.changed);
    let patch_frame = next
        .track()
        .and_then(|p| p.patch_frame.clone())
        .expect("a patch frame");
    assert_eq!(patch_frame.half_extent, [0.5, 0.5]);
    assert_eq!(patch_frame.center, centre, "a centred resize moves nothing");
    assert_eq!(next.track().and_then(|p| p.bitmap.clone()), None);
    for (k, observation) in next.observations.iter().enumerate() {
        let measurement = observation.track.as_ref().expect("a track slot");
        assert_eq!(measurement.keypoint, keypoints[k], "the sighting stays");
        assert_eq!(
            measurement.plain_zncc, None,
            "what was read over the old square goes"
        );
    }
    assert!(resize_patch(&track, &edited, 0.0, None).is_err());
    let held = track
        .track()
        .and_then(|p| p.patch_frame.as_ref())
        .expect("a patch frame")
        .half_extent[0];
    assert!(
        !resize_patch(&track, &edited, held, None)
            .expect("the size it has")
            .1
            .changed
    );
}

#[test]
fn a_turn_keeps_the_axes_and_the_normal_and_lands_the_corner_under_the_release_point() {
    let scene = Scene::new();
    let edited = distorted(&edited_fixture(&scene, WORLD));
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (camera, pose) = view(&edited, track.observations[0].image as usize);
    let before = track
        .track()
        .and_then(|p| p.patch_frame.clone())
        .expect("a patch frame");

    let angle = 0.42_f64;
    // Where the `(1, 1)` corner has to land for that turn: the corner's own
    // in-plane offset, rotated about the normal, projected through the lens.
    let rotation = nalgebra::Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(before.normal()),
        angle,
    );
    let offset = before.u_axis * before.half_extent[0] + before.v_axis * before.half_extent[1];
    let expected = {
        let turned = before.center + rotation * offset;
        let pc = pose.transform_point_homogeneous(turned.coords, before.w);
        let (u, v) = camera.ray_to_pixel([pc.x, pc.y, pc.z]).expect("in front");
        [u, v]
    };

    let (next, report) = spin_patch(&track, &edited, angle).expect("a finite angle");
    assert!(report.changed);
    assert!((report.degrees - angle.to_degrees()).abs() < 1e-12);
    let after = next
        .track()
        .and_then(|p| p.patch_frame.clone())
        .expect("a patch frame");
    assert!((after.u_axis.norm() - before.u_axis.norm()).abs() < 1e-12);
    assert!((after.v_axis.norm() - before.v_axis.norm()).abs() < 1e-12);
    assert!(
        (after.normal() - before.normal()).norm() < 1e-12,
        "a turn about the normal keeps the plane and the face"
    );
    assert_eq!(after.center, before.center, "a turn moves no sighting");
    assert_eq!(after.half_extent, before.half_extent);
    assert_eq!(
        next.observations[0].site(),
        track.observations[0].site(),
        "a turn moves no sighting"
    );

    let landed = corner_pixel(&after, &camera, &pose, 1.0, 1.0);
    assert!(
        (landed[0] - expected[0]).abs() < 1e-6 && (landed[1] - expected[1]).abs() < 1e-6,
        "the turned corner should land on {expected:?}, it landed on {landed:?}",
    );
    assert!(!spin_patch(&track, &edited, 0.0).expect("no turn").1.changed);
    assert!(spin_patch(&track, &edited, f64::NAN).is_err());
}

#[test]
fn a_cluster_edge_drag_scales_the_shape_and_holds_the_far_edge_of_the_parallelogram() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let where_at = scene.project(0, WORLD);
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(0, where_at)).expect("a usable seed");
    let mut track = track_of(&bench, &report.label);
    // A sheared shape, so the test says something about anisotropy surviving.
    let shape = [[6.0, 1.5], [-0.5, 4.0]];
    let measurement = track.observations[0].cluster.as_mut().expect("a seed");
    measurement.seed_shape = shape;
    measurement.zncc = Some(0.8);
    let radius = track.cluster().expect("a cluster").radius;

    // The parallelogram's corners, before.
    let corner = |position: [f64; 2], shape: [[f64; 2]; 2], s: f64, t: f64| {
        [
            position[0] + shape[0][0] * s * radius + shape[0][1] * t * radius,
            position[1] + shape[1][0] * s * radius + shape[1][1] * t * radius,
        ]
    };
    let far_before = corner(where_at, shape, -1.0, 0.0);
    // A pointer inside the photograph: the step clamps one that is not, and this
    // test is about the arithmetic rather than about the clamp.
    let out = corner(where_at, shape, 1.1, 0.0);
    assert!(
        out[0] >= 0.0 && out[0] < f64::from(IMG_W) && out[1] >= 0.0 && out[1] < f64::from(IMG_H),
        "the drag target {out:?} has to be on the photograph"
    );

    let (next, report) =
        resize_patch_to_pixel(&track, &edited, Viewpoint::Observation(0), Edge::PlusU, out)
            .expect("a usable drag");
    assert!(report.changed);
    let cluster = next.observations[0].cluster.as_ref().expect("a seed");
    let scaled = cluster.seed_shape;
    // One scalar: the shear is exactly the shear it had.
    let scale = scaled[0][0] / shape[0][0];
    for (row, was) in scaled.iter().zip(&shape) {
        for (now, was) in row.iter().zip(was) {
            assert!(
                (now - was * scale).abs() < 1e-12,
                "the shape was not scaled uniformly"
            );
        }
    }
    let position = cluster.seed_position;
    let dragged = corner(position, scaled, 1.0, 0.0);
    assert!(
        (dragged[0] - out[0]).abs() < 1e-9 && (dragged[1] - out[1]).abs() < 1e-9,
        "the dragged edge should land on {out:?}, it landed on {dragged:?}",
    );
    let far_after = corner(position, scaled, -1.0, 0.0);
    assert!(
        (far_after[0] - far_before[0]).abs() < 1e-9 && (far_after[1] - far_before[1]).abs() < 1e-9,
        "the far edge moved from {far_before:?} to {far_after:?}",
    );
    assert_eq!(
        cluster.zncc, None,
        "the refinement was run at another shape"
    );
    assert!((report.half - half_width_px(scaled, radius)).abs() < 1e-12);
}

#[test]
fn a_hand_set_cluster_shape_re_seeds_the_sighting_and_does_not_pin_its_verdict() {
    let scene = Scene::new();
    let where_at = scene.project(0, WORLD);
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(0, where_at)).expect("a usable seed");
    let mut track = unpinned(track_of(&bench, &report.label));
    let moved = [where_at[0] + 4.0, where_at[1]];
    let measurement = track.observations[0].cluster.as_mut().expect("a seed");
    measurement.position = Some(moved);
    measurement.zncc = Some(0.77);
    let radius = track.cluster().expect("a cluster").radius;

    let turned = [[0.0, -7.0], [7.0, 0.0]];
    let (next, report) = shape_observation(&track, 0, turned).expect("a shape with area");
    assert!(report.changed);
    assert_eq!(report.shape, turned);
    assert!((report.half_px - half_width_px(turned, radius)).abs() < 1e-12);
    let cluster = next.observations[0].cluster.as_ref().expect("a seed");
    assert_eq!(cluster.seed_position, moved, "re-seeded where it was drawn");
    assert_eq!(cluster.seed_shape, turned);
    assert_eq!(cluster.zncc, None);
    assert!(
        !next.observations[0].pinned,
        "a size is not a ruling on whether the sighting belongs"
    );
    assert!(shape_observation(&track, 0, [[1.0, 2.0], [2.0, 4.0]]).is_err());
}

#[test]
fn the_patch_steps_refuse_the_stage_they_do_not_belong_to() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let where_at = scene.project(0, WORLD);
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(0, where_at)).expect("a usable seed");
    let cluster = track_of(&bench, &report.label);
    assert!(matches!(
        resize_patch(&cluster, &edited, 0.1, None),
        Err(TrackEditError::WrongStage { .. })
    ));
    assert!(matches!(
        spin_patch(&cluster, &edited, 0.1),
        Err(TrackEditError::WrongStage { .. })
    ));

    let (bench, label) = bench_with_point(&edited, 0);
    let at_track = track_of(&bench, &label);
    assert!(matches!(
        shape_observation(&at_track, 0, [[5.0, 0.0], [0.0, 5.0]]),
        Err(TrackEditError::WrongStage { .. })
    ));
    assert!(matches!(
        sight_observation(&at_track, &edited, 9, [1.0, 2.0]),
        Err(TrackEditError::NoSuchObservation { .. })
    ));
}

// ---- Finite points and bearings --------------------------------------------
//
// The boundary is a property of the rays and not of the picture, so the fixture
// these tests turn is the *capture*: the same textured plane, put two hundred
// units out and looked at from cameras five centimetres apart, whose sightings
// fix a direction and no depth. One camera of it sits twenty units off to the
// side, so the very same eight sightings plus a ninth of its own do fix one --
// which is what makes promotion and demotion two settings of one dial.

/// The distant plane the bearing fixture stands on.
const FAR_Z: f64 = 200.0;

/// How far apart the bearing fixture's near cameras step along world `+x`.
const FAR_STEP: f64 = 0.05;

/// How many near cameras it has: the rays whose parallax is a third of a pixel
/// across the whole run.
const FAR_NEAR_VIEWS: usize = 8;

/// Where the one camera with real baseline sits along world `+x`.
const FAR_OFFSET_X: f64 = 20.0;

/// The image index of that camera.
const FAR_OFFSET_IMAGE: u32 = FAR_NEAR_VIEWS as u32;

/// The world half-extent the far plane's patch has: the same apparent size the
/// near scene's patch has, which is what keeps the two fixtures comparable.
const FAR_HALF_WORLD: f64 = 6.0;

/// Where the far fixture's point stands: straight ahead of the near run, on the
/// distant plane.
fn far_world() -> Point3<f64> {
    Point3::new(0.0, 0.0, FAR_Z)
}

/// The unit bearing the far point is seen along, which is what a `w = 0` row of
/// it stores.
fn far_direction() -> Point3<f64> {
    Point3::from(far_world().coords.normalize())
}

/// The capture: eight cameras stepping by [`FAR_STEP`] along world `+x`, and a
/// ninth [`FAR_OFFSET_X`] away, all looking down `+z` at the plane `z = FAR_Z`.
fn far_scene() -> Scene {
    let mut centers: Vec<[f64; 3]> = (0..FAR_NEAR_VIEWS)
        .map(|k| [k as f64 * FAR_STEP, 0.0, 0.0])
        .collect();
    centers.push([FAR_OFFSET_X, 0.0, 0.0]);
    Scene::from_centers(&centers, FAR_Z)
}

/// The angular half-extent a bearing on the far plane carries.
fn far_angular_half() -> f64 {
    FAR_HALF_WORLD / FAR_Z
}

/// A version of [`far_scene`] holding the far point as a `w = 0` bearing on its
/// tangent patch frame, observed by the eight near cameras.
fn far_bearing_edited(scene: &Scene) -> EditedReconstruction {
    let patch_frame = OrientedPatch::from_infinity_direction(
        far_direction(),
        Vector3::new(0.0, 1.0, 0.0),
        [far_angular_half(), far_angular_half()],
    );
    let observing: Vec<u32> = (0..FAR_NEAR_VIEWS as u32).collect();
    EditedReconstruction::new(Arc::new(with_columns(
        fixture_of(scene, far_direction(), 0.0, &observing, &patch_frame),
        BITMAP_R,
    )))
}

/// A version of [`far_scene`] holding the far point as a finite `w = 1` point on
/// a scene-unit plane patch, observed by the same eight near cameras: the same
/// sightings, stored as the thing the geometry does not support.
fn far_finite_edited(scene: &Scene) -> EditedReconstruction {
    let patch_frame = OrientedPatch::from_center_normal(
        far_world(),
        Vector3::new(0.0, 0.0, -1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [FAR_HALF_WORLD, FAR_HALF_WORLD],
    );
    let observing: Vec<u32> = (0..FAR_NEAR_VIEWS as u32).collect();
    EditedReconstruction::new(Arc::new(with_columns(
        fixture_of(scene, far_world(), 1.0, &observing, &patch_frame),
        BITMAP_R,
    )))
}

/// The classification a fit reported.
fn call_of(report: &FitReport) -> TrackClassification {
    report
        .classification
        .expect("a track-stage fit classifies its rays")
}

#[test]
fn a_bearing_whose_rays_stay_parallel_stays_a_bearing_at_the_size_it_had() {
    let scene = far_scene();
    let edited = far_bearing_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let before = patch_frame_of(&track);
    assert_eq!(before.w, 0.0, "the fixture stores a bearing");

    // What a reading of the track as it stands makes of each sighting: the fit
    // has to agree with this, because a fit that promoted the patch frame to a
    // provisional depth would re-warp every view and walk the sightings.
    // The fixture's stored bitmap is blank, so the reading renders its own
    // before it scores the rows against it.
    let mut blank = track.clone();
    payload_of(&mut blank).bitmap = None;
    let (read, _) = evaluate_rendering_bitmap(
        &blank,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &EvaluateOptions::default(),
        &test_fit_options(),
        &Progress::none(),
    )
    .expect("eight sightings in");
    let seen: Vec<f64> = read
        .observations
        .iter()
        .map(|o| {
            o.track
                .as_ref()
                .and_then(|m| m.plain_zncc)
                .expect("a bearing's tangent patch frame registers in every view")
        })
        .collect();
    assert!(
        seen.iter().all(|&z| z > 0.5),
        "the reading should agree in every view, it scored {seen:?}"
    );

    let (fitted, report) = fit_over(&scene, &edited, &track).expect("eight sightings in");
    let call = call_of(&report);
    assert!(
        call.at_infinity,
        "a third of a pixel of parallax over two hundred units is a bearing, \
         the fit said {call}"
    );
    assert!(
        matches!(
            call.reason,
            ClassificationReason::BearingCostBelowThreshold
                | ClassificationReason::ScoreBelowThreshold
        ),
        "{call}"
    );
    assert!(call.depth_score < call.threshold, "{call}");
    assert!(
        call.depth_likelihood_ratio.is_nan(),
        "no point fit runs for a bearing: {call}"
    );
    assert_eq!(call.sigma_px, TEST_SIGMA_PX);
    assert!(call.max_pair_angle_deg < 0.5, "{call}");
    assert_eq!(report.kept_at_seed, 0);

    let after = patch_frame_of(&fitted);
    assert_eq!(after.w, 0.0, "a bearing stays a bearing");
    assert!(
        (after.center.coords.norm() - 1.0).abs() < 1e-12,
        "a bearing's coordinate is a unit direction, it is {}",
        after.center
    );
    assert_eq!(
        after.half_extent, before.half_extent,
        "no promotion, so no rescale"
    );
    assert_eq!(
        fitted.track().expect("the track stage").position,
        Some(after.center),
        "the coordinate and the frame's centre are one thing"
    );

    // No drift: every sighting is where the reading found it, and scores what
    // the reading scored.
    for (k, observation) in fitted.observations.iter().enumerate() {
        let m = observation.track.as_ref().expect("a track slot");
        let was = read.observations[k]
            .track
            .as_ref()
            .and_then(|m| m.keypoint)
            .expect("a seed");
        let now = m.keypoint.expect("a keypoint");
        let moved = f64::from(now[0] - was[0]).hypot(f64::from(now[1] - was[1]));
        assert!(moved < 1.0, "sighting {k} moved {moved} px");
        let zncc = m.plain_zncc.expect("a score");
        assert!(zncc > 0.5, "sighting {k} scored {zncc}");
        assert!(
            (zncc - seen[k]).abs() < 0.2,
            "sighting {k} scored {zncc} where the reading scored {}",
            seen[k]
        );
        assert_eq!(m.walked_px, None, "sighting {k} was not walked");
    }
}

#[test]
fn a_bearings_ray_angle_is_measured_against_the_bearing() {
    // The angle to a bearing is the angle between the sighting's ray and the
    // direction itself. Measuring it against a phantom point one unit from the
    // world origin -- which is what applying the pose's translation to a unit
    // direction does -- would print tens of degrees for rays that agree to a
    // thousandth of one.
    let scene = far_scene();
    let edited = far_bearing_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (read, report) = evaluate_over(&scene, &edited, &track).expect("eight sightings in");
    assert!(report.at_infinity, "the reading knows it read a bearing");
    for (k, observation) in read.observations.iter().enumerate() {
        let angle = observation
            .track
            .as_ref()
            .and_then(|m| m.ray_angle_deg)
            .expect("an angle");
        assert!(
            angle < 0.1,
            "sighting {k}'s ray agrees with the bearing to a thousandth of a degree, \
             the panel would show {angle}"
        );
    }
}

#[test]
fn a_finite_track_fits_finite_and_says_which_test_settled_it() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let (fitted, report) = fit_over(&scene, &edited, &track).expect("two observations in");
    let call = call_of(&report);
    assert!(
        !call.at_infinity,
        "fifteen degrees of parallax is a point, the fit said {call}"
    );
    assert!(
        matches!(
            call.reason,
            ClassificationReason::ScoreCleared | ClassificationReason::MidpointBoundCleared
        ),
        "{call}"
    );
    assert!(call.depth_likelihood_ratio >= call.threshold, "{call}");
    assert!(call.max_pair_angle_deg > 1.0, "{call}");
    assert!((call.coordinate - WORLD).norm() < 0.02, "{call}");
    let after = patch_frame_of(&fitted);
    assert_eq!(after.w, 1.0);
    assert_eq!(after.center, call.coordinate);
}

#[test]
fn a_bearing_given_a_sighting_with_real_baseline_becomes_a_point() {
    let scene = far_scene();
    let edited = far_bearing_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    let before = patch_frame_of(&track);

    // The ninth camera, twenty units off to the side: the sighting that gives
    // the track a depth. It sits where the plane's own point projects, which is
    // what a person pointing at the same piece of surface would do.
    let pixel = scene.project(FAR_OFFSET_IMAGE as usize, far_world());
    let (added, _) = add_observation(&track, &ObservationSeed::at_pixel(FAR_OFFSET_IMAGE, pixel))
        .expect("a finite pixel");
    let last = added.observations.len() - 1;
    let (turned, _) = set_verdict(&added, last, Verdict::In).expect("the new observation");
    track = turned;

    let (fitted, report) = fit_over(&scene, &edited, &track).expect("nine sightings in");
    let call = call_of(&report);
    assert!(
        !call.at_infinity,
        "a twenty-unit baseline resolves two hundred units of depth, the fit said {call}"
    );
    assert!(
        (call.coordinate - far_world()).norm() < 2.0,
        "the promoted point should stand on the plane, it stands at {}",
        call.coordinate
    );
    let after = patch_frame_of(&fitted);
    assert_eq!(after.w, 1.0, "a promotion writes a place");
    assert_eq!(after.center, call.coordinate);
    // The angular extents became world ones that keep the patch the size it
    // looked in the images that see it, which from cameras about FAR_Z away
    // is a factor of about FAR_Z.
    let grew = after.half_extent[0] / before.half_extent[0];
    assert!(
        (grew / FAR_Z - 1.0).abs() < 0.1,
        "the frame grew by {grew} where the observing cameras are about {FAR_Z} away"
    );
}

#[test]
fn a_finite_track_whose_rays_no_longer_resolve_a_depth_becomes_a_bearing() {
    let scene = far_scene();
    let edited = far_finite_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let before = patch_frame_of(&track);
    assert_eq!(before.w, 1.0, "the fixture stores a place");

    let (fitted, report) = fit_over(&scene, &edited, &track).expect("eight sightings in");
    let call = call_of(&report);
    assert!(
        call.at_infinity,
        "the eight near cameras cannot resolve two hundred units, the fit said {call}"
    );
    let after = patch_frame_of(&fitted);
    assert_eq!(after.w, 0.0, "a demotion writes a bearing");
    assert!(
        (after.center.coords.norm() - 1.0).abs() < 1e-12,
        "a bearing's coordinate is a unit direction, it is {}",
        after.center
    );
    assert!(
        (after.center.coords - far_direction().coords).norm() < 1e-3,
        "the bearing should be the direction the sightings agree on, it is {}",
        after.center
    );
    // The world extents became the angular ones that keep the size the patch
    // looked in the images that see it, a factor of about the distance the
    // patch frame stood at from them.
    let shrank = before.half_extent[0] / after.half_extent[0];
    assert!(
        (shrank / FAR_Z - 1.0).abs() < 0.1,
        "the frame shrank by {shrank} where the frame stood about {FAR_Z} out"
    );
    assert_eq!(
        fitted.track().expect("the track stage").position,
        Some(after.center)
    );
}

/// The images the size tests call `in`: three cameras about two units from the
/// point, the way the Kerry Park capture's three observing cameras were.
const NEAR_IN_VIEWS: [usize; 3] = [0, 1, 2];

/// A capture whose camera cloud is spread wide while the three cameras that see
/// the point stand close to it, so the cloud's centroid is several times further
/// from the point than they are.
fn spread_scene() -> Scene {
    Scene::from_centers(
        &[
            [-0.4, 0.0, 0.0],
            [0.4, 0.1, 0.0],
            [0.0, -0.4, 0.0],
            [40.0, 40.0, -30.0],
            [-40.0, 40.0, -30.0],
            [40.0, -40.0, -30.0],
            [-40.0, -40.0, -30.0],
        ],
        PLANE_Z,
    )
}

/// The point the size tests place, two units in front of the near cameras.
fn spread_point() -> Point3<f64> {
    Point3::new(0.0, 0.0, 2.0)
}

/// How large `patch_frame` looks in image `i` of `scene`, in px: the geometric mean
/// of its two projected half-axes, read off the projections of its edge
/// midpoints.
fn looks_px(scene: &Scene, i: usize, patch_frame: &OrientedPatch) -> f64 {
    let at = |s: f64, t: f64| {
        let (xyz, w) = patch_frame.corner_homogeneous(s, t);
        scene.project_homogeneous(i, Point3::from(xyz), w)
    };
    let half = |a: [f64; 2], b: [f64; 2]| 0.5 * (a[0] - b[0]).hypot(a[1] - b[1]);
    (half(at(1.0, 0.0), at(-1.0, 0.0)) * half(at(0.0, 1.0), at(0.0, -1.0))).sqrt()
}

/// The size a finite point's patch is given is the one it looked as a bearing
/// in the images that see it, not the one the camera cloud's centroid would
/// scale it to.
#[test]
fn a_bearing_placed_at_a_depth_keeps_its_size_in_the_images_that_see_it() {
    let scene = spread_scene();
    let views = scene.views();
    let point = spread_point();

    // The fixture has to be one the old rule got wrong: the centroid is several
    // times further from the point than the cameras that see it.
    let centroid = (0..scene.len())
        .map(|i| views[i].cam_from_world.inverse_translation_origin().coords)
        .sum::<Vector3<f64>>()
        / scene.len() as f64;
    let near = views[0].cam_from_world.inverse_translation_origin();
    assert!((point.coords - centroid).norm() > 5.0 * (point - near).norm());

    let direction = Point3::from(Vector3::new(0.05, -0.03, 1.0).normalize());
    let bearing = OrientedPatch::from_infinity_direction(direction, Vector3::y(), [0.03, 0.02]);
    let placed = super::fit::placed_patch_frame(&bearing, point, false, &views, &NEAR_IN_VIEWS);

    assert_eq!(placed.w, 1.0);
    assert_eq!(placed.center, point);
    assert_eq!(placed.u_axis, bearing.u_axis, "the axes are kept");
    assert_eq!(placed.v_axis, bearing.v_axis, "the axes are kept");
    assert!(
        (placed.half_extent[0] / placed.half_extent[1] - 1.5).abs() < 1e-12,
        "one scale for both axes keeps the aspect"
    );
    for i in NEAR_IN_VIEWS {
        let was = looks_px(&scene, i, &bearing);
        let is = looks_px(&scene, i, &placed);
        assert!(
            (is / was - 1.0).abs() < 0.03,
            "image {i}: the bearing looked {was:.2} px and the point looks {is:.2} px"
        );
    }
}

/// A point turned into a bearing and back is the size it started at, and the
/// bearing in between is the size the point was.
#[test]
fn a_point_turned_bearing_and_back_keeps_its_size() {
    let scene = spread_scene();
    let views = scene.views();
    let point = spread_point();
    let direction = Point3::from(Vector3::new(0.05, -0.03, 1.0).normalize());
    let finite =
        OrientedPatch::from_center_normal(point, -direction.coords, Vector3::y(), [0.05, 0.05]);

    let bearing = super::fit::placed_patch_frame(&finite, direction, true, &views, &NEAR_IN_VIEWS);
    assert_eq!(bearing.w, 0.0);
    assert_eq!(bearing.center, direction);
    let back = super::fit::placed_patch_frame(&bearing, point, false, &views, &NEAR_IN_VIEWS);

    for i in NEAR_IN_VIEWS {
        let was = looks_px(&scene, i, &finite);
        let far = looks_px(&scene, i, &bearing);
        let is = looks_px(&scene, i, &back);
        assert!(
            (far / was - 1.0).abs() < 0.03,
            "image {i}: the point looked {was:.2} px and the bearing looks {far:.2} px"
        );
        assert!(
            (is / was - 1.0).abs() < 0.01,
            "image {i}: the point looked {was:.2} px and looks {is:.2} px after the round trip"
        );
    }
}

/// A point the fit moves along its rays, to a third of the distance, keeps the
/// size it looked in the images that see it, rather than its world size, which
/// would look three times as large from there.
#[test]
fn a_point_moved_in_depth_keeps_its_size_in_the_images_that_see_it() {
    let scene = spread_scene();
    let views = scene.views();
    let near = spread_point();
    let far = Point3::from(near.coords * 3.0);
    let finite = OrientedPatch::from_center_normal(far, -Vector3::z(), Vector3::y(), [0.15, 0.15]);

    let placed = super::fit::placed_patch_frame(&finite, near, false, &views, &NEAR_IN_VIEWS);

    assert_eq!(placed.w, 1.0);
    assert_eq!(placed.center, near);
    assert_eq!(placed.u_axis, finite.u_axis, "the axes are kept");
    assert_eq!(placed.v_axis, finite.v_axis, "the axes are kept");
    for i in NEAR_IN_VIEWS {
        let was = looks_px(&scene, i, &finite);
        let is = looks_px(&scene, i, &placed);
        assert!(
            (is / was - 1.0).abs() < 0.03,
            "image {i}: the patch looked {was:.2} px and looks {is:.2} px after the move"
        );
    }
}

/// With no `in` image to measure in, the extents fall back to the observing
/// cameras' distance, and with none of those either they are carried over.
#[test]
fn a_patch_frame_with_nothing_to_measure_falls_back_to_the_observing_distance() {
    let scene = spread_scene();
    let views = scene.views();
    let point = spread_point();
    let bearing = OrientedPatch::from_infinity_direction(
        Point3::from(Vector3::z()),
        Vector3::y(),
        [0.03, 0.03],
    );

    // A bearing pointing away from every camera projects into none of them, so
    // nothing measures it; the start is the one camera's distance to the point.
    let behind = OrientedPatch::from_infinity_direction(
        Point3::from(-Vector3::z()),
        Vector3::y(),
        [0.03, 0.03],
    );
    let placed = super::fit::placed_patch_frame(&behind, point, false, &views, &[0]);
    let distance = (point - views[0].cam_from_world.inverse_translation_origin()).norm();
    assert!((placed.half_extent[0] / (0.03 * distance) - 1.0).abs() < 1e-12);

    let carried = super::fit::placed_patch_frame(&bearing, point, false, &views, &[]);
    assert_eq!(carried.half_extent, bearing.half_extent);
}

#[test]
fn a_sighting_the_fit_would_walk_past_the_bar_keeps_its_seed_and_says_so() {
    // Eight sightings aligned to the reference render, and the one moved off
    // it is the only row with anywhere to walk back to. A bar of
    // two grid px, and that one put four image px off the truth: the correlation
    // will want it back, and that is further than the person said a sighting may
    // be moved.
    let scene = far_scene();
    let edited = far_bearing_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    track.thresholds.max_shift_px = 2.0;
    let truth = track.observations[0]
        .track
        .as_ref()
        .and_then(|m| m.keypoint)
        .expect("a stored keypoint");
    let moved = [truth[0] + 4.0, truth[1]];
    track.observations[0]
        .track
        .as_mut()
        .expect("a track slot")
        .keypoint = Some(moved);

    let (fitted, report) = fit_over(&scene, &edited, &track).expect("eight sightings in");
    assert_eq!(report.kept_at_seed, 1, "{report}");
    let held = fitted.observations[0].track.as_ref().expect("a track slot");
    assert_eq!(
        held.keypoint,
        Some(moved),
        "a sighting the fit refused to walk keeps the pixel it had"
    );
    let walked = held.walked_px.expect("the row says how far the peak sat");
    assert!(
        walked > track.thresholds.max_shift_px,
        "the peak sat {walked} px away, past the {} px bar",
        track.thresholds.max_shift_px
    );
    assert!(
        held.plain_zncc.is_some(),
        "a sighting kept at its seed is still read there"
    );
    // The pixel the walk would have reached is kept, and it is the place the
    // correlation wanted: back near the truth the sighting was moved off.
    let to = held.walked_to.expect("the row says where the peak sat");
    let back = (to[0] - f64::from(truth[0])).hypot(to[1] - f64::from(truth[1]));
    assert!(
        back < 1.0,
        "the walk would have ended {back} px from the truth"
    );
    // walked_px is the distance to walked_to on the patch's plane in grid px,
    // and the image distance is a fixed multiple of it for this one sighting:
    // the patch's scale in that photograph.
    let from_seed = (to[0] - f64::from(moved[0])).hypot(to[1] - f64::from(moved[1]));
    assert!(
        from_seed > 3.0 && walked.is_finite(),
        "the walk went {from_seed} image px, {walked} grid px"
    );
    // The walked pixel's tile is scored against the bitmap the fit rendered,
    // as the row's own tile is at its seed, so the two compare: the walk
    // would have bought the better score.
    let scored = held
        .walked_plain_zncc
        .expect("the tile at the walked pixel is scored");
    let at_seed = held.plain_zncc.expect("scored at the seed");
    assert!(scored > at_seed, "walked {scored}, at the seed {at_seed}");
    assert!(held.walked_plain_zncc_middle.is_some());
    assert!(held.walked_plain_zncc_grid.is_some());
    assert!(held.walked_blur_matched_zncc.is_some());
    assert!(held.walked_blur_matched_zncc_middle.is_some());
    assert!(held.walked_blur_matched_zncc_grid.is_some());
    // Both sets are the scorer's own reading of the tile at the walked pixel
    // against the bitmap the fit rendered.
    {
        use crate::patch::member_coherence::MemberCoherenceParams;
        use crate::patch::reference_view::render_view_tile;
        use crate::patch::stored_bitmap::{stored_bitmap_planes, BitmapScorer};
        let payload = fitted.track().expect("a track-stage payload");
        let bitmap = payload.bitmap.as_ref().expect("the fit rendered a bitmap");
        let bitmap = stored_bitmap_planes(bitmap.view()).expect("a square bitmap");
        let patch_frame = payload
            .patch_frame
            .clone()
            .expect("a track-stage patch frame");
        let localize = EvaluateOptions::default().localize;
        let tile = render_view_tile(
            &patch_frame,
            &scene.views()[fitted.observations[0].image as usize],
            &mut crate::camera::sampler::test_regions(
                scene.views()[fitted.observations[0].image as usize].source,
            ),
            Some(to),
            localize.resolution.max(2) as usize,
            localize.sampler,
            &Progress::none(),
        )
        .unwrap();
        let direct = BitmapScorer::new(&bitmap, MemberCoherenceParams::default().window)
            .score(&tile.planes(), None)
            .unwrap();
        assert_eq!(held.walked_plain_zncc, Some(direct.plain_zncc));
        assert_eq!(
            held.walked_plain_zncc_middle,
            Some(direct.plain_zncc_middle)
        );
        assert_eq!(held.walked_plain_zncc_grid, Some(direct.plain_zncc_grid));
        assert_eq!(
            held.walked_blur_matched_zncc,
            Some(direct.blur_matched_zncc)
        );
        assert_eq!(
            held.walked_blur_matched_zncc_middle,
            Some(direct.blur_matched_zncc_middle)
        );
        assert_eq!(
            held.walked_blur_matched_zncc_grid,
            Some(direct.blur_matched_zncc_grid)
        );
    }
    let mut cleared = held.clone();
    cleared.clear_walked_scores();
    assert_eq!(
        (
            cleared.walked_plain_zncc,
            cleared.walked_plain_zncc_middle,
            cleared.walked_plain_zncc_grid,
        ),
        (None, None, None)
    );
    assert_eq!(
        (
            cleared.walked_blur_matched_zncc,
            cleared.walked_blur_matched_zncc_middle,
            cleared.walked_blur_matched_zncc_grid,
        ),
        (None, None, None)
    );
    // A reading after the fit scores it again against the bitmap it reads.
    let (read, _) = evaluate_over(&scene, &edited, &fitted).expect("eight sightings in");
    let again = read.observations[0].track.as_ref().expect("a track slot");
    assert_eq!(again.walked_to, held.walked_to, "a reading moves no walk");
    assert_eq!(again.walked_plain_zncc, held.walked_plain_zncc);
    // The other sighting was inside the bar, so it moved and carries no flag.
    let other = fitted.observations[1].track.as_ref().expect("a track slot");
    assert_eq!(other.walked_px, None);
    assert_eq!(other.walked_to, None);
    assert_eq!(other.walked_plain_zncc, None);

    // Accepting the walk is putting the sighting there by hand: the keypoint
    // lands on the walked pixel, the verdict is pinned, and the measurements
    // read at the seed, the walk's among them, are dropped.
    let (accepted, report) =
        sight_observation(&fitted, &edited, 0, to).expect("a pixel on the photograph");
    assert!(report.changed);
    let placed = &accepted.observations[0];
    assert!(placed.pinned);
    let m = placed.track.as_ref().expect("a track slot");
    assert_eq!(m.keypoint, Some([to[0] as f32, to[1] as f32]));
    assert_eq!(m.walked_px, None);
    assert_eq!(m.walked_to, None);
    assert_eq!(m.walked_plain_zncc, None);
    assert_eq!(m.walked_blur_matched_zncc, None);
}

#[test]
fn the_bench_s_shift_bar_defaults_to_the_localizer_s_search_radius() {
    assert_eq!(Thresholds::default().max_shift_px, 6.0);
    assert_eq!(Thresholds::default().max_projection_error_px, 40.0);
    assert_eq!(Thresholds::default().max_shift_px, BENCH_MAX_SHIFT_PX);
    assert_eq!(
        KeypointLocalizeParams::default().search,
        BENCH_MAX_SHIFT_PX,
        "the evaluation looks as far as the batch localizer does"
    );
    // The kernel keeps its own bar, in units of the member's scale: the
    // batch pass is not moved by the bench.
    assert_eq!(ClusterRefineParams::default().max_shift_scales, 2.0);
}

#[test]
fn the_bench_s_zncc_bars_default_below_the_cluster_refinement_s() {
    assert_eq!(Thresholds::default().min_zncc, BENCH_MIN_ZNCC);
    assert_eq!(Thresholds::default().min_zncc_middle, BENCH_MIN_ZNCC_MIDDLE);
    assert_eq!(
        Thresholds::default().cluster_min_zncc,
        BENCH_CLUSTER_MIN_ZNCC
    );
    assert_eq!(
        Thresholds::default().cluster_min_zncc_middle,
        BENCH_CLUSTER_MIN_ZNCC_MIDDLE
    );
    // The kernel keeps its own bar: the batch pass is not moved by the bench.
    assert_eq!(ClusterRefineParams::default().min_zncc, 0.85);
}

#[test]
fn the_bench_s_self_similarity_bar_sits_under_the_largest_radius_searched() {
    use crate::patch::self_similarity::SelfSimilarityParams;
    assert_eq!(
        Thresholds::default().max_zncc_self_similarity_radius,
        BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS
    );
    assert!(
        BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS
            < f64::from(SelfSimilarityParams::default().max_radius),
        "a bar at the largest radius would turn nothing out"
    );
    // The bench's refinement turns its own member gate off: the bench judges
    // the radius in its painting instead.
    assert!(!EvaluateOptions::default()
        .cluster
        .member_self_similarity_gate_is_on());
}

#[test]
fn an_upgrade_of_a_bearing_comes_back_a_bearing_and_commits_as_one() {
    let scene = far_scene();
    let edited = far_bearing_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let half = patch_frame_of(&track).half_extent[0];

    // Down to the cluster stage, which throws the 3D away, and back up, which
    // builds it again from the sightings alone. A capture that only ever stated
    // a direction has to come back stating one.
    let (down, _) = stage_over(&scene, &edited, &track, StageKind::Cluster).expect("a downgrade");
    assert_eq!(down.stage_kind(), StageKind::Cluster);
    let (up, report) = stage_over(&scene, &edited, &down, StageKind::Track).expect("an upgrade");
    let fitted = report.fit.expect("an upgrade runs the track stage's fit");
    let call = call_of(&fitted);
    assert!(call.at_infinity, "the upgrade said {call}");
    let patch_frame = patch_frame_of(&up);
    assert_eq!(
        patch_frame.w, 0.0,
        "an upgrade of a bearing frames a bearing"
    );
    assert_eq!(
        patch_frame.half_extent[0], patch_frame.half_extent[1],
        "an upgrade frames a square bearing"
    );
    assert!(
        (patch_frame.center.coords.norm() - 1.0).abs() < 1e-12,
        "a bearing's coordinate is a unit direction, it is {}",
        patch_frame.center
    );
    assert!(
        (patch_frame.half_extent[0] / half - 1.0).abs() < 0.3,
        "a round trip through the cluster stage should keep the size: {} against {half}",
        patch_frame.half_extent[0]
    );

    // And the commit writes the row the format states for a bearing.
    let (next, written) = commit(&edited, &up).expect("a fitted bearing");
    let view = next.point(written.point).expect("just written");
    let point = view.point();
    assert_eq!(point.w, 0.0, "a bearing commits as a bearing");
    assert!(
        (point.position.coords.norm() - 1.0).abs() < 1e-9,
        "a w = 0 row stores a unit direction, it stores {}",
        point.position
    );
    assert_eq!(
        point.normal,
        Vector3::zeros(),
        "a w = 0 row carries a zero normal"
    );
    assert_eq!(view.normal_confidence(), Some(0));
    // And it survives materialisation, counted as a point at infinity.
    let (materialized, _) = next.materialize();
    assert_eq!(materialized.point_set.infinity_point_count, 1);
}

#[test]
fn moving_sizing_and_turning_a_bearing_keeps_its_direction_on_the_unit_sphere() {
    let scene = far_scene();
    let edited = far_bearing_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let before = patch_frame_of(&track);
    let (camera, pose) = view(&edited, 0);
    let unit = |patch_frame: &OrientedPatch, what: &str| {
        assert_eq!(patch_frame.w, 0.0, "{what} kept the representation");
        assert!(
            (patch_frame.center.coords.norm() - 1.0).abs() < 1e-12,
            "{what} left the direction at {}",
            patch_frame.center.coords.norm()
        );
        assert!(patch_frame.half_extent[0] > 0.0 && patch_frame.half_extent[1] > 0.0);
    };

    // A slide: the pointer two pixels off the centre's own projection.
    let centre = corner_pixel(&before, &camera, &pose, 0.0, 0.0);
    let (slid, _) = translate_patch_to_pixel(
        &track,
        &edited,
        Viewpoint::Observation(0),
        [centre[0] + 2.0, centre[1]],
        None,
    )
    .expect("a pixel the ray reaches");
    let patch_frame = patch_frame_of(&slid);
    unit(&patch_frame, "a slide");
    assert_eq!(
        slid.track().expect("the track stage").position,
        Some(patch_frame.center),
        "a slide carries the coordinate with the centre"
    );
    assert_ne!(
        patch_frame.center, before.center,
        "a slide moves the bearing"
    );

    // An edge drag.
    let out = corner_pixel(&before, &camera, &pose, 0.0, 1.8);
    let (resized, _) =
        resize_patch_to_pixel(&track, &edited, Viewpoint::Observation(0), Edge::PlusV, out)
            .expect("a pixel the ray reaches");
    let patch_frame = patch_frame_of(&resized);
    unit(&patch_frame, "an edge drag");
    assert_eq!(
        resized.track().expect("the track stage").position,
        Some(patch_frame.center)
    );

    // A centred resize and a turn, neither of which moves the centre.
    let (sized, _) =
        resize_patch(&track, &edited, before.half_extent[0] * 1.5, None).expect("a positive half");
    let patch_frame = patch_frame_of(&sized);
    unit(&patch_frame, "a centred resize");
    assert_eq!(patch_frame.center, before.center);

    let (turned, _) = spin_patch(&track, &edited, 0.3).expect("a finite angle");
    let patch_frame = patch_frame_of(&turned);
    unit(&patch_frame, "a turn");
    assert_eq!(patch_frame.center, before.center);
    assert!(
        (patch_frame.normal() + before.center.coords).norm() < 1e-9,
        "a bearing's outward normal is minus its direction, it turned to {}",
        patch_frame.normal()
    );
}

// ---- The outcomes of the test ----------------------------------------------
//
// On an ill-conditioned solve the inverse-depth z-score can clear 4 on a depth
// nothing in the photographs supports: the least-squares midpoint of
// near-parallel, slightly inconsistent rays lands wherever the inconsistency
// throws it. The likelihood-ratio test fits both models to the same sightings,
// so the case is an ordinary outcome: the depth buys almost nothing, and the
// score says so. The shape below is that case,
// built to order: the sightings agree with a bearing to a couple of pixels, and
// the z-score clears 4 on a point a few units out.

/// How far the 5256-shaped fixture tilts its sightings across the run, in px
/// per camera: a weak linear trend, which is the parallax signal the midpoint
/// solve reads a depth out of.
const SKEW_TREND_PX: f64 = 0.2;

/// How far it throws them off that trend, in px, alternating: the inconsistency
/// that makes the rays skew, so the depth the solve reads is noise.
const SKEW_JITTER_PX: f64 = 1.5;

/// The 5256 shape's sightings: one per near camera, a weak linear tilt in `u`
/// about the bearing's own projection with an alternating jitter in `v`.
fn skewed_sightings(scene: &Scene) -> Vec<([f64; 2], usize)> {
    let centre = scene.project_homogeneous(0, far_direction(), 0.0);
    (0..FAR_NEAR_VIEWS)
        .map(|k| {
            let du = -SKEW_TREND_PX * (k as f64 - 3.5);
            let dv = if k % 2 == 0 {
                SKEW_JITTER_PX
            } else {
                -SKEW_JITTER_PX
            };
            ([centre[0] + du, centre[1] + dv], k)
        })
        .collect()
}

/// Classify `rays` over `views` at `sigma_px`, with no held coordinate, the
/// default threshold and a minimum depth of `min_depth`; hand back the rays
/// too.
fn classify_at(
    views: &[crate::patch::normal_refine::ProjectedImage<'_>],
    rays: &[([f64; 2], usize)],
    sigma_px: f64,
    min_depth: f64,
) -> (TrackClassification, TrackRays) {
    let (_, built) = super::fit::triangulate_rays(rays, views, sigma_px).expect("a solve");
    let call = classify_track_rays(
        &built,
        None,
        min_depth,
        crate::reconstruction::triangulation::DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD,
    )
    .unwrap()
    .expect("enough rays for the test");
    (call, built)
}

/// [`classify_at`] at [`TEST_SIGMA_PX`] and a minimum depth of a hundredth of a
/// unit.
fn classify_over(
    views: &[crate::patch::normal_refine::ProjectedImage<'_>],
    rays: &[([f64; 2], usize)],
) -> (TrackClassification, TrackRays) {
    classify_at(views, rays, TEST_SIGMA_PX, 0.01)
}

/// The inverse-depth z-score of `rays` at a 1 px noise floor, kept as a
/// diagnostic.
fn z_at_one_px(views: &[crate::patch::normal_refine::ProjectedImage<'_>], rays: &TrackRays) -> f64 {
    use crate::reconstruction::triangulation::{depth_uncertainty_batch, triangulate_batch};
    let offsets = [0, rays.len()];
    let tri = triangulate_batch(&rays.dirs, &rays.centers, &offsets).unwrap();
    let (fx, fy) = views[0].camera.focal_lengths();
    let sigma_rad = vec![1.0 / fx.max(fy); rays.len()];
    depth_uncertainty_batch(&tri, &rays.dirs, &rays.centers, &offsets, &sigma_rad).unwrap()[0]
        .inverse_depth_z
}

#[test]
fn a_depth_the_sightings_do_not_support_has_a_score_below_the_threshold() {
    let scene = far_scene();
    let views = scene.views();
    let rays = skewed_sightings(&scene);
    let (call, built) = classify_over(&views, &rays);

    // The z-score at a 1 px floor accepts this depth: the fixture is the case a
    // z-score gets wrong, without which the test would not be about anything.
    let z = z_at_one_px(&views, &built);
    assert!(z > 4.0, "the z-score should clear 4: {z}");

    // The jitter costs the bearing more than the threshold, so it is the score
    // that decides, and the trend is too weak for a depth to buy much.
    assert!(call.at_infinity, "a bad depth got through: {call}");
    assert_eq!(call.reason, ClassificationReason::ScoreBelowThreshold);
    assert!(call.bearing_cost >= call.threshold, "{call}");
    assert!(call.depth_score < call.threshold, "{call}");
    assert!(call.midpoint_bound < call.threshold, "{call}");
    assert!(
        (call.coordinate.coords.norm() - 1.0).abs() < 1e-12,
        "the coordinate is the unit bearing, it is {}",
        call.coordinate
    );
    assert!(
        (call.coordinate.coords - far_direction().coords).norm() < 1e-2,
        "the bearing is the direction the sightings agree on, it is {}",
        call.coordinate
    );
    let said = call.to_string();
    assert!(
        said.contains("depth score") && said.contains("under the 25 threshold"),
        "the sentence names the score and the threshold: {said}"
    );
}

#[test]
fn a_well_explained_depth_with_a_low_z_is_a_point() {
    // The far point's exact projections from the eight near cameras: a third
    // of a pixel of parallax. At a noise level of a fiftieth of a pixel that is
    // a depth the photographs place, whatever the 1 px floor said.
    let scene = far_scene();
    let views = scene.views();
    let rays: Vec<([f64; 2], usize)> = (0..FAR_NEAR_VIEWS)
        .map(|k| (scene.project(k, far_world()), k))
        .collect();
    let (call, built) = classify_at(&views, &rays, 0.02, 0.01);

    let z = z_at_one_px(&views, &built);
    assert!(z < 4.0, "a z-score reads this as near infinity: {z}");
    assert!(!call.at_infinity, "{call}");
    assert_eq!(call.reason, ClassificationReason::ScoreCleared, "{call}");
    assert!(call.depth_likelihood_ratio >= call.threshold, "{call}");
    assert!(
        (call.coordinate - far_world()).norm() < 1.0,
        "the point stands on the plane: {call}"
    );
    assert!(
        (call.distance - FAR_Z).abs() < 2.0,
        "and about {FAR_Z} from the cameras: {call}"
    );

    // The same rays at the tests' half pixel are a bearing: the verdict
    // follows the noise level, and a noisier capture asks more of a depth.
    let (noisy, _) = classify_over(&views, &rays);
    assert!(noisy.at_infinity, "{noisy}");
}

#[test]
fn a_depth_the_sightings_do_support_is_a_point() {
    // The near scene's own track, at its exact projections: the parallax is
    // fifteen degrees, the bearing cannot bend toward it, and the depth clears
    // the threshold by orders of magnitude.
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let views = scene.views();
    let rays: Vec<([f64; 2], usize)> = track
        .observations
        .iter()
        .map(|o| {
            let k = o
                .track
                .as_ref()
                .and_then(|m| m.keypoint)
                .expect("a keypoint");
            ([f64::from(k[0]), f64::from(k[1])], o.image as usize)
        })
        .collect();
    let (call, _) = classify_over(&views, &rays);

    assert!(!call.at_infinity, "{call}");
    assert!(
        matches!(
            call.reason,
            ClassificationReason::ScoreCleared | ClassificationReason::MidpointBoundCleared
        ),
        "{call}"
    );
    assert!(call.bearing_cost > 100.0 * call.threshold, "{call}");
    assert!((call.coordinate - WORLD).norm() < 0.02, "{call}");
    assert!(call.to_string().contains("likelihood ratio"), "{call}");
}

/// Rays built by hand, each weighted for an isotropic angular noise.
fn hand_rays(dirs: &[Vector3<f64>], centers: &[Point3<f64>], sigma_rad: f64) -> TrackRays {
    let dirs: Vec<Vector3<f64>> = dirs.iter().map(|d| d.normalize()).collect();
    TrackRays {
        weights: dirs
            .iter()
            .map(|d| crate::reconstruction::triangulation::isotropic_ray_weight(d, sigma_rad))
            .collect(),
        dirs,
        centers: centers.to_vec(),
        sigma_px: 1.0,
    }
}

/// Rays from a ring of five cameras around a point, all looking at it, each
/// with an angular noise of 0.04 rad: the bearing describes nothing, so the
/// depth score linearised at it says little, and it is the midpoint bound that
/// decides.
#[test]
fn rays_spread_over_a_wide_angle_are_a_point_on_the_midpoint_bound() {
    let heights = [1.0, 1.2, 0.8, 1.1, 0.9];
    let centers: Vec<Point3<f64>> = (0..5)
        .map(|i| {
            let a = (72.0 * i as f64).to_radians();
            Point3::new(5.0 * a.cos(), heights[i], 5.0 * a.sin())
        })
        .collect();
    let target = Point3::new(0.5, 0.0, 0.2);
    let dirs: Vec<Vector3<f64>> = centers.iter().map(|c| target - c).collect();
    let rays = hand_rays(&dirs, &centers, 0.04);
    let call = classify_track_rays(&rays, None, 0.05, 25.0)
        .unwrap()
        .expect("five rays");
    assert!(!call.at_infinity, "{call}");
    assert_eq!(
        call.reason,
        ClassificationReason::MidpointBoundCleared,
        "{call}"
    );
    assert!(call.depth_score < call.threshold, "{call}");
    assert!(call.midpoint_bound > 10.0 * call.threshold, "{call}");
    assert!((call.coordinate - target).norm() < 1e-6, "{call}");
    assert!(call.to_string().contains("midpoint bound"), "{call}");
}

/// Rays built by hand with a weight missing are refused rather than indexed
/// past the weights.
#[test]
fn rays_without_a_weight_each_are_refused() {
    let centers = [Point3::new(-1.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
    let dirs: Vec<Vector3<f64>> = centers
        .iter()
        .map(|c| Point3::new(0.0, 0.0, 5.0) - c)
        .collect();
    let mut rays = hand_rays(&dirs, &centers, 1e-3);
    rays.weights.pop();
    assert_eq!(
        classify_track_rays(&rays, None, 0.05, 25.0).unwrap_err(),
        crate::reconstruction::triangulation::PointBearingInputError::WeightsLength {
            weights: 1,
            rays: 2
        }
    );
}

/// Parallel rays: the bearing fits them exactly, so its cost is under any
/// threshold and no depth can clear it.
#[test]
fn parallel_rays_are_a_bearing_on_the_bearing_cost() {
    let centers = [
        Point3::new(-1.0, 0.0, 0.0),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
    ];
    let rays = hand_rays(&[Vector3::z(); 3], &centers, 1e-3);
    let call = classify_track_rays(&rays, None, 0.01, 25.0)
        .unwrap()
        .expect("three rays");
    assert!(call.at_infinity, "{call}");
    assert_eq!(call.reason, ClassificationReason::BearingCostBelowThreshold);
    assert!(
        (call.coordinate.coords - Vector3::z()).norm() < 1e-9,
        "{call}"
    );
    assert!(call.distance.is_nan());
    assert!(!call.to_string().contains("NaN"), "{call}");
}

/// The consumer rule: a finite verdict whose fitted point is nearer an
/// observing camera than the minimum depth is no point to store, and the track
/// is written as its bearing.
#[test]
fn a_finite_verdict_with_no_usable_point_is_written_as_the_bearing() {
    let target = Point3::new(0.0, 0.0, 10.0);
    let centers = [
        Point3::new(-1.0, 0.0, 0.0),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
    ];
    let dirs: Vec<Vector3<f64>> = centers.iter().map(|c| target - c).collect();
    let rays = hand_rays(&dirs, &centers, 1e-3);

    let placed = classify_track_rays(&rays, None, 0.1, 25.0)
        .unwrap()
        .expect("three rays");
    assert!(!placed.at_infinity, "{placed}");
    assert!((placed.coordinate - target).norm() < 1e-6, "{placed}");

    // The same rays, with a minimum depth past the point.
    let call = classify_track_rays(&rays, None, 50.0, 25.0)
        .unwrap()
        .expect("three rays");
    assert!(call.at_infinity, "{call}");
    assert_eq!(call.reason, ClassificationReason::NoUsablePoint);
    assert!(call.depth_score >= call.threshold, "{call}");
    assert!(call.depth_likelihood_ratio >= call.threshold, "{call}");
    assert!(call.to_string().contains("no usable point"), "{call}");

    // A usable place held when the fit finds none is kept, as reclassification
    // keeps a usable stored point: the minimum depth rules out the fitted
    // point, ten units out, and not the held one, sixty units out.
    let held = Point3::new(0.0, 0.0, 60.0);
    let kept = classify_track_rays(&rays, Some((held, false)), 30.0, 25.0)
        .unwrap()
        .expect("three rays");
    assert!(!kept.at_infinity, "{kept}");
    assert_eq!(kept.reason, ClassificationReason::HeldPointKept);
    assert_eq!(kept.coordinate, held);
    // A held place inside the minimum depth is not kept either.
    let near = classify_track_rays(&rays, Some((target, false)), 30.0, 25.0)
        .unwrap()
        .expect("three rays");
    assert_eq!(near.reason, ClassificationReason::NoUsablePoint);
    assert!(near.at_infinity, "{near}");
}

/// A finite track's fit starts where it stands, and a held bearing is no start:
/// the classification is the consumer rule's fit from that position.
#[test]
fn the_point_fit_starts_from_the_held_position() {
    let target = Point3::new(0.3, -0.2, 10.0);
    let centers = [
        Point3::new(-1.0, 0.0, 0.0),
        Point3::new(0.0, 0.5, 0.0),
        Point3::new(1.0, 0.0, 0.0),
    ];
    // A little inconsistency, so the fit has somewhere to go.
    let dirs: Vec<Vector3<f64>> = centers
        .iter()
        .enumerate()
        .map(|(k, c)| target - c + Vector3::new(0.0, 1e-3 * k as f64, 0.0))
        .collect();
    let rays = hand_rays(&dirs, &centers, 1e-3);
    let held = Point3::new(0.29, -0.21, 9.9);

    let call = classify_track_rays(&rays, Some((held, false)), 0.1, 25.0)
        .unwrap()
        .expect("three rays");
    let expected = crate::analysis::point_or_bearing::fit_usable_point(
        &rays.dirs,
        &rays.centers,
        &rays.weights,
        Some(held),
        0.1,
        25.0,
    )
    .unwrap();
    assert_eq!(Some(call.coordinate), expected.point, "{call}");
    assert_eq!(
        call.depth_likelihood_ratio,
        expected.fit.expect("a fit").depth_likelihood_ratio
    );

    // A held bearing is a direction, not a place to start from.
    let from_bearing =
        classify_track_rays(&rays, Some((Point3::from(Vector3::z()), true)), 0.1, 25.0)
            .unwrap()
            .expect("three rays");
    let from_nothing = classify_track_rays(&rays, None, 0.1, 25.0)
        .unwrap()
        .expect("three rays");
    assert_eq!(from_bearing, from_nothing);
}

/// Two cameras looking at each other along one line: the bearing fits both rays
/// exactly, and is behind one of them.
fn facing_rays() -> TrackRays {
    let centers = [Point3::new(-1.0, 0.0, 0.0), Point3::new(3.0, 0.0, 0.0)];
    hand_rays(&[Vector3::x(), -Vector3::x()], &centers, 1e-3)
}

/// A bearing verdict whose bearing is behind a camera describes no sighting
/// there, so the track is placed by the point fit instead.
#[test]
fn a_bearing_behind_a_camera_is_placed_by_the_point_fit() {
    let rays = facing_rays();
    let call = classify_track_rays(&rays, Some((Point3::origin(), false)), 0.1, 25.0)
        .unwrap()
        .expect("two rays");
    assert!(call.bearing_cost < call.threshold, "{call}");
    assert!(!call.at_infinity, "{call}");
    assert_eq!(call.reason, ClassificationReason::BearingBehindCamera);
    // Anywhere between the two cameras fits; the fit started from the origin
    // and stays on the segment.
    assert!(
        call.coordinate.x > -1.0 && call.coordinate.x < 3.0,
        "{call}"
    );
    assert!(
        call.to_string().contains("behind an observing camera"),
        "{call}"
    );
}

/// When no point is usable either, the track keeps what it had, or takes the
/// bearing when it had nothing.
#[test]
fn a_track_nothing_describes_keeps_what_it_held() {
    let rays = facing_rays();
    let held = Point3::new(0.5, 0.0, 0.0);
    let call = classify_track_rays(&rays, Some((held, false)), 100.0, 25.0)
        .unwrap()
        .expect("two rays");
    assert_eq!(call.reason, ClassificationReason::LeftUnusable);
    assert!(!call.at_infinity);
    assert_eq!(call.coordinate, held);

    let call = classify_track_rays(&rays, None, 100.0, 25.0)
        .unwrap()
        .expect("two rays");
    assert_eq!(call.reason, ClassificationReason::LeftUnusable);
    assert!(call.at_infinity, "{call}");
    assert!(!call.to_string().contains("NaN"), "{call}");
}

/// A fit with no `sigma_px` reads the reconstruction's measured noise level,
/// and every version cloned from one value reads the one measurement.
#[test]
fn a_fit_classifies_at_the_reconstructions_measured_noise() {
    let scene = Scene::new();
    // The fixture's stored keypoints moved a third of a pixel off the exact
    // projections, alternately, so the level it measures is a third of a pixel.
    let mut recon = fixture_with_columns(&scene, WORLD, BITMAP_R);
    if let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() {
        for (row, mut xy) in keypoints_xy.rows_mut().into_iter().enumerate() {
            let sign = if row % 2 == 0 { 1.0 } else { -1.0 };
            xy[0] += sign / 3.0;
            xy[1] -= sign / 3.0;
        }
    }
    let edited = EditedReconstruction::new(Arc::new(recon));
    let measured = edited
        .base_reprojection_noise_px(&Progress::none())
        .expect("not cancelled")
        .expect("the fixture's finite point measures one");
    assert_eq!(
        Some(measured),
        edited
            .base
            .reprojection_noise_px(&Progress::none())
            .expect("inline pixels"),
        "the cached level is the base's own"
    );
    // A clone shares the measurement rather than taking its own.
    assert_eq!(
        edited.clone().base_reprojection_noise_px(&Progress::none()),
        Ok(Ok(measured))
    );

    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (_, report) = fit(
        &track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &FitOptions::default(),
        &Progress::none(),
    )
    .expect("a fit");
    let call = call_of(&report);
    assert!((measured - 1.0 / 3.0).abs() < 1e-3, "measured {measured}");
    assert_eq!(call.sigma_px, measured, "{call}");
    assert_eq!(call.min_depth, edited.base.min_point_depth());
    assert!(!call.at_infinity, "{call}");

    // Keypoints at the exact projections have residuals of 0, and the measure
    // is the resolution an `f32` keypoint states instead, a ten-thousandth of
    // a pixel or so, which the fit classifies at rather than refusing.
    let exact = edited_with_columns(&scene, WORLD);
    let resolution = crate::analysis::reprojection_noise::keypoint_resolution_px(&exact.base);
    assert_eq!(
        exact.base_reprojection_noise_px(&Progress::none()),
        Ok(Ok(resolution))
    );
    let (bench, label) = bench_with_point(&exact, 0);
    let (_, report) = fit(
        &track_of(&bench, &label),
        &exact,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &FitOptions::default(),
        &Progress::none(),
    )
    .expect("a fit");
    let call = call_of(&report);
    assert_eq!(call.sigma_px, resolution, "{call}");
    assert!(resolution > 0.0 && resolution < 1e-3);
    assert!(!call.at_infinity, "{call}");
}

/// A reconstruction with no finite point has no noise level to measure, and a
/// fit there asks for one rather than guessing.
#[test]
fn a_fit_over_a_reconstruction_with_no_finite_point_needs_a_noise_level() {
    let scene = far_scene();
    let edited = far_bearing_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let refused = fit(
        &track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &FitOptions::default(),
        &Progress::none(),
    )
    .expect_err("no noise level to classify at");
    assert!(
        matches!(
            &refused,
            FitError::NoNoiseLevel(why) if why.contains("no observation of a finite point")
        ),
        "{refused}"
    );
    // A level the caller gives is not a level that weights nothing.
    let refused = fit(
        &track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &FitOptions {
            sigma_px: Some(0.0),
            ..FitOptions::default()
        },
        &Progress::none(),
    )
    .expect_err("a zero noise level");
    assert!(matches!(refused, FitError::NoNoiseLevel(_)), "{refused}");
}

#[test]
fn a_fit_of_the_unsupported_depth_writes_the_bearing() {
    // The same shape, through the whole fit rather than through the
    // classification alone: what the step writes is the bearing, at the patch frame
    // size it arrived with.
    let scene = far_scene();
    let edited = far_bearing_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let mut track = track_of(&bench, &label);
    let before = patch_frame_of(&track);
    for (k, (pixel, image)) in skewed_sightings(&scene).into_iter().enumerate() {
        assert_eq!(track.observations[k].image as usize, image);
        track.observations[k]
            .track
            .as_mut()
            .expect("a track slot")
            .keypoint = Some([pixel[0] as f32, pixel[1] as f32]);
    }
    // A bar wide enough that the fit keeps the sightings where they were put,
    // so what is under test is the classification and not the walk.
    track.thresholds.max_shift_px = 64.0;

    let (fitted, report) = fit_over(&scene, &edited, &track).expect("eight sightings in");
    let call = call_of(&report);
    assert!(call.at_infinity, "the fit wrote a point: {report}");
    let after = patch_frame_of(&fitted);
    assert_eq!(after.w, 0.0);
    assert_eq!(after.half_extent, before.half_extent);
}

// ---- A bearing that carries no patch --------------------------------------

/// [`far_bearing_edited`] with the patch-frame columns stripped: the bearing a
/// node with no `patch_u_halfvec` holds, which is every row of a `sift_files`
/// value.
fn far_bearing_without_patch_frame(scene: &Scene) -> EditedReconstruction {
    let patch_frame = OrientedPatch::from_infinity_direction(
        far_direction(),
        Vector3::new(0.0, 1.0, 0.0),
        [far_angular_half(), far_angular_half()],
    );
    let observing: Vec<u32> = (0..FAR_NEAR_VIEWS as u32).collect();
    let mut recon = fixture_of(scene, far_direction(), 0.0, &observing, &patch_frame);
    recon.point_set.patch_u_halfvec_xyz = None;
    recon.point_set.patch_v_halfvec_xyz = None;
    recon.rebuild_derived_fields();
    EditedReconstruction::new(Arc::new(recon))
}

/// A bearing is a bearing because the **point** says `w = 0`, and a node with no
/// patch frames has no patch frame to read a `w` off. Reading the patch frame put the three
/// numbers under `position` and committed them back as a place one unit from the
/// world origin.
#[test]
fn a_bearing_with_no_patch_frame_is_still_a_bearing() {
    let scene = far_scene();
    let edited = far_bearing_without_patch_frame(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let payload = track.track().expect("the track stage");

    assert_eq!(payload.patch_frame, None, "the node stores no patch frame");
    assert!(
        payload.at_infinity,
        "the point's own w = 0 is what says it is a bearing"
    );
    let coordinate = payload.position.expect("a bearing has a coordinate");
    assert!(
        (coordinate.coords.norm() - 1.0).abs() < 1e-9,
        "a w = 0 row stores a unit direction, it stores {coordinate}"
    );

    // And it commits back as the row it came from.
    let (next, written) = commit(&edited, &track).expect("eight sightings in, with a coordinate");
    let point = next.point(written.point).expect("just written").point();
    assert_eq!(point.w, 0.0, "a frameless bearing commits as a bearing");
    assert!(
        (point.position.coords.norm() - 1.0).abs() < 1e-9,
        "it stores {}",
        point.position
    );

    // The two steps that need a patch still refuse, in their own words.
    assert_eq!(
        evaluate_preconditions(&track),
        Err(EvaluateError::NoPatchFrame)
    );
    assert_eq!(fit_preconditions(&track), Err(FitError::NoPatchFrame));
    assert_eq!(
        set_stage_preconditions(&track, StageKind::Cluster),
        Err(StageError::NoPatchFrame)
    );
}

/// The same node's finite twin, so the flag is read and not assumed: a `w = 1`
/// row with no patch frame is a place.
#[test]
fn a_frameless_finite_point_is_not_a_bearing() {
    let scene = far_scene();
    let patch_frame = OrientedPatch::from_center_normal(
        far_world(),
        Vector3::new(0.0, 0.0, -1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [FAR_HALF_WORLD, FAR_HALF_WORLD],
    );
    let observing: Vec<u32> = (0..FAR_NEAR_VIEWS as u32).collect();
    let mut recon = fixture_of(&scene, far_world(), 1.0, &observing, &patch_frame);
    recon.point_set.patch_u_halfvec_xyz = None;
    recon.point_set.patch_v_halfvec_xyz = None;
    recon.rebuild_derived_fields();
    let edited = EditedReconstruction::new(Arc::new(recon));

    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let payload = track.track().expect("the track stage");
    assert_eq!(payload.patch_frame, None);
    assert!(!payload.at_infinity, "a w = 1 row is a place");

    let (next, written) = commit(&edited, &track).expect("a finite commit");
    assert_eq!(
        next.point(written.point).expect("just written").point().w,
        1.0
    );
}

// ---- No effect --------------------------------------------------------------

/// A step told to do what has already been done says so and leaves the value
/// alone. The comparison cannot be exact: a pixel named on the wire or under a
/// pointer is turned into a ray, met with the patch's plane and projected back,
/// and that round trip does not return bit for bit -- which is how a drag
/// released on its own start came to report "moved by 0.000 units".
#[test]
fn a_patch_edit_that_changes_nothing_reports_no_effect() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    // The centre put back under the pixel it already projects to.
    let site = track.observations[0].site().expect("a sighting");
    let (moved, report) =
        translate_patch_to_pixel(&track, &edited, Viewpoint::Observation(0), site, None)
            .expect("the sighting's own pixel");
    assert!(!report.changed, "the patch already sits there: {report:?}");
    assert_eq!(report.moved, 0.0);
    assert_eq!(moved, track, "a no-effect step gives the track back");

    // A resize repeated: the second drag names the size the first left.
    let target = [site[0] + 3.0, site[1] + 1.0];
    let (bigger, first) = resize_patch_to_pixel(
        &track,
        &edited,
        Viewpoint::Observation(0),
        Edge::PlusU,
        target,
    )
    .expect("a usable drag");
    assert!(first.changed);
    let (again, second) = resize_patch_to_pixel(
        &bigger,
        &edited,
        Viewpoint::Observation(0),
        Edge::PlusU,
        target,
    )
    .expect("the same drag");
    assert!(
        !second.changed,
        "the patch is already that size: {second:?}"
    );
    assert_eq!(again, bigger);

    // A turn under a nanoradian is no turn.
    let (still, turn) = spin_patch(&track, &edited, 1e-12).expect("a finite angle");
    assert!(!turn.changed, "a nanoradian is not a gesture");
    assert_eq!(still, track);

    // A sighting put back within a thousandth of a pixel of where it sits.
    let nudged = [site[0] + 1e-6, site[1] - 1e-6];
    let (_, placed) = sight_observation(&track, &edited, 0, nudged).expect("a pixel on the sensor");
    assert!(
        !placed.changed,
        "the sighting already sits there: {placed:?}"
    );
}

/// The cluster stage's two hand edits, judged the same way.
#[test]
fn a_cluster_edit_that_changes_nothing_reports_no_effect() {
    let scene = Scene::new();
    let edited = edited_fixture(&scene, WORLD);
    let where_at = scene.project(0, WORLD);
    let (bench, report) =
        create_cluster(&Bench::new(), &pixel_seed(0, where_at)).expect("a usable seed");
    let track = track_of(&bench, &report.label);
    let shape = track.observations[0].shape().expect("a seed shape");

    let (same, report) = shape_observation(&track, 0, shape).expect("the shape it has");
    assert!(!report.changed, "the sighting already has that shape");
    assert_eq!(same, track);

    // An edge put back under the pixel it already reaches.
    let radius = track.cluster().expect("a cluster").radius;
    let edge = [
        where_at[0] + shape[0][0] * radius,
        where_at[1] + shape[1][0] * radius,
    ];
    let (held, report) = resize_patch_to_pixel(
        &track,
        &edited,
        Viewpoint::Observation(0),
        Edge::PlusU,
        edge,
    )
    .expect("the edge's own pixel");
    assert!(!report.changed, "the parallelogram is already that size");
    assert_eq!(held, track);
}

/// A painting that proposes the verdicts the track already carries moves
/// nothing, and the report says so rather than leaving a caller to compare two
/// tracks.
#[test]
fn a_painting_that_moves_no_verdict_reports_no_effect() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);

    let (painted, first) = apply_thresholds(&track);
    let (again, second) = apply_thresholds(&painted);
    assert!(!second.changed, "the second painting moved something");
    assert_eq!(again.observations, painted.observations);
    assert_eq!(first.changed, painted.observations != track.observations);
}

// ---- The photograph's own bounds -------------------------------------------

/// A pixel a pointer was dragged past the edge of the picture to, or a call
/// carrying two numbers of its own, names no place on the photograph: `(-500,
/// -500)` of a 128 px patch_frame is no column and no row, and the patch whose centre
/// was slid to meet that pixel's ray was flung across the reconstruction. The
/// step takes the nearest place the photograph does name, and says that it did.
#[test]
fn a_pixel_off_the_photograph_is_brought_inside_it() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let off = [-500.0, -500.0];

    let (_, report) =
        translate_patch_to_pixel(&track, &edited, Viewpoint::Observation(0), off, None)
            .expect("a finite pixel");
    assert_eq!(
        report.clamped_from,
        Some(off),
        "the move did not say it clamped"
    );
    assert!(
        report.pixel[0] >= 0.0
            && report.pixel[0] < f64::from(IMG_W)
            && report.pixel[1] >= 0.0
            && report.pixel[1] < f64::from(IMG_H),
        "the centre landed at {:?}, off the photograph",
        report.pixel
    );

    let (_, report) = sight_observation(&track, &edited, 0, off).expect("a finite pixel");
    assert_eq!(report.clamped_from, Some(off));
    assert_eq!(
        report.pixel, [CLAMP_INSET_PX; 2],
        "the nearest pixel is the corner, brought just inside it"
    );

    let (_, report) =
        resize_patch_to_pixel(&track, &edited, Viewpoint::Observation(0), Edge::PlusU, off)
            .expect("a finite pixel");
    assert_eq!(report.clamped_from, Some(off));
    assert_eq!(report.pixel, Some([CLAMP_INSET_PX; 2]));

    // And the far end is the largest pixel the sensor has rather than its width,
    // `[0, width)` being half open.
    let past = [f64::from(IMG_W) + 9.0, f64::from(IMG_H) + 9.0];
    let (_, report) = sight_observation(&track, &edited, 0, past).expect("a finite pixel");
    assert_eq!(report.clamped_from, Some(past));
    assert!(
        report.pixel[0] < f64::from(IMG_W) && report.pixel[1] < f64::from(IMG_H),
        "a pixel at the width names a column the sensor does not have: {:?}",
        report.pixel
    );

    // A pixel on the photograph is left exactly where it was named.
    let site = track.observations[0].site().expect("a sighting");
    let (_, report) = sight_observation(&track, &edited, 0, [site[0] + 2.0, site[1]])
        .expect("a pixel on the sensor");
    assert_eq!(report.clamped_from, None);
}

// ---- What a classification says --------------------------------------------

/// Every reason has a sentence, and none prints `NaN`: a bearing has no
/// distance and a bearing verdict runs no point fit, and the sentence leaves
/// those out rather than printing a number that is not one.
#[test]
fn every_reason_reads_as_a_sentence_without_nan() {
    let call = TrackClassification {
        at_infinity: true,
        coordinate: Point3::new(0.0, 0.0, 1.0),
        reason: ClassificationReason::BearingCostBelowThreshold,
        sigma_px: 0.216,
        threshold: 25.0,
        bearing_cost: 3.1,
        depth_score: 0.4,
        midpoint_bound: 0.0,
        depth_likelihood_ratio: f64::NAN,
        distance: f64::NAN,
        min_depth: 0.05,
        num_views: 10,
        max_pair_angle_deg: 0.01,
    };
    let finite = TrackClassification {
        at_infinity: false,
        coordinate: Point3::new(1.0, 2.0, 3.0),
        depth_likelihood_ratio: 131.9,
        distance: 515.2,
        depth_score: 132.0,
        ..call
    };
    let cases = [
        (call, "the bearing's cost 3.1 is under the 25 threshold"),
        (
            TrackClassification {
                reason: ClassificationReason::ScoreBelowThreshold,
                bearing_cost: 40.0,
                ..call
            },
            "depth score 0.4 and midpoint bound 0.0 under the 25 threshold",
        ),
        (
            TrackClassification {
                reason: ClassificationReason::ScoreCleared,
                ..finite
            },
            "depth score 132.0 over the 25 threshold, likelihood ratio 131.9",
        ),
        (
            TrackClassification {
                reason: ClassificationReason::MidpointBoundCleared,
                midpoint_bound: 900.0,
                depth_score: 0.0,
                ..finite
            },
            "midpoint bound 900.0 over the 25 threshold",
        ),
        (
            TrackClassification {
                reason: ClassificationReason::NoUsablePoint,
                depth_score: 40.0,
                ..call
            },
            "the point fit gave no usable point",
        ),
        (
            TrackClassification {
                reason: ClassificationReason::BearingBehindCamera,
                ..finite
            },
            "placed by a point fit with likelihood ratio 131.9",
        ),
        (
            TrackClassification {
                reason: ClassificationReason::HeldPointKept,
                ..finite
            },
            "so the track keeps the usable place it held",
        ),
        (
            TrackClassification {
                reason: ClassificationReason::LeftUnusable,
                ..call
            },
            "neither a usable point nor the bearing describes every sighting",
        ),
    ];
    for (case, phrase) in cases {
        let said = case.to_string();
        assert!(said.contains(phrase), "{said}");
        assert!(!said.contains("NaN"), "{said}");
        assert!(
            !said.contains('\n') && !said.contains("  "),
            "one line, single-spaced: {said:?}"
        );
        assert!(said.contains("at 0.216 px noise over 10 rays"), "{said}");
        assert_eq!(
            said.contains("515.200 from the observing cameras"),
            !case.at_infinity,
            "{said}"
        );
        assert!(!case.reason.name().is_empty());
    }
}

/// A caller's `sigma_px` and the scores it gives can be far outside the range
/// positional notation prints in a few characters; the sentence prints them in
/// exponent notation instead, through `Readable`.
#[test]
fn an_extreme_number_in_the_sentence_prints_in_exponent_notation() {
    let said = TrackClassification {
        at_infinity: false,
        coordinate: Point3::new(1e300, 2.0, 3.0),
        reason: ClassificationReason::ScoreCleared,
        sigma_px: 1e300,
        threshold: 25.0,
        bearing_cost: 1e40,
        depth_score: 1e40,
        midpoint_bound: 1e40,
        depth_likelihood_ratio: 1e40,
        distance: 1e300,
        min_depth: 0.05,
        num_views: 10,
        max_pair_angle_deg: 0.01,
    }
    .to_string();
    assert!(said.len() < 300, "{said}");
    assert!(said.contains("depth score 1.0e40"), "{said}");
    assert!(said.contains("at 1.000e300 px noise"), "{said}");
}

/// A sighting whose pixel gives no ray (here, one that is not a number) is not
/// in the triangulation, and two sightings with one ray between them are
/// refused in those terms rather than as one observation.
#[test]
fn sightings_that_give_too_few_rays_are_refused_as_such() {
    let scene = Scene::new();
    let views = scene.views();
    let pixel = scene.project(0, WORLD);
    let refused = super::fit::triangulate_rays(
        &[(pixel, 0), ([f64::NAN, f64::NAN], 1)],
        &views,
        TEST_SIGMA_PX,
    )
    .expect_err("one ray");
    assert_eq!(
        refused,
        FitError::TooFewRays {
            usable: 1,
            sightings: 2
        }
    );
    assert!(refused.to_string().contains("only 1 of the 2"), "{refused}");
}

/// A bench commit builds its record from the track, stating no patch surface
/// rows: a commit that keeps the point's patch frame keeps its rows, one of a
/// track whose patch was turned, as a normal step leaves it, has the old
/// surface read again from the new frame and stays measured, and one whose
/// patch was also grown so far that less than half the old surface lies
/// under it becomes unmeasured.
#[test]
fn a_commit_keeps_the_surface_of_an_unmoved_patch_and_resamples_a_turned_one() {
    use crate::reconstruction::data::test_support::{
        default_rows, stops_from, surface_rows, surface_status, with_test_patch_surface,
        with_test_view_direction_terms,
    };
    use sfmtool_sfmr_format::PatchSurfaceStatus;
    let scene = Scene::new();
    let mut recon = fixture_with_columns(&scene, WORLD, BITMAP_R);
    with_test_patch_surface(&mut recon, BITMAP_R);
    let recon = with_test_view_direction_terms(&recon);
    let edited = EditedReconstruction::new(Arc::new(recon));
    let (bench, label) = bench_with_point(&edited, 0);
    let rows_after = |next: &EditedReconstruction, point: u32| {
        let (mat, map) = next.materialize();
        let at = PointMap::Rows(map).forward(point).unwrap() as usize;
        mat.point_set.validate_patch_surface().unwrap();
        let frame = mat.point_set.stored_patch_frame(at).unwrap();
        (
            (
                surface_rows(&mat.point_set, at),
                surface_status(&mat.point_set, at),
            ),
            default_rows(&mat.point_set, at),
            frame,
        )
    };
    // The view-direction term of the committed point: its coefficients, and
    // the stops it gives one direction.
    let from = Vector3::new(0.48, -0.6, 0.64);
    let term_after = |next: &EditedReconstruction, point: u32| {
        let (mat, map) = next.materialize();
        let at = PointMap::Rows(map).forward(point).unwrap() as usize;
        let set = &mat.point_set;
        (set.view_direction_term(at), stops_from(set, at, &from))
    };
    // The term a commit would write is read without the commit.
    let term_before = |track: &EditableTrack| committed_view_direction_term(&edited, track);
    let old_term = term_after(&edited, 0);
    let old = surface_rows(&edited.base.point_set, 0);
    assert_eq!(
        surface_status(&edited.base.point_set, 0),
        PatchSurfaceStatus::Measured
    );
    let old_frame = edited.base.point_set.stored_patch_frame(0).unwrap();

    let (read, _) = evaluate_over(&scene, &edited, &track_of(&bench, &label)).expect("two in");
    let (next, report) = commit(&edited, &read).expect("two in, with a position");
    assert!(report.changed);
    let (rows, _, frame) = rows_after(&next, report.point);
    assert_eq!(frame, old_frame, "an evaluation moves no patch");
    assert_eq!(rows, (old.clone(), PatchSurfaceStatus::Measured));
    assert_eq!(term_after(&next, report.point), old_term);
    assert_eq!(term_before(&read), old_term.0);

    let mut turned = read.clone();
    let Stage::Track(payload) = &mut turned.stage else {
        panic!("an evaluated track is at the track stage");
    };
    let patch = payload.patch_frame.as_mut().expect("a patch frame");
    patch.v_axis = -patch.v_axis;
    patch.u_axis = -patch.u_axis;
    let mut grown = turned.clone();
    let (next, report) = commit(&edited, &turned).expect("the turned track commits");
    let (rows, default, frame) = rows_after(&next, report.point);
    assert_ne!(frame, old_frame, "the patch was turned");
    // A half turn about the normal: the first two coefficients change sign
    // and the direction keeps its stops.
    let (term, stops) = term_after(&next, report.point);
    assert_ne!(term, old_term.0);
    assert_eq!(term_before(&turned), term);
    assert!((stops.unwrap() - old_term.1.unwrap()).abs() < 1e-6);
    let mut expected = vec![0i8; old.0.len()];
    let carry = crate::reconstruction::carry_patch_surface_rows(
        Some(crate::reconstruction::OldPatchRows {
            frame: &old_frame,
            heights: &old.0,
            status: PatchSurfaceStatus::Measured,
        }),
        &frame,
        crate::reconstruction::PatchFrameEdit::Compared,
        &mut expected,
    );
    assert!(
        matches!(
            carry,
            crate::reconstruction::PatchSurfaceCarry::Resample { .. }
        ),
        "{carry:?}"
    );
    assert_eq!(
        rows.0 .0, expected,
        "the old surface read from the turned frame"
    );
    assert_eq!(rows.1, PatchSurfaceStatus::Measured);
    assert_ne!(rows.0, default);

    let Stage::Track(payload) = &mut grown.stage else {
        panic!("an evaluated track is at the track stage");
    };
    let patch = payload.patch_frame.as_mut().expect("a patch frame");
    patch.half_extent = patch.half_extent.map(|h| h * 2.0);
    assert_eq!(term_before(&grown), None);
    let (next, report) = commit(&edited, &grown).expect("the grown track commits");
    let (rows, default, frame) = rows_after(&next, report.point);
    assert_ne!(frame, old_frame, "the patch was grown and turned");
    assert_eq!(
        term_after(&next, report.point).0,
        None,
        "a grown patch covers another piece of surface"
    );
    assert_ne!(old, default);
    assert_eq!(rows, (default, PatchSurfaceStatus::Unmeasured));
}

// ── The noise measurement's share of a step's progress ──────────────────

/// Each phase `run` enters, in order, with the fraction of the whole its
/// `Progress` last reported before it was entered (0 before any).
fn phases_with_fractions(run: impl FnOnce(&Progress<'_>)) -> Vec<(String, f32)> {
    use crate::progress::Event;
    use std::sync::Mutex;
    let last = Mutex::new(0.0f32);
    let entered = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Fraction { of_whole } => *last.lock().unwrap() = of_whole,
        Event::Enter { phase, .. } => entered
            .lock()
            .unwrap()
            .push((phase.to_string(), *last.lock().unwrap())),
        _ => {}
    };
    run(&Progress::to(&sink));
    entered.into_inner().unwrap()
}

/// The first fit over a base measures its noise level first, in a `measure
/// noise` phase in a share of the range of its own, so the fit's own phases
/// start with the bar short of full; a second fit finds the level kept and
/// measures nothing.
#[test]
fn a_fit_measures_the_noise_in_a_share_of_its_progress_of_its_own() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let run = |edited: &EditedReconstruction| {
        phases_with_fractions(|progress| {
            fit(
                &track,
                edited,
                &scene.views(),
                &RegionPool::for_kernel_call(),
                &FitOptions::default(),
                progress,
            )
            .expect("a fit");
        })
    };
    let first = run(&edited);
    let names: Vec<&str> = first.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names[..3], ["measure noise", "read pixels", "residuals"]);
    assert!(names[3..].contains(&"localize"), "{names:?}");
    assert!(names[3..].contains(&"bitmap"), "{names:?}");
    for (phase, fraction) in &first[3..] {
        assert!(*fraction <= 0.1 + 1e-6, "{phase} entered at {fraction}");
    }

    let second = run(&edited.clone());
    assert!(
        second.iter().all(|(n, _)| n != "measure noise"),
        "{second:?}"
    );
}

/// An upgrade over a base that has not measured its noise level measures it
/// first, in a share of the range of its own, before the triangulation and
/// the fit it ends with.
#[test]
fn an_upgrade_measures_the_noise_in_a_share_of_its_progress_of_its_own() {
    let scene = Scene::new();
    let edited = edited_with_columns(&scene, WORLD);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    let (cluster, _) =
        stage_over(&scene, &edited, &track, StageKind::Cluster).expect("a downgrade");
    assert!(edited.base_reprojection_noise_is_unmeasured());
    let entered = phases_with_fractions(|progress| {
        set_stage(
            &cluster,
            &edited,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            StageKind::Track,
            &FitOptions::default(),
            progress,
        )
        .expect("two observations in");
    });
    let names: Vec<&str> = entered.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names[..3], ["measure noise", "read pixels", "residuals"]);
    assert_eq!(
        names.iter().filter(|&&n| n == "measure noise").count(),
        1,
        "{names:?}"
    );
    assert!(names[3..].contains(&"bitmap"), "{names:?}");
    for (phase, fraction) in &entered[3..] {
        assert!(*fraction <= 0.1 + 1e-6, "{phase} entered at {fraction}");
    }
}

/// Labels the file does not store, each with the error and the sentence that
/// every step and commit of a measurement or an annotation refuses it with.
fn refused_labels() -> Vec<(String, StoredLabelError, String)> {
    let control = |character, index| StoredLabelError::ControlCharacter { character, index };
    let holds = |code: &str| {
        format!(
            "a label must not hold a control character, and this one holds {code} at index 1, \
             counting characters from 0"
        )
    };
    let blank = "a label must not be empty or only white space".to_string();
    vec![
        (String::new(), StoredLabelError::Blank, blank.clone()),
        (" \t\n".into(), StoredLabelError::Blank, blank),
        (
            "é".repeat(513),
            StoredLabelError::TooLong { characters: 513 },
            "a label has at most 512 characters, and this one has 513".into(),
        ),
        ("é\0a".into(), control('\0', 1), holds("U+0000")),
        ("é\na".into(), control('\n', 1), holds("U+000A")),
        ("é\ta".into(), control('\t', 1), holds("U+0009")),
        ("é\u{85}a".into(), control('\u{85}', 1), holds("U+0085")),
        (
            "é\u{2028}a".into(),
            StoredLabelError::LineBreak {
                character: '\u{2028}',
                index: 1,
            },
            "a label is one line of text, and this one holds the line break U+2028 at index 1, \
             counting characters from 0"
                .into(),
        ),
    ]
}
