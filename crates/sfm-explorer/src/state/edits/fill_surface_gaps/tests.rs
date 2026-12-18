// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Fill Surface Gaps in the viewer: one version per run that writes a
//! fill-in, the report kept with it and found from the versions after it,
//! Undo back out of it, a run that writes none, the overlay folded in, the
//! failed entries of a cancel, of a refusal and of an unreadable photograph,
//! and the Action Log's sentence.
//!
//! Which pairs are sites and how a fill-in is measured are core's, and are
//! tested there (`crates/sfmtool-core/src/bench/tests/fill_surface_gaps.rs`).
//! The fixture is the smallest scene with one site: a textured plane seen by
//! eight pinholes, with a measured patch far from the others and two more
//! 2.4 half-extents apart.

use std::sync::{Arc, OnceLock};

use nalgebra::{Point3, UnitQuaternion, Vector3};
use ndarray::Array2;

use sfmtool_core::bench::{
    FillIn, FillInDrop, FillOutcome, FillSite, FillSurfaceGapsOptions, FillSurfaceGapsReport,
    SiteRefusals, SurfaceAgreement,
};
use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::{CameraIntrinsics, CameraModel};
use sfmtool_core::patch::cloud::OrientedPatch;
use sfmtool_core::{ObservationSource, SfmrReconstruction, TrackObservation};

use super::{fill_summary, worst_first};
use crate::action_log::Entry;
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::AppState;

/// The photographs' edge, in pixels.
const SIZE: u32 = 256;
/// The pinholes' focal length, in pixels.
const FOCAL: f64 = 200.0;
/// The plane's depth along world `+z`, which every camera looks down.
const DEPTH: f64 = 4.0;
/// The patches' half-extent: 12.5 px in every photograph.
const HALF: f64 = 0.25;
/// The camera centres, on the plane `z = 0`.
const CENTRES: [[f64; 2]; 8] = [
    [1.2, 0.0],
    [-1.2, 0.0],
    [0.0, 1.2],
    [0.0, -1.2],
    [0.85, 0.85],
    [-0.85, 0.85],
    [0.85, -0.85],
    [-0.85, -0.85],
];
/// The patches' centres on the plane: the last two are a site, 2.4
/// half-extents apart, and the first is more than `max_separation` from both.
const TILES: [[f64; 2]; 3] = [[0.2, 1.1], [-0.3, 0.0], [0.3, 0.0]];

/// The plane's grey level at world `(x, y)`: three sinusoids whose periods
/// are 10 to 18 px in the photographs.
fn texture(x: f64, y: f64) -> f64 {
    127.5 + 55.0 * (x * 17.0).sin() + 45.0 * (y * 23.0).cos() + 25.0 * ((x + y) * 31.0).sin()
}

/// The fixture's reconstruction: [`SfmrReconstruction::demo`]'s eight images
/// re-posed at [`CENTRES`], all looking down world `+z` through one pinhole,
/// and [`TILES`] as its points, each observed by every image at its exact
/// projection, with a patch frame facing the cameras and a flat patch
/// surface, measured where `measured`.
fn gap_recon(measured: bool) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(TILES.len());
    recon.image_set.cameras = vec![CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: f64::from(SIZE) / 2.0,
            principal_point_y: f64::from(SIZE) / 2.0,
        },
        width: SIZE,
        height: SIZE,
        rolling_shutter: None,
    }];
    assert_eq!(recon.image_set.images.len(), CENTRES.len());
    // A half-turn about x puts the camera's -z axis along world +z.
    let rotation = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
    for (image, centre) in recon.image_set.images.iter_mut().zip(CENTRES) {
        image.camera_index = 0;
        image.quaternion_wxyz = rotation;
        image.translation_xyz = -(rotation * Vector3::new(centre[0], centre[1], 0.0));
    }

    let normal = Vector3::new(0.0, 0.0, -1.0);
    let set = &mut recon.point_set;
    let images = CENTRES.len();
    for (point, tile) in set.points.iter_mut().zip(TILES) {
        point.position = Point3::new(tile[0], tile[1], DEPTH);
        point.w = 1.0;
        point.normal = normal.cast();
    }
    set.tracks = (0..TILES.len())
        .flat_map(|p| {
            (0..images).map(move |image| TrackObservation {
                image_index: image as u32,
                point_index: p as u32,
            })
        })
        .collect();
    set.observation_counts = vec![images as u32; TILES.len()];
    let mut keypoints = Array2::<f32>::zeros((set.tracks.len(), 2));
    for (row, track) in set.tracks.iter().enumerate() {
        let image = &recon.image_set.images[track.image_index as usize];
        let point = set.points[track.point_index as usize].position;
        let cam = image.quaternion_wxyz * point.coords + image.translation_xyz;
        let (x, y) = recon.image_set.cameras[0]
            .ray_to_pixel([cam.x, cam.y, cam.z])
            .expect("every camera sees every patch");
        keypoints[[row, 0]] = x as f32;
        keypoints[[row, 1]] = y as f32;
    }
    set.keypoints_xy = Some(keypoints);
    let mut u = Array2::<f32>::zeros((TILES.len(), 3));
    let mut v = Array2::<f32>::zeros((TILES.len(), 3));
    for (p, point) in set.points.iter().enumerate() {
        let patch =
            OrientedPatch::from_center_normal(point.position, normal, Vector3::y(), [HALF, HALF]);
        for c in 0..3 {
            u[[p, c]] = (patch.u_axis[c] * HALF) as f32;
            v[[p, c]] = (patch.v_axis[c] * HALF) as f32;
        }
    }
    set.patch_u_halfvec_xyz = Some(u);
    set.patch_v_halfvec_xyz = Some(v);
    set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; images],
    };
    recon.metadata.feature_source = "embedded_patches".to_string();
    recon.rebuild_derived_fields();

    let mut recon = recon
        .to_patch_surfaces(&sfmtool_core::progress::Progress::none())
        .expect("every point has a frame");
    if measured {
        let mut surface = recon
            .point_set
            .patch_surface()
            .expect("just converted")
            .clone();
        surface.status.fill(1);
        recon.point_set.patch_surface = Some(Arc::new(surface));
        recon
            .point_set
            .validate_patch_surface()
            .expect("default rows may be measured");
    }
    recon
}

/// What each camera of [`gap_recon`] sees of the textured plane, as the RGB
/// bytes of a [`SIZE`] by [`SIZE`] photograph.
fn photographs() -> &'static Vec<Vec<u8>> {
    static PHOTOGRAPHS: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
    PHOTOGRAPHS.get_or_init(|| {
        let recon = gap_recon(true);
        let camera = &recon.image_set.cameras[0];
        recon
            .image_set
            .images
            .iter()
            .map(|image| {
                let world_from_cam = image.quaternion_wxyz.inverse();
                let centre = image.camera_center();
                let mut data = Vec::with_capacity((SIZE * SIZE * 3) as usize);
                for row in 0..SIZE {
                    for col in 0..SIZE {
                        let ray = camera
                            .pixel_to_ray(f64::from(col) + 0.5, f64::from(row) + 0.5)
                            .unwrap();
                        let d = world_from_cam * Vector3::from(ray);
                        let t = (DEPTH - centre.z) / d.z;
                        let grey = texture(centre.x + t * d.x, centre.y + t * d.y)
                            .clamp(0.0, 255.0)
                            .round() as u8;
                        data.extend([grey; 3]);
                    }
                }
                data
            })
            .collect()
    })
}

/// A state holding one node of `recon`, with the plane's photograph cached
/// for every image but `missing`, which then has no file to be read from
/// either.
fn state_of(recon: SfmrReconstruction, missing: Option<usize>) -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    for (image, photograph) in photographs().iter().enumerate() {
        if Some(image) != missing {
            let photograph = ImageU8::new(SIZE, SIZE, 3, photograph.clone()).unwrap();
            state.insert_photograph(id, image, photograph);
        }
    }
    (state, id)
}

/// A state holding [`gap_recon`] with every patch surface measured and every
/// photograph cached: one site, between points 1 and 2.
pub(crate) fn gap_state() -> (AppState, ReconId) {
    state_of(gap_recon(true), None)
}

/// [`gap_state`] after a run at the defaults has landed.
pub(crate) fn filled_state() -> (AppState, ReconId) {
    let (mut state, id) = gap_state();
    state
        .start_fill_surface_gaps(id, &FillSurfaceGapsOptions::default())
        .expect("the fixture holds measured patch surfaces");
    state.finish_background_tasks();
    (state, id)
}

/// The newest Action Log entry.
fn newest(state: &AppState) -> &Entry {
    state.action_log.entries().next_back().expect("an entry")
}

fn versions(state: &AppState) -> usize {
    state.scene[0].history.versions().len()
}

/// A run pushes one version: a new base holding the input's points at their
/// indexes and the fill-in after them, with the run's report kept under that
/// version's serial, an entry that says what was written, and the selection
/// where it was. Undo returns the base the node had and leaves no report for
/// that version; redo brings both back.
#[test]
fn a_run_pushes_one_version_keeps_its_report_and_undo_restores_the_old_base() {
    let (mut state, id) = gap_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    state.selected_point = Some(PointRef::new(id, 1));
    assert!(state.scene[0].fill_surface_gaps_run().is_none());

    state
        .start_fill_surface_gaps(id, &FillSurfaceGapsOptions::default())
        .expect("the fixture holds measured patch surfaces");
    state.finish_background_tasks();

    let node = &state.scene[0];
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert_eq!(versions(&state), 2, "{}", entry.text);
    assert!(!Arc::ptr_eq(&before, &node.edited().base));
    assert!(node.edited().deleted_points.is_empty() && node.edited().added.points.is_empty());
    assert_eq!(node.point_count(), 4, "one fill-in after the three points");
    for p in 0..3 {
        assert_eq!(
            node.recon().point_set.points[p],
            before.point_set.points[p],
            "point {p} moved"
        );
    }
    // The fill-in is on the plane, between its neighbours.
    let fill_in = node.recon().point_set.points[3].position;
    assert!(
        fill_in.x.abs() < 0.1 && fill_in.y.abs() < 0.1 && (fill_in.z - DEPTH).abs() < 0.05,
        "{fill_in}"
    );
    let version = node.history.current_version();
    assert_eq!(version.label, "Filled the surface gaps of demo");
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, 1)),
        "the run moved the selection"
    );
    assert!(
        entry.text.starts_with(
            "Filled the surface gaps of demo: 1 fill-in written at 1 site of 1 pair, 1 of them \
             agreeing with both neighbours within 3 sigma, worst agreement: point 3 at "
        ),
        "{}",
        entry.text
    );

    let run = node.fill_surface_gaps_run().expect("the run's report");
    assert_eq!(run.serial, version.serial);
    assert_eq!(run.noise_bar_sigmas, 3.0);
    assert_eq!(run.report.accepted(), 1);
    let (site, written) = run.report.fill_ins().next().expect("one fill-in");
    assert_eq!((site.neighbours, written.point), ([1, 2], 3));
    assert_eq!(node.fill_surface_gaps_runs.len(), 1);

    state.undo(id).expect("one version to take back");
    assert!(
        Arc::ptr_eq(&before, &state.scene[0].edited().base),
        "Undo did not return to the value before the run"
    );
    assert_eq!(state.scene[0].point_count(), 3);
    assert!(
        state.scene[0].fill_surface_gaps_run().is_none(),
        "a report was found for a version before its run"
    );
    state.redo(id).expect("one version to redo");
    assert_eq!(state.scene[0].point_count(), 4);
    assert!(state.scene[0].fill_surface_gaps_run().is_some());
}

/// A selection on a fill-in is dropped by the undo that removes the point,
/// and the fill-in's id is that of the version the run made.
#[test]
fn undo_drops_a_selection_on_a_fill_in() {
    let (mut state, id) = filled_state();
    state.select_point(PointRef::new(id, 3));
    assert_eq!(state.selected_point, Some(PointRef::new(id, 3)));
    let name = crate::scene::point_id(&state.scene[0], 3);
    assert!(name.ends_with("_3"), "{name}");

    state.undo(id).expect("one version to take back");
    assert_eq!(
        state.selected_point, None,
        "the selection was carried back to an index that holds nothing"
    );
}

/// A later version still finds the run's report, and a second run that adds
/// nothing pushes no version and leaves the first run's report in place.
#[test]
fn a_run_that_writes_no_fill_in_pushes_no_version_and_keeps_no_report() {
    let (mut state, id) = filled_state();
    let first = state.scene[0].history.current_version().serial;

    state
        .start_fill_surface_gaps(id, &FillSurfaceGapsOptions::default())
        .expect("the gate holds as before");
    state.finish_background_tasks();

    assert_eq!(
        versions(&state),
        2,
        "a run that added nothing made a version"
    );
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    // The first run's fill-in is in the gap, so the pair is refused, and the
    // fill-in is too close to each neighbour to be a pair's site.
    assert!(
        entry
            .text
            .starts_with("Filled the surface gaps of demo: 0 fill-ins written at 0 sites of "),
        "{}",
        entry.text
    );
    assert!(entry.text.contains("1 covered"), "{}", entry.text);
    assert!(!entry.text.contains("agreeing"), "{}", entry.text);
    let node = &state.scene[0];
    assert_eq!(node.fill_surface_gaps_runs.len(), 1);
    assert_eq!(
        node.fill_surface_gaps_run().expect("the first run").serial,
        first
    );

    // A point edit later, the report is still the one behind the cursor.
    state
        .delete_point(PointRef::new(id, 0))
        .expect("a live point");
    assert_eq!(versions(&state), 3);
    assert_eq!(
        state.scene[0]
            .fill_surface_gaps_run()
            .expect("the run behind the cursor")
            .serial,
        first
    );
}

/// A reconstruction whose patch surfaces are all unmeasured passes the gate
/// and has no pair: no version, and an entry that counts the points.
#[test]
fn unmeasured_surfaces_give_no_pair_and_no_version() {
    let (mut state, id) = state_of(gap_recon(false), None);
    state
        .start_fill_surface_gaps(id, &FillSurfaceGapsOptions::default())
        .expect("the gate asks for patch surfaces, not measured ones");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert_eq!(
        entry.text,
        "Filled the surface gaps of demo: 0 fill-ins written at 0 sites of 0 pairs, 3 points \
         with no measured patch surface"
    );
    assert!(state.scene[0].fill_surface_gaps_runs.is_empty());
}

/// The overlay is folded in before the run, so the fill-in's index is the
/// one after the surviving points, and the selection follows the fold.
#[test]
fn a_pending_point_edit_is_folded_in_and_the_selection_follows_it() {
    let (mut state, id) = gap_state();
    // The far patch is the first point, so the fold moves the two
    // neighbours' indexes down by one.
    state
        .delete_point(PointRef::new(id, 0))
        .expect("a live point");
    state.selected_point = Some(PointRef::new(id, 2));

    state
        .start_fill_surface_gaps(id, &FillSurfaceGapsOptions::default())
        .expect("the gate reads the value at the cursor");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert!(!newest(&state).failed, "{}", newest(&state).text);
    assert_eq!(versions(&state), 3);
    assert!(
        node.edited().deleted_points.is_empty(),
        "the overlay was kept"
    );
    assert_eq!(node.edited().base.point_count(), 3);
    assert_eq!(state.selected_point, Some(PointRef::new(id, 1)));
    let run = node.fill_surface_gaps_run().expect("the run's report");
    let (site, fill_in) = run.report.fill_ins().next().expect("one fill-in");
    assert_eq!((site.neighbours, fill_in.point), ([0, 1], 2));
}

#[test]
fn a_cancelled_run_pushes_no_version_and_writes_a_failed_entry() {
    let (mut state, id) = gap_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    state
        .start_fill_surface_gaps(id, &FillSurfaceGapsOptions::default())
        .expect("the fixture holds measured patch surfaces");
    state.cancel_background_tasks();
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
    assert!(state.scene[0].fill_surface_gaps_runs.is_empty());
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert_eq!(entry.text, "Fill surface gaps of demo cancelled");
}

#[test]
fn a_photograph_that_cannot_be_read_fails_the_run_and_names_the_image() {
    let (mut state, id) = state_of(gap_recon(true), Some(1));
    let name = state.scene[0].recon().image_set.images[1].name.clone();
    state
        .start_fill_surface_gaps(id, &FillSurfaceGapsOptions::default())
        .expect("the gate reads no photograph");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Fill surface gaps of demo refused: ")
            && entry.text.contains(&name),
        "{}",
        entry.text
    );
}

/// The gate's reasons a node can be made to give, each refused at the start
/// with a failed entry and no task: no patch surfaces, and a setting the run
/// does not take, in the core's sentence.
#[test]
fn a_node_without_patch_surfaces_and_a_bad_setting_are_refused_at_the_start() {
    let recon = gap_recon(true)
        .drop_patch_surfaces(
            None,
            &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
            &sfmtool_core::progress::Progress::none(),
        )
        .expect("the surfaces drop")
        .0;
    let (mut state, id) = state_of(recon, None);
    let refusal = state
        .fill_surface_gaps_refusal(id)
        .expect("no patch surfaces");
    assert!(
        refusal.starts_with("This reconstruction holds no patch surfaces."),
        "{refusal}"
    );
    let message = state
        .start_fill_surface_gaps(id, &FillSurfaceGapsOptions::default())
        .expect_err("refused");
    assert_eq!(
        message,
        format!("Fill surface gaps of demo refused: {refusal}")
    );
    let entry = newest(&state);
    assert!(entry.failed && entry.text == message, "{}", entry.text);

    let (mut state, id) = gap_state();
    assert_eq!(state.fill_surface_gaps_refusal(id), None);
    let message = state
        .start_fill_surface_gaps(
            id,
            &FillSurfaceGapsOptions {
                max_separation: 1.0,
                ..Default::default()
            },
        )
        .expect_err("max_separation is under min_separation");
    assert_eq!(
        message,
        "Fill surface gaps of demo refused: max_separation is 1, and it must be \
         min_separation or more"
    );
    assert!(newest(&state).failed);
    assert_eq!(versions(&state), 1);
    assert_eq!(state.busy_refusal(id), None, "a refused run started a task");
}

/// A site between `a` and `b`, accepted as `point` with agreements `z`, or
/// dropped.
fn site(a: u32, b: u32, outcome: Result<(u32, [Option<f32>; 2]), FillInDrop>) -> FillSite {
    FillSite {
        neighbours: [a, b],
        centre: [0.0; 3],
        half_extent: 0.25,
        gap_px: 0.1,
        outcome: match outcome {
            Ok((point, z)) => FillOutcome::Accepted(FillIn {
                point,
                views: 4,
                added_by_search: 0,
                included_share: 0.9,
                moved_half_extents: 0.1,
                agreement: z.map(|z| {
                    z.map(|z| SurfaceAgreement {
                        parallax_px: z * 0.15,
                        z,
                        texels: 100,
                    })
                }),
            }),
            Err(drop) => FillOutcome::Dropped(drop),
        },
    }
}

/// A report of four fill-ins and three dropped sites, with refusals of three
/// kinds.
pub(crate) fn mixed_report() -> FillSurfaceGapsReport {
    FillSurfaceGapsReport {
        points_at_infinity: 2,
        unmeasured_points: 1,
        candidate_pairs: 16,
        refusals: SiteRefusals {
            too_close: 5,
            depth_edge: 3,
            crease: 1,
            ..Default::default()
        },
        sites: vec![
            site(0, 1, Ok((10, [Some(0.5), Some(-1.0)]))),
            site(
                1,
                2,
                Err(FillInDrop::NotConverged {
                    moved_half_extents: 0.2,
                }),
            ),
            site(2, 3, Ok((11, [Some(-4.3), Some(0.2)]))),
            site(3, 4, Ok((12, [None, None]))),
            site(
                4,
                5,
                Err(FillInDrop::TooFewViews {
                    views: 2,
                    needed: 3,
                }),
            ),
            site(5, 6, Ok((13, [None, Some(2.0)]))),
            site(
                6,
                7,
                Err(FillInDrop::NotConverged {
                    moved_half_extents: 0.3,
                }),
            ),
        ],
        colour_test: None,
    }
}

/// Worst first is by the larger `|z|`, descending, a fill-in with no
/// agreement last.
#[test]
fn worst_first_orders_by_the_larger_abs_z_and_puts_no_agreement_last() {
    let report = mixed_report();
    let order: Vec<u32> = worst_first(&report)
        .into_iter()
        .map(|(_, fill_in)| fill_in.point)
        .collect();
    assert_eq!(order, [11, 13, 10, 12]);
}

/// The sentence names every count that is not zero, the drops and the
/// refusals by reason in the report's order, and the three fill-ins that
/// agree worst; a count of zero is left out.
#[test]
fn the_sentence_counts_the_run_and_names_the_worst_fill_ins() {
    assert_eq!(
        fill_summary(&mixed_report(), 3.0),
        "4 fill-ins written at 7 sites of 16 pairs, 1 of them agreeing with both neighbours \
         within 3 sigma, 3 sites dropped (2 not converged, 1 too few views), 9 pairs refused \
         (5 too close, 3 depth edge, 1 crease), 2 points at infinity skipped, 1 point with no \
         measured patch surface, worst agreement: point 11 at 4.3 sigma, point 13 at 2.0 \
         sigma, point 10 at 1.0 sigma"
    );
    // The bar is the run's own.
    assert!(
        fill_summary(&mixed_report(), 0.75)
            .contains("0 of them agreeing with both neighbours within 0.75 sigma"),
        "{}",
        fill_summary(&mixed_report(), 0.75)
    );
    // A run whose colour test could not be read says so at the end.
    let missing = FillSurfaceGapsReport {
        colour_test: Some(sfmtool_core::bench::MaskedPlaneColourTest::PhotographsMissing),
        ..mixed_report()
    };
    assert_eq!(
        fill_summary(&missing, 3.0),
        format!(
            "{}, visibility bits decided by cell shift, as the colour test was not read and \
             needs the photograph of every image a point observes",
            fill_summary(&mixed_report(), 3.0)
        )
    );
    let empty = FillSurfaceGapsReport {
        points_at_infinity: 0,
        unmeasured_points: 0,
        candidate_pairs: 0,
        refusals: SiteRefusals::default(),
        sites: Vec::new(),
        colour_test: None,
    };
    assert_eq!(
        fill_summary(&empty, 3.0),
        "0 fill-ins written at 0 sites of 0 pairs"
    );
}
