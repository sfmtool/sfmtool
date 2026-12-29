// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Fill Surface Gaps through [`AppState::start_op`]: the version of a run that
//! writes a fill-in and of one that writes none, the sites kept with it, Undo
//! back out of it, the pending edits merged, the failed entries of a cancel and
//! of an unreadable photograph, and the refusals.
//!
//! What a run gives and its sentence are the op's, and are tested with it
//! (`crates/sfmtool-ops/tests/fill_surface_gaps_ops.rs`), over the same scene;
//! which pairs are sites and how a fill-in is measured are core's.

use std::sync::Arc;

use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::progress::Progress;
use sfmtool_core::{ObservationSource, SfmrReconstruction};
use sfmtool_params::serde_json::json;

use super::{newest, op_refusal, versions, ConfiguredOp, OpRun};
use crate::background::Finished;
use crate::progress::Collector;
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::AppState;
use crate::test_support::phase_rows;

#[path = "../../../../../../sfmtool-ops/tests/support/gap_scene.rs"]
mod gap_scene;

use gap_scene::{gap_recon, photographs, DEPTH, SIZE};

#[cfg(feature = "mcp")]
#[path = "../../../../../../sfmtool-ops/tests/support/gap_report.rs"]
mod gap_report;

#[cfg(feature = "mcp")]
pub(crate) use gap_report::mixed_report;

fn fill() -> ConfiguredOp {
    ConfiguredOp::at_defaults(&sfmtool_ops::FillSurfaceGaps)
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

/// A state holding the scene with every patch surface measured and every
/// photograph cached: one site, between points 1 and 2.
pub(crate) fn gap_state() -> (AppState, ReconId) {
    state_of(gap_recon(true), None)
}

/// Runs the op at its defaults on `id` to its end.
fn run(state: &mut AppState, id: ReconId) {
    state.start_op(id, &fill()).expect("not refused");
    state.finish_background_tasks();
}

/// [`gap_state`] after a run at the defaults has landed.
pub(crate) fn filled_state() -> (AppState, ReconId) {
    let (mut state, id) = gap_state();
    run(&mut state, id);
    (state, id)
}

/// The values kept with the version at the cursor.
fn values(state: &AppState) -> &OpRun {
    let version = state.scene[0].history.current_version();
    version.op_run.as_ref().expect("a run made it")
}

/// A run pushes one version: a new base with the input's points at their
/// indexes and the fill-in after them, an entry that says what was written,
/// the sites kept with the version, and the selection where it was. Undo
/// returns the base the node had.
#[test]
fn a_run_pushes_one_version_and_undo_restores_the_old_base() {
    let (mut state, id) = gap_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    state.selected_point = Some(PointRef::new(id, 1));

    run(&mut state, id);

    let node = &state.scene[0];
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert_eq!(versions(&state), 2, "{}", entry.text);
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
    assert_eq!(
        node.history.current_version().label,
        "Filled the surface gaps of demo"
    );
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
    let kept = values(&state);
    assert_eq!(kept.summary()["accepted"], json!(1));
    assert_eq!(kept.summary()["sites"], json!({ "count": 1 }));
    let sites = kept.list("sites").expect("the sites");
    assert_eq!(sites[0]["neighbours"], json!([1, 2]));
    assert_eq!(sites[0]["outcome"]["point"], json!(3));

    state.undo(id).expect("one version to take back");
    assert!(
        Arc::ptr_eq(&before, &state.scene[0].edited().base),
        "Undo did not return to the value before the run"
    );
    state.redo(id).expect("one version to redo");
    assert_eq!(state.scene[0].point_count(), 4);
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

/// A run that writes no fill-in pushes a version of the same reconstruction,
/// whose label says so, as the entry does; with an edit pending the version
/// holds it merged, and says that too.
#[test]
fn a_run_that_writes_no_fill_in_pushes_a_version_that_says_so() {
    let (mut state, id) = filled_state();
    let filled = Arc::clone(&state.scene[0].edited().base);
    run(&mut state, id);

    assert_eq!(versions(&state), 3);
    let node = &state.scene[0];
    assert!(Arc::ptr_eq(&filled, &node.edited().base));
    let label = &node.history.current_version().label;
    // The first run's fill-in is in the gap, so the pair is refused, and the
    // fill-in is too close to each neighbour to be a pair's site.
    assert!(
        label.starts_with("Filled the surface gaps of demo: 0 fill-ins written at 0 sites of "),
        "{label}"
    );
    assert!(label.contains("1 covered"), "{label}");
    assert!(!label.contains("agreeing"), "{label}");
    let entry = newest(&state);
    assert!(
        !entry.failed && entry.text.contains(label),
        "{}",
        entry.text
    );

    // Surfaces that are all unmeasured give no pair.
    let (mut state, id) = state_of(gap_recon(false), None);
    state
        .delete_point(PointRef::new(id, 0))
        .expect("a live point");
    state.selected_point = Some(PointRef::new(id, 2));
    run(&mut state, id);
    assert_eq!(versions(&state), 3);
    let node = &state.scene[0];
    assert!(!node.edited().has_edits(), "the edits are still pending");
    assert_eq!(node.point_count(), 2);
    assert_eq!(state.selected_point, Some(PointRef::new(id, 1)));
    assert_eq!(
        node.history.current_version().label,
        "Filled the surface gaps of demo: 0 fill-ins written at 0 sites of 0 pairs, 2 points \
         with no measured patch surface; pending edits merged"
    );
}

/// The pending edits are merged before the run, so the fill-in's index is the
/// one after the surviving points, and the selection follows. The phases are
/// the decode, the merge and core's, and the version is what core gives.
#[test]
fn a_pending_point_edit_is_merged_and_the_run_gives_what_core_gives() {
    let (mut state, id) = gap_state();
    // The far patch is the first point, so the merge moves the two
    // neighbours' indexes down by one.
    state
        .delete_point(PointRef::new(id, 0))
        .expect("a live point");
    state.selected_point = Some(PointRef::new(id, 2));
    let (merged, _) = state.scene[0].edited().materialize();

    let (_, job) = state.op_job(id, &fill()).expect("not refused");
    let collector = Collector::new(false);
    let Finished::RanOp(ran) = job(&collector.progress()) else {
        panic!("the run did not finish");
    };
    let detail = collector.take();
    let phases: Vec<&str> = (phase_rows(&detail).iter())
        .filter(|(_, depth, _)| *depth == 0)
        .map(|(name, _, _)| *name)
        .collect();
    assert_eq!(phases[..2], ["decode images", "materialise"]);
    assert_eq!(phases.last(), Some(&"read regions"));
    let given = ran.next.expect("a fill-in was written").0;

    let every: Vec<usize> = (0..merged.image_count()).collect();
    let decoded = (state.view_sources_for(id, &every))
        .and_then(|sources| sources.decode(&Progress::none()))
        .expect("every photograph is cached");
    let (by_core, _) = sfmtool_core::bench::fill_surface_gaps(
        &merged,
        &decoded.views(),
        &RegionPool::for_kernel_call(),
        &Default::default(),
        &Progress::none(),
    )
    .expect("the scene is taken");
    let hash = |recon: &SfmrReconstruction| recon.content_xxh128().unwrap().content_xxh128;
    assert_eq!(hash(&given), hash(&by_core));

    run(&mut state, id);
    let node = &state.scene[0];
    assert!(!newest(&state).failed, "{}", newest(&state).text);
    assert_eq!(versions(&state), 3);
    assert!(!node.edited().has_edits(), "the edits are still pending");
    assert_eq!(node.edited().base.point_count(), 3);
    assert_eq!(state.selected_point, Some(PointRef::new(id, 1)));
    let sites = values(&state).list("sites").expect("the sites");
    assert_eq!(sites[0]["neighbours"], json!([0, 1]));
    assert_eq!(sites[0]["outcome"]["point"], json!(2));
}

#[test]
fn a_cancelled_run_pushes_no_version_and_writes_a_failed_entry() {
    let (mut state, id) = gap_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    state.start_op(id, &fill()).expect("not refused");
    state.cancel_background_tasks();
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert_eq!(entry.text, "Fill surface gaps of demo cancelled");
}

#[test]
fn a_photograph_that_cannot_be_read_fails_the_run_and_names_the_image() {
    let (mut state, id) = state_of(gap_recon(true), Some(1));
    let name = state.scene[0].recon().image_set.images[1].name.clone();
    run(&mut state, id);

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

/// Each reconstruction the op cannot run on is refused at the start, with a
/// failed entry in the words that grey the menu entry, which say what to run
/// first where there is something, and no task.
#[test]
fn a_reconstruction_that_lacks_what_a_fill_in_needs_is_refused_at_the_start() {
    let flat = || {
        let (pool, progress) = (RegionPool::for_kernel_call(), Progress::none());
        let dropped = gap_recon(true).drop_patch_surfaces(None, &pool, &progress);
        dropped.expect("the surfaces drop").0
    };
    let mut no_frames = flat();
    no_frames.point_set.patch_u_halfvec_xyz = None;
    no_frames.point_set.patch_v_halfvec_xyz = None;
    let mut no_keypoints = flat();
    let images = no_keypoints.image_count();
    no_keypoints.point_set.keypoints_xy = None;
    no_keypoints.point_set.observations = ObservationSource::SiftFiles {
        feature_indexes: vec![0; no_keypoints.point_set.tracks.len()],
        feature_tool_hashes: vec![[0; 16]; images],
        sift_content_hashes: vec![[0; 16]; images],
    };
    let mut no_pose = gap_recon(true);
    for image in &mut no_pose.image_set.images {
        image.translation_xyz.x = f64::NAN;
    }
    for (recon, why) in [
        (
            flat(),
            "The reconstruction holds no patch surface; convert it to patch surfaces and refine \
             its normals with the masked-plane normal first.",
        ),
        (
            no_frames,
            "The points carry no patch frame, so there is no patch to fill between.",
        ),
        (
            no_keypoints,
            "Filling surface gaps needs an embedded_patches reconstruction; this one's \
             observations are .sift features, so convert it to embedded patches first.",
        ),
        (no_pose, "No image of this reconstruction carries a pose."),
    ] {
        let (mut state, id) = state_of(recon, None);
        assert_eq!(
            op_refusal(&state.scene[0], None, &fill()).as_deref(),
            Some(why)
        );
        let message = state.start_op(id, &fill()).expect_err("refused");
        assert_eq!(message, format!("Fill surface gaps of demo refused: {why}"));
        let entry = newest(&state);
        assert!(entry.failed && entry.text == message, "{}", entry.text);
        assert_eq!(state.busy_refusal(id), None, "a refused run started a task");
    }
    let (state, _) = gap_state();
    assert_eq!(op_refusal(&state.scene[0], None, &fill()), None);
}
