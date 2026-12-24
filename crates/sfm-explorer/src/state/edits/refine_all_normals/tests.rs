// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Refine All Normals in the viewer: one version per run of each step, Undo
//! back out of it, the overlay folded in with the selection following it, the
//! failed entries of a cancel and of an unreadable photograph, and the refusal
//! in the menu's words. The Action Log's sentence is the op's, and is tested
//! with it (`crates/sfmtool-ops/tests/run_contract.rs`).
//!
//! The step on each point is core's, and is tested there
//! (`crates/sfmtool-core/src/bench/tests/refine_normals.rs`). The fixture is
//! Refit All Points', whose photographs are a pattern in screen space rather
//! than views of one surface, so which outcome each point gets is not
//! asserted here, only that a pairwise-flow run reports outcomes that only
//! that step has.

use std::sync::Arc;

use sfmtool_core::SfmrReconstruction;

use crate::action_log::Entry;
use crate::normal_step::NormalStep;
use crate::scene::{PointRef, SceneNode};
use crate::state::edits::refit_all_points::tests::refit_state;
use crate::state::AppState;

/// The newest Action Log entry.
fn newest(state: &AppState) -> &Entry {
    state.action_log.entries().next_back().expect("an entry")
}

fn versions(state: &AppState) -> usize {
    state.scene[0].history.versions().len()
}

#[test]
fn a_refinement_pushes_one_version_with_a_new_base_and_undo_restores_the_old_one() {
    let (mut state, id) = refit_state(None);
    let before = Arc::clone(&state.scene[0].edited().base);
    let count = state.scene[0].point_count();
    state.selected_point = Some(PointRef::new(id, 5));

    state
        .start_refine_all_normals(id, NormalStep::grown_plane())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert_eq!(versions(&state), 2);
    assert!(
        !Arc::ptr_eq(&before, &node.edited().base),
        "a bulk edit reused its input's base"
    );
    assert!(node.edited().deleted_points.is_empty() && node.edited().added.points.is_empty());
    assert_eq!(node.point_count(), count, "no point was deleted or created");
    assert_eq!(
        node.history.current_version().label,
        "Refined the normals of demo with the grown-plane normal"
    );
    assert_eq!(state.selected_point, Some(PointRef::new(id, 5)));
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Refined the normals of demo with the grown-plane normal: "),
        "{}",
        entry.text
    );
    assert!(
        entry.text.contains(" finite points turned"),
        "{}",
        entry.text
    );
    // A third of the fixture's points have one observation, which the step
    // refuses, and the entry says so.
    assert!(
        entry.text.contains("with too few observations"),
        "{}",
        entry.text
    );

    state.undo(id).expect("one version to take back");
    assert!(
        Arc::ptr_eq(&before, &state.scene[0].edited().base),
        "Undo did not return to the value before the refinement"
    );
}

/// The submenu's *Pairwise Flow* runs the pairwise-flow normal on every
/// point: one version, labelled with that step, whose entry counts the points.
#[test]
fn a_pairwise_flow_refinement_pushes_one_version_named_for_its_step() {
    let (mut state, id) = refit_state(None);
    let before = Arc::clone(&state.scene[0].edited().base);
    state
        .start_refine_all_normals(id, NormalStep::pairwise_flow())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 2);
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Refined the normals of demo with the pairwise-flow normal"
    );
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Refined the normals of demo with the pairwise-flow normal: "),
        "{}",
        entry.text
    );
    assert!(
        entry.text.contains("with too few observations"),
        "{}",
        entry.text
    );
    // Words only the pairwise-flow normal's outcomes bring, so the run was
    // that step's and not the grown plane's under another label.
    assert!(
        ["from a single pair", "undetermined", "unstable"]
            .iter()
            .any(|words| entry.text.contains(words)),
        "{}",
        entry.text
    );
    state.undo(id).expect("one version to take back");
    assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
}

#[test]
fn a_pending_point_edit_is_folded_in_and_the_selection_follows_it() {
    let (mut state, id) = refit_state(None);
    let count = state.scene[0].point_count();
    state
        .delete_point(PointRef::new(id, 1))
        .expect("a live point");
    state.selected_point = Some(PointRef::new(id, 5));

    state
        .start_refine_all_normals(id, NormalStep::grown_plane())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert_eq!(versions(&state), 3);
    assert!(
        node.edited().deleted_points.is_empty(),
        "the overlay was kept"
    );
    assert_eq!(node.edited().base.point_count(), count - 1);
    assert_eq!(state.selected_point, Some(PointRef::new(id, 4)));
    assert!(!newest(&state).failed, "{}", newest(&state).text);
}

/// Of every step.
#[test]
fn a_cancelled_refinement_pushes_no_version_and_writes_a_failed_entry() {
    for step in [
        NormalStep::grown_plane(),
        NormalStep::pairwise_flow(),
        NormalStep::masked_plane(),
    ] {
        let (mut state, id) = refit_state(None);
        let before = Arc::clone(&state.scene[0].edited().base);
        state
            .start_refine_all_normals(id, step.clone())
            .expect("the fixture carries keypoints, frames and poses");
        state.cancel_background_tasks();
        state.finish_background_tasks();

        assert_eq!(versions(&state), 1, "{step:?}");
        assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
        let entry = newest(&state);
        assert!(entry.failed, "{}", entry.text);
        assert!(
            entry.text.contains("Refine all normals of demo cancelled"),
            "{}",
            entry.text
        );
    }
}

#[test]
fn a_photograph_that_cannot_be_read_fails_the_run_and_names_the_image() {
    let (mut state, id) = refit_state(Some(1));
    let name = state.scene[0].recon().image_set.images[1].name.clone();
    state
        .start_refine_all_normals(id, NormalStep::grown_plane())
        .expect("the gate reads no photograph");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert!(
        entry.text.contains(&format!("Cannot read {name}.")),
        "{}",
        entry.text
    );
}

#[test]
fn a_reconstruction_with_no_keypoints_is_refused_in_the_menu_s_own_words() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(
        crate::test_support::without_inline_keypoints(SfmrReconstruction::demo(16)),
    ));
    let id = state.selected_recon.expect("a selected reconstruction");
    let why = state
        .refine_refusal(id)
        .expect("the value carries no keypoints");
    assert!(why.contains("Convert to Embedded Patches"), "{why}");
    assert!(why.contains("refining a normal"), "{why}");
    let refused = state
        .start_refine_all_normals(id, NormalStep::grown_plane())
        .expect_err("with no keypoints there is nothing to refine");
    assert!(
        refused.starts_with("Refine all normals of demo refused: "),
        "{refused}"
    );
    assert!(refused.contains(&why), "{refused}");
    assert_eq!(versions(&state), 1);
    assert!(newest(&state).failed);
}

/// The submenu's *Masked Plane* runs the masked-plane normal on every point
/// at Track View's options: one version, labelled with that step, that Undo
/// takes back.
#[test]
fn a_masked_plane_refinement_pushes_one_version_named_for_its_step() {
    let entry = NormalStep::masked_plane()
        .configured()
        .expect("the defaults are taken");
    assert_eq!(
        format!("{entry:?}"),
        format!(
            "{:?}",
            sfmtool_core::bench::MaskedPlaneNormalOptions::default()
        ),
        "the entry runs the masked-plane normal at its defaults"
    );
    let (mut state, id) = refit_state(None);
    let before = Arc::clone(&state.scene[0].edited().base);
    state
        .start_refine_all_normals(id, NormalStep::masked_plane())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 2);
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Refined the normals of demo with the masked-plane normal"
    );
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Refined the normals of demo with the masked-plane normal: "),
        "{}",
        entry.text
    );
    state.undo(id).expect("one version to take back");
    assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
}
