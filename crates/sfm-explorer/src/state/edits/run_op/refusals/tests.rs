// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! When an op is checked again, and that the answer is the one for the
//! reconstruction and the settings asked about. The op is Refine All Normals
//! with `point_indexes`, whose check refuses an index that names no live point,
//! so that a deleted point and a changed setting each change the answer.

use std::sync::Arc;

use sfmtool_core::bench::Bench;
use sfmtool_ops::{PruneCoveredObservations, RefineAllNormals};
use sfmtool_params::serde_json::json;

use super::super::op_refusal;
use super::*;
use crate::scene::{PointRef, ReconId};
use crate::scene_graph::tests::{prunable_node, resectable_node};
use crate::state::AppState;

/// A state with one node that both ops run on.
fn state() -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    (state, id)
}

/// Refine All Normals of the point `index` alone.
fn refine(index: u32) -> ConfiguredOp {
    let params = json!({ "point_indexes": [index] });
    ConfiguredOp::new(&RefineAllNormals, params).expect("the op takes the settings")
}

fn ask(node: &SceneNode, op: &ConfiguredOp) -> Option<String> {
    op_refusal(node, None, op)
}

fn checks(node: &SceneNode) -> usize {
    node.op_refusals.0.lock().unwrap().checks
}

#[test]
fn the_same_reconstruction_and_settings_are_checked_once() {
    let (mut state, _) = state();
    let node = &mut state.scene[0];
    let missing = node.point_count() as u32;
    for _ in 0..3 {
        assert_eq!(ask(node, &refine(1)), None);
        let why = ask(node, &refine(missing)).expect("no such point");
        assert!(why.contains(&missing.to_string()), "{why}");
    }
    assert_eq!(checks(node), 2);

    // The busy sentence is not kept, nor does it hide the answer kept.
    let busy = op_refusal(node, Some("run_a is busy"), &refine(1));
    assert_eq!(busy.as_deref(), Some("run_a is busy"));
    assert_eq!(ask(node, &refine(1)), None);

    // A bench step's version shares the reconstruction.
    node.history.push_bench(Arc::new(Bench::new()), "A step");
    assert_eq!(ask(node, &refine(1)), None);
    assert_eq!(checks(node), 2);
}

/// Deleting a point leaves the base as it is and is held as a pending edit.
#[test]
fn a_pending_edit_and_its_undo_are_checked_again() {
    let (mut state, id) = state();
    assert_eq!(ask(&state.scene[0], &refine(1)), None);
    let base = Arc::clone(&state.scene[0].edited().base);

    state.delete_point(PointRef::new(id, 1)).expect("a point");
    assert!(Arc::ptr_eq(&base, &state.scene[0].edited().base));
    assert!(ask(&state.scene[0], &refine(1)).is_some());
    assert_eq!(checks(&state.scene[0]), 2);

    state.undo(id).expect("the deletion to take back");
    assert_eq!(ask(&state.scene[0], &refine(1)), None);
    state.redo(id).expect("the deletion to do again");
    assert!(ask(&state.scene[0], &refine(1)).is_some());
}

/// The next version is another reconstruction whose points have no patch frame.
#[test]
fn a_version_with_a_new_base_is_checked_again() {
    let (mut state, _) = state();
    let node = &mut state.scene[0];
    let op = ConfiguredOp::at_defaults(&PruneCoveredObservations);
    assert_eq!(ask(node, &op), None);

    let next = resectable_node("/runs/run_a.sfmr").edited().clone();
    let map = crate::document::PointMap::Removed(Vec::new());
    node.history.push(next, map, "Without patch frames");
    let why = ask(node, &op).expect("no patch frame");
    assert!(why.contains("patch frame"), "{why}");
    assert_eq!(checks(node), 2);
}

/// Both are asked at `{}`, and each says what it lacks in its own words.
#[test]
fn two_ops_at_the_same_settings_have_answers_of_their_own() {
    let mut state = AppState::new();
    state.append_node(resectable_node("/runs/run_a.sfmr"));
    let node = &state.scene[0];
    let prune = ConfiguredOp::at_defaults(&PruneCoveredObservations);
    let refine = ConfiguredOp::at_defaults(&RefineAllNormals);
    let [prune, refine] = [prune, refine].map(|op| ask(node, &op).expect("no patch frame"));
    assert_ne!(prune, refine);
    assert_eq!(checks(node), 2);
}

#[test]
fn another_node_has_answers_of_its_own() {
    let (mut state, _) = state();
    state.append_node(resectable_node("/runs/run_b.sfmr"));
    let op = ConfiguredOp::at_defaults(&PruneCoveredObservations);
    assert_eq!(ask(&state.scene[0], &op), None);
    assert!(ask(&state.scene[1], &op).is_some());
    assert_eq!(checks(&state.scene[0]), 1);
    assert_eq!(checks(&state.scene[1]), 1);
}

/// Two settings of each op are kept, so a menu entry and a dialog that are both
/// drawn check once each, and settings dragged through many values keep no more.
#[test]
fn the_answers_kept_are_two_for_each_op() {
    let (state, _) = state();
    let node = &state.scene[0];
    let prune = ConfiguredOp::at_defaults(&PruneCoveredObservations);
    assert_eq!(ask(node, &prune), None);
    for index in 0..10 {
        assert_eq!(ask(node, &refine(index)), None);
    }
    assert_eq!(node.op_refusals.0.lock().unwrap().answers.len(), 3);
    assert_eq!(checks(node), 11);
    for op in [&prune, &refine(8), &refine(9)] {
        assert_eq!(ask(node, op), None);
    }
    assert_eq!(checks(node), 11);
}
