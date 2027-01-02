// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Build Patch Cover through [`AppState::start_op`]: the version of a run that
//! replaces every point, what becomes of the selection and a bench track's origin
//! there and across Undo and Redo, and the version of a run that keeps no patch.
//!
//! What a run gives and its text are the op's, and are tested with it
//! (`crates/sfmtool-ops/tests/build_patch_cover_ops.rs`), over the same scene.

use std::sync::Arc;

use sfmtool_params::serde_json::{json, Value};

use super::{gap_state, newest, versions, ConfiguredOp};
use crate::scene::{PointRef, ReconId};
use crate::state::AppState;

/// Runs the op at `params` on `id` to its end.
fn run(state: &mut AppState, id: ReconId, params: Value) {
    let op = ConfiguredOp::new(&sfmtool_ops::BuildPatchCover, params).expect("taken");
    state.start_op(id, &op).expect("not refused");
    state.finish_background_tasks();
    assert!(!newest(state).failed, "{}", newest(state).text);
}

/// A run is one version whose points are the patches. No point of the input is one
/// of them, so the selection is cleared and a track put on the bench from a point has no
/// point to replace. Undo gives the value before the run and
/// the track its point; a selection on a patch does not go back to a point, and
/// Redo brings the cover again.
#[test]
fn a_run_replaces_the_points_and_undo_brings_them_back() {
    let (mut state, id) = gap_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    let origin = PointRef::new(id, 1);
    let item = state
        .put_point_on_bench(origin, None)
        .expect("on the bench");
    state.selected_point = Some(PointRef::new(id, 2));
    assert_eq!(state.bench_item_from_point(origin), Some(item.clone()));
    let steps = versions(&state);

    run(&mut state, id, json!({}));

    assert_eq!(versions(&state), steps + 1);
    let node = &state.scene[0];
    let cover = Arc::clone(&node.edited().base);
    let patches = cover.point_count();
    assert!(patches > 0 && !node.edited().has_edits());
    assert_eq!(cover.image_count(), before.image_count());
    assert_eq!(
        node.history.current_version().label,
        "Built a patch cover of demo"
    );
    assert_eq!(state.selected_point, None);
    for p in 0..patches {
        let point = PointRef::new(id, p);
        assert_eq!(state.bench_item_from_point(point), None, "patch {p}");
    }
    let values = node.history.current_version().op_run.as_ref();
    let summary = values.expect("a run made it").summary();
    assert_eq!(summary["patches"], json!(patches));
    assert_eq!(summary["starts"], json!({ "count": 3 }));

    state.select_point(PointRef::new(id, 0));
    state.undo(id).expect("one version to take back");
    assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
    assert_eq!(
        state.selected_point, None,
        "a patch is no point of the input"
    );
    assert_eq!(state.bench_item_from_point(origin), Some(item));

    state.selected_point = Some(origin);
    state.redo(id).expect("one version to redo");
    assert!(Arc::ptr_eq(&cover, &state.scene[0].edited().base));
    assert_eq!(state.selected_point, None);
}

/// A run that keeps no patch makes a version of the same reconstruction, whose
/// label says so and why, and the selection stays; with an edit pending the
/// version holds the points with it merged.
#[test]
fn a_run_that_keeps_no_patch_leaves_the_points() {
    let (mut state, id) = gap_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    state.selected_point = Some(PointRef::new(id, 2));
    // The scene has eight photographs.
    let strict = json!({ "min_observations": 9 });
    run(&mut state, id, strict.clone());
    assert_eq!(versions(&state), 2);
    assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
    assert_eq!(state.selected_point, Some(PointRef::new(id, 2)));
    let label = &state.scene[0].history.current_version().label;
    assert!(
        label.starts_with("Built no patch cover of demo: no patch was kept from ")
            && label.contains("with too few observations")
            && label.ends_with("so the 3 points stay"),
        "{label}"
    );

    state.delete_point(PointRef::new(id, 0)).expect("a point");
    run(&mut state, id, strict);
    let node = &state.scene[0];
    assert!(!node.edited().has_edits(), "the edits are still pending");
    assert_eq!(node.point_count(), 2);
    assert_eq!(state.selected_point, Some(PointRef::new(id, 1)));
    let label = &node.history.current_version().label;
    assert!(
        label.ends_with("so the 2 points stay; pending edits merged"),
        "{label}"
    );
}
