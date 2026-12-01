// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Convert to Patch Surfaces` and `Drop Patch Surfaces` as edits: the
//! versions they push, their Action Log sentences, undo and redo, what the
//! drop does to the measured points' bitmaps with and without photographs,
//! and their refusals.

use std::sync::Arc;

use crate::scene_graph::tests::{prunable_node, resectable_node};
use crate::state::edits::tests::surfaced_state;
use crate::state::AppState;

/// A state holding [`prunable_node`], whose 120 points carry a patch frame and
/// no patch surface.
fn framed() -> (AppState, crate::scene::ReconId) {
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    (state, id)
}

/// The newest Action Log entry's text and whether it failed.
fn newest(state: &AppState) -> (String, bool) {
    let entry = state.action_log.entries().next_back().expect("an entry");
    (entry.text.clone(), entry.failed)
}

/// Whether the node at the cursor holds patch surfaces.
fn holds(state: &AppState) -> bool {
    state.scene[0].edited().has_patch_surface()
}

/// Start the conversion or the drop on `id` and drive it to its end.
fn run(state: &mut AppState, id: crate::scene::ReconId, drop: bool) {
    if drop {
        state.start_drop_patch_surfaces(id)
    } else {
        state.start_convert_to_patch_surfaces(id)
    }
    .expect("not refused");
    state.finish_background_tasks();
}

/// The conversion pushes one version holding every point unmeasured and logs
/// its counts and the version step; undo and redo move between the two; the
/// drop of a node with nothing measured pushes a version holding none, and
/// its undo puts the surfaces back.
#[test]
fn the_conversion_and_the_drop_are_undoable_versions() {
    let (mut state, id) = framed();
    assert!(!holds(&state));

    run(&mut state, id, false);
    assert!(holds(&state));
    let versions = state.scene[0].history.versions();
    assert_eq!(versions.len(), 2);
    let (text, failed) = newest(&state);
    assert!(!failed);
    assert_eq!(
        text,
        format!(
            "Converted run_a to patch surfaces: 120 points unmeasured, 24x24 texels \
             ({} \u{2192} {})",
            versions[0].serial, versions[1].serial
        )
    );
    let surface = state.scene[0]
        .recon()
        .point_set
        .patch_surface()
        .expect("a patch surface");
    assert!(surface.status.iter().all(|&code| code == 0));

    state.undo(id).expect("one version to undo");
    assert!(!holds(&state));
    state.redo(id).expect("one version to redo");
    assert!(holds(&state));

    run(&mut state, id, true);
    assert!(!holds(&state));
    assert_eq!(state.scene[0].history.versions().len(), 3);
    let (text, failed) = newest(&state);
    assert!(!failed);
    assert!(
        text.starts_with(
            "Dropped the patch surfaces of 120 points of run_a, discarding 0 measured \
             surfaces ("
        ),
        "{text}"
    );
    state.undo(id).expect("one version to undo");
    assert!(holds(&state));
}

/// With the photographs at hand, the drop renders the two measured points'
/// bitmaps again on their flat squares and keeps every other row; its undo
/// gives back the bitmaps and the surface exactly as they were.
#[test]
fn the_drop_renders_the_measured_points_again_and_its_undo_restores_them() {
    let mut state = surfaced_state();
    let id = state.scene[0].id;
    let before = state.scene[0].recon().point_set.clone();
    let bitmaps = |state: &AppState| {
        state.scene[0]
            .recon()
            .point_set
            .patch_bitmaps_y_x_rgba
            .clone()
            .expect("a bitmap column")
    };

    run(&mut state, id, true);
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert!(
        text.starts_with(
            "Dropped the patch surfaces of 12 points of demo, discarding 2 measured \
             surfaces; those points' bitmaps and readings were rendered again on the flat \
             square ("
        ),
        "{text}"
    );
    assert!(!holds(&state));
    let after = bitmaps(&state);
    let old = before
        .patch_bitmaps_y_x_rgba
        .as_deref()
        .expect("a bitmap column");
    for p in 0..12 {
        let same = after.index_axis(ndarray::Axis(0), p) == old.index_axis(ndarray::Axis(0), p);
        assert_eq!(same, p != 3 && p != 7, "point {p}");
    }

    state.undo(id).expect("one version to undo");
    let restored = &state.scene[0].recon().point_set;
    assert_eq!(
        restored.patch_bitmaps_y_x_rgba,
        before.patch_bitmaps_y_x_rgba
    );
    assert_eq!(restored.patch_surface, before.patch_surface);
    assert_eq!(restored.points, before.points);
}

/// With no photograph to read, the drop drops the bitmap column and says so.
#[test]
fn the_drop_without_photographs_drops_the_bitmaps() {
    let mut state = surfaced_state();
    let id = state.scene[0].id;
    // An empty cache, and the fixture's workspace holds no files, so no
    // photograph can be read.
    state.photographs = Arc::new(sfmtool_core::camera::PhotographCache::new(
        sfmtool_core::camera::PhotographCacheOptions::default(),
    ));
    run(&mut state, id, true);
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert!(
        text.contains(
            "discarding 2 measured surfaces; with no photographs to render from, the patch \
             bitmaps were dropped and those points' readings cleared"
        ),
        "{text}"
    );
    let set = &state.scene[0].recon().point_set;
    assert!(set.patch_bitmaps_y_x_rgba.is_none());
    assert!(set.reference_observations.is_some());
}

/// Each edit is refused, in the sentence its greyed menu entry carries, where
/// the node is not in the mode it leaves: no patch frames, patch surfaces
/// already held, or none to drop. A refused start logs a failure and pushes
/// nothing.
#[test]
fn each_edit_is_refused_outside_the_mode_it_leaves() {
    let mut state = AppState::new();
    state.append_node(resectable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let why = state
        .convert_to_patch_surfaces_refusal(id)
        .expect("no patch frames");
    assert!(why.starts_with("run_a has no patch frames"), "{why}");
    assert!(why.contains("Convert to Embedded Patches"), "{why}");
    let refused = state
        .start_convert_to_patch_surfaces(id)
        .expect_err("refused");
    assert_eq!(
        refused,
        format!("Convert to patch surfaces of run_a refused: {why}")
    );
    assert!(newest(&state).1, "the refusal is logged as a failure");
    assert_eq!(
        state.drop_patch_surfaces_refusal(id).as_deref(),
        Some("run_a holds no patch surfaces.")
    );
    assert!(state.start_drop_patch_surfaces(id).is_err());
    assert_eq!(state.scene[0].history.versions().len(), 1);

    let (mut state, id) = framed();
    assert_eq!(state.convert_to_patch_surfaces_refusal(id), None);
    run(&mut state, id, false);
    assert_eq!(
        state.convert_to_patch_surfaces_refusal(id).as_deref(),
        Some("run_a already holds patch surfaces.")
    );
    assert_eq!(state.drop_patch_surfaces_refusal(id), None);
    assert!(state.start_convert_to_patch_surfaces(id).is_err());
    assert_eq!(state.scene[0].history.versions().len(), 2);
}
