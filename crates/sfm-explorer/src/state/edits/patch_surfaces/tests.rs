// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Convert to Patch Surfaces` and `Drop Patch Surfaces` as edits: the
//! versions they push, their Action Log sentences, undo and redo, and their
//! refusals.

use std::sync::Arc;

use crate::scene_graph::tests::{prunable_node, resectable_node};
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

/// The conversion pushes one version holding every point unmeasured, logs
/// its counts and the version step, and undo and redo move between the two;
/// the drop then pushes a version holding none, and its undo puts the
/// surfaces back.
#[test]
fn the_conversion_and_the_drop_are_undoable_versions() {
    let (mut state, id) = framed();
    assert!(!holds(&state));

    state.convert_to_patch_surfaces(id).expect("a framed node");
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

    state
        .drop_patch_surfaces(id)
        .expect("a node with patch surfaces");
    assert!(!holds(&state));
    assert_eq!(state.scene[0].history.versions().len(), 3);
    let (text, failed) = newest(&state);
    assert!(!failed);
    assert!(
        text.starts_with(
            "Dropped the patch surfaces of run_a: 0 of 120 measured surfaces discarded ("
        ),
        "{text}"
    );
    state.undo(id).expect("one version to undo");
    assert!(holds(&state));
}

/// The drop counts the measured surfaces it discards.
#[test]
fn the_drop_names_how_many_measured_surfaces_it_discards() {
    let (mut state, id) = framed();
    state.convert_to_patch_surfaces(id).unwrap();
    // A measured point may hold the default rows, so marking two points
    // measured keeps every rule of the format.
    let recon = state.scene[0].recon_mut();
    let mut surface = recon.point_set.patch_surface().unwrap().clone();
    surface.status[3] = 1;
    surface.status[7] = 1;
    recon.point_set.patch_surface = Some(Arc::new(surface));
    recon.point_set.validate_patch_surface().unwrap();

    state.drop_patch_surfaces(id).unwrap();
    let (text, _) = newest(&state);
    assert!(
        text.starts_with(
            "Dropped the patch surfaces of run_a: 2 of 120 measured surfaces discarded ("
        ),
        "{text}"
    );
}

/// Each edit is refused, in the sentence its greyed menu entry carries, where
/// the node is not in the mode it leaves: no patch frames, patch surfaces
/// already held, or none to drop. A refused call logs a failure and pushes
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
    let refused = state.convert_to_patch_surfaces(id).expect_err("refused");
    assert_eq!(
        refused,
        format!("Convert to patch surfaces of run_a refused: {why}")
    );
    assert!(newest(&state).1, "the refusal is logged as a failure");
    assert_eq!(
        state.drop_patch_surfaces_refusal(id).as_deref(),
        Some("run_a holds no patch surfaces.")
    );
    assert!(state.drop_patch_surfaces(id).is_err());
    assert_eq!(state.scene[0].history.versions().len(), 1);

    let (mut state, id) = framed();
    assert_eq!(state.convert_to_patch_surfaces_refusal(id), None);
    state.convert_to_patch_surfaces(id).unwrap();
    assert_eq!(
        state.convert_to_patch_surfaces_refusal(id).as_deref(),
        Some("run_a already holds patch surfaces.")
    );
    assert_eq!(state.drop_patch_surfaces_refusal(id), None);
    assert!(state.convert_to_patch_surfaces(id).is_err());
    assert_eq!(state.scene[0].history.versions().len(), 2);
}
