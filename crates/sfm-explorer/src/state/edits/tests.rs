// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The two edits end to end: what each does to the node's value, what the
//! selection does across it and back, and what the Action Log says.
//!
//! The GPU consequences are asserted separately, in
//! `scene_renderer/upload/tests.rs`, against a real `wgpu` device.

use std::sync::Arc;

use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::SfmrReconstruction;

use crate::action_log::Entry;
use crate::resect::tests::resect;
use crate::scene::{ImageRef, PointRef, ReconId, SceneNode};
use crate::state::edits::{PointGesture, RetriangulateFit};
use crate::state::AppState;
use crate::test_support::{assert_timed_from_the_work, phase_rows};

/// The newest Action Log entry, which is the one the operation just driven
/// wrote.
fn newest(state: &AppState) -> &Entry {
    state.action_log.entries().next_back().expect("an entry")
}

/// A state holding one demo node, selected.
fn state() -> AppState {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(64)));
    state
}

/// [`state`] whose node states no pixel: the demo value without its inline
/// keypoints.
fn keypointless_state() -> AppState {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(
        crate::test_support::without_inline_keypoints(SfmrReconstruction::demo(64)),
    ));
    state
}

/// The id of the one node.
fn node(state: &AppState) -> ReconId {
    state.selected_recon.expect("a selected reconstruction")
}

/// The Action Log's texts, oldest first.
fn texts(state: &AppState) -> Vec<String> {
    state
        .action_log
        .entries()
        .map(|entry| entry.text.clone())
        .collect()
}

// ── Delete point: the point edit ────────────────────────────────────────

#[test]
fn deleting_a_point_leaves_the_base_alone_and_costs_one_index() {
    let mut state = state();
    let id = node(&state);
    let before = Arc::clone(&state.scene[0].edited().base);
    let count = state.scene[0].point_count();

    state.selected_point = Some(PointRef::new(id, 7));
    state
        .delete_point(PointRef::new(id, 7))
        .expect("a live point");

    let node = &state.scene[0];
    assert!(
        Arc::ptr_eq(&before, &node.edited().base),
        "a point edit wrote through the base"
    );
    assert_eq!(node.point_count(), count - 1);
    assert!(node.is_point_deleted(7));
    assert!(!node.is_point_deleted(8), "an index after the hole moved");
    assert_eq!(node.history.versions().len(), 2);
}

#[test]
fn deleting_the_selected_point_clears_the_selection_and_an_undo_does_not_guess() {
    let mut state = state();
    let id = node(&state);
    state.selected_point = Some(PointRef::new(id, 3));

    state.delete_selected_point().expect("a live point");
    assert_eq!(
        state.selected_point, None,
        "a deleted point stayed selected"
    );

    state.undo(id).expect("one edit to undo");
    assert!(!state.scene[0].is_point_deleted(3));
    // The selection is not restored: the map says where an index went, not
    // what the user was looking at.
    assert_eq!(state.selected_point, None);
}

#[test]
fn a_surviving_selection_keeps_its_index_across_a_point_edit() {
    let mut state = state();
    let id = node(&state);
    state.selected_point = Some(PointRef::new(id, 9));
    state
        .delete_point(PointRef::new(id, 2))
        .expect("a live point");
    assert_eq!(state.selected_point, Some(PointRef::new(id, 9)));
}

#[test]
fn deleting_a_point_twice_is_refused_and_leaves_the_history_alone() {
    let mut state = state();
    let id = node(&state);
    state
        .delete_point(PointRef::new(id, 1))
        .expect("a live point");
    let versions = state.scene[0].history.versions().len();
    assert!(state.delete_point(PointRef::new(id, 1)).is_err());
    assert_eq!(state.scene[0].history.versions().len(), versions);
}

// ── Delete points: the many-point form ──────────────────────────────────

#[test]
fn deleting_many_points_pushes_one_version_mapped_by_the_sorted_unique_list() {
    let mut state = state();
    let id = node(&state);
    let count = state.scene[0].point_count();
    state.action_log.clear();

    state
        .delete_points(id, &[9, 2, 30, 9])
        .expect("live points");

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), 2, "one version for the list");
    assert_eq!(node.point_count(), count - 3);
    for point in [2, 9, 30] {
        assert!(node.is_point_deleted(point), "point {point} survived");
    }
    assert_eq!(
        node.history.map_into_cursor(),
        Some(&crate::document::PointMap::Removed(vec![2, 9, 30]))
    );
    assert_eq!(
        node.history.current_version().label,
        "Deleted 3 points in demo"
    );
    let texts = texts(&state);
    assert_eq!(texts.len(), 1, "{texts:?}");
    assert!(
        texts[0].starts_with("Deleted 3 points in demo ("),
        "{}",
        texts[0]
    );
}

#[test]
fn deleting_one_point_through_the_list_names_it_as_delete_point_does() {
    let mut state = state();
    let id = node(&state);
    state.delete_points(id, &[4, 4]).expect("a live point");
    state
        .delete_point(PointRef::new(id, 6))
        .expect("a live point");

    let labels: Vec<&str> = state.scene[0]
        .history
        .versions()
        .iter()
        .map(|version| version.label.as_str())
        .collect();
    assert_eq!(
        labels[1..],
        ["Deleted point 4 in demo", "Deleted point 6 in demo"]
    );
    assert_eq!(
        state.scene[0].history.map_into_cursor(),
        Some(&crate::document::PointMap::Removed(vec![6]))
    );
}

#[test]
fn deleting_many_points_clears_a_selection_on_one_and_one_undo_restores_them_all() {
    let mut state = state();
    let id = node(&state);
    state.selected_point = Some(PointRef::new(id, 11));
    state.delete_points(id, &[3, 11, 20]).expect("live points");
    assert_eq!(
        state.selected_point, None,
        "a deleted point stayed selected"
    );

    state.undo(id).expect("one edit to undo");
    for point in [3, 11, 20] {
        assert!(
            !state.scene[0].is_point_deleted(point),
            "{point} stayed gone"
        );
    }
    assert_eq!(state.selected_point, None, "an undo does not guess");

    state.selected_point = Some(PointRef::new(id, 12));
    state.delete_points(id, &[3, 11]).expect("live points");
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, 12)),
        "a surviving selection keeps its index"
    );
}

#[test]
fn a_list_naming_a_dead_point_or_nothing_is_refused_and_pushes_nothing() {
    let mut state = state();
    let id = node(&state);
    state
        .delete_point(PointRef::new(id, 5))
        .expect("a live point");
    let versions = state.scene[0].history.versions().len();

    let why = state.delete_points(id, &[1, 5]).expect_err("a dead point");
    assert!(why.starts_with("Cannot delete those points:"), "{why}");
    assert!(
        !state.scene[0].is_point_deleted(1),
        "half the list was deleted"
    );
    assert_eq!(
        state.delete_points(id, &[]),
        Err("No points to delete.".to_string())
    );
    assert_eq!(state.scene[0].history.versions().len(), versions);
}

// ── Delete image: the bulk edit ─────────────────────────────────────────

#[test]
fn deleting_an_image_produces_a_new_base_with_an_empty_overlay() {
    let mut state = state();
    let id = node(&state);
    let before = Arc::clone(&state.scene[0].edited().base);
    let images = state.scene[0].image_count();
    let name = state.scene[0].recon().image_set.images[1].name.clone();

    state.delete_image(ImageRef::new(id, 1)).expect("an image");

    let node = &state.scene[0];
    assert!(
        !Arc::ptr_eq(&before, &node.edited().base),
        "the base is the same value"
    );
    assert!(node.edited().deleted_points.is_empty());
    assert!(node.edited().added.points.is_empty());
    assert_eq!(node.image_count(), images - 1);
    assert!(node
        .recon()
        .image_set
        .images
        .iter()
        .all(|image| image.name != name));
    assert_eq!(node.id, id, "a node's identity did not survive an edit");
}

/// A stored edge follows an image delete: its vertex in the deleted image is
/// dropped, an edge left with one vertex is dropped whole, the vertices in
/// later images take their images' new indexes, and the Action Log row says
/// what was dropped. A delete that reaches no vertex says nothing of edges.
#[test]
fn deleting_an_image_drops_its_edge_vertices_and_says_so() {
    use sfmtool_core::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex};
    let vertex = |image: u32, x: f32| EdgeVertex {
        image,
        xy: [x, 20.0],
        tangent_xy: [1.0, 0.0],
        surface_left: true,
        surface_right: false,
    };
    let mut recon = SfmrReconstruction::demo(64);
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&[
        EdgeAnnotationRow {
            vertices: vec![vertex(0, 10.0), vertex(1, 11.0), vertex(3, 12.0)],
            label: "ridge".into(),
        },
        EdgeAnnotationRow {
            vertices: vec![vertex(1, 13.0), vertex(2, 14.0)],
            label: "sill".into(),
        },
    ]));
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    let id = node(&state);

    state.delete_image(ImageRef::new(id, 1)).expect("an image");
    let text = &newest(&state).text;
    assert!(
        text.contains("; edges: 3 of 5 vertices dropped, 1 of 2 edges dropped ("),
        "{text}"
    );
    let rows = state.scene[0]
        .recon()
        .image_set
        .annotations
        .edge
        .as_ref()
        .expect("one edge is left")
        .rows();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].label, "ridge");
    let places: Vec<(u32, f32)> = rows[0]
        .vertices
        .iter()
        .map(|v| (v.image, v.xy[0]))
        .collect();
    assert_eq!(places, [(0, 10.0), (2, 12.0)]);

    // Image 1 now holds no vertex.
    state.delete_image(ImageRef::new(id, 1)).expect("an image");
    let text = &newest(&state).text;
    assert!(!text.contains("edge"), "{text}");
    assert_eq!(state.scene[0].recon().edge_vertex_count(), 2);
}

#[test]
fn deleting_an_image_after_a_point_edit_folds_the_overlay_in() {
    let mut state = state();
    let id = node(&state);
    state
        .delete_point(PointRef::new(id, 0))
        .expect("a live point");
    let after_point_edit = state.scene[0].point_count();

    state.delete_image(ImageRef::new(id, 0)).expect("an image");

    let node = &state.scene[0];
    assert!(node.edited().deleted_points.is_empty());
    // The materialisation closed the hole the point edit made, so the new
    // base holds at most what the overlay did.
    assert!(node.point_count() <= after_point_edit);
    assert_eq!(node.history.versions().len(), 3);
}

#[test]
fn the_selection_follows_the_renumbering_and_comes_back_through_the_undo() {
    let mut state = state();
    let id = node(&state);
    // A point the deleted image does not orphan, so it survives the edit.
    let survivor = surviving_point(&state, 0);
    let position = state.scene[0].recon().point_set.points[survivor as usize].position;
    state.selected_point = Some(PointRef::new(id, survivor as usize));

    state.delete_image(ImageRef::new(id, 0)).expect("an image");
    let moved = state.selected_point.expect("the point survived");
    assert_eq!(
        state.scene[0].recon().point_set.points[moved.index()].position,
        position,
        "the selection followed the map onto a different point"
    );

    state.undo(id).expect("one edit to undo");
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, survivor as usize)),
        "the selection did not come back through the map"
    );
}

#[test]
fn the_last_image_cannot_be_deleted() {
    let mut state = AppState::new();
    let mut recon = SfmrReconstruction::demo(16);
    recon = recon
        .subset_by_image_indices(&[0], false)
        .expect("a one-image subset");
    state.append_node(SceneNode::demo(recon));
    let id = node(&state);
    assert!(state.delete_image(ImageRef::new(id, 0)).is_err());
    assert_eq!(state.scene[0].history.versions().len(), 1);
}

/// A point of `state`'s node that image `image` does not orphan: it has an
/// observation somewhere else.
fn surviving_point(state: &AppState, image: u32) -> u32 {
    let recon = state.scene[0].recon();
    let mut elsewhere = vec![false; recon.point_count()];
    for observation in &recon.point_set.tracks {
        if observation.image_index != image {
            elsewhere[observation.point_index as usize] = true;
        }
    }
    elsewhere
        .iter()
        .position(|&alive| alive)
        .expect("some point is seen by another image") as u32
}

// ── Undo, redo and the log ──────────────────────────────────────────────

#[test]
fn undo_and_redo_walk_the_versions_and_refuse_at_the_ends() {
    let mut state = state();
    let id = node(&state);
    assert!(!state.can_undo(id) && !state.can_redo(id));

    state
        .delete_point(PointRef::new(id, 4))
        .expect("a live point");
    assert!(state.can_undo(id) && !state.can_redo(id));

    state.undo(id).expect("one edit to undo");
    assert!(!state.can_undo(id) && state.can_redo(id));
    assert!(state.undo(id).is_err());
    assert!(!state.scene[0].is_point_deleted(4));

    state.redo(id).expect("a redo tail");
    assert!(state.scene[0].is_point_deleted(4));
    assert!(state.redo(id).is_err());
}

#[test]
fn every_edit_undo_and_redo_writes_one_log_entry_naming_the_node_and_the_serials() {
    let mut state = state();
    let id = node(&state);
    state.action_log.clear();

    state
        .delete_point(PointRef::new(id, 5))
        .expect("a live point");
    state.undo(id).expect("one edit to undo");
    state.redo(id).expect("a redo tail");

    let texts = texts(&state);
    assert_eq!(texts.len(), 3, "{texts:?}");
    assert!(
        texts[0].starts_with("Deleted point 5 in demo ("),
        "{}",
        texts[0]
    );
    assert!(
        texts[1].starts_with("Undo: Deleted point 5 in demo ("),
        "{}",
        texts[1]
    );
    assert!(
        texts[2].starts_with("Redo: Deleted point 5 in demo ("),
        "{}",
        texts[2]
    );
    // Each entry names the step it took, as `vN → vM`.
    for text in &texts {
        assert!(text.contains(" → v"), "{text}");
    }
    assert!(state
        .action_log
        .entries()
        .all(|entry| entry.kind == crate::action_log::Kind::Edit));
}

/// What a cursor move is made of, under the name of the move itself.
#[test]
fn undo_and_redo_name_the_step_the_selection_and_the_caches() {
    let mut state = state();
    let id = node(&state);
    state
        .delete_point(PointRef::new(id, 5))
        .expect("a live point");

    state.undo(id).expect("one edit to undo");
    assert_eq!(
        phase_rows(&newest(&state).detail),
        [
            ("undo", 0, 1),
            ("history step", 1, 1),
            ("selection follow", 1, 1),
            ("forget images", 1, 1),
        ],
        "{:?}",
        newest(&state).detail,
    );
    assert_timed_from_the_work(&mut state.action_log);

    state.redo(id).expect("a redo tail");
    assert_eq!(
        phase_rows(&newest(&state).detail),
        [
            ("redo", 0, 1),
            ("history step", 1, 1),
            ("selection follow", 1, 1),
            ("forget images", 1, 1),
        ],
        "{:?}",
        newest(&state).detail,
    );
}

/// A jump is a run of steps, so each stage is one row saying how many times it
/// ran rather than one row per version passed.
#[test]
fn a_jump_folds_one_row_per_stage_over_the_steps_it_walked() {
    let mut state = state();
    let id = node(&state);
    for point in [1usize, 2, 3] {
        state
            .delete_point(PointRef::new(id, point))
            .expect("a live point");
    }
    let first = serial_at(&state, 1);

    state.jump_to_version(id, first).expect("a live version");

    assert_eq!(
        phase_rows(&newest(&state).detail),
        [
            ("go to", 0, 1),
            ("history step", 1, 2),
            ("selection follow", 1, 2),
            ("forget images", 1, 1),
        ],
        "{:?}",
        newest(&state).detail,
    );
    assert_timed_from_the_work(&mut state.action_log);
}

#[test]
fn an_edit_after_an_undo_discards_the_redo_tail() {
    let mut state = state();
    let id = node(&state);
    state
        .delete_point(PointRef::new(id, 1))
        .expect("a live point");
    state
        .delete_point(PointRef::new(id, 2))
        .expect("a live point");
    state.undo(id).expect("one edit to undo");
    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");

    assert!(!state.can_redo(id));
    let node = &state.scene[0];
    assert!(node.is_point_deleted(1));
    assert!(!node.is_point_deleted(2), "the discarded version came back");
    assert!(node.is_point_deleted(3));
}

// ── Jumping to a version ────────────────────────────────────────────────

/// The serial of the node's version at `position`.
fn serial_at(state: &AppState, position: usize) -> crate::document::VersionSerial {
    state.scene[0].history.versions()[position].serial
}

#[test]
fn a_jump_back_lands_on_the_version_a_run_of_undos_would_have() {
    let mut state = state();
    let id = node(&state);
    for point in [1u32, 2, 3] {
        state
            .delete_point(PointRef::new(id, point as usize))
            .expect("a live point");
    }
    let first = serial_at(&state, 1);

    state.jump_to_version(id, first).expect("a live version");

    let node = &state.scene[0];
    assert_eq!(node.history.current_version().serial, first);
    assert!(node.is_point_deleted(1));
    assert!(!node.is_point_deleted(2));
    assert!(!node.is_point_deleted(3));
    // The versions themselves did not move: a jump walks the cursor.
    assert_eq!(node.history.versions().len(), 4);
    assert_eq!(node.history.cursor(), 1);
}

#[test]
fn a_jump_forward_returns_to_the_version_it_came_from() {
    let mut state = state();
    let id = node(&state);
    for point in [1u32, 2, 3] {
        state
            .delete_point(PointRef::new(id, point as usize))
            .expect("a live point");
    }
    let last = serial_at(&state, 3);
    let first = serial_at(&state, 1);
    state.jump_to_version(id, first).expect("a live version");

    state.jump_to_version(id, last).expect("a live version");

    let node = &state.scene[0];
    assert_eq!(node.history.current_version().serial, last);
    for point in [1u32, 2, 3] {
        assert!(node.is_point_deleted(point));
    }
}

#[test]
fn a_jump_takes_the_selection_through_every_step_it_passes() {
    let mut state = state();
    let id = node(&state);
    let survivor = surviving_point(&state, 0);
    let position = state.scene[0].recon().point_set.points[survivor as usize].position;
    state.selected_point = Some(PointRef::new(id, survivor as usize));
    let loaded = serial_at(&state, 0);

    // A point edit and then a bulk edit, so the jump back composes a
    // stable-index step with a renumbering one.
    state
        .delete_point(PointRef::new(id, survivor as usize + 1))
        .expect("a live point");
    state.delete_image(ImageRef::new(id, 0)).expect("an image");
    let moved = state.selected_point.expect("the point survived");
    assert_eq!(
        state.scene[0].recon().point_set.points[moved.index()].position,
        position
    );

    state.jump_to_version(id, loaded).expect("a live version");

    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, survivor as usize)),
        "the jump did not compose the maps a run of undos would have"
    );
}

#[test]
fn a_jump_writes_one_log_entry_naming_the_two_serials() {
    let mut state = state();
    let id = node(&state);
    state
        .delete_point(PointRef::new(id, 1))
        .expect("a live point");
    state
        .delete_point(PointRef::new(id, 2))
        .expect("a live point");
    let from = serial_at(&state, 2);
    let to = serial_at(&state, 0);
    state.action_log.clear();

    state.jump_to_version(id, to).expect("a live version");

    let texts = texts(&state);
    assert_eq!(texts.len(), 1, "{texts:?}");
    assert_eq!(texts[0], format!("Go to: Opened demo ({from} → {to})"));
    assert!(state
        .action_log
        .entries()
        .all(|entry| entry.kind == crate::action_log::Kind::Edit));
}

#[test]
fn a_jump_onto_a_released_version_is_refused_whole() {
    let mut state = state();
    let id = node(&state);
    for point in [1u32, 2, 3] {
        state
            .delete_point(PointRef::new(id, point as usize))
            .expect("a live point");
    }
    let released = serial_at(&state, 1);
    let earliest = serial_at(&state, 0);
    state.scene[0].history.versions_mut_for_test()[1].value = None;
    state.action_log.clear();

    // The released version itself, and any version the walk would pass
    // through it to reach.
    assert!(state.jump_to_version(id, released).is_err());
    assert!(state.jump_to_version(id, earliest).is_err());
    assert_eq!(
        state.scene[0].history.cursor(),
        3,
        "the cursor moved anyway"
    );
    assert_eq!(texts(&state), Vec::<String>::new());
}

#[test]
fn a_jump_to_where_the_cursor_already_is_or_to_no_version_is_refused() {
    let mut state = state();
    let id = node(&state);
    state
        .delete_point(PointRef::new(id, 1))
        .expect("a live point");
    let here = serial_at(&state, 1);
    assert!(state.jump_to_version(id, here).is_err());

    // A serial of another node's history is not one of this node's versions.
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(8)));
    let other = state.scene[1].history.current_version().serial;
    assert!(state.jump_to_version(id, other).is_err());
}

/// A jump forward is the same walk as a jump back, so its breakdown has the
/// same rows, each counting the steps.
#[test]
fn a_jump_forward_folds_the_same_rows_as_a_jump_back() {
    let mut state = state();
    let id = node(&state);
    for point in [1usize, 2, 3] {
        state
            .delete_point(PointRef::new(id, point))
            .expect("a live point");
    }
    let first = serial_at(&state, 1);
    let last = serial_at(&state, 3);
    state.jump_to_version(id, first).expect("a live version");

    state.jump_to_version(id, last).expect("a live version");

    assert_eq!(
        phase_rows(&newest(&state).detail),
        [
            ("go to", 0, 1),
            ("history step", 1, 2),
            ("selection follow", 1, 2),
            ("forget images", 1, 1),
        ],
        "{:?}",
        newest(&state).detail,
    );
    assert_timed_from_the_work(&mut state.action_log);
}

/// The whole sentence each move writes: an undo names the version it left,
/// a redo and a jump the version they landed on, and every one of them the two
/// serials in the order the cursor passed them.
#[test]
fn the_three_cursor_moves_write_their_exact_sentences() {
    let mut state = state();
    let id = node(&state);
    state
        .delete_point(PointRef::new(id, 5))
        .expect("a live point");
    let (loaded, edited) = (serial_at(&state, 0), serial_at(&state, 1));
    let loaded_label = state.scene[0].history.versions()[0].label.clone();
    let edited_label = state.scene[0].history.versions()[1].label.clone();
    state.action_log.clear();

    state.undo(id).expect("one edit to undo");
    state.redo(id).expect("a redo tail");
    state.jump_to_version(id, loaded).expect("a live version");

    assert_eq!(
        texts(&state),
        [
            format!("Undo: {edited_label} ({edited} → {loaded})"),
            format!("Redo: {edited_label} ({loaded} → {edited})"),
            format!("Go to: {loaded_label} ({edited} → {loaded})"),
        ]
    );
}

/// Every refusal of a cursor move, in the words the Edit menu, the Edit History
/// panel and the wire all pass on. None of them moves the cursor, and none of
/// them writes an entry: the caller logs the refusal, once.
#[test]
fn the_cursor_moves_refuse_in_the_states_words_and_log_nothing() {
    let mut state = state();
    let id = node(&state);
    state.action_log.clear();
    assert_eq!(state.undo(id), Err("Nothing to undo in demo.".to_string()));
    assert_eq!(state.redo(id), Err("Nothing to redo in demo.".to_string()));

    for point in [1usize, 2, 3] {
        state
            .delete_point(PointRef::new(id, point))
            .expect("a live point");
    }
    state.action_log.clear();
    assert_eq!(state.redo(id), Err("Nothing to redo in demo.".to_string()));

    let here = serial_at(&state, 3);
    assert_eq!(
        state.jump_to_version(id, here),
        Err(format!("{here} is already what demo shows."))
    );

    state.append_node(SceneNode::demo(SfmrReconstruction::demo(8)));
    let other = state.scene[1].history.current_version().serial;
    state.action_log.clear();
    assert_eq!(
        state.jump_to_version(id, other),
        Err(format!("{other} is not a version of demo."))
    );

    // A released version refuses the jump onto it and past it, and the undo
    // that would step onto it.
    let released = serial_at(&state, 2);
    let earliest = serial_at(&state, 0);
    state.scene[0].history.versions_mut_for_test()[2].value = None;
    for target in [released, earliest] {
        assert_eq!(
            state.jump_to_version(id, target),
            Err(format!(
                "Cannot go to {target}: its value, or one on the way to it, was released to \
                 keep demo inside the history budget."
            ))
        );
    }
    assert_eq!(state.undo(id), Err("Nothing to undo in demo.".to_string()));

    assert_eq!(state.scene[0].history.cursor(), 3, "a refusal moved");
    assert_eq!(texts(&state), Vec::<String>::new());
}

/// A node closed since its id was taken refuses all three moves with the one
/// sentence every operation gives a node that is gone.
#[test]
fn the_cursor_moves_refuse_a_node_that_is_gone() {
    let mut state = state();
    let id = node(&state);
    state
        .delete_point(PointRef::new(id, 1))
        .expect("a live point");
    let serial = serial_at(&state, 0);
    state.close_node(id).expect("nothing is running");
    state.action_log.clear();

    let gone = Err("That reconstruction is no longer loaded.".to_string());
    assert_eq!(state.undo(id), gone);
    assert_eq!(state.redo(id), gone);
    assert_eq!(state.jump_to_version(id, serial), gone);
    assert_eq!(texts(&state), Vec::<String>::new());
}

// ── The embedded_patches fixtures ────────────────────────────────────────

/// A demo node whose value is `embedded_patches`. No images behind it, so a
/// photometric kernel is exercised in `sfmtool-core` and through the Python
/// binding rather than here.
fn embedded_state() -> AppState {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(embedded_demo(64)));
    state
}

/// The demo reconstruction with its observations rewritten as inline keypoints
/// and a patch frame per point.
///
/// Built here rather than through `to_embedded_patches`, which reads the `.sift`
/// companions the demo value has no files for.
/// The in-plane half-extent of the patch frame the two demo fixtures carry, in
/// scene units. At the demo's focal of 1000 and its cameras' distance of
/// roughly 5, it projects to a few pixels.
pub(crate) const PATCH_HALF_EXTENT: f32 = 0.02;

pub(crate) fn embedded_demo(points: usize) -> SfmrReconstruction {
    use ndarray::Array2;
    use sfmtool_core::ObservationSource;

    let mut recon = SfmrReconstruction::demo(points);
    let images = recon.image_count();
    let observations = recon.point_set.tracks.len();
    recon.point_set.keypoints_xy =
        Some(Array2::<f32>::from_shape_fn((observations, 2), |(i, c)| {
            (i % 64) as f32 + c as f32
        }));
    recon.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; images],
    };
    let p = recon.point_count();
    let mut u = Array2::<f32>::zeros((p, 3));
    let mut v = Array2::<f32>::zeros((p, 3));
    for i in 0..p {
        u[[i, 0]] = PATCH_HALF_EXTENT;
        v[[i, 1]] = PATCH_HALF_EXTENT;
    }
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);
    recon.metadata.feature_source = "embedded_patches".to_string();
    recon.rebuild_derived_fields();
    recon
}

// ── The default patch radius ───────────────────────────

#[test]
fn the_default_radius_is_the_median_the_reconstruction_already_uses() {
    let state = embedded_state();
    let id = node(&state);
    let derived = state.default_patch_radius(ImageRef::new(id, 0));
    assert!(
        derived > 0.0 && derived != super::FALLBACK_PATCH_RADIUS_PX,
        "a node with patch frames derives its own radius, got {derived}"
    );
}

#[test]
fn a_node_with_no_patch_frames_falls_back_to_the_named_radius() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(8)));
    let id = node(&state);
    assert_eq!(
        state.default_patch_radius(ImageRef::new(id, 0)),
        super::FALLBACK_PATCH_RADIUS_PX
    );
}

// ── The projected embedded_patches fixture ─────────────────────

/// [`embedded_demo`] with every keypoint the exact projection of its point, and
/// track lengths of one, two and three cycling by point index.
///
/// The projections are what make the re-triangulation well-conditioned, and the
/// three lengths are the three outcomes: point 0 is deleted by the edit, point 1
/// becomes a bearing, point 2 stays finite and is re-solved.
///
/// Each patch frame is turned to face the cameras that observe it, the way
/// `to_embedded_patches` frames one. [`embedded_demo`]'s world-axis-aligned
/// frame is seen nearly edge-on from most of the demo's ring of cameras, and
/// its two columns then project almost parallel -- a footprint a few tenths of
/// a pixel across in one direction, which no photometric kernel can register
/// and which would make a refusal here the fixture's rather than the code's.
pub(crate) fn projected_embedded_demo(points: usize) -> SfmrReconstruction {
    projected_embedded_demo_with_tracks(points, |p| p % 3 + 1)
}

/// [`projected_embedded_demo`] with point `p` seen by the first `length(p)`
/// images.
pub(crate) fn projected_embedded_demo_with_tracks(
    points: usize,
    length: impl Fn(usize) -> usize,
) -> SfmrReconstruction {
    use ndarray::Array2;
    use sfmtool_core::patch::cloud::{mean_viewing_normal, OrientedPatch};
    use sfmtool_core::{ObservationSource, TrackObservation};

    let mut recon = embedded_demo(points);
    let tracks: Vec<TrackObservation> = (0..points)
        .flat_map(|p| {
            (0..length(p)).map(move |image| TrackObservation {
                image_index: image as u32,
                point_index: p as u32,
            })
        })
        .collect();
    let mut keypoints = Array2::<f32>::zeros((tracks.len(), 2));
    for (row, track) in tracks.iter().enumerate() {
        let image = &recon.image_set.images[track.image_index as usize];
        let point = recon.point_set.points[track.point_index as usize].position;
        let cam = image.quaternion_wxyz.to_rotation_matrix() * point.coords + image.translation_xyz;
        let (x, y) = recon.image_set.cameras[image.camera_index as usize]
            .ray_to_pixel([cam.x, cam.y, cam.z])
            .expect("every demo camera sees every demo point");
        keypoints[[row, 0]] = x as f32;
        keypoints[[row, 1]] = y as f32;
    }
    // The frames, turned toward the cameras each point is seen from.
    let half = f64::from(PATCH_HALF_EXTENT);
    let mut u = Array2::<f32>::zeros((points, 3));
    let mut v = Array2::<f32>::zeros((points, 3));
    for p in 0..points {
        let position = recon.point_set.points[p].position;
        let centers: Vec<_> = (0..length(p))
            .map(|image| recon.image_set.images[image].camera_center())
            .collect();
        let normal = mean_viewing_normal(&position, &centers);
        let patch = OrientedPatch::from_center_normal(
            position,
            normal,
            nalgebra::Vector3::z(),
            [half, half],
        );
        for c in 0..3 {
            u[[p, c]] = (patch.u_axis[c] * half) as f32;
            v[[p, c]] = (patch.v_axis[c] * half) as f32;
        }
    }
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);

    let images = recon.image_count();
    recon.point_set.observation_counts = (0..points).map(|p| length(p) as u32).collect();
    recon.point_set.tracks = tracks;
    recon.point_set.keypoints_xy = Some(keypoints);
    recon.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; images],
    };
    recon.rebuild_derived_fields();
    recon
}

// ── Resect Image: the bulk edit that re-poses one image ─────────────────

/// A state holding one node a resection can run on, with image 1's stored pose
/// pushed off the truth its own keypoints were computed at.
///
/// The fixture is the Scene Graph tests' own, because "a node a resection can
/// run on" is one thing and there is no second answer to it: the demo camera
/// ring with every observation recomputed as the pixel that camera projects the
/// point to.
fn resectable_state() -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_a.sfmr",
    ));
    let id = state.scene[0].id;
    let image = &mut state.scene[0].recon_mut().image_set.images[1];
    image.translation_xyz += nalgebra::Vector3::new(0.30, -0.20, 0.15);
    crate::resect::tests::give_cluster_patches(&mut state, id);
    (state, id)
}

/// How far image `index`'s camera centre stands from `centre`.
fn centre_offset(state: &AppState, index: usize, centre: nalgebra::Point3<f64>) -> f64 {
    (state.scene[0].recon().image_set.images[index].camera_center() - centre).norm()
}

#[test]
fn resecting_pushes_a_version_whose_base_is_new_and_whose_images_stay_put() {
    let (mut state, id) = resectable_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    let images = state.scene[0].image_count();
    let truth = crate::scene_graph::tests::resectable_node("/runs/truth.sfmr")
        .recon()
        .image_set
        .images[1]
        .camera_center();
    let moved = centre_offset(&state, 1, truth);

    resect(&mut state, id, 1).expect("the ring corroborates image 1");

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), 2);
    assert!(
        !Arc::ptr_eq(&before, &node.edited().base),
        "a bulk edit reused its input's base"
    );
    assert!(
        node.edited().deleted_points.is_empty() && node.edited().added.points.is_empty(),
        "the new version arrived with an overlay"
    );
    assert_eq!(node.image_count(), images, "the image set moved");
    let recovered = centre_offset(&state, 1, truth);
    assert!(
        recovered < moved * 0.1,
        "the resection left the camera {recovered} from the truth, having started {moved}"
    );
}

#[test]
fn the_action_log_carries_one_entry_naming_the_image_and_the_version() {
    let (mut state, id) = resectable_state();
    let entries = texts(&state).len();
    resect(&mut state, id, 1).expect("the ring corroborates image 1");
    let logged = texts(&state);
    assert_eq!(logged.len(), entries + 1, "{logged:?}");
    let last = logged.last().expect("one entry");
    assert!(
        last.starts_with("Resected image_001.jpg (run_a): 240 pts (120 finite tracks, 0 tracks at infinity, 120 clusters), "),
        "{last}"
    );
    let serials = state.scene[0].history.versions();
    assert!(
        last.ends_with(&format!(
            "failed to triangulate, 0 inconsistent ({} → {})",
            serials[0].serial, serials[1].serial
        )),
        "{last}"
    );
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Resected image_001.jpg (run_a)"
    );
}

#[test]
fn an_undo_puts_the_stored_pose_and_the_selection_back() {
    let (mut state, id) = resectable_state();
    let stored = state.scene[0].recon().image_set.images[1].camera_center();
    state.selected_point = Some(PointRef::new(id, 9));

    resect(&mut state, id, 1).expect("the ring corroborates image 1");
    let selected = state.selected_point.expect("the point survived the edit");
    assert_eq!(selected.recon, id);
    assert!(
        (state.scene[0].recon().image_set.images[1].camera_center() - stored).norm() > 1e-6,
        "the pose did not move"
    );

    state.undo(id).expect("one version to undo");
    assert_eq!(
        state.scene[0].recon().image_set.images[1].camera_center(),
        stored
    );
    assert_eq!(state.selected_point, Some(PointRef::new(id, 9)));
}

#[test]
fn a_resection_that_cannot_be_attempted_pushes_no_version_and_logs_a_failure() {
    let (mut state, id) = resectable_state();
    // A file damaged after its metadata, which is all that a look reads: the
    // call itself is refused, rather than one target's estimate.
    let path = state
        .cluster_patches(id)
        .map(|file| file.path.clone())
        .expect("the workspace has them");
    let mut bytes = std::fs::read(&path).expect("the fixture reads");
    let middle = bytes.len() / 2;
    for byte in &mut bytes[middle..middle + 64] {
        *byte = !*byte;
    }
    std::fs::write(&path, bytes).expect("it writes");

    let why = resect(&mut state, id, 1).expect_err("a file that does not read");

    assert!(why.starts_with("Resect image of run_a refused: "), "{why}");
    assert!(why.contains(&path.display().to_string()), "{why}");
    assert_eq!(state.scene[0].history.versions().len(), 1);
    let last = state.action_log.entries().last().expect("one entry");
    assert!(last.failed, "the refusal was logged as a success");
    assert_eq!(last.text, why);
}

/// `resectable_state` with image 1 as Add Images leaves an image: no pose and
/// no observations. The node's cluster-patches file was written before, so its
/// clusters still hold image 1's members.
fn unposed_state() -> (AppState, ReconId) {
    let (mut state, id) = resectable_state();
    let recon = state.scene[0].recon_mut();
    let keep_observation: Vec<bool> = recon
        .point_set
        .tracks
        .iter()
        .map(|t| t.image_index != 1)
        .collect();
    let mut remaining = vec![0usize; recon.point_set.points.len()];
    for (t, &keep) in recon.point_set.tracks.iter().zip(&keep_observation) {
        remaining[t.point_index as usize] += usize::from(keep);
    }
    let keep_point: Vec<bool> = remaining.iter().map(|&n| n > 0).collect();
    let mut without = recon
        .filter_observations_by_mask(
            &keep_point,
            &keep_observation,
            &sfmtool_core::progress::Progress::none(),
        )
        .expect("every kept point keeps an observation");
    let image = &mut without.image_set.images[1];
    image.quaternion_wxyz = nalgebra::UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
    ));
    image.translation_xyz = nalgebra::Vector3::from_element(f64::NAN);
    *recon = without;
    (state, id)
}

#[test]
fn resecting_an_unposed_image_registers_it_and_an_undo_takes_the_pose_away() {
    let (mut state, id) = unposed_state();
    assert!(!state.scene[0].recon().image_set.images[1].is_posed());
    let points = state.scene[0].recon().point_set.points.len();
    assert_eq!(state.resect_image_refusal(ImageRef::new(id, 1)), None);

    resect(&mut state, id, 1).expect("the clusters place image 1");

    let truth = crate::scene_graph::tests::resectable_node("/runs/truth.sfmr")
        .recon()
        .image_set
        .images[1]
        .camera_center();
    assert_eq!(state.scene[0].history.versions().len(), 2);
    let image = &state.scene[0].recon().image_set.images[1];
    assert!(image.is_posed());
    assert!(centre_offset(&state, 1, truth) < 0.01);
    // It observes nothing yet, so no point moved or went.
    assert_eq!(state.scene[0].recon().point_set.points.len(), points);
    let serials = state.scene[0].history.versions();
    let last = state.action_log.entries().last().expect("a row");
    assert!(!last.failed, "{}", last.text);
    assert_eq!(
        last.text,
        format!(
            "Resected image_001.jpg (run_a): 120 pts (0 finite tracks, 0 tracks at infinity, \
             120 clusters), inliers 120/120 (1.00; 0 finite tracks, 0 tracks at infinity, 120 \
             clusters), registered, 0 re-triangulated; clusters 120 considered, 0 skipped, 0 \
             untracked, 0 failed to triangulate, 0 inconsistent ({} → {})",
            serials[0].serial, serials[1].serial
        )
    );

    state.undo(id).expect("one version to undo");
    assert!(!state.scene[0].recon().image_set.images[1].is_posed());
}

#[test]
fn a_refused_estimate_pushes_no_version_and_logs_a_failure() {
    let (mut state, id) = resectable_state();
    // Image 1's keypoints now agree with nothing: the estimate finds
    // correspondences and no consensus among them, which is the refusal that
    // must not produce a version.
    {
        let recon = state.scene[0].recon_mut();
        let rows: Vec<usize> = recon
            .point_set
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, o)| o.image_index == 1)
            .map(|(row, _)| row)
            .collect();
        let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() else {
            panic!("the fixture is embedded_patches");
        };
        for (k, row) in rows.iter().enumerate() {
            keypoints_xy[[*row, 0]] = (k % 97) as f32 * 13.0;
            keypoints_xy[[*row, 1]] = (k % 53) as f32 * 11.0;
        }
    }
    // The clusters say what the tracks now say, so they corroborate nothing
    // either.
    crate::resect::tests::give_cluster_patches(&mut state, id);

    let why = resect(&mut state, id, 1).expect_err("nothing corroborates that pose");

    assert!(why.contains("refused"), "{why}");
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert!(
        state.action_log.entries().last().expect("one entry").failed,
        "the refusal was logged as a success"
    );
}

// ── Bundle adjust: the bulk edit that moves everything ──────────────────

/// The resectable node with image 1 pushed a few pixels off the pose its own
/// keypoints were computed at.
///
/// A few pixels rather than the resection fixture's tens: the adjustment is a
/// local refinement whose first round trims what disagrees by more than 50 px,
/// so a camera perturbed past that is one whose observations leave the solve
/// rather than one it pulls back.
pub(crate) fn adjustable_state() -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_a.sfmr",
    ));
    let id = state.scene[0].id;
    let image = &mut state.scene[0].recon_mut().image_set.images[1];
    image.translation_xyz += nalgebra::Vector3::new(0.02, -0.015, 0.01);
    (state, id)
}

#[test]
fn bundle_adjusting_pushes_a_version_with_a_new_base_and_keeps_the_images() {
    let (mut state, id) = adjustable_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    let images = state.scene[0].image_count();
    let truth = crate::scene_graph::tests::resectable_node("/runs/truth.sfmr")
        .recon()
        .image_set
        .images[1]
        .camera_center();
    let moved = centre_offset(&state, 1, truth);
    state.selected_point = Some(PointRef::new(id, 11));

    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("the fixture is well posed");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), 2);
    assert!(
        !Arc::ptr_eq(&before, &node.edited().base),
        "a bulk edit reused its input's base"
    );
    assert_eq!(node.image_count(), images, "the image set moved");
    assert_eq!(
        node.history.current_version().label,
        "Bundle adjusted run_a"
    );
    // The perturbed camera came back toward the pose its own observations were
    // computed at.
    assert!(centre_offset(&state, 1, truth) < moved, "{moved}");
    // Every point kept its index, so the selection names the same one.
    let selected = state.selected_point.expect("the point survived");
    assert_eq!(selected, PointRef::new(id, 11));
    assert!(state.scene[0].edited().point(selected.point).is_some());
}

#[test]
fn the_log_entry_carries_the_counts_and_the_residuals() {
    let (mut state, id) = adjustable_state();
    let entries = texts(&state).len();

    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("well posed");
    state.finish_background_tasks();

    let logged = texts(&state);
    assert_eq!(logged.len(), entries + 1, "{logged:?}");
    let last = logged.last().expect("one entry");
    assert!(
        last.starts_with("Bundle adjusted run_a: 8 images, "),
        "{last}"
    );
    assert!(last.contains("median residual "), "{last}");
    assert!(!last.contains("focal"), "the focal was held: {last}");
    // The passes say how they ended, at what noise level.
    assert!(last.contains(" at a noise level of "), "{last}");
    assert!(
        last.contains(", settled after ") || last.contains(" without settling"),
        "{last}"
    );
    // The default crosses, so the entry says what the storage decision did.
    assert!(last.contains(", free points decided at "), "{last}");
    assert!(
        last.contains(" to finite, ") && last.contains(" to directions"),
        "{last}"
    );
    let serials = state.scene[0].history.versions();
    assert!(
        last.ends_with(&format!("({} → {})", serials[0].serial, serials[1].serial)),
        "{last}"
    );
}

/// The adjustable fixture with `rows` of its observations moved 40 px off
/// where their points project, which the mismatch test sets aside.
fn mismatched_state(rows: &[usize]) -> (AppState, ReconId) {
    let (mut state, id) = adjustable_state();
    let keypoints = state.scene[0]
        .recon_mut()
        .point_set
        .keypoints_xy
        .as_mut()
        .expect("inline keypoints");
    for &row in rows {
        keypoints[[row, 0]] += 40.0;
    }
    (state, id)
}

/// The rows of the last entry's breakdown that are messages.
fn last_messages(state: &AppState) -> Vec<String> {
    let entry = state.action_log.entries().next_back().expect("an entry");
    entry
        .detail
        .iter()
        .filter_map(|row| match row {
            crate::progress::Detail::Message { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

/// With the decision steps on, observations moved off their points are set
/// aside: the entry counts them, and its breakdown lists each by its image's
/// name and its point's index in the version pushed, which still holds it.
#[test]
fn the_entry_counts_the_set_aside_observations_and_the_breakdown_lists_them() {
    let rows = [0, 40, 80];
    let (mut state, id) = mismatched_state(&rows);
    let observed: Vec<(usize, u32)> = rows
        .iter()
        .map(|&r| {
            let obs = state.scene[0].recon().point_set.tracks[r];
            (obs.image_index as usize, obs.point_index)
        })
        .collect();

    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("well posed");
    state.finish_background_tasks();

    let last = texts(&state).last().expect("one entry").clone();
    assert!(last.contains(": 3 observations set aside"), "{last}");
    let messages = last_messages(&state);
    let listed = messages
        .iter()
        .find(|m| m.starts_with("observations set aside, by image and point: "))
        .unwrap_or_else(|| panic!("no list row: {messages:?}"));
    let names: Vec<String> = (state.scene[0].recon().image_set.images.iter())
        .map(|image| image.name.clone())
        .collect();
    for (image, _) in &observed {
        assert!(listed.contains(&names[*image]), "{listed}");
    }
    // Every point's index is the one it had.
    for (_, point) in &observed {
        assert!(listed.contains(&point.to_string()), "{listed}");
    }
}

/// A point every observation of which is moved off it, each a different way,
/// is set aside and kept with its whole track, and the breakdown names it by
/// its index in the version the adjustment pushed, one lower than before it
/// where the overlay folded in had deleted a point below it. The selection
/// follows it there.
#[test]
fn a_set_aside_point_is_kept_and_named_by_its_index_after_the_adjustment() {
    let (mut state, id) = adjustable_state();
    let point = 30usize;
    {
        let point_set = &mut state.scene[0].recon_mut().point_set;
        let rows: Vec<usize> = (0..point_set.tracks.len())
            .filter(|&r| point_set.tracks[r].point_index as usize == point)
            .collect();
        assert!(rows.len() >= 3, "{rows:?}");
        let keypoints = point_set.keypoints_xy.as_mut().expect("inline keypoints");
        for (k, &row) in rows.iter().enumerate() {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            keypoints[[row, 0]] += sign * 40.0 * (k + 1) as f32;
            keypoints[[row, 1]] -= sign * 25.0 * (k + 1) as f32;
        }
    }
    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    state.selected_point = Some(PointRef::new(id, point));
    let live = state.scene[0].edited().materialize().0;

    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("well posed");
    state.finish_background_tasks();

    let last = texts(&state).last().expect("one entry").clone();
    assert!(last.contains("1 point set aside"), "{last}");
    let messages = last_messages(&state);
    assert!(
        messages.contains(&format!(
            "points set aside and kept, by index: {}",
            point - 1
        )),
        "{messages:?}"
    );
    let adjusted = state.scene[0].recon();
    assert_eq!(adjusted.point_set.points.len(), live.point_set.points.len());
    assert_eq!(adjusted.point_set.tracks, live.point_set.tracks);
    assert_eq!(state.selected_point, Some(PointRef::new(id, point - 1)));
}

/// With the decision steps off, the same observations stay in the one solve,
/// the entry says so, and the dialog opens on the node with the steps as its
/// last adjustment ran them.
#[test]
fn the_decision_steps_off_run_one_solve_and_the_dialog_opens_on_the_last_run() {
    let (mut state, id) = mismatched_state(&[0, 40, 80]);
    state.open_bundle_adjust(id);
    assert_eq!(
        state.bundle_adjust_prompt.decision_steps_box(),
        Some(false),
        "a node never adjusted opens with the steps off"
    );
    // Taken down, as Escape would, so the next open asks afresh.
    state.bundle_adjust_prompt = Default::default();

    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), false)
        .expect("well posed");
    state.finish_background_tasks();

    let last = texts(&state).last().expect("one entry").clone();
    assert!(
        last.contains(" px, one solve over every observation at a noise level of "),
        "{last}"
    );
    assert!(!last.contains("set aside"), "{last}");
    assert!(
        !last_messages(&state)
            .iter()
            .any(|m| m.starts_with("observations set aside")),
        "{last}"
    );

    // The dialog opens as the last adjustment ran, on as well as off.
    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("well posed");
    state.finish_background_tasks();
    state.open_bundle_adjust(id);
    assert_eq!(state.bundle_adjust_prompt.decision_steps_box(), Some(true));
}

#[test]
fn the_log_entry_says_nothing_of_free_points_with_the_crossing_off() {
    let (mut state, id) = adjustable_state();
    let options = sfmtool_core::BundleAdjustOptions {
        free_points: sfmtool_core::geometry::FreePointPolicy::NO_CROSS,
        ..sfmtool_core::BundleAdjustOptions::default()
    };
    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();

    let logged = texts(&state);
    let last = logged.last().expect("one entry");
    assert!(last.starts_with("Bundle adjusted run_a: "), "{last}");
    assert!(!last.contains("free points"), "{last}");
}

#[test]
fn a_released_focal_is_named_in_the_label_and_the_entry() {
    let (mut state, id) = adjustable_state();
    // The demo camera is a two-focal PINHOLE, which the adjustment's focal
    // column is not exact for; a single-focal one of the same geometry is.
    {
        let camera = &mut state.scene[0].recon_mut().image_set.cameras[0];
        let (fx, _) = camera.focal_lengths();
        let (cx, cy) = camera.principal_point();
        camera.model = sfmtool_core::CameraModel::SimplePinhole {
            focal_length: fx,
            principal_point_x: cx,
            principal_point_y: cy,
        };
    }
    let options = sfmtool_core::BundleAdjustOptions::uniform(
        1,
        sfmtool_core::reconstruction::bundle_adjust::CameraRelease::FOCAL,
    );

    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();

    assert_eq!(
        state.scene[0].history.current_version().label,
        "Bundle adjusted run_a, focal released"
    );
    let last = texts(&state).last().expect("one entry").clone();
    assert!(last.contains(", focal "), "{last}");
}

/// One camera's report, released as stated, for the wording tests.
fn adjustment(
    camera: usize,
    focal: bool,
    principal_point: bool,
    distortion: bool,
) -> sfmtool_core::CameraAdjustment {
    sfmtool_core::CameraAdjustment {
        camera,
        images: 3,
        focal_before: 1000.0,
        focal_after: if focal { 1002.5 } else { 1000.0 },
        focal_released: focal,
        distortion_released: distortion,
        principal_point_released: principal_point,
        principal_point_before: [1020.0, 768.0],
        principal_point_after: if principal_point {
            [1013.1, 787.2]
        } else {
            [1020.0, 768.0]
        },
        outermost_observed: None,
        image_focal_released: false,
        image_principal_point_released: false,
        image_radial_bspline_released: false,
        image_rolling_shutter_released: false,
        rolling_shutter_scanlines: None,
        scanlines_race: None,
        image_adjustments: None,
    }
}

#[test]
fn the_label_names_each_released_part_in_order() {
    use super::release_clause;
    assert_eq!(
        release_clause(&[adjustment(0, true, true, false)]),
        ", focal and principal point released"
    );
    assert_eq!(
        release_clause(&[adjustment(0, true, true, true)]),
        ", focal, principal point and lens distortion released"
    );
    assert_eq!(
        release_clause(&[adjustment(0, false, true, false)]),
        ", principal point released"
    );
    assert_eq!(
        release_clause(&[adjustment(0, true, false, true)]),
        ", focal and lens distortion released"
    );
    assert_eq!(
        release_clause(&[
            adjustment(0, false, true, false),
            adjustment(1, false, true, false)
        ]),
        ", principal point released on every camera"
    );
    assert_eq!(
        release_clause(&[
            adjustment(0, false, true, false),
            adjustment(1, true, false, false)
        ]),
        ", camera 0 principal point released, camera 1 focal released"
    );
}

#[test]
fn the_entry_names_each_released_principal_point_s_change() {
    use super::principal_point_changes;
    assert_eq!(
        principal_point_changes(&[adjustment(0, false, true, false)]),
        ", principal point (1020.0, 768.0) → (1013.1, 787.2)"
    );
    assert_eq!(
        principal_point_changes(&[adjustment(0, true, false, false)]),
        ""
    );
    assert_eq!(
        principal_point_changes(&[
            adjustment(0, false, false, false),
            adjustment(1, false, true, false)
        ]),
        ", camera 1 principal point (1020.0, 768.0) → (1013.1, 787.2)"
    );
}

#[test]
fn a_released_principal_point_is_named_in_the_label_and_the_entry() {
    // The demo camera is a two-focal PINHOLE: its focal cannot be released,
    // and its principal point can.
    let (mut state, id) = adjustable_state();
    let before = state.scene[0].recon().image_set.cameras[0].principal_point();
    let options = sfmtool_core::BundleAdjustOptions::uniform(
        1,
        sfmtool_core::reconstruction::bundle_adjust::CameraRelease {
            principal_point: true,
            ..sfmtool_core::reconstruction::bundle_adjust::CameraRelease::HELD
        },
    );

    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();

    assert_eq!(
        state.scene[0].history.current_version().label,
        "Bundle adjusted run_a, principal point released"
    );
    let last = texts(&state).last().expect("one entry").clone();
    let after = state.scene[0].recon().image_set.cameras[0].principal_point();
    let expected = format!(
        ", principal point ({:.1}, {:.1}) → ({:.1}, {:.1})",
        before.0, before.1, after.0, after.1
    );
    assert!(last.contains(&expected), "{last} lacks {expected}");
    assert!(!last.contains(", focal "), "{last}");
}

#[test]
fn an_undo_puts_every_pose_back() {
    let (mut state, id) = adjustable_state();
    let before: Vec<nalgebra::Point3<f64>> = state.scene[0]
        .recon()
        .image_set
        .images
        .iter()
        .map(|i| i.camera_center())
        .collect();

    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("well posed");
    state.finish_background_tasks();
    state.undo(id).expect("one version to undo");

    let after: Vec<nalgebra::Point3<f64>> = state.scene[0]
        .recon()
        .image_set
        .images
        .iter()
        .map(|i| i.camera_center())
        .collect();
    assert_eq!(before, after);
}

#[test]
fn a_node_with_no_inline_keypoints_is_refused_before_anything_is_solved() {
    let mut state = keypointless_state();
    let id = node(&state);

    let why = state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect_err("a sift_files demo carries no keypoints");

    assert!(why.contains("inline keypoints"), "{why}");
    assert_eq!(state.scene[0].history.versions().len(), 1);
    let last = state.action_log.entries().last().expect("one entry");
    assert!(last.failed, "the refusal was logged as a success");
    // The menu entry says the same thing, in the same call.
    assert!(crate::bundle_adjust_prompt::refusal(state.scene[0].edited()).is_some());
}

/// The adjustable fixture with its camera made a single-focal
/// `SIMPLE_PINHOLE`, whose focal the adjustment can release, and a copy of it
/// as camera 1 taking image 2: two cameras, the same lens, so the observations
/// still describe the geometry.
fn two_camera_state() -> (AppState, ReconId) {
    let (mut state, id) = adjustable_state();
    {
        let recon = state.scene[0].recon_mut();
        let camera = &mut recon.image_set.cameras[0];
        let (fx, _) = camera.focal_lengths();
        let (cx, cy) = camera.principal_point();
        camera.model = sfmtool_core::CameraModel::SimplePinhole {
            focal_length: fx,
            principal_point_x: cx,
            principal_point_y: cy,
        };
        let second = recon.image_set.cameras[0].clone();
        recon.image_set.cameras.push(second);
        recon.image_set.images[2].camera_index = 1;
    }
    (state, id)
}

#[test]
fn a_node_whose_images_are_taken_through_two_cameras_is_adjusted() {
    let (mut state, id) = two_camera_state();
    assert_eq!(
        crate::bundle_adjust_prompt::refusal(state.scene[0].edited()),
        None
    );

    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("two cameras are adjusted, not refused");
    state.finish_background_tasks();

    assert_eq!(state.scene[0].history.versions().len(), 2);
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Bundle adjusted run_a"
    );
}

#[test]
fn each_released_camera_is_named_in_the_entry() {
    let (mut state, id) = two_camera_state();
    let gates = crate::bundle_adjust_prompt::camera_gates(state.scene[0].edited());
    assert_eq!(
        gates.iter().map(|g| g.camera).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!(gates.iter().all(|g| g.focal_refusal.is_none()));
    // Image 2 is camera 1's, and every other image camera 0's.
    let images = state.scene[0].recon().image_set.images.len();
    assert_eq!(
        gates.iter().map(|g| g.images).collect::<Vec<_>>(),
        vec![images - 1, 1]
    );
    let options = sfmtool_core::BundleAdjustOptions::uniform(
        2,
        sfmtool_core::reconstruction::bundle_adjust::CameraRelease::FOCAL,
    );

    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();

    assert_eq!(
        state.scene[0].history.current_version().label,
        "Bundle adjusted run_a, focal released on every camera"
    );
    let last = texts(&state).last().expect("one entry").clone();
    assert!(last.contains(", camera 0 focal "), "{last}");
    assert!(last.contains(", camera 1 focal "), "{last}");
}

#[test]
fn the_distortion_gate_opens_on_a_camera_with_a_spline() {
    let (mut state, id) = two_camera_state();
    // Two SIMPLE_PINHOLE cameras: nothing to release, and each row says so.
    for gate in crate::bundle_adjust_prompt::camera_gates(state.scene[0].edited()) {
        let why = gate.distortion_refusal.expect("no camera carries a spline");
        assert!(why.contains("SFMTOOL_FISHEYE"), "{why}");
        assert!(why.contains(&format!("Camera {}", gate.camera)), "{why}");
    }
    {
        let recon = state.scene[0].recon_mut();
        let (f, _) = recon.image_set.cameras[1].focal_lengths();
        let (cx, cy) = recon.image_set.cameras[1].principal_point();
        recon.image_set.cameras[1].model = sfmtool_core::CameraModel::SfmtoolPinhole {
            focal_length: f,
            principal_point_x: cx,
            principal_point_y: cy,
            bspline_rho_max: 1.0,
            bspline: vec![0.0; 4],
        };
    }
    let gates = crate::bundle_adjust_prompt::camera_gates(state.scene[0].edited());
    assert!(gates[0].distortion_refusal.is_some());
    assert_eq!(gates[1].distortion_refusal, None);
    let options = sfmtool_core::BundleAdjustOptions {
        releases: vec![
            sfmtool_core::reconstruction::bundle_adjust::CameraRelease::FOCAL,
            sfmtool_core::reconstruction::bundle_adjust::CameraRelease::FOCAL_AND_DISTORTION,
        ],
        ..sfmtool_core::BundleAdjustOptions::default()
    };
    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Bundle adjusted run_a, camera 0 focal released, camera 1 focal and lens distortion \
         released"
    );
}

#[test]
fn the_distortion_gate_opens_on_a_simple_radial_fisheye() {
    let (mut state, id) = two_camera_state();
    {
        let recon = state.scene[0].recon_mut();
        let (f, _) = recon.image_set.cameras[0].focal_lengths();
        let (cx, cy) = recon.image_set.cameras[0].principal_point();
        recon.image_set.cameras[0].model = sfmtool_core::CameraModel::SimpleRadialFisheye {
            focal_length: f,
            principal_point_x: cx,
            principal_point_y: cy,
            radial_distortion_k1: 0.0,
        };
    }
    let gates = crate::bundle_adjust_prompt::camera_gates(state.scene[0].edited());
    assert_eq!(gates[0].distortion_refusal, None);
    // Camera 1 held while camera 0 releases both.
    let options = sfmtool_core::BundleAdjustOptions {
        releases: vec![
            sfmtool_core::reconstruction::bundle_adjust::CameraRelease::FOCAL_AND_DISTORTION,
            sfmtool_core::reconstruction::bundle_adjust::CameraRelease::HELD,
        ],
        ..sfmtool_core::BundleAdjustOptions::default()
    };
    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Bundle adjusted run_a, camera 0 focal and lens distortion released, camera 1 held"
    );
}

#[test]
fn the_focal_gate_names_the_camera_that_cannot_release_its_focal() {
    let (mut state, _) = two_camera_state();
    {
        let recon = state.scene[0].recon_mut();
        let (f, _) = recon.image_set.cameras[1].focal_lengths();
        let (cx, cy) = recon.image_set.cameras[1].principal_point();
        recon.image_set.cameras[1].model = sfmtool_core::CameraModel::Pinhole {
            focal_length_x: f,
            focal_length_y: f,
            principal_point_x: cx,
            principal_point_y: cy,
        };
    }
    let edited = state.scene[0].edited();
    assert_eq!(crate::bundle_adjust_prompt::refusal(edited), None);
    let gates = crate::bundle_adjust_prompt::camera_gates(edited);
    assert_eq!(gates[0].focal_refusal, None);
    let why = gates[1]
        .focal_refusal
        .as_deref()
        .expect("camera 1 is a PINHOLE");
    assert!(why.contains("camera 1, a PINHOLE camera"), "{why}");
}

#[test]
fn the_gate_and_the_focal_gate_pass_on_a_node_that_can_be_adjusted() {
    let (state, _) = adjustable_state();
    let edited = state.scene[0].edited();
    assert_eq!(crate::bundle_adjust_prompt::refusal(edited), None);
    // The demo camera is a two-focal PINHOLE, whose focal the adjustment cannot
    // release: the checkbox is greyed and says so.
    assert!(crate::bundle_adjust_prompt::camera_gates(edited)[0]
        .focal_refusal
        .is_some());
}

// ── Move camera: the bulk edit that moves one pose ──────────────────────

#[test]
fn moving_a_camera_pushes_a_new_base_and_leaves_the_image_set_where_it_was() {
    let (mut state, id) = adjustable_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    let images = state.scene[0].image_count();
    let points = state.scene[0].point_count();
    state.selected_point = Some(PointRef::new(id, 11));
    // Back to the pose image 1's own keypoints were computed at, which is what
    // `adjustable_state` moved it off.
    let truth = crate::scene_graph::tests::resectable_node("/runs/truth.sfmr");
    let pose =
        sfmtool_core::reconstruction::move_camera::pose_of(&truth.recon().image_set.images[1]);

    state
        .move_camera(ImageRef::new(id, 1), &pose)
        .expect("a posed image and a finite pose");

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), 2);
    assert!(
        !Arc::ptr_eq(&before, &node.edited().base),
        "a bulk edit reused its input's base"
    );
    assert_eq!(node.image_count(), images, "the image set moved");
    assert_eq!(node.point_count(), points, "the move deleted a point");
    let label = node.history.current_version().label.clone();
    assert!(label.starts_with("Moved camera "), "{label}");
    assert!(label.contains("points re-solved"), "{label}");
    // The identity map: the selection stays on the point it was on, and the
    // value still holds it.
    let selected = state.selected_point.expect("the point survived");
    assert_eq!(selected, PointRef::new(id, 11));
    assert!(state.scene[0].edited().point(11).is_some());
}

#[test]
fn a_move_of_an_image_that_is_not_there_pushes_no_version_and_logs_a_failure() {
    let (mut state, id) = adjustable_state();
    let pose = sfmtool_core::reconstruction::move_camera::pose_of(
        &state.scene[0].recon().image_set.images[0],
    );

    let why = state
        .move_camera(ImageRef::new(id, 99), &pose)
        .expect_err("there is no image 99");

    assert!(why.contains("no longer in the reconstruction"), "{why}");
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert!(
        state.action_log.entries().last().expect("one entry").failed,
        "the refusal was logged as a success"
    );
}

#[test]
fn an_undo_of_a_move_puts_the_pose_back() {
    let (mut state, id) = adjustable_state();
    let before = state.scene[0].recon().image_set.images[1].camera_center();
    let truth = crate::scene_graph::tests::resectable_node("/runs/truth.sfmr");
    let pose =
        sfmtool_core::reconstruction::move_camera::pose_of(&truth.recon().image_set.images[1]);

    state
        .move_camera(ImageRef::new(id, 1), &pose)
        .expect("a posed image and a finite pose");
    let moved = state.scene[0].recon().image_set.images[1].camera_center();
    assert!((moved - before).norm() > 1e-6, "the move moved nothing");

    state.undo(id).expect("one edit to undo");
    let restored = state.scene[0].recon().image_set.images[1].camera_center();
    assert!((restored - before).norm() < 1e-12);
}

// ── What an edit says its time went on ─────────────────────────────────

/// The four stages every bulk edit has, over the one that is not the
/// adjustment: the overlay fold, the kernel, the row map read off its two
/// values, and the version push, after the resection's own look for the
/// cluster patches.
#[test]
fn a_bulk_edit_names_the_fold_the_kernel_the_map_and_the_push() {
    let (mut state, id) = adjustable_state();
    crate::resect::tests::give_cluster_patches(&mut state, id);
    // A point edit first, so there is an overlay to fold and the fold is one of
    // the rows rather than a stage that did not run.
    state
        .delete_point(PointRef::new(id, 7))
        .expect("a live point");

    resect(&mut state, id, 1).expect("the fixture's image 1 resects from its own observations");

    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert_eq!(
        phase_rows(&entry.detail),
        [
            ("find the cluster patches", 0, 1),
            ("materialise", 0, 1),
            ("resect", 0, 1),
            ("row map", 0, 1),
            ("push version", 0, 1)
        ],
        "{:?}",
        entry.detail,
    );
    assert_timed_from_the_work(&mut state.action_log);
}

/// An empty overlay materialises to its own base, so the fold does not run and
/// leaves no row: three stages rather than four.
#[test]
fn a_bulk_edit_with_nothing_to_fold_names_no_materialise() {
    let mut state = state();
    let id = node(&state);

    state.delete_image(ImageRef::new(id, 1)).expect("an image");

    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert_eq!(
        phase_rows(&entry.detail),
        [("subset", 0, 1), ("row map", 0, 1), ("push version", 0, 1)],
        "{:?}",
        entry.detail,
    );
}

// ── What a cursor move does to the image selection ──────────────────────

/// A cursor move carries the photograph on screen with it.
///
/// Undo, redo and a jump are steps through the node's *history*; none of them
/// says anything about what the person is looking at, and a point edit does not
/// touch the image set at all. The one thing that can take the photograph
/// away is a move across an edit that deleted it, and the selection follows by
/// **name**, so an image renumbered by such a move is found again rather than
/// silently swapped for its neighbour.
#[test]
fn a_cursor_move_keeps_the_photograph_that_is_on_screen() {
    let mut state = state();
    let id = node(&state);
    state.select_image(Some(ImageRef::new(id, 3)));
    let camera = state.selected_camera;

    state
        .delete_point(PointRef::new(id, 7))
        .expect("a live point");
    state.undo(id).expect("the point edit");
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 3)));
    assert_eq!(state.selected_camera, camera, "the lens went with it");

    state.redo(id).expect("the redo tail");
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 3)));

    let first = state.scene[0].history.versions()[0].serial;
    state.jump_to_version(id, first).expect("a live version");
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 3)));
}

/// The one move that can take the photograph away: undoing a delete of an
/// *earlier* image renumbers the one on screen, and the selection follows the
/// photograph rather than the index it used to hold.
#[test]
fn a_cursor_move_across_a_deleted_image_follows_the_photograph() {
    let mut state = state();
    let id = node(&state);
    let name = state.image_name(ImageRef::new(id, 5));
    state.select_image(Some(ImageRef::new(id, 5)));

    state
        .delete_image(ImageRef::new(id, 1))
        .expect("a live image");
    assert_eq!(
        state.selected_image,
        Some(ImageRef::new(id, 4)),
        "the delete did not move the selection down with the image set"
    );
    assert_eq!(state.image_name(ImageRef::new(id, 4)), name);

    state.undo(id).expect("the delete");
    assert_eq!(
        state.selected_image,
        Some(ImageRef::new(id, 5)),
        "the undo did not put the selection back on the same photograph"
    );

    // And deleting the photograph on screen leaves nothing to show.
    state
        .delete_image(ImageRef::new(id, 5))
        .expect("a live image");
    assert_eq!(state.selected_image, None);
}

// -- Convert to embedded patches: the bulk edit that changes the source ---

/// A `sift_files` node called `run_a` whose workspace is `dir`, with a real
/// `.sift` file per image.
///
/// The demo value is `sift_files` already, and is taken without its inline
/// keypoints, so every pixel is read from the companions; what this adds is
/// the companions the conversion reads -- the affine shapes its default
/// `FeatureSize` sizing needs, and the detections it copies as keypoints --
/// and the workspace metadata saying where they are.
pub(crate) fn convertible_state(dir: &std::path::Path) -> (AppState, ReconId) {
    let mut recon = crate::test_support::without_inline_keypoints(SfmrReconstruction::demo(24));
    recon.workspace_dir = dir.to_path_buf();
    recon.metadata.workspace.absolute_path = dir.display().to_string();
    recon.metadata.workspace.relative_path = ".".into();
    recon.metadata.workspace.contents.feature_prefix_dir = "features/sift-test".into();
    for image in 0..recon.image_count() {
        let count = recon.point_set.max_track_feature_index[image] as usize + 1;
        // Distinct per feature and per image, so a keypoint the conversion
        // copied can be told from a zero it did not.
        let positions: Vec<[f64; 2]> = (0..count)
            .map(|feature| [100.0 + feature as f64, 200.0 + image as f64])
            .collect();
        let path = recon.sift_path_for_image(image).unwrap();
        std::fs::create_dir_all(path.parent().expect("a feature directory")).unwrap();
        crate::sift_index::tests::write_sift(
            &path,
            &recon.image_set.images[image].name,
            &vec![vec![0u8; 128]; count],
            &positions,
        );
    }
    crate::test_support::record_sift_content_hashes(&mut recon);
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(&dir.join("run_a.sfmr"), recon));
    let id = state.scene[0].id;
    (state, id)
}

/// The conversion pushes one version whose base is `embedded_patches`, with
/// every point and every image still there and every index where it was.
#[test]
fn converting_pushes_one_embedded_patches_version_over_the_same_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = convertible_state(dir.path());
    let points = state.scene[0].point_count();
    let images = state.scene[0].image_count();
    let observations = state.scene[0].edited().observation_count();
    let before = Arc::clone(&state.scene[0].edited().base);
    state.selected_point = Some(PointRef::new(id, 11));

    state
        .start_convert_to_embedded_patches(id)
        .expect("the fixture has a .sift file per image");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), 2);
    assert!(
        !Arc::ptr_eq(&before, &node.edited().base),
        "a bulk edit reused its input's base"
    );
    assert_eq!(
        node.recon().point_set.observations.name(),
        "embedded_patches"
    );
    assert_eq!(node.recon().metadata.feature_source, "embedded_patches");
    // What the panels' embedded path needs of the value: a keypoint per
    // observation, and a frame with a real extent to derive each sighting's
    // affine shape from. A zero frame would draw a degenerate ellipse in
    // every overlay that reads one.
    let keypoints = node
        .recon()
        .point_set
        .keypoints_xy()
        .expect("an embedded_patches value carries its keypoints");
    assert_eq!(keypoints.shape(), [observations, 2]);
    let u = node
        .recon()
        .point_set
        .patch_u_halfvec_xyz
        .as_ref()
        .expect("the conversion frames every point");
    let v = node
        .recon()
        .point_set
        .patch_v_halfvec_xyz
        .as_ref()
        .expect("the conversion frames every point");
    for point in 0..points {
        for half in [u, v] {
            let norm: f32 = (0..3).map(|c| half[[point, c]] * half[[point, c]]).sum();
            assert!(
                norm > 0.0,
                "point {point} was framed with a zero half-vector"
            );
        }
    }
    assert_eq!(node.point_count(), points);
    assert_eq!(node.image_count(), images);
    assert_eq!(node.edited().observation_count(), observations);
    assert_eq!(
        node.history.current_version().label,
        "Converted run_a to embedded patches"
    );
    // The map is the identity, so the selection stays on the index it was on
    // and that index is still a live point.
    assert_eq!(state.selected_point, Some(PointRef::new(id, 11)));
    assert!(state.scene[0].edited().point(11).is_some());
    let map = state.scene[0]
        .history
        .map_into_cursor()
        .expect("the version carries its map");
    for point in 0..points as u32 {
        assert_eq!(map.forward(point), Some(point), "point {point} moved");
        assert_eq!(
            map.inverse(point),
            Some(point),
            "point {point} came from elsewhere"
        );
    }
    // With no photographs in this fixture there is nothing to render, but the
    // conversion still produces its frames and inline keypoints.
    assert!(!state.scene[0].has_patch_data());
}

/// The conversion sizes each patch at the embedded-patch default, a full edge
/// of 15 feature sizes: its frames are exactly those a direct conversion at a
/// half-extent of 7.5 times the median keypoint scale gives.
#[test]
fn converting_sizes_patches_at_fifteen_feature_sizes() {
    use sfmtool_core::patch::cloud::{PatchExtent, PatchNormal, ViewReduce};
    use sfmtool_core::progress::Progress;

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = convertible_state(dir.path());
    let source = Arc::clone(&state.scene[0].edited().base);
    let direct = |factor: f64| {
        source
            .to_embedded_patches(
                PatchNormal::MeanViewing,
                PatchExtent::FeatureSize {
                    factor,
                    across: ViewReduce::Median,
                },
                &Progress::none(),
            )
            .expect("the fixture has a .sift file per image")
    };
    let expected = direct(7.5);

    state
        .start_convert_to_embedded_patches(id)
        .expect("the fixture has a .sift file per image");
    state.finish_background_tasks();

    let converted = state.scene[0].recon();
    let halves = |recon: &SfmrReconstruction| {
        (
            recon.point_set.patch_u_halfvec_xyz.clone().expect("frames"),
            recon.point_set.patch_v_halfvec_xyz.clone().expect("frames"),
        )
    };
    assert_eq!(halves(converted), halves(&expected));
    // The fixture's sizes depend on the factor, so a conversion at another
    // size would not match.
    assert_ne!(halves(converted), halves(&direct(2.5)));
}

/// A photograph whose file is removed after the conversion's read phase
/// decoded it, and whose tiles the cache has evicted since, fails the
/// conversion with the read's error, naming the file, and pushes no version.
#[test]
fn converting_fails_when_a_photograph_is_removed_after_its_tiles_were_evicted() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = convertible_state(dir.path());
    let camera = &state.scene[0].recon().image_set.cameras[0];
    let photograph =
        image::RgbImage::from_pixel(camera.width, camera.height, image::Rgb([40, 80, 120]));
    let paths: Vec<std::path::PathBuf> = state.scene[0].recon().image_set.images[..2]
        .iter()
        .map(|image| dir.path().join(&image.name))
        .collect();
    for path in &paths {
        photograph.save(path).unwrap();
    }
    state.photographs = crate::test_support::one_photograph_cache();

    let job = state.convert_to_embedded_patches_job(id).unwrap();
    let job = crate::test_support::removing_on_render(job, paths.clone());
    state
        .start_background_task(crate::background::Operation::TO_EMBEDDED_PATCHES, id, job)
        .unwrap();
    state.finish_background_tasks();

    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Convert to embedded patches of run_a refused: ")
            && entry.text.contains("a photograph could not be read: ")
            && entry.text.ends_with(": no such file")
            && paths
                .iter()
                .any(|path| entry.text.contains(&*path.to_string_lossy())),
        "{}",
        entry.text
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
}

#[test]
fn converting_renders_and_persists_patch_bitmaps_when_photographs_are_available() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = convertible_state(dir.path());
    let camera = &state.scene[0].recon().image_set.cameras[0];
    let photograph =
        image::RgbImage::from_pixel(camera.width, camera.height, image::Rgb([40, 80, 120]));
    // Two readable views suffice for the first point's bitmap. The other images
    // are deliberately absent, as they may be when a workspace has moved.
    for image in &state.scene[0].recon().image_set.images[..2] {
        photograph.save(dir.path().join(&image.name)).unwrap();
    }

    state.start_convert_to_embedded_patches(id).unwrap();
    state.finish_background_tasks();

    let recon = state.scene[0].recon();
    let bitmaps = recon
        .point_set
        .patch_bitmaps_y_x_rgba
        .as_ref()
        .expect("the conversion rendered a bitmap column");
    assert_eq!(bitmaps.shape()[0], recon.point_count());
    assert!(bitmaps.iter().any(|&channel| channel != 0));
    assert!(!recon.point_set.patch_bitmaps_for_display);
    assert!(state.scene[0].has_patch_data());
    // The stored column records the reference observation each row is the
    // render of, the ones a render of the same value picks.
    let references = recon
        .point_set
        .reference_observations
        .clone()
        .expect("a value with patch frames carries the reference column");
    let rendered = sfmtool_core::patch::display_bitmaps::render_patch_bitmap_column(
        recon,
        &sfmtool_core::camera::PhotographCache::new(sfmtool_core::camera::PhotographCacheOptions {
            budget_bytes: 0,
            ..Default::default()
        }),
        &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
        &sfmtool_core::progress::Progress::none(),
    )
    .expect("not cancelled")
    .expect("two photographs are readable");
    assert_eq!(references, rendered.reference_observations);
    assert_eq!(&rendered.bitmaps, bitmaps.as_ref());

    let saved = dir.path().join("converted.sfmr");
    std::fs::write(dir.path().join(".sfm-workspace.json"), "{}").unwrap();
    recon
        .save(&saved, &sfmtool_core::progress::Progress::none())
        .unwrap();
    let reloaded = SfmrReconstruction::load(&saved, &sfmtool_core::progress::Progress::none())
        .expect("the bitmaps are stored, not display-only");
    assert_eq!(
        reloaded.point_set.patch_bitmaps_y_x_rgba.as_ref(),
        Some(bitmaps)
    );
    assert!(!reloaded.point_set.patch_bitmaps_for_display);
    assert_eq!(reloaded.point_set.reference_observations, Some(references));
}

/// The entry says what it did, with the two counts, and the sentence ends on
/// the serials the frame stamped.
#[test]
fn the_conversions_entry_carries_the_counts() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = convertible_state(dir.path());
    let entries = texts(&state).len();

    state
        .start_convert_to_embedded_patches(id)
        .expect("well posed");
    state.finish_background_tasks();

    let logged = texts(&state);
    assert_eq!(logged.len(), entries + 1, "{logged:?}");
    let last = logged.last().expect("one entry");
    assert!(
        last.starts_with("Converted run_a to embedded patches: 24 points framed, 8 images read ("),
        "{last}"
    );
    let serials = state.scene[0].history.versions();
    assert!(
        last.ends_with(&format!(
            "({} \u{2192} {})",
            serials[0].serial, serials[1].serial
        )),
        "{last}"
    );
}

/// Undo puts the `sift_files` version back, with its feature indexes and no
/// patch frame.
#[test]
fn an_undo_restores_the_sift_files_version() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = convertible_state(dir.path());

    state
        .start_convert_to_embedded_patches(id)
        .expect("well posed");
    state.finish_background_tasks();
    state.undo(id).expect("one version to undo");

    let recon = state.scene[0].recon();
    assert_eq!(recon.point_set.observations.name(), "sift_files");
    assert!(recon.point_set.feature_indexes().is_some());
    assert!(recon.point_set.patch_u_halfvec_xyz.is_none());
}

/// A node that is already `embedded_patches` is refused, in the sentence the
/// greyed menu entry carries, and nothing is pushed.
#[test]
fn an_embedded_patches_node_is_refused() {
    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_a.sfmr",
    ));
    let id = state.scene[0].id;

    assert_eq!(
        state.convert_to_embedded_patches_refusal(id).as_deref(),
        Some("run_a is already an embedded_patches reconstruction.")
    );
    let why = state
        .start_convert_to_embedded_patches(id)
        .expect_err("there is no .sift to copy from");
    assert!(why.contains("already an embedded_patches"), "{why}");
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert!(newest(&state).failed);
}

/// A node with no `.sift` companion fails in the kernel's own words, and
/// pushes nothing.
#[test]
fn a_missing_sift_file_fails_the_operation() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = convertible_state(dir.path());
    // Every companion removed, so the sizing step has nothing to read.
    std::fs::remove_dir_all(dir.path().join("features")).unwrap();

    state
        .start_convert_to_embedded_patches(id)
        .expect("nothing refused it before it ran");
    state.finish_background_tasks();

    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Convert to embedded patches of run_a refused: ")
            && entry.text.contains("building patch frames failed"),
        "{}",
        entry.text
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
}

// ── The same values as the command line ─────────────────────────────────

/// Convert to Embedded Patches and Refine All Normals give the values
/// `sfm xform --to-embedded-patches --add-patch-bitmaps --refine-normals`
/// writes, with the photographs in core.
#[test]
fn converting_and_refining_give_the_xform_steps_values() {
    let dir = tempfile::tempdir().unwrap();
    assert_converting_and_refining_give_the_xform_steps_values(dir.path());
}

/// The same, with every photograph out of core: the viewer and the steps read
/// the same stored levels.
#[test]
fn converting_and_refining_give_the_xform_steps_values_out_of_core() {
    let dir = tempfile::tempdir().unwrap();
    // In a workspace, the demo's 1920 x 1080 photographs are out of core:
    // a side is over 1536 px.
    std::fs::write(
        dir.path()
            .join(sfmtool_core::workspace::WORKSPACE_FILE_NAME),
        r#"{"version": 2}"#,
    )
    .unwrap();
    assert_converting_and_refining_give_the_xform_steps_values(dir.path());
    let mipmaps = dir
        .path()
        .join(sfmtool_core::camera::mipmap::MIPMAP_DIR_NAME);
    assert!(
        std::fs::read_dir(&mipmaps).is_ok_and(|mut files| files.next().is_some()),
        "the photographs were read out of core, from their mipmaps"
    );
}

/// Convert [`convertible_state`]'s node to embedded patches and refine all its
/// normals in the viewer, and compare each value with what the `sfm xform`
/// steps make of the same input.
///
/// The expectation is derived the way the steps derive it, not by calling the
/// viewer's own functions: the bindings' core calls with the steps' default
/// settings, over every photograph read through a photograph cache of its own,
/// as `ImagePyramidSet.read(recon, cache=…)` reads them for the run.
fn assert_converting_and_refining_give_the_xform_steps_values(dir: &std::path::Path) {
    use sfmtool_core::bench::{refine_normals, RefineNormalsOptions};
    use sfmtool_core::camera::sampler::RegionPool;
    use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
    use sfmtool_core::geometry::RigidTransform;
    use sfmtool_core::patch::cloud::{PatchExtent, PatchNormal, ViewReduce};
    use sfmtool_core::patch::keypoint_subpixel::KeypointSubpixelParams;
    use sfmtool_core::patch::normal_refine::ProjectedImage;
    use sfmtool_core::patch::stored_bitmap::{render_patch_cloud_bitmaps, UnreferencedPoints};
    use sfmtool_core::patch::PatchCloud;
    use sfmtool_core::progress::Progress;

    let (mut state, id) = convertible_state(dir);
    let source = Arc::clone(&state.scene[0].edited().base);
    // A pattern of a few pixels' period that differs between the axes and
    // between the images, so every render reads pixels that tell the levels
    // apart.
    let camera = &source.image_set.cameras[0];
    let (width, height) = (camera.width, camera.height);
    for (index, image) in source.image_set.images.iter().enumerate() {
        let picture = image::RgbImage::from_fn(width, height, |x, y| {
            let v = ((x + 3 * index as u32) % 9 * 14 + y % 7 * 18) as u8;
            image::Rgb([v, v / 2 + 64, 255 - v])
        });
        picture.save(dir.join(&image.name)).unwrap();
    }

    state
        .start_convert_to_embedded_patches(id)
        .expect("the fixture has a .sift file per image");
    state.finish_background_tasks();
    let converted = Arc::clone(&state.scene[0].edited().base);
    assert_eq!(converted.point_set.observations.name(), "embedded_patches");
    let refine = crate::normal_step::NormalStep::masked_plane().refine_all();
    state
        .start_op(id, &refine.expect("the defaults are taken"))
        .expect("the converted node carries keypoints, frames and poses");
    state.finish_background_tasks();
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    let refined = Arc::clone(&state.scene[0].edited().base);

    // The photographs, read through a cache of the steps' own.
    let paths: Vec<std::path::PathBuf> = source
        .image_set
        .images
        .iter()
        .map(|image| dir.join(&image.name))
        .collect();
    let paths: Vec<&std::path::Path> = paths.iter().map(|path| path.as_path()).collect();
    let (found, _) = PhotographCache::new(PhotographCacheOptions::default())
        .get_many(&paths, &Progress::none())
        .unwrap();
    let photographs: Vec<TiledPhotograph> = found
        .into_iter()
        .map(|photograph| Arc::unwrap_or_clone(photograph.expect("readable")))
        .collect();
    let cameras: Vec<_> = (0..source.image_count())
        .map(|i| source.image_intrinsics(i).into_owned())
        .collect();
    let poses: Vec<RigidTransform> = source
        .image_set
        .images
        .iter()
        .map(|im| {
            let q = im.quaternion_wxyz;
            let t = im.translation_xyz;
            RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
        })
        .collect();
    let views: Vec<ProjectedImage<'_>> = cameras
        .iter()
        .zip(&poses)
        .zip(&photographs)
        .map(|((camera, cam_from_world), source)| ProjectedImage {
            camera,
            cam_from_world,
            source,
        })
        .collect();

    // `--to-embedded-patches`: the binding's defaults, a full patch edge of
    // fifteen features halved to the library's half-extent.
    let expected = source
        .to_embedded_patches(
            PatchNormal::MeanViewing,
            PatchExtent::FeatureSize {
                factor: 7.5,
                across: ViewReduce::Median,
            },
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(
        converted.point_set.patch_u_halfvec_xyz,
        expected.point_set.patch_u_halfvec_xyz
    );
    assert_eq!(
        converted.point_set.patch_v_halfvec_xyz,
        expected.point_set.patch_v_halfvec_xyz
    );
    assert_eq!(converted.keypoints_xy(), expected.keypoints_xy());

    // `--add-patch-bitmaps`: `PatchCloud.render_bitmaps` at its defaults over
    // the stored frames, every view read.
    let cloud = PatchCloud::from_stored_patch_frames(&expected)
        .unwrap()
        .expect("patch frames");
    let some_views: Vec<Option<ProjectedImage<'_>>> = views.iter().cloned().map(Some).collect();
    let column = render_patch_cloud_bitmaps(
        &cloud,
        &expected,
        &some_views,
        &RegionPool::for_kernel_call(),
        &KeypointSubpixelParams::default(),
        UnreferencedPoints::Pick,
        &Progress::none(),
    )
    .unwrap();
    let bitmaps = converted
        .point_set
        .patch_bitmaps_y_x_rgba
        .as_ref()
        .expect("the conversion rendered bitmaps");
    // The renders read pixels: some row is not zero.
    assert!(bitmaps.iter().any(|&channel| channel != 0));
    assert_eq!(bitmaps.as_ref(), &column.bitmaps);
    assert_eq!(
        converted.point_set.reference_observations.as_ref(),
        Some(&column.reference_observations)
    );

    // `--refine-normals`: the op Refine All Normals at its defaults, the
    // masked-plane normal, over the value the two steps above wrote.
    let (expected, report) = refine_normals(
        &converted,
        &views,
        &RegionPool::for_kernel_call(),
        &RefineNormalsOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert!(
        report.points.iter().any(|(_, point)| matches!(
            point.outcome,
            sfmtool_core::bench::RefineNormalsOutcome::Turned { .. }
        )),
        "the refinement turned a normal"
    );
    assert_eq!(
        refined.point_set.patch_u_halfvec_xyz,
        expected.point_set.patch_u_halfvec_xyz
    );
    assert_eq!(
        refined.point_set.patch_v_halfvec_xyz,
        expected.point_set.patch_v_halfvec_xyz
    );
    assert_eq!(
        refined.point_set.patch_bitmaps_y_x_rgba,
        expected.point_set.patch_bitmaps_y_x_rgba
    );
}

// ── Retriangulate: the point edit and its whole-value sibling ───────────

/// The resectable node with one point pushed off the place its own keypoints
/// were computed at, so a retriangulation has somewhere to pull it back to.
fn nudged_point_state(point: u32) -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_a.sfmr",
    ));
    let id = state.scene[0].id;
    state.scene[0].recon_mut().point_set.points[point as usize].position +=
        nalgebra::Vector3::new(0.05, -0.04, 0.03);
    (state, id)
}

/// Where the fixture's pixels were computed from, which is where a
/// retriangulation of that point has to head back toward.
fn truth_position(point: u32) -> nalgebra::Point3<f64> {
    crate::scene_graph::tests::resectable_node("/runs/truth.sfmr")
        .recon()
        .point_set
        .points[point as usize]
        .position
}

/// Where `state`'s node holds the point that started life at index `origin`.
fn live_position(state: &AppState, origin: u32) -> nalgebra::Point3<f64> {
    let edited = state.scene[0].edited();
    let index = edited
        .live_index_of_base(origin)
        .expect("the point is still somewhere");
    edited.point(index).expect("a live point").point().position
}

#[test]
fn retriangulating_a_point_leaves_the_base_alone_and_moves_only_that_point() {
    let (mut state, id) = nudged_point_state(11);
    let before = Arc::clone(&state.scene[0].edited().base);
    let truth = truth_position(11);
    let neighbour = before.point_set.points[12].position;
    let away = (live_position(&state, 11) - truth).norm();

    state
        .retriangulate_point(PointRef::new(id, 11), RetriangulateFit::AllObservations)
        .expect("the fixture retriangulates");

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), 2);
    assert!(
        Arc::ptr_eq(&before, &node.edited().base),
        "a point edit rewrote its input's base"
    );
    assert_eq!(node.point_count(), before.point_count());
    // The nudged point came back toward the place its own pixels state, and
    // nothing beside it moved.
    assert!((live_position(&state, 11) - truth).norm() < away, "{away}");
    assert_eq!(live_position(&state, 12), neighbour);
}

#[test]
fn a_retriangulated_point_takes_a_new_index_the_selection_follows() {
    let (mut state, id) = nudged_point_state(11);
    state.selected_point = Some(PointRef::new(id, 11));

    state
        .retriangulate_point(PointRef::new(id, 11), RetriangulateFit::AllObservations)
        .expect("the fixture retriangulates");

    let selected = state.selected_point.expect("the point survived");
    assert_eq!(selected.recon, id);
    assert_ne!(selected.point, 11, "delete-and-re-add reuses no index");
    assert!(state.scene[0].edited().point(selected.point).is_some());
}

#[test]
fn the_point_entry_names_the_version_and_the_verdict() {
    let (mut state, id) = nudged_point_state(11);
    state
        .retriangulate_point(PointRef::new(id, 11), RetriangulateFit::AllObservations)
        .expect("the fixture retriangulates");

    assert_eq!(
        state.scene[0].history.current_version().label,
        "Retriangulated point 11 in run_a"
    );
    let text = newest(&state).text.clone();
    // What happened to the point, then the index the rewrite gave it, read off
    // the operation's status for that point.
    let now = state.scene[0]
        .edited()
        .live_index_of_base(11)
        .expect("the point survived");
    assert_ne!(now, 11);
    assert!(
        text.starts_with(&format!(
            "Retriangulated point 11 in run_a: finite, now point {now} ("
        )),
        "{text}"
    );
    // The two stages a point edit has, and the core operation's three
    // underneath the first of them.
    let rows = phase_rows(&newest(&state).detail);
    assert!(
        rows.iter().any(|&(name, ..)| name == "retriangulate"),
        "{rows:?}"
    );
    assert!(
        rows.iter().any(|&(name, ..)| name == "push version"),
        "{rows:?}"
    );
    assert_timed_from_the_work(&mut state.action_log);
}

#[test]
fn a_point_entry_that_moved_nothing_says_so_and_names_no_new_index() {
    // The fixture's own point stands where its pixels put it, so the solve
    // answers with the geometry it has: nothing is rewritten and the index
    // stays.
    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_a.sfmr",
    ));
    let id = state.scene[0].id;
    let first = state
        .retriangulate_point(PointRef::new(id, 11), RetriangulateFit::AllObservations)
        .map(|_| newest(&state).text.clone())
        .expect("the fixture retriangulates");
    // A first pass may still move the point by the rounding of its f32
    // pixels, so the second pass is the one asked about.
    let index = state.scene[0]
        .edited()
        .live_index_of_base(11)
        .expect("the point survived");
    state
        .retriangulate_point(
            PointRef::new(id, index as usize),
            RetriangulateFit::AllObservations,
        )
        .expect("the fixture retriangulates");
    let text = newest(&state).text.clone();
    assert!(
        text.starts_with(&format!(
            "Retriangulated point {index} in run_a: finite, unchanged ("
        )),
        "{first} / {text}"
    );
}

#[test]
fn undo_puts_the_point_back_where_it_was() {
    let (mut state, id) = nudged_point_state(11);
    let before = live_position(&state, 11);
    state
        .retriangulate_point(PointRef::new(id, 11), RetriangulateFit::AllObservations)
        .expect("the fixture retriangulates");
    assert_ne!(live_position(&state, 11), before);
    state.undo(id).expect("one version to take back");
    assert_eq!(live_position(&state, 11), before);
}

#[test]
fn retriangulating_a_point_a_reconstruction_no_longer_holds_is_refused() {
    let (mut state, id) = nudged_point_state(11);
    let count = state.scene[0].point_count();
    let why = state
        .retriangulate_point(
            PointRef::new(id, count + 5),
            RetriangulateFit::AllObservations,
        )
        .expect_err("that index names nothing");
    assert!(why.contains("Cannot retriangulate point"), "{why}");
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert!(newest(&state).failed);
}

#[test]
fn retriangulating_every_point_pushes_one_version_with_a_new_base() {
    let (mut state, id) = nudged_point_state(11);
    let before = Arc::clone(&state.scene[0].edited().base);
    let truth = truth_position(11);
    let away = (live_position(&state, 11) - truth).norm();
    let count = state.scene[0].point_count();
    state.selected_point = Some(PointRef::new(id, 11));

    state
        .start_retriangulate_all_points(id, RetriangulateFit::AllObservations)
        .expect("the fixture is well posed");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), 2);
    assert!(
        !Arc::ptr_eq(&before, &node.edited().base),
        "a bulk edit reused its input's base"
    );
    assert_eq!(node.point_count(), count, "no point was deleted or created");
    assert_eq!(node.history.current_version().label, "Retriangulated run_a");
    assert!((live_position(&state, 11) - truth).norm() < away, "{away}");
    // No index moved, so the selection is where it was.
    assert_eq!(state.selected_point, Some(PointRef::new(id, 11)));
    let entry = newest(&state);
    assert!(
        entry.text.starts_with("Retriangulated run_a: "),
        "{}",
        entry.text
    );
    assert!(entry.text.contains("points moved"), "{}", entry.text);
}

#[test]
fn the_whole_value_entry_counts_what_happened_to_each_point() {
    use sfmtool_core::reconstruction::triangulation::{
        DisagreeingObservation, GeometryChange, PointCensus, PointVerdict, RetriangulateOutcome,
        RetriangulateReport, RetriangulatedPoint,
    };
    let solved = |verdict, pruned, change| RetriangulateOutcome::Solved {
        verdict,
        pruned,
        change,
    };
    let outcomes = [
        solved(
            PointVerdict::Finite,
            0,
            GeometryChange::Moved { shift: Some(0.5) },
        ),
        solved(PointVerdict::Finite, 0, GeometryChange::Unchanged),
        solved(
            PointVerdict::FinitePruned,
            2,
            GeometryChange::Moved { shift: Some(1.5) },
        ),
        solved(PointVerdict::Behind, 0, GeometryChange::Crossed),
        solved(PointVerdict::Thin, 0, GeometryChange::Crossed),
        solved(PointVerdict::NoDepth, 0, GeometryChange::Crossed),
        solved(PointVerdict::NoDepth, 0, GeometryChange::Crossed),
        RetriangulateOutcome::Kept,
        RetriangulateOutcome::NoConsensus,
        RetriangulateOutcome::Held,
    ];
    let report = RetriangulateReport {
        points: outcomes
            .iter()
            .enumerate()
            .map(|(k, &outcome)| RetriangulatedPoint {
                index: k as u32,
                new_index: k as u32,
                outcome,
                // The point behind a camera was ranged, so its crossing
                // released it.
                released: k == 3,
                disagreeing: 0,
            })
            .collect(),
        observations: 18,
        census: PointCensus::default(),
        // Two observations of the first point disagree with the rest of it.
        disagreeing: [1, 3]
            .map(|observation| DisagreeingObservation {
                point: 0,
                observation,
                image_index: observation,
            })
            .to_vec(),
    };
    assert_eq!(
        super::retriangulate_summary(&report),
        "6 of 9 points moved, 4 crossed to or from infinity, \
         1 released from their constraint, 1 too thin to place, \
         2 with no depth in their rays at the noise level, \
         1 behind a camera that sees them, 1 placed on the observations that agree, \
         1 left where they were for too few observations, \
         1 left where they were with no consensus, 2 disagreeing observations kept, \
         1 held, median shift 1.0000"
    );
}

#[test]
fn a_node_whose_images_are_taken_through_two_cameras_is_retriangulated() {
    let (mut state, id) = two_camera_state();
    assert_eq!(state.retriangulate_refusal(id), None);
    let count = state.scene[0].point_count();

    state
        .start_retriangulate_all_points(id, RetriangulateFit::AllObservations)
        .expect("two cameras are retriangulated, not refused");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), 2);
    assert_eq!(node.point_count(), count, "no point was deleted or created");
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(entry.text.starts_with("Retriangulated "), "{}", entry.text);
}

#[test]
fn a_cancelled_whole_value_retriangulation_pushes_no_version() {
    let (mut state, id) = nudged_point_state(11);
    let before = live_position(&state, 11);
    state
        .start_retriangulate_all_points(id, RetriangulateFit::AllObservations)
        .expect("the fixture is well posed");
    state.cancel_background_tasks();
    state.finish_background_tasks();

    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert_eq!(live_position(&state, 11), before);
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .contains("Retriangulate all points of run_a cancelled"),
        "{}",
        entry.text
    );
}

#[test]
fn a_reconstruction_with_no_pixels_is_refused_in_the_menu_s_own_words() {
    // The value states no inline keypoint, so there is no pixel to cast a
    // ray through -- and the entry's greying and the call's refusal are the
    // same sentence.
    let mut state = keypointless_state();
    let id = node(&state);
    let why = state
        .retriangulate_refusal(id)
        .expect("the demo value carries no keypoints");
    assert!(why.contains("no inline"), "{why}");
    let refused = state
        .start_retriangulate_all_points(id, RetriangulateFit::AllObservations)
        .expect_err("with no pixels there is nothing to solve from");
    assert!(refused.contains(&why), "{refused}");
    assert_eq!(state.scene[0].history.versions().len(), 1);
}

// ── Where a step's photographs come from ────────────────────────────────

/// The demo value with a camera of `w x h`, so a test's photographs can be
/// small and still be their camera's size.
fn demo_with_camera_size(w: u32, h: u32) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(64);
    let camera = &mut recon.image_set.cameras[0];
    (camera.width, camera.height) = (w, h);
    recon
}

/// A cached photograph is already cut into tiles, so a step over nothing but
/// cached photographs reads no file and decodes nothing: what reaches the
/// kernels is made of the tiles the cache keeps.
///
/// The cache's counters as well as the pixels, because a decode would give
/// the same pixels and cost the seconds this cache exists to remove.
#[test]
fn a_step_over_cached_photographs_takes_their_tiles_as_they_are() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(demo_with_camera_size(8, 8)));
    let id = node(&state);
    let images = state.scene[0].image_count();
    assert!(images > 1, "the demo node has images to read");

    for index in 0..images {
        let image = ImageU8::new(8, 8, 3, vec![index as u8; 8 * 8 * 3]).unwrap();
        let path = crate::state::photograph_path(state.scene[0].recon(), index)
            .expect("an image of the node");
        state.photographs.insert(&path, image);
    }

    let needed: Vec<usize> = (0..images).collect();
    let sources = state.view_sources_for(id, &needed).expect("a loaded node");
    let collector = crate::progress::Collector::new(false);
    let decoded = sources
        .decode(&collector.progress())
        .expect("every photograph was cached, so nothing was read");

    for index in 0..images {
        assert_eq!(
            crate::test_support::level_0_pixels(decoded.photographs()[index].as_ref().unwrap()),
            vec![index as u8; 8 * 8 * 3],
            "image {index} is not the photograph the cache holds",
        );
    }
    let stats = state.photographs.stats();
    assert_eq!((stats.misses, stats.decodes), (0, 0), "nothing was decoded");
    let note = crate::test_support::phase_note(&collector.take(), "decode images")
        .expect("a decode images note");
    assert!(
        note.starts_with(&format!(
            "0 read from disk, {images} reused from the cache, cache "
        )),
        "{note}"
    );
}

/// The images a step does not read share one placeholder, so a node of a
/// hundred images costs a step over two of them two pyramids and not a hundred.
#[test]
fn the_images_a_step_does_not_read_share_one_placeholder() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(demo_with_camera_size(8, 8)));
    let id = node(&state);
    let images = state.scene[0].image_count();
    assert!(images > 2, "the demo node has images to leave unused");
    state.insert_photograph(id, 0, ImageU8::new(8, 8, 3, vec![7u8; 8 * 8 * 3]).unwrap());

    let sources = state.view_sources_for(id, &[0]).expect("a loaded node");
    let collector = crate::progress::Collector::new(false);
    let decoded = sources
        .decode(&collector.progress())
        .expect("the one image the step reads was cached");

    let views = decoded.views();
    for index in 2..images {
        assert!(
            std::ptr::eq(views[1].source, views[index].source),
            "unused image {index} carries a placeholder of its own",
        );
    }
    let note = crate::test_support::phase_note(&collector.take(), "decode images")
        .expect("a decode images note");
    assert!(
        note.starts_with("0 read from disk, 1 reused from the cache, cache "),
        "{note}"
    );
}

/// A state whose one node's photographs are real files: small JPEGs, one per
/// image, in a temporary workspace the node reads them from.
fn state_with_photographs_on_disk() -> (AppState, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let mut recon = demo_with_camera_size(16, 12);
    recon.workspace_dir = dir.path().to_path_buf();
    for (i, image) in recon.image_set.images.iter().enumerate() {
        let path = dir.path().join(&image.name);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("a directory");
        image::RgbImage::from_fn(16, 12, |x, y| image::Rgb([x as u8, y as u8, i as u8]))
            .save(&path)
            .expect("a written photograph");
    }
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    (state, dir)
}

/// What a step's worker decodes stays in the viewer's photograph cache, so the
/// next step over the same images reads nothing from disk.
#[test]
fn a_second_step_over_the_same_images_reads_nothing_from_disk() {
    let (state, _dir) = state_with_photographs_on_disk();
    let id = node(&state);
    let needed = [0usize, 1, 2];

    let collector = crate::progress::Collector::new(false);
    let first = state
        .view_sources_for(id, &needed)
        .expect("a loaded node")
        .decode(&collector.progress())
        .expect("the photographs are on disk");
    let note = crate::test_support::phase_note(&collector.take(), "decode images")
        .expect("a decode images note");
    assert!(
        note.starts_with("3 read from disk, 0 reused from the cache, cache "),
        "{note}"
    );

    let second = state
        .view_sources_for(id, &needed)
        .expect("a loaded node")
        .decode(&collector.progress())
        .expect("the photographs are cached");
    let note = crate::test_support::phase_note(&collector.take(), "decode images")
        .expect("a decode images note");
    assert!(
        note.starts_with("0 read from disk, 3 reused from the cache, cache "),
        "{note}"
    );
    assert_eq!(
        state.photographs.stats().misses,
        3,
        "a photograph was read twice"
    );
    for index in needed {
        assert_eq!(
            crate::test_support::level_0_pixels(first.photographs()[index].as_ref().unwrap()),
            crate::test_support::level_0_pixels(second.photographs()[index].as_ref().unwrap()),
        );
    }
}

/// An image that cannot be read refuses a step that needs every photograph,
/// with the refusal naming it.
#[test]
fn a_step_refuses_on_an_unreadable_photograph() {
    let (state, dir) = state_with_photographs_on_disk();
    let id = node(&state);
    let name = state.scene[0].recon().image_set.images[1].name.clone();
    std::fs::remove_file(dir.path().join(&name)).expect("the photograph was written");

    let collector = crate::progress::Collector::new(false);
    let refusal = state
        .view_sources_for(id, &[0, 1])
        .expect("a loaded node")
        .decode(&collector.progress())
        .err()
        .expect("image 1 has no file");
    assert_eq!(refusal, format!("Cannot read {name}."));
    collector.take();

    let available = state
        .view_sources_for(id, &[0, 1])
        .expect("a loaded node")
        .decode_available(0, &collector.progress())
        .expect("not cancelled");
    assert_eq!(available.photographs().iter().flatten().count(), 1);
    let note = crate::test_support::phase_note(&collector.take(), "decode images")
        .expect("a decode images note");
    assert!(
        note.starts_with("1 read from disk, 0 reused from the cache, 1 unreadable, cache "),
        "the refused step looked for the files first and decoded nothing: {note}"
    );
}

/// A photograph that is not the size its camera says would be sampled at the
/// wrong pixels, so it refuses a step that needs every photograph, and a step
/// that can do without some leaves it out and says so.
#[test]
fn a_step_refuses_or_leaves_out_a_photograph_of_another_size_than_its_camera() {
    let (state, dir) = state_with_photographs_on_disk();
    let id = node(&state);
    let name = state.scene[0].recon().image_set.images[1].name.clone();
    image::RgbImage::new(12, 16)
        .save(dir.path().join(&name))
        .expect("a written photograph");

    let collector = crate::progress::Collector::new(false);
    let sources = || state.view_sources_for(id, &[0, 1]).expect("a loaded node");
    let refusal = sources()
        .decode(&collector.progress())
        .err()
        .expect("image 1 is turned");
    assert_eq!(
        refusal,
        format!("{name} is 12 x 16 px, but its camera is 16 x 12 px.")
    );
    collector.take();

    let available = sources()
        .decode_available(0, &collector.progress())
        .expect("not cancelled");
    let present: Vec<bool> = (available.photographs().iter().take(3))
        .map(|photograph| photograph.is_some())
        .collect();
    assert_eq!(present, [true, false, false]);
    let note = crate::test_support::phase_note(&collector.take(), "decode images")
        .expect("a decode images note");
    assert!(
        note.starts_with(
            "0 read from disk, 2 reused from the cache, 0 unreadable, \
             1 not their camera's size, cache "
        ),
        "{note}"
    );
}

/// Deleting an image renumbers the image set, and the photographs stay: the
/// cache is keyed by path, which the renumbering does not change.
#[test]
fn deleting_an_image_keeps_the_decoded_photographs() {
    let mut state = state();
    let id = node(&state);
    let images = state.scene[0].image_count();
    for index in 0..images {
        state.insert_photograph(
            id,
            index,
            ImageU8::new(4, 4, 3, vec![index as u8; 48]).unwrap(),
        );
    }
    let tiles = state.photographs.stats().tiles;

    state.delete_image(ImageRef::new(id, 1)).expect("an image");

    // Old image 2 is now image 1, and its photograph is still the one decoded.
    assert_eq!(state.scene[0].image_count(), images - 1);
    for (new, old) in (0..images - 1).map(|new| (new, if new == 0 { 0 } else { new + 1 })) {
        let now = state.cached_photograph(id, new).expect("still cached");
        assert_eq!(
            crate::test_support::level_0_pixels(&now),
            vec![old as u8; 48],
            "image {new} lost its photograph to the renumbering"
        );
    }
    assert_eq!(
        state.photographs.stats().tiles,
        tiles,
        "no tile was dropped"
    );
}

// ── The point gestures ──────────────────────────────────────────────────

#[test]
fn choosing_retriangulate_selects_the_point_and_pushes_its_version() {
    let (mut state, id) = nudged_point_state(11);
    let point = PointRef::new(id, 11);
    state.apply_point_gesture(
        PointGesture::Retriangulate(point, RetriangulateFit::AllObservations),
        crate::dock::Tab::Viewer3D,
    );
    assert_eq!(state.scene[0].history.versions().len(), 2);
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Retriangulated point 11 in run_a"
    );
    // The selection moved to the point first, and then followed the edit.
    let selected = state.selected_point.expect("the point survived");
    assert_eq!(selected.recon, id);
    assert!(state.scene[0].edited().point(selected.point).is_some());
}

#[test]
fn choosing_edit_on_bench_stages_the_track_and_raises_the_panel() {
    let (mut state, id) = nudged_point_state(11);
    let point = PointRef::new(id, 11);
    // Closed first, so that what the gesture does to the dock is visible: the
    // default layout already carries the panel.
    state.hide_panel(crate::dock::Tab::TrackView);
    assert!(!state.is_panel_open(crate::dock::Tab::TrackView));

    state.apply_point_gesture(PointGesture::EditOnBench(point), crate::dock::Tab::Viewer3D);

    assert_eq!(state.selected_point, Some(point));
    // The same staging ticking Track View's Edit box does, and then the
    // panel itself, because this gesture was made somewhere the panel is not.
    let bench = state.scene[0].history.current_bench();
    assert_eq!(bench.entries().len(), 1, "the point is not on the bench");
    assert!(state.is_panel_open(crate::dock::Tab::TrackView));
}

/// Edit on Bench from Image Detail, with Track View docked behind it in the
/// same node, stages the track and leaves Image Detail in front: raising
/// Track View there would hide the image the double-click was made in.
#[test]
fn edit_on_bench_from_image_detail_does_not_cover_it_with_track_view() {
    use crate::dock::Tab;
    let (mut state, id) = nudged_point_state(11);
    let point = PointRef::new(id, 11);
    state.hide_panel(Tab::TrackView);
    let at = state.dock.find_tab(&Tab::ImageDetail).expect("docked");
    state
        .dock
        .leaf_mut(at.node_path())
        .expect("a leaf")
        .append_tab(Tab::TrackView);
    let at = state.dock.find_tab(&Tab::ImageDetail).expect("docked");
    let _ = state.dock.set_active_tab(at);

    state.apply_point_gesture(PointGesture::EditOnBench(point), Tab::ImageDetail);

    assert_eq!(state.scene[0].history.current_bench().entries().len(), 1);
    assert!(state.focused_item_label(id).is_some(), "nothing is focused");
    assert!(
        state.panel_is_in_front(Tab::ImageDetail),
        "Image Detail was covered"
    );
    assert!(!state.panel_is_in_front(Tab::TrackView));
}

/// A second Edit on Bench on the same point -- a double-click after a menu, or
/// one double-click after another -- focuses the item that is there rather
/// than putting a second one on, and raises the panel again.
///
/// This is what makes a double-click safe: the gesture arrives as two clicks
/// and the panel is reached from two places, so the step has to be one a
/// reader can repeat without collecting duplicates.
#[test]
fn a_second_edit_on_bench_on_one_point_focuses_the_item_already_there() {
    let (mut state, id) = nudged_point_state(11);
    let point = PointRef::new(id, 11);
    state.apply_point_gesture(PointGesture::EditOnBench(point), crate::dock::Tab::Viewer3D);
    let label = state
        .focused_item_label(id)
        .expect("a track is focused")
        .to_string();

    state.hide_panel(crate::dock::Tab::TrackView);
    state.apply_point_gesture(PointGesture::EditOnBench(point), crate::dock::Tab::Viewer3D);

    let bench = state.scene[0].history.current_bench();
    assert_eq!(bench.entries().len(), 1, "a second item joined the bench");
    assert_eq!(
        state.focused_item_label(id),
        Some(label.as_str()),
        "the item already there is not the focused one",
    );
    assert!(state.is_panel_open(crate::dock::Tab::TrackView));
}

/// The raise is a layout operation, so it has to reach the dock the state
/// holds. The frame takes that dock *out* of the state while a tab body draws
/// and puts it straight back, which is why both panels' gestures are drained
/// in `app.rs` after the `DockArea` call rather than inside one.
///
/// Applied against the placeholder the swap leaves behind, the staging still
/// lands and the raise is thrown away with the placeholder -- which is the
/// regression this pins.
#[test]
fn a_gesture_applied_while_the_dock_is_swapped_out_loses_the_raise() {
    let (mut state, id) = nudged_point_state(11);
    let point = PointRef::new(id, 11);
    state.hide_panel(crate::dock::Tab::TrackView);

    let dock = std::mem::replace(&mut state.dock, egui_dock::DockState::new(Vec::new()));
    state.apply_point_gesture(PointGesture::EditOnBench(point), crate::dock::Tab::Viewer3D);
    let placeholder = std::mem::replace(&mut state.dock, dock);

    assert!(
        placeholder.find_tab(&crate::dock::Tab::TrackView).is_some(),
        "the raise did not land on the placeholder, so this test proves nothing",
    );
    assert!(
        !state.is_panel_open(crate::dock::Tab::TrackView),
        "the raise reached the real dock from inside the swap",
    );
}

/// [`two_camera_state`] with camera 1 a four-coefficient `SFMTOOL_PINHOLE` on
/// a 45° domain whose spline is flat, so it is still the pinhole the
/// observations were made through.
fn spline_camera_state() -> (AppState, ReconId) {
    let (mut state, id) = two_camera_state();
    let recon = state.scene[0].recon_mut();
    let (f, _) = recon.image_set.cameras[1].focal_lengths();
    let (cx, cy) = recon.image_set.cameras[1].principal_point();
    recon.image_set.cameras[1].model = sfmtool_core::CameraModel::SfmtoolPinhole {
        focal_length: f,
        principal_point_x: cx,
        principal_point_y: cy,
        bspline_rho_max: 1.0,
        bspline: vec![0.0; 4],
    };
    (state, id)
}

#[test]
fn a_refit_of_a_spline_pushes_one_version_labelled_with_the_change() {
    let (mut state, id) = spline_camera_state();
    let request = crate::state::edits::SwitchCameraModelRequest {
        camera: 1,
        coeff_count: Some(6),
        spline_domain_deg: Some(50.0),
        ..Default::default()
    };
    let entry = state.switch_camera_model(id, &request).expect("a refit");
    assert_eq!(
        entry.refit.theta_fit_source,
        sfmtool_core::camera::refit_intrinsics::ThetaFitSource::SplineDomain
    );

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), 2);
    assert_eq!(
        node.history.current_version().label,
        "Refit spline of camera 1 of run_a: 4 → 6 coefficients, domain 45.0° → 50.0°"
    );
    let camera = &node.recon().image_set.cameras[1];
    assert_eq!(camera.model.radial_spline().expect("a spline").0.len(), 6);
    // Only the named camera changed.
    assert_eq!(
        node.recon().image_set.cameras[0].model_name(),
        "SIMPLE_PINHOLE"
    );
    let row = newest(&state);
    assert!(!row.failed);
    assert!(
        row.text.contains("fit rms ") && row.text.contains("median error"),
        "{}",
        row.text
    );

    // Undo is the old camera back.
    state.undo(id).expect("one edit to undo");
    let camera = &state.scene[0].recon().image_set.cameras[1];
    assert_eq!(camera.model.radial_spline().expect("a spline").0.len(), 4);
}

#[test]
fn a_refused_switch_names_the_camera_and_pushes_nothing() {
    let (mut state, id) = spline_camera_state();
    let request = crate::state::edits::SwitchCameraModelRequest {
        camera: 1,
        spline_domain_deg: Some(95.0),
        ..Default::default()
    };
    let why = state
        .switch_camera_model(id, &request)
        .expect_err("past 90°");
    assert!(why.contains("camera 1"), "{why}");
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert!(newest(&state).failed);

    // A coefficient count on a model without a spline is refused too.
    let request = crate::state::edits::SwitchCameraModelRequest {
        camera: 0,
        coeff_count: Some(6),
        ..Default::default()
    };
    let why = state
        .switch_camera_model(id, &request)
        .expect_err("no spline");
    assert!(why.contains("camera 0"), "{why}");
}

/// The Action Log's free-point clause counts the points the decision could not
/// score after the other counts, and says nothing of them when there are none.
#[test]
fn the_free_point_clause_counts_the_unscored_points() {
    let mut decision = sfmtool_core::geometry::FreePointDecision {
        sigma_px: Some(0.412),
        observation_count: 100,
        outlier_count: 0,
        decided: true,
        converged: true,
        to_finite: 3,
        to_direction: 25,
        unscored: 0,
    };
    assert_eq!(
        super::free_point_clause(Some(&decision)),
        ", free points decided at 0.412 px: 3 to finite, 25 to directions"
    );
    decision.unscored = 2;
    assert_eq!(
        super::free_point_clause(Some(&decision)),
        ", free points decided at 0.412 px: 3 to finite, 25 to directions, 2 not scored"
    );
    decision.converged = false;
    assert_eq!(
        super::free_point_clause(Some(&decision)),
        ", free points decided at 0.412 px before the final round converged: 3 to \
         finite, 25 to directions, 2 not scored"
    );
}

/// [`adjustment`] with each image's focal and principal point released as
/// stated, which also moves the shared value of each kind.
fn per_image(
    camera: usize,
    image_focal: bool,
    image_principal_point: bool,
    distortion: bool,
) -> sfmtool_core::CameraAdjustment {
    use sfmtool_core::reconstruction::bundle_adjust::{
        ImageAdjustmentParameter, ImageAdjustmentSpread, ImagePriorWidths, NearPrior,
    };
    let mut c = adjustment(camera, image_focal, image_principal_point, distortion);
    c.image_focal_released = image_focal;
    c.image_principal_point_released = image_principal_point;
    c.image_adjustments = Some(ImageAdjustmentSpread {
        images: 3,
        focal_mean: 0.0,
        focal_std: 0.004,
        principal_point_mean: [0.0, 0.0],
        principal_point_std: [19.0, 21.0],
        radial_bspline_mean: [0.0; 2],
        radial_bspline_std: [0.0; 2],
        rolling_shutter_mean: [0.0; 3],
        rolling_shutter_std: [0.0; 3],
        prior: ImagePriorWidths {
            focal: if image_focal { 0.0042 } else { f64::NAN },
            principal_point: if image_principal_point {
                0.0131
            } else {
                f64::NAN
            },
            ..ImagePriorWidths::NAN
        },
        prior_derived: true,
        spread: ImagePriorWidths {
            focal: 0.0042,
            principal_point: 0.0131,
            ..ImagePriorWidths::NAN
        },
        near_prior: vec![
            NearPrior {
                image: 4,
                parameter: ImageAdjustmentParameter::PrincipalPoint,
                widths: 2.5,
            },
            NearPrior {
                image: 4,
                parameter: ImageAdjustmentParameter::Focal,
                widths: 2.1,
            },
            NearPrior {
                image: 7,
                parameter: ImageAdjustmentParameter::PrincipalPoint,
                widths: 3.0,
            },
        ],
        at_bound: Vec::new(),
    });
    c
}

#[test]
fn the_label_names_the_parts_released_per_image() {
    use super::release_clause;
    assert_eq!(
        release_clause(&[per_image(0, true, true, false)]),
        ", focal and principal point released per image"
    );
    assert_eq!(
        release_clause(&[per_image(0, false, true, false)]),
        ", principal point released per image"
    );
    assert_eq!(
        release_clause(&[per_image(0, true, false, true)]),
        ", lens distortion released, focal released per image"
    );
    let mut shared_focal = per_image(0, false, true, false);
    shared_focal.focal_released = true;
    assert_eq!(
        release_clause(&[shared_focal]),
        ", focal released, principal point released per image"
    );
    assert_eq!(
        release_clause(&[
            per_image(0, false, true, false),
            adjustment(1, true, false, false)
        ]),
        ", camera 0 principal point released per image, camera 1 focal released"
    );
}

#[test]
fn the_entry_names_each_camera_s_per_image_widths() {
    use super::image_prior_clause;
    let short_side = |_| 1536.0;
    let focal = |_| 1400.0;
    assert_eq!(
        image_prior_clause(&[per_image(0, true, true, false)], short_side, focal),
        ", per-image widths focal 0.42 %, principal point 1.31 % of the short side \
         (20.1 px), derived, 2 images beyond two widths"
    );
    let mut fixed = per_image(1, false, true, false);
    fixed.image_adjustments.as_mut().unwrap().prior_derived = false;
    fixed
        .image_adjustments
        .as_mut()
        .unwrap()
        .near_prior
        .truncate(1);
    assert_eq!(
        image_prior_clause(
            &[adjustment(0, true, false, false), fixed],
            short_side,
            focal
        ),
        ", camera 1 per-image widths principal point 1.31 % of the short side (20.1 px), \
         fixed, 1 image beyond two widths"
    );
    assert_eq!(
        image_prior_clause(&[adjustment(0, true, true, false)], short_side, focal),
        ""
    );
}

#[test]
fn a_per_image_principal_point_is_named_in_the_label_and_the_entry() {
    // The demo camera is a two-focal PINHOLE, whose principal point can be
    // released per image. Each image takes its own offset, the camera takes
    // their mean, and the entry names the camera's change and the widths.
    let (mut state, id) = adjustable_state();
    let before = state.scene[0].recon().image_set.cameras[0].principal_point();
    let options = sfmtool_core::BundleAdjustOptions::uniform(
        1,
        sfmtool_core::reconstruction::bundle_adjust::CameraRelease {
            image_principal_point: true,
            ..sfmtool_core::reconstruction::bundle_adjust::CameraRelease::HELD
        },
    );

    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();

    assert_eq!(
        state.scene[0].history.current_version().label,
        "Bundle adjusted run_a, principal point released per image"
    );
    let recon = state.scene[0].recon();
    assert!(
        recon
            .image_set
            .camera_per_image_adjustments(0)
            .principal_point
    );
    let after = recon.image_set.cameras[0].principal_point();
    let last = texts(&state).last().expect("one entry").clone();
    let expected = format!(
        ", principal point ({:.1}, {:.1}) → ({:.1}, {:.1})",
        before.0, before.1, after.0, after.1
    );
    assert!(last.contains(&expected), "{last} lacks {expected}");
    assert!(
        last.contains(", per-image widths principal point "),
        "{last}"
    );
    assert!(last.contains(", derived"), "{last}");
    assert!(!last.contains("per-image widths focal"), "{last}");
}

/// `c` with each image's radial correction released as `radial` states, and
/// its rolling-shutter rates released on `scanlines` where that is `Some`, at
/// the widths the final round ran under.
fn with_corrections(
    mut c: sfmtool_core::CameraAdjustment,
    radial: bool,
    scanlines: Option<sfmtool_core::camera::RollingShutterScanlines>,
) -> sfmtool_core::CameraAdjustment {
    c.image_radial_bspline_released = radial;
    c.image_rolling_shutter_released = scanlines.is_some();
    c.rolling_shutter_scanlines = scanlines;
    if let Some(spread) = c.image_adjustments.as_mut() {
        if radial {
            spread.prior.radial_bspline = 0.0012;
        }
        if scanlines.is_some() {
            spread.prior.rolling_shutter = 0.002;
        }
    }
    c
}

#[test]
fn the_label_names_the_corrections_released_per_image() {
    use super::release_clause;
    use sfmtool_core::camera::RollingShutterScanlines::Rows;
    assert_eq!(
        release_clause(&[with_corrections(
            per_image(0, false, false, false),
            true,
            Some(Rows)
        )]),
        ", radial distortion and rolling shutter released per image"
    );
    assert_eq!(
        release_clause(&[with_corrections(
            per_image(0, true, true, false),
            true,
            Some(Rows)
        )]),
        ", focal, radial distortion, principal point and rolling shutter released per image"
    );
    assert_eq!(
        release_clause(&[
            with_corrections(per_image(0, false, false, false), false, Some(Rows)),
            adjustment(1, false, false, false)
        ]),
        ", camera 0 rolling shutter released per image, camera 1 held"
    );
}

#[test]
fn the_entry_names_the_widths_of_the_corrections() {
    use super::image_prior_clause;
    use sfmtool_core::camera::RollingShutterScanlines::Columns;
    let short_side = |_| 1536.0;
    let focal = |_| 1400.0;
    assert_eq!(
        image_prior_clause(
            &[with_corrections(
                per_image(0, false, false, false),
                true,
                Some(Columns)
            )],
            short_side,
            focal
        ),
        ", per-image widths radial distortion 0.00120 of the focal (1.7 px), rolling shutter \
         0.00200 rad per short side, derived, 2 images beyond two widths"
    );
}

#[test]
fn the_entry_names_the_scanlines_and_both_costs_of_a_race() {
    use super::scanlines_clause;
    use sfmtool_core::camera::RollingShutterScanlines::{Columns, Rows};
    let stored = with_corrections(per_image(0, false, false, false), false, Some(Rows));
    assert_eq!(
        scanlines_clause(std::slice::from_ref(&stored)),
        ", rolling shutter on rows"
    );

    let mut raced = with_corrections(per_image(0, false, false, false), false, Some(Columns));
    raced.scanlines_race = Some(sfmtool_core::reconstruction::bundle_adjust::ScanlinesRace {
        rows_cost: 52349.0,
        columns_cost: 49350.0,
        observations: 24931,
        sigma_px: 0.146,
        stopped_early: false,
        stop: None,
    });
    assert_eq!(
        scanlines_clause(std::slice::from_ref(&raced)),
        ", rolling shutter on columns chosen: cost 52349.0 with rows, 49350.0 with columns \
         over 24931 observations, both solves run to the end"
    );

    // A race whose trailing solve was stopped names it, where, and the gap,
    // and the winner's cost at the end.
    let mut stopped = with_corrections(per_image(0, false, false, false), false, Some(Rows));
    stopped.scanlines_race = Some(sfmtool_core::reconstruction::bundle_adjust::ScanlinesRace {
        rows_cost: 16552.7,
        columns_cost: 17506.1,
        observations: 24918,
        sigma_px: 0.31,
        stopped_early: true,
        stop: Some(sfmtool_core::reconstruction::bundle_adjust::ScanlinesStop {
            stopped: Columns,
            round: 1,
            iteration: 12,
            gap: 953.38,
            winner_cost: 48612.41,
        }),
    });
    assert_eq!(
        scanlines_clause(std::slice::from_ref(&stopped)),
        ", rolling shutter on rows chosen: columns stopped at round 1, iteration 12: \
         cost 16552.7 with rows, 17506.1 with columns (gap 953.4 over 24918 observations)"
    );

    // Over several cameras each is named; a camera that released no rates
    // says nothing, and neither does a solve where none did.
    let mut camera_1 = stored.clone();
    camera_1.camera = 1;
    assert_eq!(
        scanlines_clause(&[adjustment(0, true, false, false), camera_1]),
        ", camera 1 rolling shutter on rows"
    );
    assert_eq!(scanlines_clause(&[per_image(0, true, true, false)]), "");
}

/// The demo node with its camera an `SFMTOOL_PINHOLE` whose spline is flat,
/// which projects as the `PINHOLE` did, and stores no scanlines setting.
fn sfmtool_pinhole_state() -> (AppState, ReconId) {
    let (mut state, id) = adjustable_state();
    let recon = state.scene[0].recon_mut();
    *recon = crate::test_support::as_sfmtool_pinhole(recon.clone());
    (state, id)
}

#[test]
fn the_correction_gates_open_on_an_sfmtool_pinhole_and_name_the_camera_elsewhere() {
    // The demo's two-focal PINHOLE: both greyed, naming the camera and the model.
    let (state, _) = adjustable_state();
    let gate = &crate::bundle_adjust_prompt::camera_gates(state.scene[0].edited())[0];
    for why in [
        gate.image_radial_bspline_refusal.as_deref(),
        gate.image_rolling_shutter_refusal.as_deref(),
    ] {
        let why = why.expect("a PINHOLE cannot take the corrections");
        assert!(why.contains("Camera 0, a PINHOLE camera"), "{why}");
        assert!(why.contains("SFMTOOL_PINHOLE"), "{why}");
    }
    assert_eq!(gate.scanlines, None);

    let (mut state, _) = sfmtool_pinhole_state();
    let gate = &crate::bundle_adjust_prompt::camera_gates(state.scene[0].edited())[0];
    assert_eq!(gate.image_radial_bspline_refusal, None);
    assert_eq!(gate.image_rolling_shutter_refusal, None);

    // A domain end that is not positive closes the radial correction alone,
    // and a stored setting is what the Scanlines choice opens on.
    {
        let recon = state.scene[0].recon_mut();
        if let sfmtool_core::CameraModel::SfmtoolPinhole {
            bspline_rho_max, ..
        } = &mut recon.image_set.cameras[0].model
        {
            *bspline_rho_max = 0.0;
        }
        let mut flags = recon.image_set.camera_per_image_adjustments(0);
        flags.rolling_shutter_scanlines =
            Some(sfmtool_core::camera::RollingShutterScanlines::Columns);
        recon.image_set.per_image_adjustments = vec![flags];
    }
    let gate = &crate::bundle_adjust_prompt::camera_gates(state.scene[0].edited())[0];
    let why = gate
        .image_radial_bspline_refusal
        .as_deref()
        .expect("no domain to correct on");
    assert!(why.contains("The spline of camera 0"), "{why}");
    assert_eq!(gate.image_rolling_shutter_refusal, None);
    assert_eq!(
        gate.scanlines,
        Some(sfmtool_core::camera::RollingShutterScanlines::Columns)
    );
}

#[test]
fn a_camera_gate_lists_the_per_image_parameters_its_camera_varies() {
    use sfmtool_core::reconstruction::bundle_adjust::ImageAdjustmentParameter;
    let (mut state, _) = sfmtool_pinhole_state();
    let gate = &crate::bundle_adjust_prompt::camera_gates(state.scene[0].edited())[0];
    assert!(gate.varied.is_empty(), "the demo varies nothing per image");
    {
        // A flag alone and a non-zero value alone each count as varying.
        let recon = state.scene[0].recon_mut();
        let mut flags = recon.image_set.camera_per_image_adjustments(0);
        flags.rolling_shutter = true;
        recon.image_set.per_image_adjustments = vec![flags];
        recon.image_set.images[1]
            .intrinsic_adjustment
            .principal_point = [0.001, 0.0];
    }
    let gate = &crate::bundle_adjust_prompt::camera_gates(state.scene[0].edited())[0];
    assert_eq!(
        gate.varied,
        vec![
            ImageAdjustmentParameter::PrincipalPoint,
            ImageAdjustmentParameter::RollingShutter
        ]
    );
}

#[test]
fn a_rolling_shutter_with_unknown_scanlines_runs_both_solves_and_names_both_costs() {
    let (mut state, id) = sfmtool_pinhole_state();
    let options = sfmtool_core::BundleAdjustOptions {
        rolling_shutter_scanlines: vec![Some(
            sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice::Unknown,
        )],
        ..sfmtool_core::BundleAdjustOptions::uniform(
            1,
            sfmtool_core::reconstruction::bundle_adjust::CameraRelease {
                image_radial_bspline: true,
                image_rolling_shutter: true,
                ..sfmtool_core::reconstruction::bundle_adjust::CameraRelease::HELD
            },
        )
    };

    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();

    assert_eq!(
        state.scene[0].history.current_version().label,
        "Bundle adjusted run_a, radial distortion and rolling shutter released per image"
    );
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    let text = &entry.text;
    assert!(
        text.contains(", per-image widths radial distortion "),
        "{text}"
    );
    assert!(text.contains(", rolling shutter on "), "{text}");
    assert!(text.contains(" chosen: cost "), "{text}");
    assert!(text.contains(" with rows, "), "{text}");
    assert!(text.contains(" with columns over "), "{text}");
    assert!(text.contains("both solves run to the end"), "{text}");
    // The progress reported both solves of the race.
    let phases: Vec<&str> = phase_rows(&entry.detail)
        .into_iter()
        .map(|(name, _, _)| name)
        .collect();
    assert!(phases.contains(&"solve with rows"), "{phases:?}");
    assert!(phases.contains(&"solve with columns"), "{phases:?}");
    // The setting kept is written into the camera.
    let flags = state.scene[0]
        .recon()
        .image_set
        .camera_per_image_adjustments(0);
    assert!(flags.rolling_shutter && flags.radial_bspline);
    assert!(flags.rolling_shutter_scanlines.is_some());
}

#[test]
fn a_rolling_shutter_on_a_given_setting_runs_one_solve_and_names_it() {
    let (mut state, id) = sfmtool_pinhole_state();
    let options = sfmtool_core::BundleAdjustOptions {
        rolling_shutter_scanlines: vec![Some(
            sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice::Columns,
        )],
        ..sfmtool_core::BundleAdjustOptions::uniform(
            1,
            sfmtool_core::reconstruction::bundle_adjust::CameraRelease {
                image_rolling_shutter: true,
                ..sfmtool_core::reconstruction::bundle_adjust::CameraRelease::HELD
            },
        )
    };

    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();

    let text = &newest(&state).text;
    assert!(text.contains(", rolling shutter on columns"), "{text}");
    assert!(!text.contains(" chosen: "), "{text}");
    assert_eq!(
        state.scene[0]
            .recon()
            .image_set
            .camera_per_image_adjustments(0)
            .rolling_shutter_scanlines,
        Some(sfmtool_core::camera::RollingShutterScanlines::Columns)
    );
}

#[test]
fn a_race_whose_trailing_solve_is_stopped_says_where_in_the_entry_and_the_breakdown() {
    // The demo is noiseless, so its two solves end nearly level; a threshold
    // of nothing and a count of one let the rule stop the trailing solve.
    let (mut state, id) = sfmtool_pinhole_state();
    let options = sfmtool_core::BundleAdjustOptions {
        rolling_shutter_scanlines: vec![Some(
            sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice::Unknown,
        )],
        scanlines_early_stop:
            sfmtool_core::reconstruction::bundle_adjust::ScanlinesEarlyStopOptions {
                enabled: true,
                gap_threshold: 0.0,
                count: 1,
            },
        ..sfmtool_core::BundleAdjustOptions::uniform(
            1,
            sfmtool_core::reconstruction::bundle_adjust::CameraRelease {
                image_radial_bspline: true,
                image_rolling_shutter: true,
                ..sfmtool_core::reconstruction::bundle_adjust::CameraRelease::HELD
            },
        )
    };
    state
        .start_bundle_adjust(id, &options, true)
        .expect("well posed");
    state.finish_background_tasks();

    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    let text = &entry.text;
    assert!(text.contains(" chosen: "), "{text}");
    assert!(text.contains(" stopped at round "), "{text}");
    assert!(text.contains(" with columns (gap "), "{text}");
    assert!(!text.contains("both solves run to the end"), "{text}");
    // The stopped solve's row in the breakdown ends early and says where.
    let stopped: Vec<_> = entry
        .detail
        .iter()
        .filter_map(|row| match row {
            crate::progress::Detail::Phase { name, note, .. }
                if name.starts_with("solve with ") =>
            {
                Some((name.clone(), note.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(stopped.len(), 2, "{stopped:?}");
    assert_eq!(
        stopped
            .iter()
            .filter(|(_, note)| note
                .as_deref()
                .is_some_and(|n| n.starts_with("stopped at round ")))
            .count(),
        1,
        "{stopped:?}"
    );
}

// ── A node holding patch surfaces ──────────────────────────────

/// A state holding [`projected_embedded_demo`]'s twelve points with a
/// photograph cached for every image, each point's first observation as its
/// reference, a stored bitmap column at `R = 8`, and patch surfaces with
/// points 3 and 7 measured (on the default rows, which a measured point may
/// hold): what `Drop Patch Surfaces` has points to render again for.
pub(crate) fn surfaced_state() -> AppState {
    let mut recon = projected_embedded_demo(12);
    let n = recon.point_set.points.len();
    recon.point_set.reference_observations = Some(vec![0; n]);
    recon.point_set.patch_bitmaps_y_x_rgba =
        Some(Arc::new(ndarray::Array4::from_elem((n, 8, 8, 4), 7u8)));
    let mut recon = recon
        .to_patch_surfaces(&sfmtool_core::progress::Progress::none())
        .expect("framed");
    let mut surface = recon
        .point_set
        .patch_surface()
        .expect("just converted")
        .clone();
    surface.status[3] = 1;
    surface.status[7] = 1;
    recon.point_set.patch_surface = Some(Arc::new(surface));
    recon
        .point_set
        .validate_patch_surface()
        .expect("default rows may be measured");
    let (state, _) = crate::bench::tests::state_of(recon);
    state
}

/// The frozen seoul_bull solve, read in place: a solve's defects, so the
/// passes set points aside.
const SEOUL_BULL_SOLVE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr"
);

/// The two medians of the last entry's line, before and after.
fn headline_medians(line: &str) -> (f64, f64) {
    let rest = line.split("median residual ").nth(1).expect("the medians");
    let mut numbers = rest
        .split([' ', '→'])
        .filter_map(|word| word.parse::<f64>().ok());
    (
        numbers.next().expect("before"),
        numbers.next().expect("after"),
    )
}

/// The median the breakdown's `residuals before` row states.
fn breakdown_before(state: &AppState) -> f64 {
    last_messages(state)
        .iter()
        .find_map(|m| m.strip_prefix("median ")?.split(' ').next()?.parse().ok())
        .expect("the residuals before row")
}

/// On the seoul_bull solve the passes set points aside, and the value pushed
/// holds every one of them with its whole track, the decision steps on or
/// off. The line's medians are over every observation, so its before is the
/// breakdown's. With the decision steps off, one solve close to least squares
/// leaves the median about where it was while it moves the poses.
#[test]
fn an_adjusted_solve_keeps_every_point_and_its_medians_are_over_all_of_them() {
    let load = || {
        let path = std::path::Path::new(SEOUL_BULL_SOLVE);
        let recon = SfmrReconstruction::load(path, &sfmtool_core::progress::Progress::none())
            .expect("the solve file loads");
        let mut state = AppState::new();
        state.append_node(SceneNode::from_path(path, recon));
        let id = state.scene[0].id;
        (state, id)
    };

    let (mut state, id) = load();
    let tracks = state.scene[0].recon().point_set.tracks.clone();
    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("well posed");
    state.finish_background_tasks();
    let last = texts(&state).last().expect("one entry").clone();
    assert!(last.contains(" points set aside"), "{last}");
    let adjusted = state.scene[0].recon();
    assert_eq!(adjusted.point_set.points.len(), 623);
    assert_eq!(adjusted.point_set.tracks, tracks);
    let (before, after) = headline_medians(&last);
    let every = breakdown_before(&state);
    assert!((every - 0.302).abs() < 0.002, "{every}");
    assert!((before - every).abs() < 0.0005, "{before} against {every}");
    assert!(after < before, "{last}");

    let (mut state, id) = load();
    let pose = state.scene[0].recon().image_set.images[3].translation_xyz;
    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), false)
        .expect("well posed");
    state.finish_background_tasks();
    let last = texts(&state).last().expect("one entry").clone();
    assert!(
        last.contains(", one solve over every observation"),
        "{last}"
    );
    assert_eq!(state.scene[0].recon().point_set.tracks, tracks);
    let (before, after) = headline_medians(&last);
    assert!((before - breakdown_before(&state)).abs() < 0.0005, "{last}");
    assert!((after - before).abs() < 0.005, "{last}");
    let moved = (state.scene[0].recon().image_set.images[3].translation_xyz - pose).norm();
    assert!(
        moved > 1e-4,
        "the one solve did not move the poses: {moved}"
    );
}

/// The clauses of what moved on the bench, for one and for several, alone and after
/// the clause of the stored ones of its kind, the distances first.
#[test]
fn a_deletion_names_the_images_its_endpoints_and_vertices_moved_to() {
    use sfmtool_core::bench::ImageDeletion;
    let text = super::image_deletion_text;
    for (n, endpoints, vertices) in [
        (
            1,
            "1 endpoint moved to another image",
            "1 vertex moved to another image",
        ),
        (
            2,
            "2 endpoints moved to other images",
            "2 vertices moved to other images",
        ),
    ] {
        let distances = ImageDeletion {
            endpoints_moved: n,
            ..Default::default()
        };
        assert_eq!(
            text(None, None, &distances),
            format!("; distances on the bench: {endpoints}")
        );
        let edges = ImageDeletion {
            vertices_moved: n,
            ..Default::default()
        };
        assert_eq!(
            text(None, None, &edges),
            format!("; edges on the bench: {vertices}")
        );
    }
    let deletion = ImageDeletion {
        endpoints_moved: 1,
        endpoints_cleared: 1,
        vertices_moved: 2,
        vertices_dropped: 1,
        ..Default::default()
    };
    let stored = |text: &str| Some(text.to_string());
    assert_eq!(
        text(stored("distances: D"), stored("edges: E"), &deletion),
        "; distances: D; on the bench: 1 moved; edges: E; on the bench: 2 moved, 1 removed; \
         cleared 1 bench measurement endpoint in it"
    );
    assert_eq!(text(None, None, &ImageDeletion::default()), "");
}
