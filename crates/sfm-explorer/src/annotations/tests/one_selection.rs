// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The one selection of a stored measurement or a stored annotation, on a
//! reconstruction that stores both
//! ([`measured_and_edged_state`](crate::annotations::fixture::measured_and_edged_state)):
//! selecting one kind replaces the other, the focused item of either kind
//! keeps the selection on its origin, and the selection follows the row map
//! of its own kind.

use super::*;
use crate::annotations::fixture::measured_and_edged_state;
use crate::measurements::{measurement_count, EndpointSide, MeasurementRef};
use sfmtool_core::bench::EdgeSides;

/// Every Action Log row's text, oldest first.
fn log_texts(state: &AppState) -> Vec<String> {
    state.action_log.entries().map(|e| e.text.clone()).collect()
}

/// How many measurements node `id` stores at the version it shows.
fn measurements_stored(state: &AppState, id: ReconId) -> usize {
    let node = crate::scene::node_by_id(&state.scene, id).unwrap();
    measurement_count(node.edited().measurements())
}

/// Selecting an edge deselects the selected measurement and its endpoint,
/// and selecting a measurement deselects the selected edge. Each writes its
/// one `Selected …` row and no `Deselected …` row, and the image the
/// endpoint selected stays.
#[test]
fn selecting_one_kind_replaces_a_selection_of_the_other() {
    let (mut state, id) = measured_and_edged_state();
    let distance = MeasurementRef::distance(id, 4);
    let edge = AnnotationRef::edge(id, 1);
    state.select_endpoint(distance, EndpointSide::A);
    assert_eq!(state.selected_measurement(), Some(distance), "test setup");
    assert_eq!(state.selected_endpoint, Some(EndpointSide::A), "test setup");
    let image = state.selected_image;
    assert_eq!(image, Some(ImageRef::new(id, 1)), "test setup");
    let rows = log_texts(&state).len();

    state.select_annotation(edge);
    assert_eq!(state.selected_annotation(), Some(edge));
    assert_eq!(state.selected_measurement(), None);
    assert_eq!(state.selected_endpoint, None);
    assert_eq!(
        state.selected_image, image,
        "selecting an edge moved the image"
    );
    assert_eq!(
        log_texts(&state)[rows..],
        ["Selected edge #1 in measured"],
        "one row, and none for the measurement it replaced"
    );

    let rows = log_texts(&state).len();
    state.select_measurement(distance);
    assert_eq!(state.selected_measurement(), Some(distance));
    assert_eq!(state.selected_annotation(), None);
    assert_eq!(
        log_texts(&state)[rows..],
        ["Selected distance #4 in measured"],
        "one row, and none for the edge it replaced"
    );
}

/// A Ctrl-click on a row not selected selects it, which replaces a selection
/// of the other kind, and a Ctrl-click on the selected row clears the one
/// selection: the other kind is not selected again.
#[test]
fn a_ctrl_click_replaces_the_other_kind_and_then_clears_the_selection() {
    let (mut state, id) = measured_and_edged_state();
    let distance = MeasurementRef::distance(id, 0);
    let edge = AnnotationRef::edge(id, 2);
    state.select_measurement(distance);
    assert_eq!(state.selected_measurement(), Some(distance), "test setup");

    state.click_annotation(edge, Click::Toggle);
    assert_eq!(state.selected_annotation(), Some(edge));
    assert_eq!(state.selected_measurement(), None);
    state.click_annotation(edge, Click::Toggle);
    assert_eq!(state.selected_measurement_or_annotation, None);
    assert_eq!(last_row(&state).as_deref(), Some("Deselected edge"));

    state.select_annotation(edge);
    assert_eq!(state.selected_annotation(), Some(edge), "test setup");
    state.click_measurement(distance, Click::Toggle);
    assert_eq!(state.selected_measurement(), Some(distance));
    assert_eq!(state.selected_annotation(), None);
    state.click_measurement(distance, Click::Toggle);
    assert_eq!(state.selected_measurement_or_annotation, None);
    assert_eq!(last_row(&state).as_deref(), Some("Deselected measurement"));
}

/// `clear_selection` clears the one selection whichever kind it holds, with
/// one row.
#[test]
fn clear_selection_clears_either_kind() {
    let (mut state, id) = measured_and_edged_state();
    state.select_annotation(AnnotationRef::edge(id, 0));
    assert!(state.selected_annotation().is_some(), "test setup");
    state.clear_selection();
    assert_eq!(state.selected_measurement_or_annotation, None);
    assert_eq!(last_row(&state).as_deref(), Some("Cleared selection"));

    state.select_endpoint(MeasurementRef::distance(id, 1), EndpointSide::B);
    assert!(state.selected_measurement().is_some(), "test setup");
    assert!(state.selected_endpoint.is_some(), "test setup");
    state.clear_selection();
    assert_eq!(state.selected_measurement_or_annotation, None);
    assert_eq!(state.selected_endpoint, None);
}

/// Selecting a stored measurement unfocuses a focused annotation item, and
/// selecting a stored edge unfocuses a focused measurement item, each with
/// the `Stopped editing` row before the selection's. A put of the other kind
/// does the same and focuses its own item.
#[test]
fn selecting_a_row_of_the_other_kind_unfocuses_the_focused_item() {
    let (mut state, id) = measured_and_edged_state();
    let distance = MeasurementRef::distance(id, 0);
    let edge = AnnotationRef::edge(id, 1);
    state.put_annotation_on_bench(edge).unwrap();
    assert_eq!(state.focused_item_label(id), Some("edge #1"), "test setup");
    assert_eq!(state.selected_annotation(), Some(edge), "test setup");

    state.select_measurement(distance);
    assert_eq!(state.focused_item_label(id), None);
    assert_eq!(state.selected_measurement(), Some(distance));
    assert_eq!(state.selected_annotation(), None);
    let texts = log_texts(&state);
    assert_eq!(
        texts[texts.len() - 2..],
        [
            "Stopped editing edge #1",
            "Selected distance #0 in measured"
        ]
    );

    state.put_measurement_on_bench(distance).unwrap();
    assert_eq!(
        state.focused_item_label(id),
        Some("distance #0"),
        "test setup"
    );
    state.select_annotation(AnnotationRef::edge(id, 2));
    assert_eq!(state.focused_item_label(id), None);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );
    assert_eq!(state.selected_measurement(), None);
    let texts = log_texts(&state);
    assert_eq!(
        texts[texts.len() - 2..],
        [
            "Stopped editing distance #0",
            "Selected edge #2 in measured"
        ]
    );

    // A put of a stored edge while a measurement item is focused selects the
    // edge and leaves its own item the focused one.
    state.focus_bench_item(id, "distance #0").unwrap();
    assert_eq!(state.selected_measurement(), Some(distance), "test setup");
    state.put_annotation_on_bench(edge).unwrap();
    assert_eq!(state.focused_item_label(id), Some("edge #1"));
    assert_eq!(state.selected_annotation(), Some(edge));
    assert_eq!(state.selected_measurement(), None);
}

/// Focusing an item of either kind selects its origin, or clears the one
/// selection where it has none, whichever kind was selected before.
#[test]
fn focusing_an_item_sets_or_clears_the_one_selection_for_both_kinds() {
    let (mut state, id) = measured_and_edged_state();
    // With the box clear a new measurement is not committed, so it has no
    // origin.
    state.measurement_auto_commit = false;
    let distance = MeasurementRef::distance(id, 2);
    let edge = AnnotationRef::edge(id, 0);
    state.put_measurement_on_bench(distance).unwrap();
    state.put_annotation_on_bench(edge).unwrap();
    assert_eq!(state.selected_annotation(), Some(edge), "test setup");

    // An item with an origin, of each kind, over a selection of the other.
    state.focus_bench_item(id, "distance #2").unwrap();
    assert_eq!(state.selected_measurement(), Some(distance));
    assert_eq!(state.selected_annotation(), None);
    assert_eq!(log_texts(&state).last().unwrap(), "Editing distance #2");
    state.focus_bench_item(id, "edge #0").unwrap();
    assert_eq!(state.selected_annotation(), Some(edge));
    assert_eq!(state.selected_measurement(), None);
    assert_eq!(log_texts(&state).last().unwrap(), "Editing edge #0");

    // A new edge has no origin: starting it focuses it, which clears a
    // selected measurement and its endpoint.
    state.unfocus_bench_item();
    state.select_endpoint(distance, EndpointSide::A);
    assert_eq!(state.selected_measurement(), Some(distance), "test setup");
    assert_eq!(state.selected_endpoint, Some(EndpointSide::A), "test setup");
    let sides = EdgeSides {
        left: true,
        right: false,
    };
    let new_edge = state
        .start_edge(ImageRef::new(id, 2), [14.6, 20.2], [1.0, 0.0], sides)
        .unwrap()
        .label;
    assert_eq!(state.focused_item_label(id), Some(new_edge.as_str()));
    assert_eq!(state.selected_measurement_or_annotation, None);
    assert_eq!(state.selected_endpoint, None);

    // A new measurement has no origin either: starting it clears a selected
    // edge.
    state.unfocus_bench_item();
    state.select_annotation(edge);
    assert_eq!(state.selected_annotation(), Some(edge), "test setup");
    let started = state
        .start_measurement(ImageRef::new(id, 0), [20.0, 20.0])
        .unwrap();
    assert_eq!(state.focused_item_label(id), Some(started.label.as_str()));
    assert_eq!(state.selected_measurement_or_annotation, None);
}

/// An image delete renumbers both kinds, and the selection follows the map
/// of its own kind: with image 2 deleted every measurement keeps its row,
/// while edge 1 is dropped and edge 2 becomes edge 1. An undo and a redo
/// carry the selection through the same map.
#[test]
fn an_image_delete_and_its_undo_follow_the_row_map_of_the_selections_kind() {
    let (mut state, id) = measured_and_edged_state();
    let image = ImageRef::new(id, 2);

    // A measurement at row 2, where the annotation map would move it to 1.
    state.select_measurement(MeasurementRef::distance(id, 2));
    state.delete_image(image).unwrap();
    assert_eq!(measurements_stored(&state, id), 5, "test setup");
    let labels: Vec<String> = stored(&state, id).into_iter().map(|r| r.label).collect();
    assert_eq!(labels, ["ridge", "eave"], "test setup");
    assert_eq!(
        state.selected_measurement(),
        Some(MeasurementRef::distance(id, 2))
    );
    state.undo(id).unwrap();
    assert_eq!(
        state.selected_measurement(),
        Some(MeasurementRef::distance(id, 2))
    );

    // A measurement at row 1, where the annotation map would clear it.
    state.select_measurement(MeasurementRef::distance(id, 1));
    state.redo(id).unwrap();
    assert_eq!(
        state.selected_measurement(),
        Some(MeasurementRef::distance(id, 1))
    );
    state.undo(id).unwrap();

    // An edge at row 2, where the measurement map would leave it at 2, a row
    // the version after the delete does not hold.
    state.select_annotation(AnnotationRef::edge(id, 2));
    state.redo(id).unwrap();
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    state.undo(id).unwrap();
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );

    // The edge the delete drops is cleared, and stays cleared on the undo.
    state.select_annotation(AnnotationRef::edge(id, 1));
    state.redo(id).unwrap();
    assert_eq!(state.selected_measurement_or_annotation, None);
}

/// A delete of one kind renumbers that kind's rows alone: a selection of the
/// other kind stays on its row across the delete and its undo.
#[test]
fn a_delete_of_one_kind_leaves_a_selection_of_the_other_kind_on_its_row() {
    let (mut state, id) = measured_and_edged_state();
    state.select_annotation(AnnotationRef::edge(id, 2));
    state
        .delete_measurement(MeasurementRef::distance(id, 0))
        .unwrap();
    assert_eq!(measurements_stored(&state, id), 4, "test setup");
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );
    state.undo(id).unwrap();
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );

    state.select_measurement(MeasurementRef::distance(id, 3));
    state.delete_annotation(AnnotationRef::edge(id, 0)).unwrap();
    assert_eq!(stored(&state, id).len(), 2, "test setup");
    assert_eq!(
        state.selected_measurement(),
        Some(MeasurementRef::distance(id, 3))
    );
    state.undo(id).unwrap();
    assert_eq!(
        state.selected_measurement(),
        Some(MeasurementRef::distance(id, 3))
    );
}

/// A commit selects the row it wrote, which replaces a selection of the
/// other kind, and an undo of it with the item focused keeps the selection
/// on the item's origin.
#[test]
fn a_commit_selects_its_row_over_a_selection_of_the_other_kind() {
    let (mut state, id) = measured_and_edged_state();
    state.measurement_auto_commit = false;
    let edge = AnnotationRef::edge(id, 1);
    state
        .put_measurement_on_bench(MeasurementRef::distance(id, 3))
        .unwrap();
    state.unfocus_bench_item();
    state.select_annotation(edge);
    assert_eq!(state.selected_annotation(), Some(edge), "test setup");
    let committed = state.commit_bench_measurement(id, "distance #3").unwrap();
    assert_eq!(state.selected_measurement(), Some(committed.measurement));
    assert_eq!(state.selected_annotation(), None);

    state.put_annotation_on_bench(edge).unwrap();
    assert_eq!(state.selected_annotation(), Some(edge), "test setup");
    // The stored edge is deleted, so the focused item's origin is gone and
    // nothing is selected; the undo brings the row back and selects it.
    state.delete_annotation(edge).unwrap();
    assert_eq!(state.focused_item_label(id), Some("edge #1"));
    assert_eq!(state.selected_measurement_or_annotation, None);
    state.undo(id).unwrap();
    assert_eq!(state.selected_annotation(), Some(edge));
    assert_eq!(state.selected_measurement(), None);
}

/// A commit of an item that is not the focused one selects the row it
/// wrote, so it unfocuses a focused item of the other kind and clears that
/// item's selected endpoint: an annotation commit with a new measurement
/// focused, and a measurement commit with an annotation item focused.
#[test]
fn a_commit_unfocuses_a_focused_item_of_the_other_kind() {
    let (mut state, id) = measured_and_edged_state();
    state.measurement_auto_commit = false;
    let edge = AnnotationRef::edge(id, 1);
    state.put_annotation_on_bench(edge).unwrap();
    let started = state
        .start_measurement(ImageRef::new(id, 0), [20.0, 20.0])
        .unwrap();
    state.select_item_endpoint(id, EndpointSide::A);
    assert_eq!(state.selected_endpoint, Some(EndpointSide::A), "test setup");
    assert_eq!(
        state.focused_item_label(id),
        Some(started.label.as_str()),
        "test setup"
    );
    let committed = state.commit_bench_annotation(id, "edge #1").unwrap();
    assert_eq!(state.selected_annotation(), Some(committed.annotation));
    assert_eq!(state.focused_item_label(id), None);
    assert_eq!(state.selected_endpoint, None);

    state
        .put_measurement_on_bench(MeasurementRef::distance(id, 3))
        .unwrap();
    state.focus_bench_item(id, "edge #1").unwrap();
    assert_eq!(state.selected_annotation(), Some(edge), "test setup");
    assert_eq!(state.focused_item_label(id), Some("edge #1"), "test setup");
    let committed = state.commit_bench_measurement(id, "distance #3").unwrap();
    assert_eq!(state.selected_measurement(), Some(committed.measurement));
    assert_eq!(state.selected_annotation(), None);
    assert_eq!(state.focused_item_label(id), None);
}

/// A focused track stays focused while the one selection changes kind, and
/// the selection keeps its kind across an undo and a redo of a commit of the
/// other kind: a selected measurement stays on its row, and a selected edge
/// that the undone commit had appended is cleared and no measurement is
/// selected in its place.
#[test]
fn a_focused_track_stays_and_an_undone_commit_leaves_the_other_kind() {
    let (mut state, id) = measured_and_edged_state();
    state.measurement_auto_commit = false;
    state
        .put_point_on_bench(PointRef::new(id, 0), None)
        .unwrap();
    let track = state.focused_item_label(id).map(str::to_string);
    assert!(track.is_some(), "test setup");
    state.select_endpoint(MeasurementRef::distance(id, 4), EndpointSide::A);
    assert_eq!(state.selected_endpoint, Some(EndpointSide::A), "test setup");
    state.select_annotation(AnnotationRef::edge(id, 0));
    assert_eq!(state.focused_item_label(id).map(str::to_string), track);
    assert_eq!(state.selected_endpoint, None);
    assert_eq!(state.selected_measurement(), None);
    state.select_measurement(MeasurementRef::distance(id, 4));
    assert_eq!(state.focused_item_label(id).map(str::to_string), track);
    assert_eq!(state.selected_annotation(), None);
    state.unfocus_bench_item();

    // An item whose stored row was deleted commits as a new row, edge 2.
    let edge = AnnotationRef::edge(id, 1);
    let distance = MeasurementRef::distance(id, 3);
    state.put_annotation_on_bench(edge).unwrap();
    state.delete_annotation(edge).unwrap();
    state.select_measurement(distance);
    assert_eq!(state.focused_item_label(id), None, "test setup");
    let committed = state.commit_bench_annotation(id, "edge #1").unwrap();
    assert_eq!(
        committed.annotation,
        AnnotationRef::edge(id, 2),
        "test setup"
    );
    assert_eq!(state.selected_annotation(), Some(committed.annotation));

    state.select_measurement(distance);
    state.undo(id).unwrap();
    assert_eq!(state.selected_measurement(), Some(distance));
    state.redo(id).unwrap();
    assert_eq!(state.selected_measurement(), Some(distance));

    state.select_annotation(committed.annotation);
    assert_eq!(
        state.selected_annotation(),
        Some(committed.annotation),
        "test setup"
    );
    state.undo(id).unwrap();
    assert_eq!(state.selected_measurement_or_annotation, None);
}
