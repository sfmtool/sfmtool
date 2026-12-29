// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An annotation on the bench, on the fixture in
//! [`crate::annotations::fixture`]: putting a stored edge on and focusing
//! it, starting a new one, following an item's origin across the edits that
//! renumber rows, the commit, the direct delete, and the selection rules a
//! focused annotation item keeps.

use std::sync::Arc;

use sfmtool_core::bench::{self, BenchItem, EdgeSides, EditableAnnotation};
use sfmtool_core::EdgeAnnotationRow;

use crate::annotations::fixture::{
    edged_reconstruction, edges, editable_edged_state as edged_state, with_edges, SLANTED,
};
use crate::annotations::{edge_rows, AnnotationRef};
use crate::bench::annotation::{AnnotationCommitted, AnnotationStep};
use crate::bench::measurement::{AutoCommit, FocusedCommitted};
use crate::bench::ViewOnlyStep;
use crate::scene::{ImageRef, PointRef, ReconId, SceneNode};
use crate::state::AppState;

const LEFT: EdgeSides = EdgeSides {
    left: true,
    right: false,
};

fn version_count(state: &AppState, id: ReconId) -> usize {
    state.node(id).unwrap().history.versions().len()
}

fn item(state: &AppState, id: ReconId, label: &str) -> Arc<EditableAnnotation> {
    Arc::clone(state.bench_annotation(id, label).expect("on the bench"))
}

/// The row an item's origin names at the cursor.
fn origin_row(state: &AppState, id: ReconId, label: &str) -> Option<u32> {
    let node = state.node(id).unwrap();
    state.resolved_annotation_origin(node, &item(state, id, label))
}

/// The stored edges of node `id`, at the version it shows.
fn stored(state: &AppState, id: ReconId) -> Vec<EdgeAnnotationRow> {
    edge_rows(state.node(id).unwrap().edited().annotations())
}

fn stored_labels(state: &AppState, id: ReconId) -> Vec<String> {
    stored(state, id).into_iter().map(|row| row.label).collect()
}

/// The images of an item's vertices, in order.
fn item_images(state: &AppState, id: ReconId, label: &str) -> Vec<u32> {
    let item = item(state, id, label);
    let edge = item.as_edge().unwrap();
    edge.vertices.iter().map(|v| v.image).collect()
}

/// What a commit of the item `label` is refused with while it has one vertex.
fn one_vertex(label: &str) -> String {
    format!("Cannot commit {label}: a stored edge has at least 2 vertices, and this one has 1.")
}

fn log_texts(state: &AppState) -> Vec<String> {
    state.action_log.entries().map(|e| e.text.clone()).collect()
}

/// Add a vertex at the end of the item `label`, at `x` of image `image`, as
/// one bench version pushed by hand, with no Action Log row:
/// `AppState::step_bench_annotation` is the step the viewer makes.
fn add_vertex(state: &mut AppState, id: ReconId, label: &str, image: u32, x: f64) {
    let held = item(state, id, label);
    let index = state.node_index(id).unwrap();
    let node = &state.scene[index];
    let next = bench::add_edge_vertex(
        node.edited(),
        &held,
        held.vertex_count(),
        image,
        [x, 20.0],
        [1.0, 0.0],
        None,
    )
    .expect("a vertex the edge takes");
    let bench = node
        .history
        .current_bench()
        .replace(label, BenchItem::Annotation(Arc::new(next)))
        .unwrap();
    state.scene[index]
        .history
        .push_bench(Arc::new(bench), "added a vertex");
}

/// A put copies the row as the file holds it, labels the item by its kind
/// and row, focuses it, selects its row and leaves the point selection.
#[test]
fn a_put_copies_the_row_focuses_the_item_and_selects_its_row() {
    let (mut state, id) = edged_state();
    state.select_point(PointRef::new(id, 1));
    let before = version_count(&state, id);
    let put = state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    assert_eq!(put.label, "edge #1");
    assert!(put.made);
    assert_eq!(version_count(&state, id), before + 1);
    let held = item(&state, id, "edge #1");
    assert_eq!(held.label, "sill");
    let vertices = &held.as_edge().unwrap().vertices;
    let places: Vec<(u32, [f64; 2])> = vertices.iter().map(|v| (v.image, v.pixel)).collect();
    assert_eq!(places, [(1, [13.0, 20.0]), (2, [14.0, 20.0])]);
    assert!(vertices.iter().all(|v| v.tangent == SLANTED));
    assert!(vertices.iter().all(|v| !v.sides.left && v.sides.right));
    assert_eq!(origin_row(&state, id, "edge #1"), Some(1));
    assert_eq!(state.focused_item_label(id), Some("edge #1"));
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    assert_eq!(state.selected_point, Some(PointRef::new(id, 1)));
    let texts = log_texts(&state);
    let row = texts.last().unwrap();
    assert!(row.starts_with("Put edge #1 on the bench"), "{row}");
    // The put is a bench step, so the node stays clean.
    assert!(!state.node(id).unwrap().history.is_dirty());
}

/// A put of a row whose item is on the bench already focuses that item and
/// pushes no version, whichever item was focused before.
#[test]
fn a_second_put_focuses_the_item_already_there() {
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    assert_eq!(state.focused_item_label(id), Some("edge #0"));
    let before = version_count(&state, id);
    let again = state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    assert_eq!(again.label, "edge #1");
    assert!(!again.made);
    assert_eq!(version_count(&state, id), before);
    assert_eq!(state.bench(id).unwrap().len(), 2);
    assert_eq!(state.focused_item_label(id), Some("edge #1"));
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
}

/// A put of a row the reconstruction does not store is refused with the
/// number it stores, and changes nothing.
#[test]
fn a_put_of_a_row_past_the_rows_is_refused() {
    let (mut state, id) = edged_state();
    let before = version_count(&state, id);
    let refused = state
        .put_annotation_on_bench(AnnotationRef::edge(id, 7))
        .unwrap_err();
    assert_eq!(
        refused,
        "edged stores 3 edge annotations, so there is no edge #7."
    );
    assert_eq!(version_count(&state, id), before);
    assert_eq!(state.selected_annotation(), None);
}

/// A new edge holds the one vertex given, its tangent normalised, with
/// core's default label and no origin; it is focused, and the selected
/// annotation is cleared since the item has no row.
#[test]
fn a_new_edge_holds_one_vertex_as_given_and_is_focused() {
    let (mut state, id) = edged_state();
    state.select_annotation(AnnotationRef::edge(id, 0));
    let before = version_count(&state, id);
    let started = state
        .start_edge(ImageRef::new(id, 2), [14.6, 20.2], [3.0, 4.0], LEFT)
        .unwrap();
    let label = started.label;
    assert_eq!(label, "edge from image_002@15,20");
    assert_eq!(version_count(&state, id), before + 1);
    let held = item(&state, id, &label);
    assert_eq!(held.origin, None);
    assert_eq!(held.label, "edge 1");
    let vertices = &held.as_edge().unwrap().vertices;
    assert_eq!(vertices.len(), 1);
    assert_eq!(vertices[0].image, 2);
    assert_eq!(vertices[0].pixel, [14.6, 20.2]);
    assert_eq!(vertices[0].tangent, [0.6, 0.8]);
    assert_eq!(vertices[0].sides, LEFT);
    assert_eq!(state.focused_item_label(id), Some(label.as_str()));
    assert_eq!(state.selected_annotation(), None);
    let texts = log_texts(&state);
    let row = texts.last().unwrap();
    assert!(
        row.starts_with("Put edge from image_002@15,20 on the bench"),
        "{row}"
    );
    // Auto-Commit is ticked, and an edge of one vertex cannot be stored, so
    // the start stands on the bench alone.
    assert_eq!(started.commit, AutoCommit::Refused(one_vertex(&label)));
    assert_eq!(
        state.action_log.entries().last().unwrap().kind,
        crate::action_log::Kind::Bench
    );
    assert!(!state.node(id).unwrap().history.is_dirty());
    assert_eq!(stored_labels(&state, id), ["ridge", "sill", "eave"]);
}

/// A new edge is refused, in core's sentence, for an image past the image
/// set, a pixel outside its image, a tangent that names no direction and a
/// pair of flags with neither set, and each refusal leaves the bench empty.
#[test]
fn a_new_edge_is_refused_in_cores_sentence() {
    let (mut state, id) = edged_state();
    let before = version_count(&state, id);
    let inside = [14.6, 20.2];
    let along = [1.0, 0.0];
    let neither = EdgeSides {
        left: false,
        right: false,
    };
    // An image, a pixel, a tangent, the side flags, and the refusal.
    type Case = (u32, [f64; 2], [f64; 2], EdgeSides, &'static str);
    let cases: [Case; 6] = [
        (
            99,
            inside,
            along,
            LEFT,
            "Cannot start an edge there: vertex 0 is in image 99, past the reconstruction's 8 \
             images.",
        ),
        (
            2,
            [1920.0, 20.0],
            along,
            LEFT,
            "Cannot start an edge there: vertex 0's pixel (1920, 20) is outside image 2, which \
             is [0, 1920) x [0, 1080).",
        ),
        (
            2,
            [f64::NAN, 20.0],
            along,
            LEFT,
            "Cannot start an edge there: vertex 0's pixel (NaN, 20) is outside image 2, which is \
             [0, 1920) x [0, 1080).",
        ),
        (
            2,
            inside,
            [0.0, 0.0],
            LEFT,
            "Cannot start an edge there: vertex 0's tangent (0, 0) is not a direction: it must \
             be finite and not zero.",
        ),
        (
            2,
            inside,
            [f64::INFINITY, 1.0],
            LEFT,
            "Cannot start an edge there: vertex 0's tangent (inf, 1) is not a direction: it must \
             be finite and not zero.",
        ),
        (
            2,
            inside,
            along,
            neither,
            "Cannot start an edge there: vertex 0 has neither side flag set: a vertex states a \
             surface to the left of the edge, to the right, or both.",
        ),
    ];
    for (image, pixel, tangent, sides, sentence) in cases {
        assert_eq!(
            state.start_edge(ImageRef::new(id, image as usize), pixel, tangent, sides),
            Err(sentence.to_string())
        );
    }
    assert_eq!(version_count(&state, id), before);
    assert!(state.bench(id).unwrap().is_empty());
    assert_eq!(state.focused_item_label(id), None);
}

/// A commit replaces the row the item's origin names, as one `Edit` version
/// that marks the node dirty, selects the row and leaves the item seated on
/// it; the same commit again writes nothing.
#[test]
fn a_commit_replaces_the_origin_row() {
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    add_vertex(&mut state, id, "edge #1", 4, 15.0);
    state.selected_measurement_or_annotation = None;
    let before = version_count(&state, id);
    let done = state.commit_bench_annotation(id, "edge #1").unwrap();
    assert_eq!(done.annotation, AnnotationRef::edge(id, 1));
    assert!(done.replaced);
    assert!(done.changed);
    assert_eq!(version_count(&state, id), before + 1);
    assert!(state.node(id).unwrap().history.is_dirty());
    let rows = stored(&state, id);
    assert_eq!(stored_labels(&state, id), ["ridge", "sill", "eave"]);
    let images: Vec<u32> = rows[1].vertices.iter().map(|v| v.image).collect();
    assert_eq!(images, [1, 2, 4]);
    assert_eq!(rows[0], edges()[0]);
    assert_eq!(rows[2], edges()[2]);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    assert_eq!(state.focused_item_label(id), Some("edge #1"));
    assert_eq!(origin_row(&state, id, "edge #1"), Some(1));
    // The commit's row is an `Edit` row; the selection's row follows it.
    let kinds: Vec<crate::action_log::Kind> = state
        .action_log
        .entries()
        .filter(|e| e.text.starts_with("Committed edge #1 in edged"))
        .map(|e| e.kind)
        .collect();
    assert_eq!(kinds, [crate::action_log::Kind::Edit]);

    // The row holds the item now, so a second commit pushes no version.
    state.selected_measurement_or_annotation = None;
    let again = state.commit_bench_annotation(id, "edge #1").unwrap();
    assert!(!again.changed);
    assert_eq!(again.annotation, AnnotationRef::edge(id, 1));
    assert_eq!(version_count(&state, id), before + 1);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );

    // One undo takes the commit back: the row holds two vertices again.
    state.undo(id).expect("an undo");
    assert_eq!(stored(&state, id)[1], edges()[1]);
    assert_eq!(item_images(&state, id, "edge #1"), [1, 2, 4]);
}

/// A commit of an item with no origin appends a row, which the item is then
/// seated on, so a later commit of a change replaces that row.
#[test]
fn a_commit_of_a_new_edge_appends_a_row() {
    let (mut state, id) = edged_state();
    let label = state
        .start_edge(ImageRef::new(id, 2), [14.6, 20.2], [1.0, 0.0], LEFT)
        .unwrap()
        .label;
    add_vertex(&mut state, id, &label, 3, 30.0);
    let done = state.commit_bench_annotation(id, &label).unwrap();
    assert_eq!(done.annotation, AnnotationRef::edge(id, 3));
    assert!(!done.replaced);
    assert!(done.changed);
    assert_eq!(
        stored_labels(&state, id),
        ["ridge", "sill", "eave", "edge 1"]
    );
    let appended = &stored(&state, id)[3];
    assert_eq!(appended.vertices[0].xy, [14.6, 20.2]);
    assert!(appended.vertices[0].surface_left && !appended.vertices[0].surface_right);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 3))
    );
    assert_eq!(origin_row(&state, id, &label), Some(3));
    let texts = log_texts(&state);
    assert!(
        texts
            .iter()
            .any(|t| t.starts_with("Added edge #3 in edged")),
        "{texts:?}"
    );

    add_vertex(&mut state, id, &label, 4, 40.0);
    let second = state.commit_bench_annotation(id, &label).unwrap();
    assert_eq!(second.annotation, AnnotationRef::edge(id, 3));
    assert!(second.replaced);
    assert_eq!(stored(&state, id).len(), 4);
    assert_eq!(stored(&state, id)[3].vertices.len(), 3);
}

/// A commit is refused, in core's sentence, for an edge with one vertex, and
/// for a label that names no item or an item of another kind; each refusal
/// pushes no version.
#[test]
fn a_commit_is_refused_for_one_vertex_no_item_and_another_kind() {
    let (mut state, id) = edged_state();
    let edge = state
        .start_edge(ImageRef::new(id, 2), [14.6, 20.2], [1.0, 0.0], LEFT)
        .unwrap()
        .label;
    let measurement = state
        .start_measurement(ImageRef::new(id, 0), [10.0, 20.0])
        .unwrap()
        .label;
    let before = version_count(&state, id);
    assert_eq!(
        state.commit_bench_annotation(id, &edge),
        Err(one_vertex(&edge))
    );
    assert_eq!(
        state.commit_bench_annotation(id, "nope"),
        Err("Nothing on the bench is called nope.".to_string())
    );
    assert_eq!(
        state.commit_bench_annotation(id, &measurement),
        Err(format!(
            "{measurement} is a measurement, not an annotation."
        ))
    );
    // And a measurement step names the edge as what it is.
    assert_eq!(
        state.commit_bench_measurement(id, &edge),
        Err(format!("{edge} is an annotation, not a measurement."))
    );
    assert_eq!(version_count(&state, id), before);
    assert_eq!(stored_labels(&state, id), ["ridge", "sill", "eave"]);
}

/// Deleting a stored edge is one `Edit` version whose row map the selected
/// annotation and an item's origin follow, forward and across an undo and a
/// redo; an item whose row was deleted stays on the bench, and its commit
/// appends the edge again.
#[test]
fn a_delete_renumbers_the_rows_and_the_selection_and_origins_follow() {
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 2))
        .unwrap();
    let before = version_count(&state, id);
    state.delete_annotation(AnnotationRef::edge(id, 0)).unwrap();
    assert_eq!(version_count(&state, id), before + 1);
    assert_eq!(stored_labels(&state, id), ["sill", "eave"]);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    assert_eq!(origin_row(&state, id, "edge #2"), Some(1));
    assert_eq!(state.focused_item_label(id), Some("edge #2"));
    assert!(state.node(id).unwrap().history.is_dirty());
    let texts = log_texts(&state);
    let row = texts.last().unwrap();
    assert!(row.starts_with("Deleted edge #0 in edged"), "{row}");
    assert_eq!(
        state.action_log.entries().last().unwrap().kind,
        crate::action_log::Kind::Edit
    );

    state.undo(id).expect("an undo");
    assert_eq!(stored_labels(&state, id), ["ridge", "sill", "eave"]);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );
    assert_eq!(origin_row(&state, id, "edge #2"), Some(2));
    state.redo(id).expect("a redo");
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    assert_eq!(origin_row(&state, id, "edge #2"), Some(1));

    // The item's own row: the selection is cleared and the origin names no
    // row, and the item stays on the bench, focused.
    state.delete_annotation(AnnotationRef::edge(id, 1)).unwrap();
    assert_eq!(stored_labels(&state, id), ["sill"]);
    assert_eq!(state.selected_annotation(), None);
    assert_eq!(origin_row(&state, id, "edge #2"), None);
    assert_eq!(state.focused_item_label(id), Some("edge #2"));
    let done = state.commit_bench_annotation(id, "edge #2").unwrap();
    assert_eq!(done.annotation, AnnotationRef::edge(id, 1));
    assert!(!done.replaced);
    assert_eq!(stored_labels(&state, id), ["sill", "eave"]);

    // A row past the rows is refused in core's sentence.
    assert_eq!(
        state.delete_annotation(AnnotationRef::edge(id, 5)),
        Err(
            "Cannot delete that annotation: there is no edge #5: the reconstruction has 2 edge \
             annotations, edge #0 to #1"
                .to_string()
        )
    );
}

/// An undo of a delete of an edge that is not selected keeps the selection
/// on its edge, at the row the undo gives it back: the selection is carried
/// by the step's row map, not by its index.
#[test]
fn an_undo_and_a_redo_carry_the_selected_edge_by_the_row_map() {
    let (mut state, id) = edged_state();
    state.delete_annotation(AnnotationRef::edge(id, 0)).unwrap();
    // `eave` is row 1 after the delete and row 2 before it.
    state.select_annotation(AnnotationRef::edge(id, 1));
    assert_eq!(stored(&state, id)[1].label, "eave", "test setup");
    state.undo(id).expect("an undo");
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );
    // `ridge`, selected before the redo, is the row the redo deletes.
    state.select_annotation(AnnotationRef::edge(id, 0));
    state.redo(id).expect("a redo");
    assert_eq!(state.selected_annotation(), None);
}

/// Deleting an image acts on the items as it acts on the stored edges: a
/// vertex in the image is removed, later images move down, and each item's
/// origin follows its row or names none where the row was dropped. The
/// delete's row says how many bench vertices it removed, and an undo brings
/// back the items, their origins and the selected annotation.
#[test]
fn an_image_delete_moves_the_items_with_the_stored_rows() {
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 2))
        .unwrap();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );

    state
        .delete_image(ImageRef::new(id, 1))
        .expect("the delete");
    // `ridge` keeps two vertices, `sill` is dropped and `eave` is row 1.
    assert_eq!(stored_labels(&state, id), ["ridge", "eave"]);
    assert_eq!(item_images(&state, id, "edge #2"), [0, 0, 1]);
    assert_eq!(origin_row(&state, id, "edge #2"), Some(1));
    // `sill`'s item keeps its vertex in what was image 2, with no row.
    assert_eq!(item_images(&state, id, "edge #1"), [1]);
    assert_eq!(origin_row(&state, id, "edge #1"), None);
    assert_eq!(state.focused_item_label(id), Some("edge #1"));
    assert_eq!(state.selected_annotation(), None);
    let texts = log_texts(&state);
    let row = texts.last().unwrap();
    assert!(row.contains("; removed 1 bench edge vertex in it"), "{row}");

    state.undo(id).expect("an undo");
    assert_eq!(item_images(&state, id, "edge #2"), [0, 0, 2]);
    assert_eq!(item_images(&state, id, "edge #1"), [1, 2]);
    assert_eq!(origin_row(&state, id, "edge #2"), Some(2));
    assert_eq!(origin_row(&state, id, "edge #1"), Some(1));
    // The focused item's origin was the selection (none) before the undo,
    // so it is again after it.
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
}

/// An item whose every vertex is in the deleted image is discarded and
/// unfocused, and the delete's row names it.
#[test]
fn an_image_delete_discards_an_item_with_no_vertex_left() {
    let (mut state, id) = edged_state();
    let label = state
        .start_edge(ImageRef::new(id, 5), [14.6, 20.2], [1.0, 0.0], LEFT)
        .unwrap()
        .label;
    state
        .delete_image(ImageRef::new(id, 5))
        .expect("the delete");
    assert!(state.bench(id).unwrap().is_empty());
    assert_eq!(state.focused_item_label(id), None);
    let texts = log_texts(&state);
    let row = texts.last().unwrap();
    assert!(
        row.contains(&format!(
            "; removed 1 bench edge vertex in it and discarded {label}, which had no other vertex"
        )),
        "{row}"
    );
}

/// Sorting the images gives each vertex of an item its image's new index and
/// leaves its origin, its focus, the selected vertex and the selected annotation
/// where they were.
#[test]
fn an_image_sort_renumbers_an_items_vertices_and_keeps_its_origin() {
    let demo = crate::state::edits::tests::embedded_demo(64);
    let order: Vec<u32> = (0..demo.image_count() as u32).rev().collect();
    let reversed = demo.subset_by_image_indices(&order, false).unwrap();
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(with_edges(reversed)));
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    assert_eq!(item_images(&state, id, "edge #0"), [0, 1, 3], "test setup");
    state.click_item_vertex(id, 1, crate::click::Click::Select);

    state.sort_images_by_name(id).expect("the sort runs");
    assert_eq!(item_images(&state, id, "edge #0"), [7, 6, 4]);
    assert_eq!(state.selected_edge_vertex(id), Some(1));
    assert_eq!(origin_row(&state, id, "edge #0"), Some(0));
    assert_eq!(state.focused_item_label(id), Some("edge #0"));
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 0))
    );
    // The item and its row still hold the same vertices, so a commit writes
    // nothing.
    let done = state.commit_bench_annotation(id, "edge #0").unwrap();
    assert!(!done.changed);
}

/// Selecting any stored annotation but a focused annotation item's origin
/// unfocuses the item, with its row before the selection's; selecting the
/// origin keeps it focused, and so does selecting a point of its node.
#[test]
fn selecting_another_edge_unfocuses_a_focused_annotation_item() {
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    state.select_annotation(AnnotationRef::edge(id, 1));
    state.select_point(PointRef::new(id, 0));
    assert_eq!(state.focused_item_label(id), Some("edge #1"));

    state.select_annotation(AnnotationRef::edge(id, 0));
    assert_eq!(state.focused_item_label(id), None);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 0))
    );
    let texts = log_texts(&state);
    let tail = &texts[texts.len() - 2..];
    assert_eq!(
        tail,
        ["Stopped editing edge #1", "Selected edge #0 in edged"]
    );

    // Focusing the item again selects its origin, with no row of its own
    // beside `Editing`.
    state.focus_bench_item(id, "edge #1").unwrap();
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    assert_eq!(log_texts(&state).last().unwrap(), "Editing edge #1");
}

/// On a `sift_files` node the bench is view-only: a stored edge goes on and
/// is deleted, and a new edge and a commit are refused with the bench's
/// sentence, each naming what to do again.
#[test]
fn a_view_only_bench_takes_a_put_and_refuses_a_new_edge_and_a_commit() {
    // The demo reconstruction keeps its patches in `.sift` files.
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(
        std::path::Path::new("edged.sfmr"),
        edged_reconstruction(),
    ));
    let new_edge = state
        .bench_view_only_refusal(id, ViewOnlyStep::NewEdge)
        .expect("view-only");
    assert!(
        new_edge.ends_with(", then start the edge again."),
        "{new_edge}"
    );
    let commit = state
        .bench_view_only_refusal(id, ViewOnlyStep::AnnotationCommit)
        .expect("view-only");
    assert!(
        commit.ends_with(", then commit the annotation again."),
        "{commit}"
    );
    assert_eq!(
        state.start_edge(ImageRef::new(id, 2), [14.6, 20.2], [1.0, 0.0], LEFT),
        Err(new_edge)
    );
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    assert_eq!(state.commit_bench_annotation(id, "edge #0"), Err(commit));
    state.delete_annotation(AnnotationRef::edge(id, 2)).unwrap();
    assert_eq!(stored_labels(&state, id), ["ridge", "sill"]);
}

/// While a background task holds the node, a put of an edge not on the
/// bench, a new edge, a commit and a delete are refused in the busy
/// sentence, and a put of an edge already on the bench still focuses it.
#[test]
fn the_steps_are_refused_while_a_task_holds_the_node() {
    use crate::background::{Finished, Operation};
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    state.unfocus_bench_item();
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    let busy = state.busy_refusal(id).expect("the task holds the node");
    let before = version_count(&state, id);
    assert_eq!(
        state
            .put_annotation_on_bench(AnnotationRef::edge(id, 1))
            .map(|_| ()),
        Err(busy.clone())
    );
    assert_eq!(
        state.start_edge(ImageRef::new(id, 2), [14.6, 20.2], [1.0, 0.0], LEFT),
        Err(busy.clone())
    );
    assert_eq!(
        state.commit_bench_annotation(id, "edge #0").map(|_| ()),
        Err(busy.clone())
    );
    assert_eq!(
        state.delete_annotation(AnnotationRef::edge(id, 1)),
        Err(busy)
    );
    assert_eq!(version_count(&state, id), before);
    let put = state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    assert!(!put.made);
    assert_eq!(state.focused_item_label(id), Some("edge #0"));
}

/// A double-click on a Bench Annotations row focuses the item and raises
/// Annotation View (G2), over the panel in front of it, and never over the
/// Scene tree (G9).
#[test]
fn a_bench_annotation_rows_double_click_focuses_it_and_raises_annotation_view() {
    use crate::dock::Tab;
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    state.unfocus_bench_item();
    // Another edge is selected, so the focus is what selects the item's row.
    state.select_annotation(AnnotationRef::edge(id, 0));
    assert_eq!(state.focused_item_label(id), None, "test setup");
    state.show_panel(Tab::AnnotationView);
    state.show_panel(Tab::TrackView);
    assert!(!state.panel_is_in_front(Tab::AnnotationView), "test setup");
    assert!(state.panel_is_in_front(Tab::TrackView), "test setup");

    state.edit_bench_item_at(id, 0);
    assert_eq!(state.focused_item_label(id), Some("edge #1"));
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    assert!(state.panel_is_in_front(Tab::AnnotationView));
    assert!(state.panel_is_in_front(Tab::SceneGraph));

    // Docked behind the Scene tree, it stays behind.
    crate::test_support::dock_behind_the_scene_tree(&mut state, Tab::AnnotationView);
    state.unfocus_bench_item();
    state.edit_bench_item_at(id, 0);
    assert_eq!(state.focused_item_label(id), Some("edge #1"));
    assert!(state.panel_is_in_front(Tab::SceneGraph));
    assert!(!state.panel_is_in_front(Tab::AnnotationView));
}

/// The Edit box for an edge: ticked with one selected it puts it on, cleared
/// it unfocuses and keeps the selection, and ticked with neither kind
/// selected it goes back to the last item of either kind, passing over a
/// track. A tick for a node that does not hold the selection does not put it
/// on.
#[test]
fn the_edit_box_puts_focuses_and_unfocuses_an_edge() {
    use crate::measurements::MeasurementRef;
    let (mut state, id) = crate::annotations::fixture::measured_and_edged_state();
    assert_eq!(
        state.set_measurement_or_annotation_editing(id, true),
        Err(crate::bench::measurement::nothing_to_edit())
    );
    let other = state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("other.sfmr"),
        crate::annotations::fixture::editable_edged_reconstruction(),
    ));
    state.select_annotation(AnnotationRef::edge(id, 1));
    assert_eq!(
        state.set_measurement_or_annotation_editing(other, true),
        Err(crate::bench::measurement::nothing_to_edit())
    );
    assert_eq!(state.focused_item(), None);
    assert_eq!(state.bench_annotation(id, "edge #1"), None);
    state
        .set_measurement_or_annotation_editing(id, true)
        .unwrap();
    assert_eq!(state.focused_annotation_label(id), Some("edge #1"));
    assert_eq!(state.focused_measurement_label(id), None);
    state
        .set_measurement_or_annotation_editing(id, false)
        .unwrap();
    assert_eq!(state.focused_item(), None);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );

    state
        .put_measurement_on_bench(MeasurementRef::distance(id, 0))
        .unwrap();
    let tick_with_nothing_selected = |state: &mut AppState| {
        state.unfocus_bench_item();
        state.selected_measurement_or_annotation = None;
        state
            .set_measurement_or_annotation_editing(id, true)
            .unwrap();
        state.focused_item_label(id).map(str::to_string)
    };
    assert_eq!(
        tick_with_nothing_selected(&mut state).as_deref(),
        Some("distance #0")
    );
    state.focus_bench_item(id, "edge #1").unwrap();
    state
        .put_point_on_bench(PointRef::new(id, 0), None)
        .unwrap();
    assert_eq!(state.focused_annotation_label(id), None);
    assert_eq!(
        tick_with_nothing_selected(&mut state).as_deref(),
        Some("edge #1")
    );
}

/// What greys the panel's *Commit* is the sentence the commit refuses with:
/// for a busy node, a view-only bench, an open proposal, a label that names
/// no annotation and an edge of one vertex, and nothing for one it takes.
#[test]
fn the_commit_buttons_refusal_is_the_commits() {
    use crate::background::{Finished, Operation};
    fn refusal(state: &mut AppState, id: ReconId, label: &str) -> String {
        let shown = state
            .annotation_commit_refusal(id, label)
            .expect("a refusal");
        let commit = state.commit_bench_annotation(id, label).map(|_| ());
        assert_eq!(commit, Err(shown.clone()));
        shown
    }
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    assert_eq!(state.annotation_commit_refusal(id, "edge #1"), None);
    let none = refusal(&mut state, id, "edge #7");
    assert_eq!(none, "Nothing on the bench is called edge #7.");
    let one = state
        .start_edge(ImageRef::new(id, 2), [14.6, 20.2], [1.0, 0.0], LEFT)
        .unwrap()
        .label;
    assert!(refusal(&mut state, id, &one).starts_with(&format!("Cannot commit {one}: ")));
    state
        .open_camera_model_proposal(crate::scene::CameraRef::new(id, 0), None)
        .expect("opens");
    state.settle_camera_model_proposal_job();
    assert_eq!(
        refusal(&mut state, id, "edge #1"),
        crate::camera_model_proposal::PROPOSAL_OPEN_HINT
    );

    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    let busy = state.busy_refusal(id).expect("busy");
    assert_eq!(refusal(&mut state, id, "edge #1"), busy);

    let (mut state, id) = crate::annotations::fixture::edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    assert!(refusal(&mut state, id, "edge #1").contains("view-only"));
}

/// While a camera model proposal is open on the node, a commit and a delete
/// are refused with the proposal's sentence and push no version, and a put,
/// which is a bench step, is allowed.
#[test]
fn a_commit_and_a_delete_are_refused_while_a_proposal_is_open() {
    use crate::camera_model_proposal::PROPOSAL_OPEN_HINT;
    use crate::scene::CameraRef;
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    add_vertex(&mut state, id, "edge #1", 4, 15.0);
    state
        .open_camera_model_proposal(CameraRef::new(id, 0), None)
        .expect("opens");
    // The proposal's job holds the node while it runs; once it has answered,
    // the proposal stays open and only it refuses.
    state.settle_camera_model_proposal_job();
    assert_eq!(state.busy_refusal(id), None, "test setup");
    let before = version_count(&state, id);
    assert_eq!(
        state.commit_bench_annotation(id, "edge #1").map(|_| ()),
        Err(PROPOSAL_OPEN_HINT.to_string())
    );
    assert_eq!(
        state.delete_annotation(AnnotationRef::edge(id, 0)),
        Err(PROPOSAL_OPEN_HINT.to_string())
    );
    assert_eq!(version_count(&state, id), before);
    assert_eq!(stored(&state, id), edges());
    let put = state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    assert!(put.made);
}

/// One step of each kind that the fixture's `ridge`, three vertices in
/// images 0, 1 and 3, takes on an editable bench.
fn every_step() -> Vec<AnnotationStep> {
    vec![
        AnnotationStep::AddVertex {
            vertex: None,
            image: 3,
            pixel: [40.0, 20.0],
            tangent: None,
            sides: None,
        },
        AnnotationStep::MoveVertex {
            vertex: 0,
            image: 0,
            pixel: [30.0, 25.0],
            tangent: None,
        },
        AnnotationStep::SetVertexTangent {
            vertex: 0,
            tangent: [0.0, 1.0],
        },
        AnnotationStep::SetVertexSides {
            vertex: 0,
            sides: EdgeSides::BOTH,
        },
        AnnotationStep::SetSides(EdgeSides::BOTH),
        AnnotationStep::Reverse,
        AnnotationStep::RemoveVertex { vertex: 1 },
        AnnotationStep::SetLabel("rim".to_string()),
    ]
}

/// Every edit step is refused on a view-only bench, in the bench's sentence
/// naming what to do again, and while a background task holds the node, in
/// the busy sentence; neither pushes a version. With the bench editable and
/// no task, the same steps are each taken.
#[test]
fn the_edit_steps_are_refused_on_a_view_only_bench_and_while_a_task_holds_the_node() {
    use crate::background::{Finished, Operation};
    // The demo reconstruction keeps its patches in `.sift` files.
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(
        std::path::Path::new("edged.sfmr"),
        edged_reconstruction(),
    ));
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    let view_only = state
        .bench_view_only_refusal(id, ViewOnlyStep::AnnotationEdit)
        .expect("view-only");
    assert!(
        view_only.ends_with(", then edit the annotation again."),
        "{view_only}"
    );
    let before = version_count(&state, id);
    for step in every_step() {
        assert_eq!(
            state.step_bench_annotation(id, "edge #0", &step),
            Err(view_only.clone()),
            "{step:?}"
        );
    }
    assert_eq!(version_count(&state, id), before);

    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    let busy = state.busy_refusal(id).expect("the task holds the node");
    let before = version_count(&state, id);
    for step in every_step() {
        assert_eq!(
            state.step_bench_annotation(id, "edge #0", &step),
            Err(busy.clone()),
            "{step:?}"
        );
    }
    assert_eq!(version_count(&state, id), before);

    // The same steps with nothing in the way, each one version of the bench
    // alone with Auto-Commit clear.
    let (mut state, id) = edged_state();
    state.measurement_auto_commit = false;
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    for step in every_step() {
        let before = version_count(&state, id);
        let done = state
            .step_bench_annotation(id, "edge #0", &step)
            .unwrap_or_else(|why| panic!("{step:?}: {why}"));
        assert!(done.changed, "{step:?}");
        assert_eq!(done.commit, AutoCommit::NotAsked, "{step:?}");
        assert_eq!(version_count(&state, id), before + 1, "{step:?}");
        assert_eq!(state.focused_item_label(id), Some("edge #0"), "{step:?}");
        let row = state.action_log.entries().last().unwrap();
        assert_eq!(row.kind, crate::action_log::Kind::Bench, "{step:?}");
    }
    assert_eq!(item(&state, id, "edge #0").label, "rim");
    assert_eq!(item_images(&state, id, "edge #0"), [3, 1, 0]);
    // The stored rows are as they were, and the node is clean.
    assert_eq!(stored(&state, id), edges());
    assert!(!state.node(id).unwrap().history.is_dirty());
    assert!(state.annotation_uncommitted(id, "edge #0"));
}

/// A pixel or a tangent that is not finite is refused in core's sentence by
/// the step it is given to, and pushes no version.
#[test]
fn a_pixel_or_a_tangent_that_is_not_finite_is_refused() {
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    let before = version_count(&state, id);
    let held = item(&state, id, "edge #0");
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (step, expected) in [
            (
                AnnotationStep::AddVertex {
                    vertex: None,
                    image: 0,
                    pixel: [bad, 20.0],
                    tangent: Some([1.0, 0.0]),
                    sides: None,
                },
                "is outside image 0",
            ),
            (
                AnnotationStep::AddVertex {
                    vertex: None,
                    image: 0,
                    pixel: [10.0, bad],
                    tangent: None,
                    sides: None,
                },
                "is outside image 0",
            ),
            (
                AnnotationStep::AddVertex {
                    vertex: None,
                    image: 0,
                    pixel: [10.0, 20.0],
                    tangent: Some([bad, 0.0]),
                    sides: None,
                },
                "is not a direction: it must be finite and not zero",
            ),
            (
                AnnotationStep::MoveVertex {
                    vertex: 0,
                    image: 0,
                    pixel: [bad, bad],
                    tangent: None,
                },
                "is outside image 0",
            ),
            (
                AnnotationStep::MoveVertex {
                    vertex: 0,
                    image: 0,
                    pixel: [10.0, 20.0],
                    tangent: Some([0.0, bad]),
                },
                "is not a direction: it must be finite and not zero",
            ),
            (
                AnnotationStep::SetVertexTangent {
                    vertex: 2,
                    tangent: [bad, bad],
                },
                "is not a direction: it must be finite and not zero",
            ),
        ] {
            let refused = state
                .step_bench_annotation(id, "edge #0", &step)
                .expect_err("not finite");
            assert!(refused.contains(expected), "{step:?}: {refused}");
        }
    }
    assert_eq!(version_count(&state, id), before);
    assert_eq!(item(&state, id, "edge #0"), held);
}

/// A camera model proposal open on the node refuses a commit and not an edit
/// step: with Auto-Commit ticked the step stands on the bench alone, with the
/// proposal's sentence, and once the proposal has ended the next step commits
/// both. A step that brings the item back to its row is pushed alone and names
/// the row.
#[test]
fn a_refused_commit_leaves_the_edit_step_on_the_bench() {
    use crate::action_log::Kind;
    use crate::camera_model_proposal::{Dropped, PROPOSAL_OPEN_HINT};
    use crate::scene::CameraRef;
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    state
        .open_camera_model_proposal(CameraRef::new(id, 0), None)
        .expect("opens");
    state.settle_camera_model_proposal_job();
    assert_eq!(state.busy_refusal(id), None, "test setup");
    assert!(!state.annotation_uncommitted(id, "edge #1"));
    let before = version_count(&state, id);
    let done = state
        .step_bench_annotation(id, "edge #1", &AnnotationStep::Reverse)
        .expect("a bench step");
    assert!(done.changed);
    assert_eq!(
        done.commit,
        AutoCommit::Refused(PROPOSAL_OPEN_HINT.to_string())
    );
    assert_eq!(version_count(&state, id), before + 1);
    assert_eq!(version_label(&state, id), "Reversed edge #1");
    assert_eq!(state.action_log.entries().last().unwrap().kind, Kind::Bench);
    assert_eq!(item_images(&state, id, "edge #1"), [2, 1]);
    assert_eq!(stored(&state, id), edges());
    assert!(state.annotation_uncommitted(id, "edge #1"));
    assert_eq!(
        state.commit_bench_annotation(id, "edge #1").map(|_| ()),
        Err(PROPOSAL_OPEN_HINT.to_string())
    );

    assert!(state.drop_camera_model_proposal(id, Dropped::Cancelled));
    // Reversed again, the item is what its row holds.
    let back = state
        .step_bench_annotation(id, "edge #1", &AnnotationStep::Reverse)
        .unwrap();
    assert_eq!(back.commit, committed(id, 1, true, false));
    assert_eq!(version_count(&state, id), before + 2);
    assert_eq!(version_label(&state, id), "Reversed edge #1");
    assert_eq!(stored(&state, id), edges());
    assert!(!state.annotation_uncommitted(id, "edge #1"));

    let label = AnnotationStep::SetLabel("lintel".into());
    let next = state.step_bench_annotation(id, "edge #1", &label).unwrap();
    assert_eq!(next.commit, committed(id, 1, true, true));
    assert_eq!(stored_labels(&state, id), ["ridge", "lintel", "eave"]);
}

// ---- Auto-Commit -----------------------------------------------------------

/// A new edge started while a camera model proposal is open is refused its
/// commit in the proposal's sentence, not for its one vertex.
#[test]
fn a_start_under_a_proposal_gives_the_proposals_sentence() {
    use crate::camera_model_proposal::PROPOSAL_OPEN_HINT;
    let (mut state, id) = edged_state();
    state
        .open_camera_model_proposal(crate::scene::CameraRef::new(id, 0), None)
        .expect("opens");
    state.settle_camera_model_proposal_job();
    let started = state
        .start_edge(ImageRef::new(id, 2), [14.6, 20.2], [1.0, 0.0], LEFT)
        .unwrap();
    assert_eq!(
        started.commit,
        AutoCommit::Refused(PROPOSAL_OPEN_HINT.to_string())
    );
}

/// The outcome of a step whose commit named row `index`.
fn committed(
    id: ReconId,
    index: usize,
    replaced: bool,
    changed: bool,
) -> AutoCommit<AnnotationCommitted> {
    AutoCommit::Committed(AnnotationCommitted {
        annotation: AnnotationRef::edge(id, index),
        replaced,
        changed,
    })
}

/// The label of the version `id` stands at.
fn version_label(state: &AppState, id: ReconId) -> String {
    let node = state.node(id).unwrap();
    node.history.current_version().label.clone()
}

/// The row the item `label` would be stored as.
fn as_row(item: &EditableAnnotation) -> EdgeAnnotationRow {
    EdgeAnnotationRow {
        vertices: item
            .as_edge()
            .unwrap()
            .vertices
            .iter()
            .map(|v| sfmtool_core::EdgeVertex {
                image: v.image,
                xy: v.pixel.map(|c| c as f32),
                tangent_xy: v.tangent,
                surface_left: v.sides.left,
                surface_right: v.sides.right,
            })
            .collect(),
        label: item.label.clone(),
    }
}

/// With Auto-Commit ticked, a step of each kind and its commit are one
/// version labelled with both, with one `Edit` row: the stored row holds what
/// the item does, the node is dirty and the row is selected. One undo takes
/// back the item and the row together, and a redo puts both back.
#[test]
fn with_auto_commit_each_annotation_step_and_its_commit_are_one_version() {
    use crate::action_log::Kind;
    let (mut state, id) = edged_state();
    assert!(state.measurement_auto_commit, "ticked at launch");
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    assert!(!state.node(id).unwrap().history.is_dirty());
    // The item and the stored rows at each version, from the put on.
    let shown = |state: &AppState| (as_row(&item(state, id, "edge #0")), stored(state, id));
    let mut passed = vec![shown(&state)];
    for step in every_step() {
        let before = version_count(&state, id);
        let edits = |state: &AppState| {
            let entries = state.action_log.entries();
            entries.filter(|e| e.kind == Kind::Edit).count()
        };
        let edits_before = edits(&state);
        state.selected_measurement_or_annotation = None;
        let done = state.step_bench_annotation(id, "edge #0", &step).unwrap();
        assert_eq!(done.commit, committed(id, 0, true, true), "{step:?}");
        assert_eq!(version_count(&state, id), before + 1, "{step:?}");
        assert_eq!(edits(&state), edits_before + 1, "{step:?}");
        let label = version_label(&state, id);
        let (text, commit) = label.split_once(" and committed ").expect("both");
        assert!(text.contains("edge #0"), "{label}");
        assert_eq!(commit, "edge #0 in edged");
        let (held, rows) = shown(&state);
        assert_eq!(rows[0], held, "{step:?}");
        assert_ne!(rows[0], passed.last().unwrap().1[0], "{step:?}");
        assert_eq!(rows[1..], edges()[1..], "{step:?}");
        assert!(state.node(id).unwrap().history.is_dirty());
        assert_eq!(
            state.selected_annotation(),
            Some(AnnotationRef::edge(id, 0))
        );
        assert_eq!(state.focused_item_label(id), Some("edge #0"));
        assert!(!state.annotation_uncommitted(id, "edge #0"));
        passed.push((held, rows));
    }
    assert_eq!(
        version_label(&state, id),
        "Set the label of edge #0 to \"rim\" and committed edge #0 in edged"
    );
    for expected in passed.iter().rev().skip(1) {
        state.undo(id).unwrap();
        assert_eq!(&shown(&state), expected);
    }
    assert!(!state.node(id).unwrap().history.is_dirty());
    for expected in &passed[1..] {
        state.redo(id).unwrap();
        assert_eq!(&shown(&state), expected);
    }

    // The label it holds already: no version, and no commit asked.
    let before = version_count(&state, id);
    let same = AnnotationStep::SetLabel("rim".to_string());
    let done = state.step_bench_annotation(id, "edge #0", &same).unwrap();
    assert!(!done.changed);
    assert_eq!(done.commit, AutoCommit::NotAsked);
    assert_eq!(version_count(&state, id), before);
}

/// A vertex at the end of an edge, at `x` of image `image`.
fn add_at_end(image: u32, x: f64) -> AnnotationStep {
    AnnotationStep::AddVertex {
        vertex: None,
        image,
        pixel: [x, 20.0],
        tangent: Some([1.0, 0.0]),
        sides: None,
    }
}

/// With Auto-Commit ticked, the step that adds a new edge's second vertex is
/// the first one committed, and appends the row; the next replaces it. An undo
/// of the append leaves the item with its first vertex and no row.
#[test]
fn with_auto_commit_a_new_edges_second_vertex_appends_its_row() {
    let (mut state, id) = edged_state();
    let label = state
        .start_edge(ImageRef::new(id, 2), [14.0, 20.0], [1.0, 0.0], LEFT)
        .unwrap()
        .label;
    // A step on the one vertex stays on the bench as the start did.
    let sides = AnnotationStep::SetSides(EdgeSides::BOTH);
    let step = state.step_bench_annotation(id, &label, &sides).unwrap();
    assert_eq!(step.commit, AutoCommit::Refused(one_vertex(&label)));
    assert_eq!(stored(&state, id), edges());
    assert!(!state.node(id).unwrap().history.is_dirty());

    let before = version_count(&state, id);
    let second = state
        .step_bench_annotation(id, &label, &add_at_end(2, 40.0))
        .unwrap();
    assert_eq!(second.commit, committed(id, 3, false, true));
    assert_eq!(version_count(&state, id), before + 1);
    assert_eq!(
        version_label(&state, id),
        format!(
            "Added vertex 1 of {label} at image_002.jpg (40.0, 20.0) and added edge #3 in edged"
        )
    );
    assert_eq!(stored(&state, id)[3], as_row(&item(&state, id, &label)));
    assert_eq!(origin_row(&state, id, &label), Some(3));
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 3))
    );
    let third = state
        .step_bench_annotation(id, &label, &add_at_end(3, 50.0))
        .unwrap();
    assert_eq!(third.commit, committed(id, 3, true, true));
    assert_eq!(stored(&state, id).len(), 4);

    state.undo(id).unwrap();
    state.undo(id).unwrap();
    assert_eq!(item_images(&state, id, &label), [2]);
    assert_eq!(origin_row(&state, id, &label), None);
    assert_eq!(stored(&state, id), edges());
}

/// With Auto-Commit ticked, removing one of a stored edge's two vertices
/// stands on the bench alone, the row keeping both, and the next vertex added
/// is committed onto that row.
#[test]
fn with_auto_commit_an_edge_cut_to_one_vertex_keeps_its_row() {
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    let cut = AnnotationStep::RemoveVertex { vertex: 0 };
    let done = state.step_bench_annotation(id, "edge #1", &cut).unwrap();
    assert_eq!(done.commit, AutoCommit::Refused(one_vertex("edge #1")));
    assert_eq!(item_images(&state, id, "edge #1"), [2]);
    assert_eq!(stored(&state, id), edges());
    assert_eq!(origin_row(&state, id, "edge #1"), Some(1));
    let done = state
        .step_bench_annotation(id, "edge #1", &add_at_end(5, 50.0))
        .unwrap();
    assert_eq!(done.commit, committed(id, 1, true, true));
    assert_eq!(stored(&state, id)[1], as_row(&item(&state, id, "edge #1")));
    assert_eq!(stored(&state, id).len(), 3);
}

/// With Auto-Commit ticked, a step follows the item's row where a delete has
/// moved it, and adds the row back where a delete has taken it, as a
/// measurement's step does; discarding the item then leaves that row.
#[test]
fn with_auto_commit_a_step_follows_its_row_and_adds_a_deleted_one_back() {
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    state.delete_annotation(AnnotationRef::edge(id, 0)).unwrap();
    let label = |to: &str| AnnotationStep::SetLabel(to.into());
    let done = state
        .step_bench_annotation(id, "edge #1", &label("lintel"))
        .unwrap();
    assert_eq!(done.commit, committed(id, 0, true, true));
    assert_eq!(stored_labels(&state, id), ["lintel", "eave"]);

    state.delete_annotation(AnnotationRef::edge(id, 0)).unwrap();
    assert_eq!(stored_labels(&state, id), ["eave"]);
    assert_eq!(state.selected_annotation(), None);
    assert!(state.annotation_uncommitted(id, "edge #1"));
    let done = state
        .step_bench_annotation(id, "edge #1", &label("rim"))
        .unwrap();
    assert_eq!(done.commit, committed(id, 1, false, true));
    assert_eq!(stored_labels(&state, id), ["eave", "rim"]);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    state.discard_bench_item(id, "edge #1").unwrap();
    assert!(state.bench(id).unwrap().is_empty());
    assert_eq!(stored_labels(&state, id), ["eave", "rim"]);
}

/// Ticking Auto-Commit commits what the focused annotation item holds
/// uncommitted, as *Commit* would, in a version of its own, and no other item;
/// clearing it commits nothing, and neither does a tick over an item its row holds or over
/// an edge of one vertex.
#[test]
fn ticking_auto_commit_commits_the_focused_edge() {
    let (mut state, id) = edged_state();
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 1))
        .unwrap();
    assert_eq!(state.set_measurement_auto_commit(false), None);
    // Another item that holds what its row does not, which is not focused.
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    let other = AnnotationStep::SetLabel("hip".into());
    state.step_bench_annotation(id, "edge #0", &other).unwrap();
    state.focus_bench_item(id, "edge #1").unwrap();
    let label = AnnotationStep::SetLabel("lintel".into());
    state.step_bench_annotation(id, "edge #1", &label).unwrap();
    assert_eq!(stored(&state, id), edges());
    let before = version_count(&state, id);
    assert_eq!(
        state.set_measurement_auto_commit(true),
        Some(Ok(FocusedCommitted::Annotation(AnnotationCommitted {
            annotation: AnnotationRef::edge(id, 1),
            replaced: true,
            changed: true,
        })))
    );
    assert_eq!(version_count(&state, id), before + 1);
    assert_eq!(version_label(&state, id), "Committed edge #1 in edged");
    assert_eq!(stored_labels(&state, id), ["ridge", "lintel", "eave"]);
    assert!(state.annotation_uncommitted(id, "edge #0"));

    state.set_measurement_auto_commit(false);
    let before = version_count(&state, id);
    assert_eq!(state.set_measurement_auto_commit(true), None);
    state.set_measurement_auto_commit(false);
    state
        .start_edge(ImageRef::new(id, 2), [14.0, 20.0], [1.0, 0.0], LEFT)
        .unwrap();
    assert_eq!(state.set_measurement_auto_commit(true), None);
    // The start is the one version since.
    assert_eq!(version_count(&state, id), before + 1);
    assert_eq!(stored(&state, id).len(), 3);
}
