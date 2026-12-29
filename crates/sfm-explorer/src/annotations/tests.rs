// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rows' text, the selection, and what an image delete, an image sort,
//! an undo and a redo do to the selected edge, on the fixture in
//! [`super::fixture`].

use sfmtool_core::{EdgeAnnotationRow, SfmrReconstruction};

use super::fixture::{edged_reconstruction, edged_state, edges, with_edges};
use super::*;
use crate::click::Click;
use crate::scene::{CameraRef, ImageRef, PointRef, SceneNode};
use crate::state::AppState;

/// The stored edges of node `id`, at the version it shows.
fn stored(state: &AppState, id: ReconId) -> Vec<EdgeAnnotationRow> {
    let node = crate::scene::node_by_id(&state.scene, id).unwrap();
    edge_rows(node.edited().annotations())
}

/// The last Action Log row's text.
fn last_row(state: &AppState) -> Option<String> {
    state.action_log.entries().last().map(|e| e.text.clone())
}

/// A row reads as its title, its label, and how many vertices it has in how
/// many images, each in the singular for one; the count is of every edge.
#[test]
fn the_rows_read_as_the_scene_tree_draws_them() {
    let recon = edged_reconstruction();
    let rows = edge_rows(&recon.image_set.annotations);
    let id = ReconId::next();
    let texts: Vec<String> = rows
        .iter()
        .enumerate()
        .map(|(index, row)| row_text(AnnotationRef::edge(id, index), row))
        .collect();
    assert_eq!(
        texts,
        [
            "Edge #0  ridge  3 vertices in 3 images",
            "Edge #1  sill  2 vertices in 2 images",
            "Edge #2  eave  3 vertices in 2 images",
        ]
    );
    assert_eq!(annotation_count(&recon.image_set.annotations), 3);
    assert_eq!(
        annotation_count(&SfmrReconstruction::demo(8).image_set.annotations),
        0
    );

    // A row a file cannot hold, read without a label and in the singular.
    let short = EdgeAnnotationRow {
        vertices: rows[0].vertices[..1].to_vec(),
        label: String::new(),
    };
    assert_eq!(
        row_text(AnnotationRef::edge(id, 7), &short),
        "Edge #7  1 vertex in 1 image"
    );
}

/// Selecting an edge selects its reconstruction and nothing else: the image
/// and the point stay as they were. It logs one row, selecting it again logs
/// none, and an edge the version does not hold selects nothing.
#[test]
fn selecting_an_edge_selects_nothing_else() {
    let (mut state, id) = edged_state();
    state.select_image(Some(ImageRef::new(id, 2)));
    state.select_point(PointRef::new(id, 1));
    state.select_annotation(AnnotationRef::edge(id, 1));
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 2)));
    assert_eq!(state.selected_point, Some(PointRef::new(id, 1)));
    assert_eq!(
        last_row(&state).as_deref(),
        Some("Selected edge #1 in edged")
    );
    let rows = state.action_log.entries().count();

    state.select_annotation(AnnotationRef::edge(id, 1));
    assert_eq!(state.action_log.entries().count(), rows, "a row was logged");
    state.select_annotation(AnnotationRef::edge(id, 3));
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1)),
        "an edge the version does not hold was selected"
    );
}

/// A Ctrl-click on an edge not selected selects it as a click does; a click
/// on the selected edge keeps it; a Ctrl-click on it deselects it.
#[test]
fn a_ctrl_click_on_the_selected_edge_deselects_it() {
    let (mut state, id) = edged_state();
    let edge = AnnotationRef::edge(id, 2);
    state.click_annotation(edge, Click::Toggle);
    assert_eq!(
        state.selected_annotation(),
        Some(edge),
        "a Ctrl-click selects"
    );
    state.click_annotation(edge, Click::Select);
    assert_eq!(
        state.selected_annotation(),
        Some(edge),
        "a click toggled it"
    );
    state.click_annotation(edge, Click::Toggle);
    assert_eq!(state.selected_annotation(), None);
    assert_eq!(last_row(&state).as_deref(), Some("Deselected edge"));
}

/// The selected edge is inside the selected reconstruction: selecting another
/// reconstruction, or an image, a camera or a point of one, clears it, and
/// `clear_selection` clears it where it is the only selection.
#[test]
fn the_selected_edge_stays_inside_the_selected_reconstruction() {
    type Select = fn(&mut AppState, ReconId);
    let select_other: [(&str, Select); 4] = [
        ("reconstruction", |state, other| state.select_recon(other)),
        ("image", |state, other| {
            state.select_image(Some(ImageRef::new(other, 0)))
        }),
        ("camera", |state, other| {
            state.select_camera(Some(CameraRef::new(other, 0)))
        }),
        ("point", |state, other| {
            state.select_point(PointRef::new(other, 0))
        }),
    ];
    let mut cleared_by = Vec::new();
    for (what, select) in select_other {
        let (mut state, id) = edged_state();
        let other = state.append_node(SceneNode::demo(SfmrReconstruction::demo(8)));
        state.select_annotation(AnnotationRef::edge(id, 0));
        assert_eq!(
            state.selected_annotation(),
            Some(AnnotationRef::edge(id, 0)),
            "test setup"
        );
        select(&mut state, other);
        if state.selected_annotation().is_none() {
            cleared_by.push(what);
        }
    }
    assert_eq!(cleared_by, ["reconstruction", "image", "camera", "point"]);

    let (mut state, id) = edged_state();
    state.select_annotation(AnnotationRef::edge(id, 0));
    state.clear_selection();
    assert_eq!(state.selected_annotation(), None);
    assert_eq!(last_row(&state).as_deref(), Some("Cleared selection"));
}

/// Deleting an image drops the edges left with fewer than two vertices and
/// renumbers the rest: a selection on a later row moves with its edge, one on
/// a dropped row is cleared, and one on an edge that only lost a vertex
/// stays.
#[test]
fn a_deleted_image_moves_the_selection_with_its_edge_or_clears_it() {
    // Image 1 holds a vertex of `ridge`, which keeps two, and one of the two
    // of `sill`, which is dropped, so `eave` becomes row 1.
    for (selected, after) in [(2, Some(1)), (1, None), (0, Some(0))] {
        let (mut state, id) = edged_state();
        state.select_annotation(AnnotationRef::edge(id, selected));
        state
            .delete_image(ImageRef::new(id, 1))
            .expect("the delete runs");
        assert_eq!(
            state.selected_annotation(),
            after.map(|index| AnnotationRef::edge(id, index)),
            "edge {selected}"
        );
        let labels: Vec<String> = stored(&state, id).into_iter().map(|r| r.label).collect();
        assert_eq!(labels, ["ridge", "eave"]);
    }
}

/// The row map of an image delete counts a vertex in an image past the set
/// as dropped, as the subset does, and reads columns of mismatched lengths
/// without a panic.
#[test]
fn the_row_map_of_a_delete_follows_the_subset() {
    let mut recon = edged_reconstruction();
    assert_eq!(
        edge_rows_after_deleting_image(&recon, 1),
        [Some(0), None, Some(1)]
    );
    assert_eq!(
        edge_rows_after_deleting_image(&recon, 0),
        [Some(0), Some(1), None]
    );
    // `sill`'s second vertex names an image the set does not have.
    let edge = recon.image_set.annotations.edge.as_mut().unwrap();
    edge.image_indexes[4] = 99;
    assert_eq!(
        edge_rows_after_deleting_image(&recon, 7),
        [Some(0), None, Some(1)]
    );
    // The last edge's count names more vertices than the columns hold.
    let edge = recon.image_set.annotations.edge.as_mut().unwrap();
    edge.vertex_counts[2] = 50;
    assert_eq!(
        edge_rows_after_deleting_image(&recon, 7),
        [Some(0), None, Some(1)]
    );
}

/// An undo or a redo carries the selected edge through the row map of each
/// step: it stays at its row across a step that moves no row, moves with its
/// edge across an image delete that dropped an earlier edge, and is cleared
/// where the step it crosses dropped its edge.
#[test]
fn undo_and_redo_carry_the_selected_edge_through_each_steps_row_map() {
    let (mut state, id) = edged_state();
    // Image 5 holds no vertex, so the delete drops nothing.
    state
        .delete_image(ImageRef::new(id, 5))
        .expect("the delete runs");
    state.select_annotation(AnnotationRef::edge(id, 1));
    state.undo(id).expect("an undo");
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );
    state.redo(id).expect("a redo");
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );

    // Image 1's delete drops `sill`, so `eave` is row 1 after it and row 2
    // before it.
    state
        .delete_image(ImageRef::new(id, 1))
        .expect("the delete runs");
    state.select_annotation(AnnotationRef::edge(id, 1));
    assert_eq!(stored(&state, id)[1].label, "eave", "test setup");
    state.undo(id).expect("an undo");
    assert_eq!(stored(&state, id)[2].label, "eave", "test setup");
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );
    state.redo(id).expect("a redo");
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 1))
    );

    // Selected before the redo, `sill` is row 1 of three; the redo drops it,
    // and row 1 of the two left is `eave`, which the prune alone would keep
    // selected.
    state.undo(id).expect("an undo");
    state.select_annotation(AnnotationRef::edge(id, 1));
    assert_eq!(stored(&state, id)[1].label, "sill", "test setup");
    state.redo(id).expect("a redo");
    assert_eq!(stored(&state, id)[1].label, "eave", "test setup");
    assert_eq!(state.selected_annotation(), None);
}

/// A selection on a row the version on screen does not hold is cleared by
/// the once-a-frame prune, and one on a row it holds is kept.
#[test]
fn the_prune_clears_a_selection_past_the_rows() {
    let (mut state, id) = edged_state();
    state.select_annotation(AnnotationRef::edge(id, 2));
    state.prune_annotation_selection();
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );
    state.selected_measurement_or_annotation = Some(
        crate::state::MeasurementOrAnnotationRef::Annotation(AnnotationRef::edge(id, 3)),
    );
    state.prune_annotation_selection();
    assert_eq!(state.selected_annotation(), None);
}

/// Sorting the images by name keeps every edge at its row with each vertex
/// in the same photograph at its new index, and the selected edge selected;
/// undo puts the indexes back.
#[test]
fn sorting_the_images_keeps_each_edge_at_its_row_in_its_photographs() {
    let demo = SfmrReconstruction::demo(64);
    let order: Vec<u32> = (0..demo.image_count() as u32).rev().collect();
    let reversed = demo.subset_by_image_indices(&order, false).unwrap();
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(with_edges(reversed)));
    let photographs = |state: &AppState| -> Vec<Vec<String>> {
        let node = crate::scene::node_by_id(&state.scene, id).unwrap();
        stored(state, id)
            .iter()
            .map(|row| {
                row.vertices
                    .iter()
                    .map(|v| crate::measurements::image_name(node.recon(), v.image))
                    .collect()
            })
            .collect()
    };
    let images = |state: &AppState| -> Vec<Vec<u32>> {
        stored(state, id)
            .iter()
            .map(|row| row.vertices.iter().map(|v| v.image).collect())
            .collect()
    };
    let names_before = photographs(&state);
    assert_eq!(
        names_before[0],
        ["image_007.jpg", "image_006.jpg", "image_004.jpg"],
        "test setup"
    );
    state.select_annotation(AnnotationRef::edge(id, 2));

    state.sort_images_by_name(id).expect("the sort runs");
    assert_eq!(images(&state), [vec![7, 6, 4], vec![6, 5], vec![7, 7, 5]]);
    assert_eq!(photographs(&state), names_before);
    let labels: Vec<String> = stored(&state, id).into_iter().map(|r| r.label).collect();
    assert_eq!(labels, ["ridge", "sill", "eave"]);
    let kept: Vec<_> = stored(&state, id)
        .iter()
        .map(|row| {
            row.vertices
                .iter()
                .map(|v| (v.xy, v.tangent_xy, v.surface_left, v.surface_right))
                .collect::<Vec<_>>()
        })
        .collect();
    let expected: Vec<_> = edges()
        .iter()
        .map(|row| {
            row.vertices
                .iter()
                .map(|v| (v.xy, v.tangent_xy, v.surface_left, v.surface_right))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(kept, expected);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );

    state.undo(id).expect("an undo");
    assert_eq!(images(&state), [vec![0, 1, 3], vec![1, 2], vec![0, 0, 2]]);
    assert_eq!(
        state.selected_annotation(),
        Some(AnnotationRef::edge(id, 2))
    );
}

mod one_selection;
