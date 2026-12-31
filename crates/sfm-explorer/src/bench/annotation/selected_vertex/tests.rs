// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The selected vertex: its clicks, and that it keeps naming the same vertex,
//! told apart by its pixel, across the focused edge item's steps, undo and redo
//! and the delete of an image, and that another annotation or image and
//! `clear_selection` clear it. Then the same rules for a stored annotation and
//! for a distance: the vertex goes from a stored annotation to its item and
//! back, and a distance's endpoint keeps its index. Then the versions that carry
//! several steps, or do not say which vertex it is. An image sort's test in
//! `bench/annotation/tests.rs` checks that the sort keeps it.

use sfmtool_core::bench::EdgeSides;

use super::*;
use crate::annotations::distance::DistanceRef;
use crate::annotations::edge::fixture::{editable_edged_state, measured_and_edged_state};
use crate::annotations::EdgeRef;
use crate::bench::annotation::distance::EndpointMove;
use crate::bench::annotation::tests::Edit;

/// Edge 2 of the fixture on the bench, `eave`: vertices at `x` 15 and 16 of
/// image 0 and 17 of image 2, each at `y = 20`.
const EAVE: &str = "edge #2";

fn state_with_the_eave(selected: usize) -> (AppState, ReconId) {
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(EdgeRef::new(id, 2)).unwrap();
    state.click_item_vertex(id, selected, Click::Select);
    assert_eq!(state.selected_item_vertex(id), Some(selected));
    (state, id)
}

/// The `x` of the selected vertex, which names it whatever its index.
fn selected_x(state: &AppState, id: ReconId) -> Option<f64> {
    let label = state.focused_edge_label(id)?;
    let item = state.bench_edge(id, label)?;
    let vertex = state.selected_item_vertex(id)?;
    Some(item.as_edge()?.vertices[vertex].pixel[0])
}

fn last_row(state: &AppState) -> String {
    state.action_log.entries().last().unwrap().text.clone()
}

fn add_at(vertex: usize) -> EdgeStep {
    EdgeStep::AddVertex {
        vertex: Some(vertex),
        image: 0,
        pixel: [40.0, 20.0],
        tangent: Some([1.0, 0.0]),
        sides: None,
    }
}

/// A click selects the vertex, its image and a reveal of its pixel, in one
/// `Selection` row and no version; a second click keeps it; a Ctrl-click on
/// it clears the vertex alone; and a vertex the edge lacks selects nothing.
#[test]
fn a_click_selects_a_vertex_and_a_ctrl_click_clears_it() {
    let (mut state, id) = state_with_the_eave(2);
    let image = ImageRef::new(id, 2);
    assert_eq!(state.selected_image, Some(image));
    let reveal = crate::image_detail::Look::Reveal {
        pixel: [17.0, 20.0],
    };
    assert_eq!(state.take_look(image), Some(reveal));
    assert_eq!(last_row(&state), "Selected vertex 2 of edge #2");
    let versions = state.node(id).unwrap().history.versions().len();
    let rows = state.action_log.entries().count();
    state.click_item_vertex(id, 2, Click::Select);
    assert_eq!(state.selected_item_vertex(id), Some(2));
    assert_eq!(state.action_log.entries().count(), rows, "a second row");
    state.click_item_vertex(id, 3, Click::Select);
    assert_eq!(state.selected_item_vertex(id), Some(2));
    state.click_item_vertex(id, 2, Click::Toggle);
    assert_eq!(state.selected_item_vertex(id), None);
    assert_eq!(last_row(&state), "Deselected vertex");
    assert_eq!(state.selected_image, Some(image));
    assert_eq!(state.focused_edge_label(id), Some(EAVE));
    assert_eq!(state.node(id).unwrap().history.versions().len(), versions);
}

/// Each step, its undo and its redo keep the selection on the vertex it was
/// on, with Auto-Commit ticked and clear; the removal of that vertex clears
/// it, and so its undo selects nothing.
#[test]
fn the_selected_vertex_follows_the_steps_and_their_undo_and_redo() {
    let left = EdgeSides {
        left: true,
        right: false,
    };
    let steps = [
        (Edit::Step(add_at(1)), Some(2)),
        (Edit::Step(add_at(2)), Some(1)),
        (Edit::Step(EdgeStep::RemoveVertex { vertex: 0 }), Some(0)),
        (Edit::Step(EdgeStep::RemoveVertex { vertex: 2 }), Some(1)),
        (Edit::Step(EdgeStep::RemoveVertex { vertex: 1 }), None),
        (Edit::Step(EdgeStep::Reverse), Some(1)),
        (Edit::Step(EdgeStep::SetSides(left)), Some(1)),
        (Edit::Label("rim"), Some(1)),
    ];
    for auto_commit in [true, false] {
        for (step, index) in &steps {
            let (mut state, id) = state_with_the_eave(1);
            state.set_annotation_auto_commit(auto_commit);
            step.make(&mut state, id, EAVE).unwrap();
            assert_eq!(state.selected_item_vertex(id), *index, "{step:?}");
            let x = index.map(|_| 16.0);
            assert_eq!(selected_x(&state, id), x, "{step:?}");
            state.undo(id).unwrap();
            assert_eq!(selected_x(&state, id), x, "the undo of {step:?}");
            state.redo(id).unwrap();
            assert_eq!(selected_x(&state, id), x, "the redo of {step:?}");
        }
    }
    // Reversed, vertex 0 is at the other end, and back again by an undo.
    let (mut state, id) = state_with_the_eave(0);
    state.step_bench_edge(id, EAVE, &EdgeStep::Reverse).unwrap();
    assert_eq!(state.selected_item_vertex(id), Some(2));
    state.undo(id).unwrap();
    assert_eq!(state.selected_item_vertex(id), Some(0));
    // An undo of a move of the vertex itself keeps it.
    let step = EdgeStep::MoveVertex {
        vertex: 0,
        image: 0,
        pixel: [30.0, 20.0],
        tangent: None,
    };
    state.step_bench_edge(id, EAVE, &step).unwrap();
    assert_eq!(selected_x(&state, id), Some(30.0));
    state.undo(id).unwrap();
    assert_eq!(selected_x(&state, id), Some(15.0));
}

/// A vertex an undo takes off the edge is deselected; and a jump over several
/// versions keeps the selection only where the edge has the same vertices.
#[test]
fn a_vertex_the_version_does_not_hold_is_deselected() {
    let (mut state, id) = state_with_the_eave(1);
    state.step_bench_edge(id, EAVE, &add_at(3)).unwrap();
    state.click_item_vertex(id, 3, Click::Select);
    state.undo(id).unwrap();
    assert_eq!(state.selected_item_vertex(id), None);

    let (mut state, id) = state_with_the_eave(1);
    let start = state.node(id).unwrap().history.current_version().serial;
    for _ in 0..2 {
        state.step_bench_edge(id, EAVE, &EdgeStep::Reverse).unwrap();
    }
    state.jump_to_version(id, start).unwrap();
    assert_eq!(selected_x(&state, id), Some(16.0), "the same vertices");
    let moved = EdgeStep::MoveVertex {
        vertex: 0,
        image: 2,
        pixel: [30.0, 20.0],
        tangent: None,
    };
    for step in [EdgeStep::Reverse, moved] {
        state.step_bench_edge(id, EAVE, &step).unwrap();
    }
    state.jump_to_version(id, start).unwrap();
    assert_eq!(state.selected_item_vertex(id), None, "other vertices");
}

/// Deleting an image moves the selection down past the vertices in it, and
/// clears it with its own vertex. The undo puts vertices back before the
/// selected one, whose image is renumbered too, so it is not followed. A
/// rename of the item keeps it.
#[test]
fn the_selected_vertex_follows_an_image_delete_and_a_rename() {
    let (mut state, id) = state_with_the_eave(2);
    state.rename_bench_item(id, EAVE, "rim").unwrap();
    assert_eq!(state.selected_item_vertex(id), Some(2));
    state.delete_image(ImageRef::new(id, 0)).unwrap();
    assert_eq!(state.selected_item_vertex(id), Some(0));
    assert_eq!(selected_x(&state, id), Some(17.0));
    state.undo(id).unwrap();
    assert_eq!(state.selected_item_vertex(id), None, "the undo");

    let (mut state, id) = state_with_the_eave(1);
    state.delete_image(ImageRef::new(id, 2)).unwrap();
    assert_eq!(selected_x(&state, id), Some(16.0));
    state.undo(id).unwrap();
    assert_eq!(selected_x(&state, id), Some(16.0));
    state.delete_image(ImageRef::new(id, 0)).unwrap();
    assert_eq!(state.selected_item_vertex(id), None);
}

/// A vertex that an image delete moves to another photograph stays selected,
/// on the stored edge and on the item, and through the undo and the redo. The
/// item and the row get the same vertices, the delete's row counts both, and the
/// undo puts back the ones there were. A vertex no other photograph sees goes.
#[test]
fn a_vertex_moved_by_an_image_delete_is_followed() {
    use crate::annotations::distance::fixture::{measured_reconstruction, project, POINTS};
    use nalgebra::Vector3;
    use sfmtool_core::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex};

    // A line up the object through the patch of point 0, which is on its left.
    let mut recon = measured_reconstruction(Some("m"));
    let on_line = |image: u32, y: f64| {
        let at = Vector3::from(POINTS[0]) + Vector3::new(0.1, y, 0.0);
        let [x0, y0] = project(&recon, image as usize, at, 1.0);
        let up = at + Vector3::new(0.0, 0.01, 0.0);
        let [x1, y1] = project(&recon, image as usize, up, 1.0);
        let (dx, dy) = (f64::from(x1 - x0), f64::from(y1 - y0));
        let left = project(
            &recon,
            image as usize,
            at - Vector3::new(0.1, 0.0, 0.0),
            1.0,
        );
        let right = dx * f64::from(left[1] - y0) - dy * f64::from(left[0] - x0) > 0.0;
        EdgeVertex {
            image,
            xy: [x0, y0],
            tangent_xy: [dx, dy].map(|c| (c / dx.hypot(dy)) as f32),
            surface_left: !right,
            surface_right: right,
        }
    };
    let bare = EdgeVertex {
        xy: crate::annotations::distance::fixture::BARE_PIXEL,
        ..on_line(0, 0.0)
    };
    let line = vec![on_line(1, -0.1), on_line(0, 0.05), on_line(1, 0.1)];
    let expected = on_line(1, 0.05);
    let with_bare = [&line[..], &[bare]].concat();
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&[
        EdgeAnnotationRow {
            vertices: line.clone(),
            label: "seam".into(),
        },
        EdgeAnnotationRow {
            vertices: with_bare,
            label: "longer".into(),
        },
    ]));
    let mut state = AppState::new();
    let node = crate::scene::SceneNode::from_path(std::path::Path::new("seam.sfmr"), recon);
    let id = state.append_node(node);
    let stored = |state: &AppState, row: usize| {
        let edges = state.scene[0].recon().annotations().edge.clone();
        edges.unwrap().rows()[row].vertices.clone()
    };
    let is_moved = |v: &EdgeVertex| {
        // Image 1 is image 0 of what is left.
        assert_eq!((v.image, v.surface_left), (0, expected.surface_left));
        let off = [0, 1].map(|c| (v.xy[c] - expected.xy[c]).abs());
        assert!(off[0].max(off[1]) < 0.01, "{v:?} against {expected:?}");
    };

    let seam = EdgeRef::new(id, 0);
    state.click_vertex(seam, 1, Click::Select);
    state.delete_image(ImageRef::new(id, 0)).unwrap();
    is_moved(&stored(&state, 0)[1]);
    assert_eq!(stored(&state, 1).len(), 3);
    let row = state.action_log.entries().last().unwrap().text.clone();
    assert!(
        row.contains("; edges: 2 of 7 vertices moved to other images, 1 dropped (v"),
        "{row}"
    );
    assert_eq!(state.selected_annotation_vertex(), Some(1));
    state.undo(id).unwrap();
    assert_eq!(stored(&state, 0), line);
    assert_eq!(state.selected_annotation_vertex(), Some(1), "the undo");
    state.redo(id).unwrap();
    assert_eq!(state.selected_annotation_vertex(), Some(1), "the redo");
    state.undo(id).unwrap();

    // On the bench, the longer one loses its last vertex.
    for row in [0, 1] {
        state
            .put_annotation_on_bench(EdgeRef::new(id, row))
            .unwrap();
    }
    state.click_item_vertex(id, 1, Click::Select);
    state.delete_image(ImageRef::new(id, 0)).unwrap();
    assert_eq!(state.selected_item_vertex(id), Some(1));
    for (row, label) in [(0, "edge #0"), (1, "edge #1")] {
        let item = state.bench_edge(id, label).unwrap();
        let item: Vec<EdgeVertex> = item
            .as_edge()
            .unwrap()
            .vertices
            .iter()
            .map(EdgeVertex::from)
            .collect();
        assert_eq!(item, stored(&state, row), "{label}");
    }
    let row = state.action_log.entries().last().unwrap().text.clone();
    assert!(
        row.contains(", 1 dropped; on the bench: 2 moved, 1 removed (v"),
        "{row}"
    );
    state.undo(id).unwrap();
    let item = state.bench_edge(id, "edge #0").unwrap();
    assert_eq!(
        EdgeVertex::from(&item.as_edge().unwrap().vertices[1]),
        line[1]
    );
}

/// A distance's endpoint that an image delete moves to another photograph stays
/// selected, on the stored distance and on the item, and through the undo and the
/// redo. The item and the row get the same endpoints, the delete's row counts both,
/// and the undo puts back the ones there were. An item's endpoint that no other
/// photograph shows is cleared.
#[test]
fn an_endpoint_moved_by_an_image_delete_is_followed() {
    use crate::annotations::distance::fixture::{measured_reconstruction, measured_state};
    use sfmtool_core::{DistanceAnnotationRow, DistanceEndpoint};

    let given = measured_reconstruction(Some("m"));
    let given = given.annotations().distance.as_ref().unwrap().rows();
    // Endpoint A of measurement 4 is where its place is in image 1.
    let expected = given[4].endpoints[0].unwrap();
    let (mut state, id) = measured_state(Some("m"));
    let stored = |state: &AppState| -> Vec<DistanceAnnotationRow> {
        let recon = state.scene[0].recon();
        recon.annotations().distance.as_ref().unwrap().rows()
    };
    let is_moved = |end: Option<DistanceEndpoint>| {
        let end = end.unwrap();
        // Image 1 is image 0 of what is left.
        assert_eq!(end.image, 0);
        let off = [0, 1].map(|c| (end.xy[c] - expected.xy[c]).abs());
        assert!(off[0].max(off[1]) < 0.01, "{end:?} against {expected:?}");
    };

    // Measurement 2's other endpoint is on no patch, so it goes.
    let first = DistanceRef::new(id, 0);
    state.click_vertex(first, 0, Click::Select);
    state.delete_image(ImageRef::new(id, 0)).unwrap();
    assert_eq!(stored(&state).len(), 4);
    is_moved(stored(&state)[0].endpoints[0]);
    let text = "from measured; distances: 6 endpoints moved to other images, \
                1 of 5 distances dropped";
    let row = last_row(&state);
    assert!(row.contains(&format!("{text} (v")), "{row}");
    assert_eq!(state.selected_annotation, Some(first.into()));
    assert_eq!(state.selected_annotation_vertex(), Some(0));
    state.undo(id).unwrap();
    assert_eq!(stored(&state), given);
    assert_eq!(state.selected_annotation_vertex(), Some(0), "the undo");
    state.redo(id).unwrap();
    assert_eq!(state.selected_annotation_vertex(), Some(0), "the redo");
    state.undo(id).unwrap();

    for row in [2, 0] {
        let distance = DistanceRef::new(id, row);
        state.put_annotation_on_bench(distance).unwrap();
    }
    let labels = ["distance #0", "distance #2"];
    let items = |state: &AppState| labels.map(|l| (**state.bench_distance(id, l).unwrap()).clone());
    let before = items(&state);
    state.click_item_vertex(id, 0, Click::Select);
    state.delete_image(ImageRef::new(id, 0)).unwrap();
    assert_eq!(state.selected_item_vertex(id), Some(0));
    let after = items(&state).map(|item| item.as_distance().unwrap().endpoints);
    let row = stored(&state).remove(0).endpoints;
    let as_stored = |end: sfmtool_core::bench::MeasurementEndpoint| DistanceEndpoint {
        image: end.image,
        xy: end.pixel.map(|c| c as f32),
    };
    assert_eq!(after[0].map(|end| end.map(as_stored)), row);
    assert!(after[1][0].is_some() && after[1][1].is_none());
    let row = last_row(&state);
    let bench = "; on the bench: 3 moved; cleared 1 bench measurement endpoint in it (v";
    assert!(row.contains(&format!("{text}{bench}")), "{row}");
    state.undo(id).unwrap();
    assert_eq!(items(&state), before);
    assert_eq!(state.selected_item_vertex(id), Some(0), "the undo");
}

/// A distance item that an image delete discards leaves no endpoint selected on the
/// stored distance it came from, which has other endpoints than the item had.
#[test]
fn a_distance_item_discarded_by_an_image_delete_leaves_no_endpoint_selected() {
    use crate::annotations::distance::fixture::{measured_state, BARE_PIXEL};
    let (mut state, id) = measured_state(Some("m"));
    state.set_annotation_auto_commit(false);
    let paw = DistanceRef::new(id, 4);
    let bare = BARE_PIXEL.map(f64::from);
    state.put_annotation_on_bench(paw).unwrap();
    for side in EndpointSide::BOTH {
        state
            .set_bench_distance_endpoint(id, "distance #4", side, 1, bare, EndpointMove::Set)
            .unwrap();
    }
    state.click_item_vertex(id, 1, Click::Select);
    state.delete_image(ImageRef::new(id, 1)).unwrap();
    assert!(state.bench(id).unwrap().is_empty());
    assert_eq!(
        state.selected_distance(),
        Some(paw),
        "the row is still selected, with both its endpoints in image 0"
    );
    assert_eq!(state.selected_annotation_vertex(), None);
}

/// An item that an image delete discards leaves no vertex selected on the stored
/// edge it came from, where that has other vertices than the item had.
#[test]
fn an_item_discarded_by_an_image_delete_leaves_no_vertex_selected() {
    let (mut state, id) = editable_edged_state();
    state.set_annotation_auto_commit(false);
    let eave = EdgeRef::new(id, 2);
    state.put_annotation_on_bench(eave).unwrap();
    for _ in 0..2 {
        let step = EdgeStep::RemoveVertex { vertex: 0 };
        state.step_bench_edge(id, "edge #2", &step).unwrap();
    }
    state.click_item_vertex(id, 0, Click::Select);
    assert_eq!(selected_x(&state, id), Some(17.0), "test setup");
    state.delete_image(ImageRef::new(id, 2)).unwrap();
    assert!(state.bench(id).unwrap().is_empty());
    assert!(
        state.selected_edge().is_some(),
        "the row is still selected, with its two vertices in image 0"
    );
    assert_eq!(state.selected_annotation_vertex(), None);
}

/// Another image, another focused item, `clear_selection` and a closed node
/// each clear it; a step on an item that is not focused leaves it, and an
/// unfocus leaves it on the stored edge the item came from.
#[test]
fn another_image_and_another_focus_clear_the_selected_vertex() {
    let (mut state, id) = state_with_the_eave(1);
    state.select_image(Some(ImageRef::new(id, 0)));
    assert_eq!(state.selected_item_vertex(id), Some(1), "its own image");
    state.select_image(Some(ImageRef::new(id, 2)));
    assert_eq!(state.selected_vertex, None);

    let (mut state, id) = state_with_the_eave(1);
    state.put_annotation_on_bench(EdgeRef::new(id, 0)).unwrap();
    assert_eq!(state.selected_vertex, None);
    state.click_item_vertex(id, 1, Click::Select);
    state.set_annotation_auto_commit(false);
    state
        .step_bench_edge(id, EAVE, &EdgeStep::RemoveVertex { vertex: 0 })
        .unwrap();
    assert_eq!(
        state.selected_item_vertex(id),
        Some(1),
        "another item's step"
    );
    state.unfocus_bench_item();
    assert_eq!(state.selected_item_vertex(id), None);
    assert_eq!(state.selected_annotation_vertex(), Some(1));
    assert_eq!(state.selected_edge(), Some(EdgeRef::new(id, 0)));

    let (mut state, id) = state_with_the_eave(1);
    state.clear_selection();
    assert_eq!(state.selected_vertex, None);
    assert_eq!(state.focused_edge_label(id), Some(EAVE));

    let (mut state, id) = state_with_the_eave(1);
    state.close_node(id).unwrap();
    assert_eq!(state.selected_vertex, None);
}

/// An annotation of each kind that [`measured_and_edged_state`] stores, with a
/// vertex both its row and its item have, and that vertex's image.
fn one_of_each(id: ReconId) -> [(AnnotationRef, usize, usize); 2] {
    [
        (EdgeRef::new(id, 1).into(), 1, 2),
        (DistanceRef::new(id, 4).into(), 0, 1),
    ]
}

/// Put `annotation` on the bench and focus its item.
fn edit(state: &mut AppState, annotation: AnnotationRef) {
    match annotation {
        AnnotationRef::Distance(measurement) => {
            state.put_annotation_on_bench(measurement).unwrap();
        }
        AnnotationRef::Edge(edge) => {
            state.put_annotation_on_bench(edge).unwrap();
        }
    }
}

/// With nothing on the bench, a click on a stored annotation's vertex selects
/// the annotation, the vertex and its image, and a Ctrl-click on it clears the
/// vertex alone, for a distance as for an edge.
#[test]
fn a_stored_annotations_vertex_is_selected_without_an_item() {
    let (mut state, id) = measured_and_edged_state();
    for (annotation, vertex, image) in one_of_each(id) {
        state.click_vertex(annotation, vertex, Click::Select);
        assert_eq!(state.selected_annotation, Some(annotation));
        assert_eq!(state.selected_annotation_vertex(), Some(vertex));
        assert_eq!(state.selected_image, Some(ImageRef::new(id, image)));
        assert_eq!(state.focused_item, None);
        state.click_vertex(annotation, vertex, Click::Toggle);
        assert_eq!(state.selected_annotation_vertex(), None, "{annotation:?}");
        assert_eq!(state.selected_annotation, Some(annotation));
        assert_eq!(state.selected_image, Some(ImageRef::new(id, image)));
    }
    // Another annotation, of the other kind, clears the vertex.
    let [(edge, vertex, _), (distance, ..)] = one_of_each(id);
    state.click_vertex(edge, vertex, Click::Select);
    state.select_annotation(distance);
    assert_eq!(state.selected_annotation_vertex(), None);
}

/// Ticking *Edit*, clearing it and discarding the item each leave the same
/// vertex selected, since the row and the item hold the same vertices.
#[test]
fn the_selected_vertex_goes_to_the_item_and_back() {
    let (mut state, id) = measured_and_edged_state();
    for (annotation, vertex, _) in one_of_each(id) {
        state.click_vertex(annotation, vertex, Click::Select);
        edit(&mut state, annotation);
        assert_eq!(state.selected_item_vertex(id), Some(vertex));
        state.unfocus_bench_item();
        assert_eq!(state.selected_item_vertex(id), None);
        assert_eq!(state.selected_annotation_vertex(), Some(vertex));
        edit(&mut state, annotation);
        let label = state.focused_item_label(id).unwrap().to_string();
        state.discard_bench_item(id, &label).unwrap();
        assert_eq!(state.selected_annotation, Some(annotation));
        assert_eq!(state.selected_annotation_vertex(), Some(vertex));
    }
}

/// An item whose edge no longer has its row's vertices takes the selection
/// with it: unfocused, the row's vertex at that index is another one.
#[test]
fn an_edited_items_vertex_is_not_the_rows() {
    let (mut state, id) = state_with_the_eave(1);
    state.set_annotation_auto_commit(false);
    state.step_bench_edge(id, EAVE, &EdgeStep::Reverse).unwrap();
    assert_eq!(state.selected_item_vertex(id), Some(1));
    state.unfocus_bench_item();
    assert_eq!(state.selected_edge(), Some(EdgeRef::new(id, 2)));
    assert_eq!(state.selected_annotation_vertex(), None);
}

/// A stored edge's vertex follows an image delete, the undo of a committed
/// step and its redo with no item focused, as an item's does.
#[test]
fn a_stored_edges_vertex_follows_the_versions() {
    let (mut state, id) = measured_and_edged_state();
    let ridge = EdgeRef::new(id, 0);
    state.put_annotation_on_bench(ridge).unwrap();
    state
        .step_bench_edge(id, "edge #0", &EdgeStep::Reverse)
        .unwrap();
    state.discard_bench_item(id, "edge #0").unwrap();
    state.click_vertex(ridge, 0, Click::Select);
    state.undo(id).unwrap();
    assert_eq!(state.selected_annotation_vertex(), Some(0), "the discard's");
    state.undo(id).unwrap();
    assert_eq!(
        state.selected_annotation_vertex(),
        Some(2),
        "the reversal's"
    );
    state.redo(id).unwrap();
    assert_eq!(state.selected_annotation_vertex(), Some(0));

    let (mut state, id) = measured_and_edged_state();
    state.click_vertex(EdgeRef::new(id, 0), 2, Click::Select);
    state.delete_image(ImageRef::new(id, 0)).unwrap();
    assert_eq!(state.selected_annotation_vertex(), Some(1));
    state.delete_image(ImageRef::new(id, 1)).unwrap();
    assert_eq!(state.selected_annotation, None, "one vertex was left");
    assert_eq!(state.selected_annotation_vertex(), None);
}

/// A distance item's endpoint is its vertex: one with no place can be
/// selected, and it stays through the commit that gives the item a row, the
/// undo of it, and the Ctrl-click that deselects the row.
#[test]
fn a_distance_items_endpoint_is_kept_through_its_commit() {
    let (mut state, id) = measured_and_edged_state();
    state.set_annotation_auto_commit(false);
    let started = state
        .start_measurement(ImageRef::new(id, 0), [100.0, 50.0])
        .unwrap();
    assert_eq!(state.selected_annotation, None, "test setup: no origin");
    let image = state.selected_image;
    state.select_item_vertex(id, 1);
    assert_eq!(state.selected_item_vertex(id), Some(1), "it has no place");
    assert_eq!(state.selected_image, image);

    state.commit_bench_annotation(id, &started.label).unwrap();
    let row = state
        .selected_annotation
        .expect("the row it was written to");
    assert_eq!(state.selected_item_vertex(id), Some(1), "the commit");
    state.click_annotation(row, Click::Toggle);
    assert_eq!(state.selected_annotation, None);
    assert_eq!(state.selected_item_vertex(id), Some(1), "the Ctrl-click");
    state.undo(id).unwrap();
    assert_eq!(state.selected_item_vertex(id), Some(1), "the undo");
}

/// The eave with vertex 0 removed and one added at the end, 16, 17, 40, on the
/// bench alone, so that the item and its row have as many vertices and hold
/// other ones at each index.
fn state_with_a_shifted_eave() -> (AppState, ReconId) {
    let (mut state, id) = state_with_the_eave(1);
    state.set_annotation_auto_commit(false);
    for step in [EdgeStep::RemoveVertex { vertex: 0 }, add_at(2)] {
        state.step_bench_edge(id, EAVE, &step).unwrap();
    }
    (state, id)
}

/// The `x` of the selected vertex of the stored eave.
fn stored_x(state: &AppState, id: ReconId) -> Option<f32> {
    assert_eq!(state.focused_item, None);
    assert_eq!(state.selected_edge(), Some(EdgeRef::new(id, 2)));
    let vertex = state.selected_annotation_vertex()?;
    let rows = edge::edge_rows(state.node(id)?.edited().annotations());
    Some(rows[2].vertices[vertex].xy[0])
}

/// An undo and a redo of a commit of several steps keep the selection on the
/// stored vertex that no step changed, wherever its index went, and clear it
/// from one the other version does not hold, though the counts are equal.
#[test]
fn a_commit_of_several_steps_moves_no_selection_to_another_vertex() {
    let (mut state, id) = state_with_a_shifted_eave();
    state.commit_bench_annotation(id, EAVE).unwrap();
    state.unfocus_bench_item();
    let row = EdgeRef::new(id, 2);
    state.click_vertex(row, 0, Click::Select);
    assert_eq!(stored_x(&state, id), Some(16.0), "test setup");
    state.undo(id).unwrap();
    assert_eq!(stored_x(&state, id), Some(16.0), "the undo");
    state.redo(id).unwrap();
    assert_eq!(stored_x(&state, id), Some(16.0), "the redo");
    state.click_vertex(row, 2, Click::Select);
    assert_eq!(stored_x(&state, id), Some(40.0), "test setup");
    state.undo(id).unwrap();
    assert_eq!(stored_x(&state, id), None, "the added vertex");
}

/// The same for an auto-committed step on an unfocused item that already held
/// steps of its own: the version it makes carries those too.
#[test]
fn an_auto_commit_of_earlier_steps_moves_no_selection_to_another_vertex() {
    let (mut state, id) = state_with_a_shifted_eave();
    state.unfocus_bench_item();
    state.set_annotation_auto_commit(true);
    let moved = EdgeStep::MoveVertex {
        vertex: 2,
        image: 0,
        pixel: [50.0, 20.0],
        tangent: None,
    };
    state.step_bench_edge(id, EAVE, &moved).unwrap();
    let row = EdgeRef::new(id, 2);
    for (vertex, x, undone) in [(0, 16.0, Some(16.0)), (2, 50.0, None)] {
        state.click_vertex(row, vertex, Click::Select);
        assert_eq!(stored_x(&state, id), Some(x), "test setup");
        state.undo(id).unwrap();
        assert_eq!(stored_x(&state, id), undone, "the undo, from {x}");
        state.redo(id).unwrap();
        assert_eq!(stored_x(&state, id), undone, "the redo, from {x}");
    }
}

/// A redo that takes the item off the bench does not pass its selected vertex
/// to the row's vertex at that index, which is another one.
#[test]
fn a_redone_discard_moves_no_selection_to_another_vertex() {
    let (mut state, id) = state_with_a_shifted_eave();
    state.discard_bench_item(id, EAVE).unwrap();
    state.undo(id).unwrap();
    state.focus_bench_item(id, EAVE).unwrap();
    state.click_item_vertex(id, 0, Click::Select);
    assert_eq!(selected_x(&state, id), Some(16.0), "test setup");
    state.redo(id).unwrap();
    assert_eq!(stored_x(&state, id), None);
}

/// A commit that carries a reversal keeps the selection on the turned vertex,
/// with the other steps it carries or alone.
#[test]
fn a_committed_reversal_keeps_the_selected_vertex() {
    for (steps, vertex) in [
        (vec![EdgeStep::Reverse], 2),
        (vec![EdgeStep::Reverse, add_at(1)], 3),
    ] {
        let (mut state, id) = state_with_the_eave(1);
        state.set_annotation_auto_commit(false);
        for step in &steps {
            state.step_bench_edge(id, EAVE, step).unwrap();
        }
        state.commit_bench_annotation(id, EAVE).unwrap();
        state.unfocus_bench_item();
        state.click_vertex(EdgeRef::new(id, 2), vertex, Click::Select);
        assert_eq!(stored_x(&state, id), Some(15.0), "test setup");
        state.undo(id).unwrap();
        assert_eq!(state.selected_annotation_vertex(), Some(0), "{steps:?}");
        state.redo(id).unwrap();
        assert_eq!(state.selected_annotation_vertex(), Some(vertex));
    }
}

/// Where a version does not say which vertex the selected one is, it is
/// deselected: of two equal vertices one was removed, or the vertex at its
/// place and image index is in another photograph.
#[test]
fn a_vertex_that_two_could_be_is_deselected() {
    let (mut state, id) = state_with_the_eave(1);
    for _ in 0..2 {
        state.step_bench_edge(id, EAVE, &add_at(1)).unwrap();
    }
    state.click_item_vertex(id, 1, Click::Select);
    state.undo(id).unwrap();
    assert_eq!(state.selected_item_vertex(id), None, "two equal vertices");

    let (mut state, id) = state_with_the_eave(1);
    let first = state
        .bench_edge(id, EAVE)
        .unwrap()
        .as_edge()
        .unwrap()
        .vertices[0];
    let twin = EdgeStep::AddVertex {
        vertex: None,
        image: 1,
        pixel: first.pixel,
        tangent: Some(first.tangent.map(f64::from)),
        sides: Some(first.sides),
    };
    state.step_bench_edge(id, EAVE, &twin).unwrap();
    state.delete_image(ImageRef::new(id, 0)).unwrap();
    state.click_item_vertex(id, 1, Click::Select);
    assert_eq!(selected_x(&state, id), Some(15.0), "test setup");
    state.undo(id).unwrap();
    assert_eq!(state.selected_item_vertex(id), None, "another photograph");
}
