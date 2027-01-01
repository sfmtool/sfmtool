// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The step tools of an edge item on the fixture in
//! `crate::annotations::edge::fixture`: an edge built from nothing, committed, read
//! back, edited and committed again; each step as one bench version that an
//! undo takes back, and with Auto-Commit ticked as one version with its
//! commit; what a vertex reads under its side flags; the offered tangent, read and taken by a vertex added with none;
//! and the refusals.

use super::super::*;
use crate::annotations::edge::fixture::{cliff_state, CLIFF_APART, CLIFF_PAST, SLANTED};
use crate::annotations::EdgeRef;

/// The fixture's edges on a reconstruction with embedded patches, whose bench
/// takes every step, labelled `edged`. Its images are 1920 x 1080.
fn editable() -> (AppState, crate::scene::ReconId, Viewer3D) {
    let (state, id) = crate::annotations::edge::fixture::editable_edged_state();
    (state, id, Viewer3D::new())
}

fn version_count(state: &AppState, id: crate::scene::ReconId) -> usize {
    state.node(id).unwrap().history.versions().len()
}

/// `tool` called on the reconstruction `edged` with `arguments`.
fn step(state: &mut AppState, viewer: &mut Viewer3D, tool: &str, arguments: Value) -> Value {
    call(state, viewer, tool, on_edged(arguments))
}

fn refused_step(
    state: &mut AppState,
    viewer: &mut Viewer3D,
    tool: &str,
    arguments: Value,
) -> String {
    refused_call(state, viewer, tool, on_edged(arguments)).0
}

fn on_edged(mut arguments: Value) -> Value {
    arguments["reconstruction_label"] = json!("edged");
    arguments
}

/// What `get_annotation` gives of each vertex that a commit stores: its
/// image, pixel, tangent and two flags.
fn stored_fields(read: &Value) -> Vec<Value> {
    read["vertices"]
        .as_array()
        .expect("an array of vertices")
        .iter()
        .map(|v| {
            json!([
                v["camera_image"],
                v["pixel"],
                v["tangent"],
                v["surface_left"],
                v["surface_right"],
            ])
        })
        .collect()
}

/// With Auto-Commit cleared, an edge of three vertices in two images is built
/// over MCP from nothing, committed as a new row and read back as it was built; put on the bench
/// again, reversed, with one vertex moved and one removed, its commit
/// replaces the row with what the steps left.
#[test]
fn an_edge_is_built_committed_read_back_edited_and_committed_again() {
    let (mut state, _, mut viewer) = editable();
    let cleared = call(
        &mut state,
        &mut viewer,
        "set_annotation_auto_commit",
        json!({ "enabled": false }),
    );
    assert_eq!(cleared["committed"], Value::Null);
    let made = step(
        &mut state,
        &mut viewer,
        "create_bench_edge",
        json!({
            "camera_image": "image_002.jpg",
            "pixel": [100.0, 200.0],
            "tangent": [4.0, 3.0],
            "surface_left": true,
            "surface_right": false,
        }),
    );
    let item = made["item"].as_str().expect("the item").to_string();
    assert_eq!(item, "edge from image_002@100,200");

    // The second vertex, in the same image, takes the offered tangent (the
    // direction from the first, 30 right and 40 down) and the first's flags.
    let second = step(
        &mut state,
        &mut viewer,
        "add_bench_edge_vertex",
        json!({ "camera_image": 2, "pixel": [130.0, 240.0] }),
    );
    assert_eq!(second["changed"], true);
    assert_eq!(second["item"], item);
    assert_eq!(second["vertex_count"], 2);
    assert_eq!(second["tangent_from"], "previous_vertex");
    assert_eq!(second["vertex"]["vertex"], 1);
    assert_eq!(second["vertex"]["tangent"], json!([0.6f32, 0.8f32]));
    assert_eq!(second["vertex"]["surface_left"], true);
    assert_eq!(second["vertex"]["surface_right"], false);
    assert_eq!(
        second["label"],
        "Added vertex 1 of edge from image_002@100,200 at image_002.jpg (130.0, 240.0), its \
         tangent worked out from the vertex before it"
    );

    // The third, in another image, with its tangent and its flags given.
    let third = step(
        &mut state,
        &mut viewer,
        "add_bench_edge_vertex",
        json!({
            "camera_image": "image_005.jpg",
            "pixel": [300.0, 400.0],
            "tangent": [-6.0, 8.0],
            "surface_left": false,
            "surface_right": true,
        }),
    );
    assert_eq!(third["vertex_count"], 3);
    assert_eq!(third["tangent_from"], "argument");
    assert_eq!(third["vertex"]["camera_image"], 5);
    assert_eq!(third["vertex"]["tangent"], json!([-0.6f32, 0.8f32]));
    let labelled = step(
        &mut state,
        &mut viewer,
        "set_bench_annotation_label",
        json!({ "label": "rim" }),
    );
    assert_eq!(labelled["annotation_label"], "rim");
    // No step wrote the reconstruction, or asked to.
    for reply in [&made, &second, &third, &labelled] {
        assert_eq!(reply["auto_commit"], false, "{reply}");
        assert_eq!(reply["committed"], Value::Null, "{reply}");
        assert!(reply.get("commit_refused").is_none(), "{reply}");
    }
    assert_eq!(labelled["dirty"], false);

    let committed = step(
        &mut state,
        &mut viewer,
        "commit_bench_annotation",
        json!({}),
    );
    assert_eq!(committed["label"], "Added edge #3 in edged");
    assert_eq!(
        committed["annotation"],
        json!({ "annotation_kind": "edge", "annotation_index": 3, "replaced": false })
    );
    let read = step(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 3 }),
    );
    assert_eq!(read["label"], "rim");
    assert_eq!(read["row_text"], "Edge #3  rim  3 vertices in 2 images");
    assert_eq!(
        stored_fields(&read),
        [
            json!([2, [100.0, 200.0], [0.8f32, 0.6f32], true, false]),
            json!([2, [130.0, 240.0], [0.6f32, 0.8f32], true, false]),
            json!([5, [300.0, 400.0], [-0.6f32, 0.8f32], false, true]),
        ]
    );

    // On the bench again, from the stored row.
    step(
        &mut state,
        &mut viewer,
        "discard_bench_item",
        json!({ "item": item }),
    );
    let put = step(
        &mut state,
        &mut viewer,
        "put_annotation_on_bench",
        json!({ "annotation_kind": "edge", "annotation_index": 3 }),
    );
    assert_eq!(put["item"], "edge #3");
    assert_eq!(put["changed"], true);

    let reversed = step(&mut state, &mut viewer, "reverse_bench_edge", json!({}));
    assert_eq!(reversed["label"], "Reversed edge #3");
    assert_eq!(reversed["vertex_count"], 3);
    // The first vertex is now the last: it moves within its image and keeps
    // the tangent the reversal gave it.
    let moved = step(
        &mut state,
        &mut viewer,
        "set_bench_edge_vertex",
        json!({ "vertex": 2, "camera_image": 2, "pixel": [90.0, 210.0] }),
    );
    assert_eq!(
        moved["label"],
        "Moved vertex 2 of edge #3 to image_002.jpg (90.0, 210.0)"
    );
    assert_eq!(moved["vertex"]["pixel"], json!([90.0, 210.0]));
    assert_eq!(moved["vertex"]["tangent"], json!([-0.8f32, -0.6f32]));
    let removed = step(
        &mut state,
        &mut viewer,
        "remove_bench_edge_vertex",
        json!({ "vertex": 1 }),
    );
    assert_eq!(removed["label"], "Removed vertex 1 of edge #3");
    assert_eq!(removed["vertex_count"], 2);
    assert!(removed.get("vertex").is_none(), "{removed}");

    let replaced = step(
        &mut state,
        &mut viewer,
        "commit_bench_annotation",
        json!({ "item": "edge #3" }),
    );
    assert_eq!(replaced["label"], "Committed edge #3 in edged");
    assert_eq!(
        replaced["annotation"],
        json!({ "annotation_kind": "edge", "annotation_index": 3, "replaced": true })
    );
    let read = step(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 3 }),
    );
    assert_eq!(read["row_text"], "Edge #3  rim  2 vertices in 2 images");
    // Reversed: each tangent negated and each pair of flags exchanged.
    assert_eq!(
        stored_fields(&read),
        [
            json!([5, [300.0, 400.0], [0.6f32, -0.8f32], true, false]),
            json!([2, [90.0, 210.0], [-0.8f32, -0.6f32], false, true]),
        ]
    );
    let listed = step(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 0, "edge": 4 })
    );
}

/// With Auto-Commit cleared, each step on an item is one bench version
/// labelled for what it did, a step that leaves the item as it is pushes none
/// and says so, and no step writes the stored row.
/// An undo takes the last step back and a redo makes it again, the item
/// focused throughout.
#[test]
fn each_step_is_a_bench_version_that_an_undo_takes_back() {
    let (mut state, id, mut viewer) = editable();
    state.annotation_auto_commit = false;
    step(
        &mut state,
        &mut viewer,
        "put_annotation_on_bench",
        json!({ "annotation_kind": "edge", "annotation_index": 1 }),
    );

    // Each call twice: the first pushes a version under the label given, the
    // second finds the item as asked for.
    for (tool, arguments, label, already) in [
        (
            "set_bench_edge_vertex_tangent",
            json!({ "vertex": 0, "tangent": [0.0, -5.0] }),
            "Set the tangent of vertex 0 of edge #1 to (0.000, -1.000)",
            "it has that tangent already",
        ),
        (
            "set_bench_edge_vertex_sides",
            json!({ "vertex": 1, "surface_left": true, "surface_right": true }),
            "Set the sides of vertex 1 of edge #1 to left and right",
            "it has those sides already",
        ),
        (
            "set_bench_edge_sides",
            json!({ "surface_left": true, "surface_right": false }),
            "Set the sides of edge #1 to left",
            "every vertex has those sides already",
        ),
        (
            "set_bench_annotation_label",
            json!({ "label": "rim" }),
            "Set the label of edge #1 to \"rim\"",
            "it has that label already",
        ),
        (
            "set_bench_edge_vertex",
            json!({ "vertex": 1, "camera_image": 3, "pixel": [40.5, 30.0], "tangent": [1, 0] }),
            "Moved vertex 1 of edge #1 to image_003.jpg (40.5, 30.0)",
            "the vertex is there already",
        ),
    ] {
        let before = version_count(&state, id);
        let first = step(&mut state, &mut viewer, tool, arguments.clone());
        assert_eq!(first["changed"], true, "{tool}");
        assert_eq!(first["label"], label, "{tool}");
        assert_eq!(first["item"], "edge #1", "{tool}");
        assert_eq!(first["dirty"], false, "{tool}");
        assert_eq!(version_count(&state, id), before + 1, "{tool}");
        let report = first["report"].as_str().expect("the step's row");
        assert!(report.starts_with(label), "{tool}: {report}");

        let second = step(&mut state, &mut viewer, tool, arguments);
        assert_eq!(second["changed"], false, "{tool}");
        assert_eq!(second["serial"], first["serial"], "{tool}");
        assert_eq!(
            second["report"],
            format!("{label}: no effect, {already}"),
            "{tool}"
        );
        assert_eq!(version_count(&state, id), before + 1, "{tool}");
    }

    let held = step(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "item": "edge #1" }),
    );
    assert_eq!(held["label"], "rim");
    assert_eq!(
        stored_fields(&held),
        [
            json!([1, [13.0, 20.0], [0.0f32, -1.0f32], true, false]),
            json!([3, [40.5, 30.0], [1.0f32, 0.0f32], true, false]),
        ]
    );
    // The stored row is as the file had it.
    let row = step(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 1 }),
    );
    assert_eq!(row["label"], "sill");
    assert_eq!(
        stored_fields(&row),
        [
            json!([1, [13.0, 20.0], SLANTED, false, true]),
            json!([2, [14.0, 20.0], SLANTED, false, true]),
        ]
    );

    let last_image = |state: &mut AppState, viewer: &mut Viewer3D| {
        let held = step(
            state,
            viewer,
            "get_annotation",
            json!({ "item": "edge #1" }),
        );
        assert_eq!(held["focused"], true, "{held}");
        held["vertices"][1]["camera_image"].clone()
    };
    step(&mut state, &mut viewer, "undo", json!({}));
    assert_eq!(last_image(&mut state, &mut viewer), 2);
    step(&mut state, &mut viewer, "redo", json!({}));
    assert_eq!(last_image(&mut state, &mut viewer), 3);
}

/// With Auto-Commit ticked, as it is at launch, the start of an edge says why
/// it is not committed; each of the eight step tools then answers with the row
/// its step was committed under, appended by the second vertex and replaced
/// from then on; a step that changes nothing names no row; a removal that
/// leaves one vertex says why it is not committed; and with the box cleared
/// and ticked again, `set_annotation_auto_commit` names the row it wrote.
#[test]
fn the_edge_tools_follow_auto_commit() {
    let (mut state, id, mut viewer) = editable();
    let stored = |state: &AppState| {
        crate::annotations::edge::edge_rows(state.node(id).unwrap().edited().annotations())
    };
    let made = step(
        &mut state,
        &mut viewer,
        "create_bench_edge",
        json!({
            "camera_image": 2,
            "pixel": [100.0, 200.0],
            "tangent": [1.0, 0.0],
            "surface_left": true,
            "surface_right": false,
        }),
    );
    let item = made["item"].as_str().expect("the item").to_string();
    let one_vertex =
        format!("Cannot commit {item}: a stored edge has at least 2 vertices, and this one has 1.");
    assert_eq!(made["auto_commit"], true, "{made}");
    assert_eq!(made["committed"], Value::Null, "{made}");
    assert_eq!(made["commit_refused"], one_vertex, "{made}");
    assert_eq!(made["label"], format!("Put {item} on the bench"));
    assert_eq!(made["dirty"], false);

    let row = |replaced: bool| json!({ "annotation_kind": "edge", "annotation_index": 3, "replaced": replaced });
    for (tool, arguments, replaced) in [
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 2, "pixel": [130.0, 240.0] }),
            false,
        ),
        (
            "set_bench_edge_vertex",
            json!({ "vertex": 0, "camera_image": 2, "pixel": [90.0, 210.0] }),
            true,
        ),
        (
            "set_bench_edge_vertex_tangent",
            json!({ "vertex": 0, "tangent": [0, 1] }),
            true,
        ),
        (
            "set_bench_edge_vertex_sides",
            json!({ "vertex": 0, "surface_left": true, "surface_right": true }),
            true,
        ),
        (
            "set_bench_edge_sides",
            json!({ "surface_left": false, "surface_right": true }),
            true,
        ),
        ("reverse_bench_edge", json!({}), true),
        (
            "set_bench_annotation_label",
            json!({ "label": "rim" }),
            true,
        ),
    ] {
        let before = version_count(&state, id);
        let was = stored(&state);
        let done = step(&mut state, &mut viewer, tool, arguments);
        assert_eq!(done["auto_commit"], true, "{done}");
        assert_eq!(done["committed"], row(replaced), "{done}");
        assert!(done.get("commit_refused").is_none(), "{done}");
        assert_eq!(done["dirty"], true, "{done}");
        let commit = if replaced { "committed" } else { "added" };
        let label = done["label"].as_str().expect("a label");
        assert!(
            label.ends_with(&format!(" and {commit} edge #3 in edged")),
            "{label}"
        );
        assert_eq!(version_count(&state, id), before + 1, "{tool}");
        assert_ne!(stored(&state), was, "{tool}");
    }
    let same = step(
        &mut state,
        &mut viewer,
        "set_bench_annotation_label",
        json!({ "label": "rim" }),
    );
    assert_eq!(same["changed"], false, "{same}");
    assert_eq!(same["auto_commit"], true, "{same}");
    assert_eq!(same["committed"], Value::Null, "{same}");
    assert!(same.get("commit_refused").is_none(), "{same}");

    let was = stored(&state);
    let cut = step(
        &mut state,
        &mut viewer,
        "remove_bench_edge_vertex",
        json!({ "vertex": 0 }),
    );
    assert_eq!(cut["changed"], true, "{cut}");
    assert_eq!(cut["vertex_count"], 1, "{cut}");
    assert_eq!(cut["committed"], Value::Null, "{cut}");
    assert_eq!(cut["commit_refused"], one_vertex, "{cut}");
    assert_eq!(stored(&state), was);

    let mut set = |state: &mut AppState, enabled: bool| {
        let arguments = json!({ "enabled": enabled });
        call(state, &mut viewer, "set_annotation_auto_commit", arguments)
    };
    set(&mut state, false);
    // The tick commits no edge of one vertex.
    assert_eq!(set(&mut state, true)["committed"], Value::Null);
    set(&mut state, false);
    state.undo(id).expect("the cut is taken back");
    state
        .set_bench_annotation_label(id, &item, "gutter")
        .unwrap();
    assert_eq!(stored(&state)[3].label, "rim");
    let ticked = set(&mut state, true);
    assert_eq!(ticked["annotation_auto_commit"]["enabled"], true);
    assert_eq!(ticked["committed"], row(true), "{ticked}");
    assert_eq!(stored(&state)[3].label, "gutter");
}

/// `get_annotation` with `item` gives each vertex the tangent offered for it
/// or the reason there is none, and a vertex added with no `tangent` takes
/// the offer for its place: from the vertex before it at the end, the
/// bisector between two vertices. Where nothing is offered the add is
/// refused, saying to pass `tangent`.
#[test]
fn a_vertex_added_with_no_tangent_takes_the_offer_or_is_refused() {
    let (mut state, id, mut viewer) = editable();
    // Auto-Commit cleared: each version's label is the step's alone.
    state.annotation_auto_commit = false;
    let made = step(
        &mut state,
        &mut viewer,
        "create_bench_edge",
        json!({
            "camera_image": 0,
            "pixel": [100.0, 100.0],
            "tangent": [1.0, 0.0],
            "surface_left": true,
            "surface_right": true,
        }),
    );
    let item = made["item"].as_str().expect("the item").to_string();
    let no_neighbour = "no neighbouring vertex is in this vertex's image at another pixel, so \
                        nothing gives a direction there";
    let offers = |state: &mut AppState, viewer: &mut Viewer3D| -> Vec<Value> {
        let read = step(state, viewer, "get_annotation", json!({ "item": item }));
        read["vertices"]
            .as_array()
            .expect("an array")
            .iter()
            .map(|v| v["offered_tangent"].clone())
            .collect()
    };
    assert_eq!(
        offers(&mut state, &mut viewer),
        [json!({ "tangent": null, "from": null, "reason": no_neighbour })]
    );

    // In another image no neighbour gives a direction.
    let before = version_count(&state, id);
    let refused = refused_step(
        &mut state,
        &mut viewer,
        "add_bench_edge_vertex",
        json!({ "camera_image": 1, "pixel": [50.0, 50.0] }),
    );
    assert_eq!(
        refused,
        format!(
            "Cannot add a vertex to {item} with no tangent given: {no_neighbour}. Pass tangent, \
             the edge's direction at the vertex as [dx, dy] in its image's pixel axes."
        )
    );
    assert_eq!(version_count(&state, id), before);

    // Straight down from the first vertex, then to the right.
    let down = step(
        &mut state,
        &mut viewer,
        "add_bench_edge_vertex",
        json!({ "camera_image": 0, "pixel": [100.0, 150.0] }),
    );
    assert_eq!(down["tangent_from"], "previous_vertex");
    assert_eq!(down["vertex"]["tangent"], json!([0.0f32, 1.0f32]));
    let right = step(
        &mut state,
        &mut viewer,
        "add_bench_edge_vertex",
        json!({ "camera_image": 0, "pixel": [150.0, 150.0] }),
    );
    assert_eq!(right["vertex"]["vertex"], 2);
    assert_eq!(right["vertex"]["tangent"], json!([1.0f32, 0.0f32]));
    // The middle vertex is now offered the bisector of its two segments, and
    // keeps the tangent it has.
    let half = std::f32::consts::FRAC_1_SQRT_2;
    assert_eq!(
        right["vertex"]["offered_tangent"],
        json!({ "tangent": [1.0f32, 0.0f32], "from": "previous_vertex", "reason": null })
    );
    let read = step(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "item": item }),
    );
    assert_eq!(
        read["vertices"][1]["offered_tangent"],
        json!({ "tangent": [half, half], "from": "bisector", "reason": null })
    );
    assert_eq!(read["vertices"][1]["tangent"], json!([0.0f32, 1.0f32]));
    assert_eq!(
        read["vertices"][0]["offered_tangent"]["from"],
        "next_vertex"
    );

    // Between vertices 0 and 1, on their segment: the bisector is its
    // direction.
    let between = step(
        &mut state,
        &mut viewer,
        "add_bench_edge_vertex",
        json!({ "vertex": 1, "camera_image": 0, "pixel": [100.0, 125.0] }),
    );
    assert_eq!(between["tangent_from"], "bisector");
    assert_eq!(between["vertex_count"], 4);
    assert_eq!(between["vertex"]["vertex"], 1);
    assert_eq!(between["vertex"]["tangent"], json!([0.0f32, 1.0f32]));
    assert_eq!(
        between["label"],
        format!(
            "Added vertex 1 of {item} at image_000.jpg (100.0, 125.0), its tangent worked out \
             from the vertices before and after it"
        )
    );
    let read = step(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "item": item }),
    );
    let ys: Vec<&Value> = read["vertices"]
        .as_array()
        .expect("an array")
        .iter()
        .map(|v| &v["pixel"][1])
        .collect();
    assert_eq!(ys, [100.0, 125.0, 150.0, 150.0]);

    // Past the last vertex's neighbour and back: the edge doubles back at
    // the new vertex, so nothing is offered for it.
    let before = version_count(&state, id);
    let refused = refused_step(
        &mut state,
        &mut viewer,
        "add_bench_edge_vertex",
        json!({ "vertex": 3, "camera_image": 0, "pixel": [300.0, 150.0] }),
    );
    assert_eq!(
        refused,
        format!(
            "Cannot add a vertex to {item} with no tangent given: the edge doubles back at this \
             vertex, turning by 180 degrees, more than 150, so the bisector of its two segments \
             is not stable. Pass tangent, the edge's direction at the vertex as [dx, dy] in its \
             image's pixel axes."
        )
    );
    assert_eq!(version_count(&state, id), before);
}

/// A call a step tool cannot make is refused with a sentence, never a panic,
/// and pushes no version: a vertex index that is negative, fractional, of
/// the wrong type, missing or past the vertices; a pixel or a tangent that
/// is null, of the wrong shape or outside what the step takes; both flags
/// false or one flag alone; a label the file does not store; the only vertex
/// removed; and an item that is missing or of another kind.
#[test]
fn the_step_tools_refuse_what_they_cannot_do() {
    let (mut state, id, mut viewer) = editable();
    let none_focused = refused_step(&mut state, &mut viewer, "reverse_bench_edge", json!({}));
    assert!(
        none_focused.starts_with("No item on edged's bench is focused."),
        "{none_focused}"
    );
    // `ridge`: three vertices, in images 0, 1 and 3.
    step(
        &mut state,
        &mut viewer,
        "put_annotation_on_bench",
        json!({ "annotation_kind": "edge", "annotation_index": 0 }),
    );
    let versions = version_count(&state, id);

    // The argument every tool that names a vertex reads it from.
    for (tool, rest) in [
        (
            "set_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": [10.0, 20.0] }),
        ),
        (
            "set_bench_edge_vertex_tangent",
            json!({ "tangent": [1, 0] }),
        ),
        (
            "set_bench_edge_vertex_sides",
            json!({ "surface_left": true, "surface_right": true }),
        ),
        ("remove_bench_edge_vertex", json!({})),
    ] {
        for (vertex, expected) in [
            (json!(-1), "wants vertex to be a whole number, zero or more"),
            (
                json!(0.5),
                "wants vertex to be a whole number, zero or more",
            ),
            (
                json!("1"),
                "wants vertex to be a whole number, zero or more",
            ),
            (
                json!([1]),
                "wants vertex to be a whole number, zero or more",
            ),
            (Value::Null, "needs vertex."),
            (
                json!(3),
                "the edge has 3 vertices, 0 to 2, so there is no vertex 3.",
            ),
            (
                json!(u64::MAX),
                "the edge has 3 vertices, 0 to 2, so there is no vertex 18446744073709551615.",
            ),
        ] {
            let mut arguments = rest.clone();
            arguments["vertex"] = vertex;
            let error = refused_step(&mut state, &mut viewer, tool, arguments.clone());
            assert!(error.contains(expected), "{tool} {arguments}: {error}");
        }
    }

    let outside = "pixel (1920, 20) is outside image 0, which is [0, 1920) x [0, 1080).";
    let no_direction = "tangent (0, 0) is not a direction: it must be finite and not zero.";
    let no_side = "has neither side flag set: a vertex states a surface to the left of the \
                   edge, to the right, or both.";
    for (tool, arguments, expected) in [
        // Adding a vertex.
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": [1920.0, 20.0], "tangent": [1, 0] }),
            format!("Cannot add a vertex to edge #0: vertex 3's {outside}"),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": [-0.5, 20.0] }),
            "Cannot add a vertex to edge #0: vertex 3's pixel (-0.5, 20) is outside image 0"
                .to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": [10.0, 20.0], "tangent": [0, 0] }),
            format!("Cannot add a vertex to edge #0: vertex 3's {no_direction}"),
        ),
        (
            "add_bench_edge_vertex",
            json!({
                "camera_image": 0, "pixel": [10.0, 20.0], "tangent": [1, 0],
                "surface_left": false, "surface_right": false,
            }),
            format!("Cannot add a vertex to edge #0: vertex 3 {no_side}"),
        ),
        (
            "add_bench_edge_vertex",
            json!({
                "camera_image": 0, "pixel": [10.0, 20.0], "tangent": [1, 0],
                "surface_left": true,
            }),
            "add_bench_edge_vertex needs surface_left and surface_right together, or neither"
                .to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "vertex": 0, "camera_image": 0, "pixel": [10.0, 20.0], "tangent": [1, 0] }),
            "wants vertex to be 1 or more".to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "vertex": 9, "camera_image": 0, "pixel": [10.0, 20.0], "tangent": [1, 0] }),
            "Cannot add a vertex to edge #0: a vertex is added between two vertices or at the \
             end, at an index from 1 to 3, so not at index 9."
                .to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "vertex": 1.5, "camera_image": 0, "pixel": [10.0, 20.0] }),
            "wants vertex to be a whole number".to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 99, "pixel": [10.0, 20.0], "tangent": [1, 0] }),
            "99".to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": null, "tangent": [1, 0] }),
            "needs pixel".to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": [10.0], "tangent": [1, 0] }),
            "wants pixel to be an array of 2 numbers".to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": [10.0, null], "tangent": [1, 0] }),
            "pixel".to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": [10.0, 20.0], "tangent": "along" }),
            "wants tangent to be an array of 2 numbers".to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": [10.0, 20.0], "tangent": [1, 0, 0] }),
            "wants tangent to be an array of 2 numbers".to_string(),
        ),
        (
            "add_bench_edge_vertex",
            json!({ "pixel": [10.0, 20.0], "tangent": [1, 0] }),
            "needs camera_image".to_string(),
        ),
        // Moving one.
        (
            "set_bench_edge_vertex",
            json!({ "vertex": 0, "camera_image": 0, "pixel": [1920.0, 20.0] }),
            format!("Cannot move vertex 0 of edge #0: vertex 0's {outside}"),
        ),
        (
            "set_bench_edge_vertex",
            json!({ "vertex": 0, "camera_image": 2, "pixel": [10.0, 20.0] }),
            "Cannot move vertex 0 of edge #0: vertex 0 moves from image 0 to image 2, and its \
             tangent is a direction in image 0: give its tangent in image 2. Pass tangent, as \
             [dx, dy] in that image's pixel axes."
                .to_string(),
        ),
        (
            "set_bench_edge_vertex",
            json!({ "vertex": 0, "camera_image": 0, "pixel": [10.0, 20.0], "tangent": [0, 0] }),
            format!("Cannot move vertex 0 of edge #0: vertex 0's {no_direction}"),
        ),
        (
            "set_bench_edge_vertex",
            json!({ "vertex": 0, "camera_image": 0, "pixel": "here" }),
            "wants pixel to be an array of 2 numbers".to_string(),
        ),
        (
            "set_bench_edge_vertex",
            json!({ "vertex": 0, "camera_image": 0.5, "pixel": [10.0, 20.0] }),
            "camera_image".to_string(),
        ),
        // A tangent.
        (
            "set_bench_edge_vertex_tangent",
            json!({ "vertex": 1, "tangent": [0.0, 0.0] }),
            format!("Cannot set the tangent of vertex 1 of edge #0: vertex 1's {no_direction}"),
        ),
        (
            "set_bench_edge_vertex_tangent",
            json!({ "vertex": 1 }),
            "needs tangent: a direction [dx, dy].".to_string(),
        ),
        (
            "set_bench_edge_vertex_tangent",
            json!({ "vertex": 1, "tangent": null }),
            "needs tangent: a direction [dx, dy].".to_string(),
        ),
        (
            "set_bench_edge_vertex_tangent",
            json!({ "vertex": 1, "tangent": [1.0, "0"] }),
            "tangent".to_string(),
        ),
        // The flags.
        (
            "set_bench_edge_vertex_sides",
            json!({ "vertex": 2, "surface_left": false, "surface_right": false }),
            format!("Cannot set the sides of vertex 2 of edge #0: vertex 2 {no_side}"),
        ),
        (
            "set_bench_edge_vertex_sides",
            json!({ "vertex": 2, "surface_left": true }),
            "needs surface_right.".to_string(),
        ),
        (
            "set_bench_edge_vertex_sides",
            json!({ "vertex": 2, "surface_left": 1, "surface_right": true }),
            "wants surface_left to be true or false".to_string(),
        ),
        (
            "set_bench_edge_sides",
            json!({ "surface_left": false, "surface_right": false }),
            format!("Cannot set the sides of edge #0: vertex 0 {no_side}"),
        ),
        (
            "set_bench_edge_sides",
            json!({ "surface_right": true }),
            "needs surface_left.".to_string(),
        ),
        // The label.
        (
            "set_bench_annotation_label",
            json!({ "label": "" }),
            "Cannot set the label of edge #0: a label must not be empty or only white space."
                .to_string(),
        ),
        (
            "set_bench_annotation_label",
            json!({ "label": "é".repeat(200_000) }),
            "Cannot set the label of edge #0: a label has at most 512 characters, and this one \
             has 200000."
                .to_string(),
        ),
        (
            "set_bench_annotation_label",
            json!({ "label": "rim\nleft" }),
            "a label must not hold a control character, and this one holds U+000A at index 3"
                .to_string(),
        ),
        (
            "set_bench_annotation_label",
            json!({ "label": "rim\u{2028}left" }),
            "a label is one line of text, and this one holds the line break U+2028 at index 3"
                .to_string(),
        ),
        (
            "set_bench_annotation_label",
            json!({ "label": 5 }),
            "wants label to be a string".to_string(),
        ),
        (
            "set_bench_annotation_label",
            json!({}),
            "needs label.".to_string(),
        ),
        // The item.
        (
            "reverse_bench_edge",
            json!({ "item": "nope" }),
            "Nothing on the bench is called nope.".to_string(),
        ),
        (
            "reverse_bench_edge",
            json!({ "item": 7 }),
            "wants item to be a string".to_string(),
        ),
        (
            "reverse_bench_edge",
            json!({ "vertex": 0 }),
            "has no argument \"vertex\"".to_string(),
        ),
    ] {
        let error = refused_step(&mut state, &mut viewer, tool, arguments.clone());
        assert!(error.contains(&expected), "{tool} {arguments}: {error}");
        assert!(error.len() < 2000, "{tool}: {} bytes", error.len());
    }
    // Each tool with the least it takes: without the reconstruction's label,
    // and with one that names none.
    for (tool, arguments) in [
        (
            "add_bench_edge_vertex",
            json!({ "camera_image": 0, "pixel": [10.0, 20.0] }),
        ),
        (
            "set_bench_edge_vertex",
            json!({ "vertex": 0, "camera_image": 0, "pixel": [10.0, 20.0] }),
        ),
        (
            "set_bench_edge_vertex_tangent",
            json!({ "vertex": 0, "tangent": [1, 0] }),
        ),
        (
            "set_bench_edge_vertex_sides",
            json!({ "vertex": 0, "surface_left": true, "surface_right": true }),
        ),
        (
            "set_bench_edge_sides",
            json!({ "surface_left": true, "surface_right": true }),
        ),
        ("reverse_bench_edge", json!({})),
        ("remove_bench_edge_vertex", json!({ "vertex": 0 })),
        ("set_bench_annotation_label", json!({ "label": "rim" })),
    ] {
        let error = refused_call(&mut state, &mut viewer, tool, arguments.clone()).0;
        assert!(
            error.contains("needs reconstruction_label."),
            "{tool}: {error}"
        );
        let mut elsewhere = arguments;
        elsewhere["reconstruction_label"] = json!("nowhere");
        let error = refused_call(&mut state, &mut viewer, tool, elsewhere).0;
        assert!(error.contains("nowhere"), "{tool}: {error}");
    }
    assert_eq!(version_count(&state, id), versions);

    // An item of another kind, and the only vertex of an edge.
    let distance = step(
        &mut state,
        &mut viewer,
        "create_bench_distance",
        json!({ "camera_image": 0, "pixel": [10.0, 20.0] }),
    );
    let distance = distance["item"].as_str().unwrap().to_string();
    let track = step(
        &mut state,
        &mut viewer,
        "create_bench_track",
        json!({ "point": 0 }),
    );
    let track = track["item"].as_str().unwrap().to_string();
    for (other, sentence) in [
        (distance, "is a distance, not an edge."),
        (track, "is a track, not an edge."),
    ] {
        for (tool, arguments) in [
            ("reverse_bench_edge", json!({})),
            ("remove_bench_edge_vertex", json!({ "vertex": 0 })),
            (
                "add_bench_edge_vertex",
                json!({ "camera_image": 0, "pixel": [10.0, 20.0], "tangent": [1, 0] }),
            ),
        ] {
            let mut arguments = arguments;
            arguments["item"] = json!(other);
            let error = refused_step(&mut state, &mut viewer, tool, arguments);
            assert_eq!(error, format!("{other} {sentence}"), "{tool}");
        }
    }
    let made = step(
        &mut state,
        &mut viewer,
        "create_bench_edge",
        json!({
            "camera_image": 0,
            "pixel": [100.0, 100.0],
            "tangent": [1.0, 0.0],
            "surface_left": true,
            "surface_right": true,
        }),
    );
    let item = made["item"].as_str().unwrap();
    let before = version_count(&state, id);
    let only = refused_step(
        &mut state,
        &mut viewer,
        "remove_bench_edge_vertex",
        json!({ "vertex": 0 }),
    );
    assert_eq!(
        only,
        format!(
            "Cannot remove vertex 0 of {item}: this is the edge's only vertex, and an edge on \
             the bench keeps at least one."
        )
    );
    assert_eq!(version_count(&state, id), before);
}

/// Every reader gives a vertex's reading under its flags: `list_annotations`
/// whether it has a position and how far past its patch it is,
/// `get_annotation` each side's candidates, the side taken and how far apart
/// the two are, or the refusal with what would answer without the flags, and a
/// step the vertex it changed, read anew.
#[test]
fn a_vertex_is_read_under_its_side_flags() {
    let (mut state, _) = cliff_state();
    let mut viewer = Viewer3D::new();
    let on = |mut arguments: Value| {
        arguments["reconstruction_label"] = json!("cliff");
        arguments
    };
    let near = |value: &Value, expected: f64, tolerance: f64| {
        let value = value.as_f64().expect("a number");
        assert!((value - expected).abs() < tolerance, "{value} {expected}");
    };

    let listed = call(&mut state, &mut viewer, "list_annotations", on(json!({})));
    let vertices = listed["annotations"][0]["vertices"].clone();
    let resolved: Vec<_> = (0..4).map(|k| vertices[k]["resolved"].clone()).collect();
    assert_eq!(resolved, [true, true, false, true].map(Value::from));
    near(&vertices[0]["past_border_patch_widths"], CLIFF_PAST, 1e-4);
    assert_eq!(vertices[0]["extrapolated_from"], "patch_plane");
    assert_eq!(vertices[1]["past_border_patch_widths"], 0.0);
    assert_eq!(vertices[1]["extrapolated_from"], Value::Null);
    assert_eq!(vertices[2]["past_border_patch_widths"], Value::Null);

    let stored = on(json!({ "annotation_kind": "edge", "annotation_index": 0 }));
    let read = call(&mut state, &mut viewer, "get_annotation", stored);
    let pick = |side: &Value| {
        let resolution = &side["resolution"];
        let chosen = resolution["chosen"].as_u64().expect("an index") as usize;
        resolution["candidates"][chosen]["point"].clone()
    };
    let one_side = &read["vertices"][0];
    assert_eq!(one_side["position_unit"], "m");
    assert_eq!(one_side["refusal"], Value::Null);
    assert_eq!(one_side["resolution"]["chosen_side"], "left");
    assert_eq!(pick(&one_side["resolution"]["left"]), 0);
    assert_eq!(one_side["resolution"]["right"], Value::Null);
    let distance = &one_side["resolution"]["distance_between_sides"];
    assert_eq!(*distance, Value::Null);

    let both = &read["vertices"][1]["resolution"];
    assert_eq!(both["chosen_side"], "right");
    assert_eq!(pick(&both["left"]), 0);
    assert_eq!(pick(&both["right"]), 1);
    near(&both["distance_between_sides"], CLIFF_APART, 1e-3);

    let refused = &read["vertices"][2];
    assert_eq!(refused["resolution"], Value::Null);
    let refusal = &refused["refusal"];
    assert_eq!(refusal["short"], "no patch on the left reaches the pixel");
    let sentence = refusal["sentence"].as_str().expect("a sentence");
    assert!(sentence.contains("without the side flags a patch on the right"));
    assert_eq!(refusal["left"]["short"], "no patch reaches the pixel");
    assert_eq!(refusal["right"], Value::Null);
    assert_eq!(refusal["unrestricted"]["side"], "right");
    assert_eq!(pick(&refusal["unrestricted"]), 2);

    let one_empty = &read["vertices"][3]["resolution"];
    assert_eq!(one_empty["chosen_side"], "right");
    assert_eq!(one_empty["left"]["resolution"], Value::Null);
    let short = &one_empty["left"]["refusal"]["short"];
    assert_eq!(*short, "no patch reaches the pixel");

    let put = on(json!({ "annotation_kind": "edge", "annotation_index": 0 }));
    call(&mut state, &mut viewer, "put_annotation_on_bench", put);
    let flags = json!({ "vertex": 2, "surface_left": false, "surface_right": true });
    let done = call(
        &mut state,
        &mut viewer,
        "set_bench_edge_vertex_sides",
        on(flags),
    );
    assert_eq!(pick(&done["vertex"]["resolution"]["right"]), 2);
    let item = on(json!({ "item": "edge #0" }));
    let read = call(&mut state, &mut viewer, "get_annotation", item);
    assert_eq!(read["vertices"][2], done["vertex"]);
}

/// `get_edge_vertex_views` lists the offers of a vertex's *Switch image…* popup,
/// and `set_bench_edge_vertex` with one of them is the switch: the vertex reads the
/// same point there, with the offered tangent. It refuses a vertex past the edge's,
/// one with no position in the button's words, and another kind of item.
#[test]
fn a_vertex_switched_over_the_wire_reads_the_same_place() {
    let (mut state, id) = cliff_state();
    let mut viewer = Viewer3D::new();
    state.put_annotation_on_bench(EdgeRef::new(id, 0)).unwrap();
    let scene = state.node(id).unwrap().label.clone();
    let on = |mut arguments: Value| {
        arguments["reconstruction_label"] = json!(scene);
        arguments
    };
    let (tool, set) = ("get_edge_vertex_views", "set_bench_edge_vertex");
    let offered = call(&mut state, &mut viewer, tool, on(json!({ "vertex": 0 })));
    assert_eq!(offered["item"], "edge #0");
    assert_eq!(
        (&offered["vertex"], &offered["camera_image"]),
        (&json!(0), &json!(0))
    );
    let view = &offered["views"][0];
    assert_eq!(view["camera_image"], 1);
    assert_eq!(view["resolves_to"], view["point"]);
    assert_eq!(view["resolves_elsewhere"], false);
    assert_eq!(
        (&view["surface_left"], &view["surface_right"]),
        (&json!(true), &json!(false))
    );
    let arguments = on(json!({
        "vertex": 0,
        "camera_image": view["camera_image"],
        "pixel": view["pixel"],
        "tangent": view["tangent"],
    }));
    let reply = call(&mut state, &mut viewer, set, arguments);
    assert_eq!(reply["changed"], true, "{reply}");
    let read = json!({ "item": "edge #0" });
    let item = call(&mut state, &mut viewer, "get_annotation", on(read));
    let vertex = &item["vertices"][0];
    assert_eq!(vertex["camera_image"], 1);
    for c in 0..2 {
        let [held, offered] = [vertex, view].map(|v| v["tangent"][c].as_f64().unwrap());
        assert!((held - offered).abs() < 1e-6, "{vertex} for {view}");
    }
    let again = call(&mut state, &mut viewer, tool, on(json!({ "vertex": 0 })));
    assert_eq!(again["views"][0]["camera_image"], 0);
    assert_eq!(again["views"][0]["point"], view["point"]);

    let past = refused_call(&mut state, &mut viewer, tool, on(json!({ "vertex": 9 })));
    let why = "edge #0 has 4 vertices, numbered from 0, so there is no vertex 9.";
    assert_eq!(past.0, why);
    let away =
        on(json!({ "vertex": 0, "camera_image": 0, "pixel": [1.0, 1.0], "tangent": [1.0, 0.0] }));
    call(&mut state, &mut viewer, set, away);
    let nowhere = refused_call(&mut state, &mut viewer, tool, on(json!({ "vertex": 0 })));
    let why = "Vertex 0 has no position, so no other image can be offered: ";
    assert!(nowhere.0.starts_with(why), "{nowhere}");
}
