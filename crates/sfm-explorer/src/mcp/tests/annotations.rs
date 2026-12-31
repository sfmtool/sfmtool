// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The annotation tools on the fixture in `crate::annotations::edge::fixture`:
//! `get_scene`'s counts and selection block, `list_annotations` and
//! `get_annotation`, their refusals, and what they list after an image is
//! deleted and after the images are sorted; the bench; and the one selection of
//! both kinds. [`distance`] has the distances and the tools of a distance
//! alone, and [`edge`] the step tools of an edge.

use super::*;
use crate::annotations::edge::fixture::{ALONG_X, SLANTED};
use crate::annotations::EdgeRef;
use crate::bench::annotation::EdgeStep;

mod distance;
mod edge;

/// Why no tangent is offered for a vertex with no neighbour in its image.
const NO_NEIGHBOUR: &str = "no neighbouring vertex is in this vertex's image at another pixel, so \
                            nothing gives a direction there";

fn edged() -> (AppState, crate::scene::ReconId, Viewer3D) {
    let (state, id) = crate::annotations::edge::fixture::edged_state();
    (state, id, Viewer3D::new())
}

/// The same edges on a reconstruction with embedded patches, whose bench
/// takes every step.
fn editable() -> (AppState, crate::scene::ReconId, Viewer3D) {
    let (state, id) = crate::annotations::edge::fixture::editable_edged_state();
    (state, id, Viewer3D::new())
}

/// `get_scene` counts the stored annotations of each kind on every
/// reconstruction, zero on one that stores none.
#[test]
fn get_scene_counts_each_kind_of_annotation() {
    let (mut state, _, mut viewer) = edged();
    state.append_node(crate::scene::SceneNode::demo(
        sfmtool_core::SfmrReconstruction::demo(8),
    ));
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(
        scene["scene"][0]["annotation_counts"],
        json!({ "distance": 0, "edge": 3 })
    );
    assert_eq!(
        scene["scene"][1]["annotation_counts"],
        json!({ "distance": 0, "edge": 0 })
    );
}

/// The `refusal` of a vertex flagged on the right alone where no patch in its
/// image reaches the pixel.
fn nothing_on_the_right() -> Value {
    json!({
        "sentence": "no patch on the right of the edge reaches the pixel; check the vertex's \
                     tangent and sides, or use Create Track Here on the flagged side",
        "short": "no patch on the right reaches the pixel",
        "left": null,
        "right": {
            "sentence": "no patch reaches the pixel; use Create Track Here at the pixel to build \
                         a track observed there",
            "short": "no patch reaches the pixel",
            "nearest": null,
        },
        "unrestricted": null,
    })
}

/// `list_annotations` gives each edge the row the Scene tree draws, with its
/// handle, its counts and where its vertices are, and an empty list for a reconstruction that stores
/// no annotations.
#[test]
fn list_annotations_gives_each_row() {
    let (mut state, _, mut viewer) = edged();
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(listed["reconstruction_label"], "edged");
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 0, "edge": 3 })
    );
    assert_eq!(
        listed["annotations"],
        json!([
            {
                "annotation_kind": "edge",
                "annotation_index": 0,
                "label": "ridge",
                "row_text": "Edge #0  ridge  3 vertices in 3 images",
                "vertex_count": 3,
                "camera_image_count": 3,
                "vertices": [
                    { "vertex": 0, "camera_image": 0, "camera_image_name": "image_000.jpg", "pixel": [10.0, 20.0], "resolved": false, "past_border_patch_widths": null, "extrapolated_from": null },
                    { "vertex": 1, "camera_image": 1, "camera_image_name": "image_001.jpg", "pixel": [11.0, 20.0], "resolved": false, "past_border_patch_widths": null, "extrapolated_from": null },
                    { "vertex": 2, "camera_image": 3, "camera_image_name": "image_003.jpg", "pixel": [12.0, 20.0], "resolved": false, "past_border_patch_widths": null, "extrapolated_from": null },
                ],
            },
            {
                "annotation_kind": "edge",
                "annotation_index": 1,
                "label": "sill",
                "row_text": "Edge #1  sill  2 vertices in 2 images",
                "vertex_count": 2,
                "camera_image_count": 2,
                "vertices": [
                    { "vertex": 0, "camera_image": 1, "camera_image_name": "image_001.jpg", "pixel": [13.0, 20.0], "resolved": false, "past_border_patch_widths": null, "extrapolated_from": null },
                    { "vertex": 1, "camera_image": 2, "camera_image_name": "image_002.jpg", "pixel": [14.0, 20.0], "resolved": false, "past_border_patch_widths": null, "extrapolated_from": null },
                ],
            },
            {
                "annotation_kind": "edge",
                "annotation_index": 2,
                "label": "eave",
                "row_text": "Edge #2  eave  3 vertices in 2 images",
                "vertex_count": 3,
                "camera_image_count": 2,
                "vertices": [
                    { "vertex": 0, "camera_image": 0, "camera_image_name": "image_000.jpg", "pixel": [15.0, 20.0], "resolved": false, "past_border_patch_widths": null, "extrapolated_from": null },
                    { "vertex": 1, "camera_image": 0, "camera_image_name": "image_000.jpg", "pixel": [16.0, 20.0], "resolved": false, "past_border_patch_widths": null, "extrapolated_from": null },
                    { "vertex": 2, "camera_image": 2, "camera_image_name": "image_002.jpg", "pixel": [17.0, 20.0], "resolved": false, "past_border_patch_widths": null, "extrapolated_from": null },
                ],
            },
        ])
    );

    let mut state = AppState::new();
    state.append_node(crate::scene::SceneNode::demo(
        sfmtool_core::SfmrReconstruction::demo(8),
    ));
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 0, "edge": 0 })
    );
    assert_eq!(listed["annotations"], json!([]));
}

/// `get_annotation` gives an edge's label and, per vertex, the image, the
/// pixel, the tangent and the two side flags as the file stores them, and why
/// it has no position in a reconstruction that stores no patches.
#[test]
fn get_annotation_gives_each_vertex_as_the_file_stores_it() {
    let (mut state, _, mut viewer) = edged();
    let one = call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 1 }),
    );
    assert_eq!(one["annotation_index"], 1);
    assert_eq!(one["label"], "sill");
    assert_eq!(one["row_text"], "Edge #1  sill  2 vertices in 2 images");
    let refusal = json!({
        "sentence": sfmtool_core::reconstruction::measurement_endpoint::EndpointRefusal
            ::NoPatchFrames.to_string(),
        "short": "no patch frames",
        "left": null,
        "right": null,
        "unrestricted": null,
    });
    assert_eq!(
        one["vertices"],
        json!([
            {
                "vertex": 0,
                "camera_image": 1,
                "camera_image_name": "image_001.jpg",
                "pixel": [13.0, 20.0],
                "tangent": SLANTED,
                "surface_left": false,
                "surface_right": true,
                "position_unit": null,
                "resolution": null,
                "refusal": refusal,
            },
            {
                "vertex": 1,
                "camera_image": 2,
                "camera_image_name": "image_002.jpg",
                "pixel": [14.0, 20.0],
                "tangent": SLANTED,
                "surface_left": false,
                "surface_right": true,
                "position_unit": null,
                "resolution": null,
                "refusal": refusal,
            },
        ])
    );

    // Each vertex keeps its own flags.
    let ridge = call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 0 }),
    );
    assert_eq!(ridge["label"], "ridge");
    let vertices = ridge["vertices"].as_array().expect("an array");
    assert_eq!(vertices.len(), 3);
    assert_eq!(vertices[2]["camera_image_name"], "image_003.jpg");
    assert_eq!(vertices[2]["tangent"], json!(ALONG_X));
    let sides: Vec<(bool, bool)> = vertices
        .iter()
        .map(|v| {
            (
                v["surface_left"].as_bool().unwrap(),
                v["surface_right"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(sides, [(true, false), (true, false), (true, true)]);
}

/// A call the tools cannot answer is refused with a sentence, never a panic:
/// an index past the rows, a reconstruction that stores no annotations, an
/// unknown or missing kind, a missing or mistyped index, and an unknown reconstruction.
#[test]
fn the_annotation_tools_refuse_what_they_cannot_answer() {
    let (mut state, _, mut viewer) = edged();
    let plain = state.append_node(crate::scene::SceneNode::demo(
        sfmtool_core::SfmrReconstruction::demo(8),
    ));
    let plain_label = state.node(plain).expect("the node").label.clone();

    let past = refused_call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": 3 }),
    );
    assert_eq!(
        past.0,
        "edged stores 3 edge annotations, so there is no annotation_index 3"
    );
    let none = refused_call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "reconstruction_label": plain_label, "annotation_kind": "edge", "annotation_index": 0 }),
    );
    assert_eq!(
        none.0,
        format!("{plain_label} stores 0 edge annotations, so there is no annotation_index 0")
    );
    let huge = refused_call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": u64::MAX }),
    );
    assert!(huge.0.contains("annotation_index"), "{huge}");

    for (arguments, expected) in [
        (
            json!({ "annotation_kind": "corner", "annotation_index": 0 }),
            "does not know the annotation_kind \"corner\"",
        ),
        (json!({}), "annotation_kind and annotation_index"),
        // A kind names no annotation alone, and an index none without a kind.
        (
            json!({ "annotation_kind": "edge" }),
            "annotation_kind and annotation_index",
        ),
        (
            json!({ "annotation_index": 0 }),
            "get_annotation needs annotation_kind.",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": "0" }),
            "annotation_index",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": -1 }),
            "annotation_index",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": 0.5 }),
            "annotation_index",
        ),
        (
            json!({ "annotation_index": 0, "annotation_kind": 3 }),
            "annotation_kind",
        ),
    ] {
        let error = refused_call(&mut state, &mut viewer, "get_annotation", arguments.clone());
        assert!(error.0.contains(expected), "{arguments}: {error}");
    }
    for (tool, arguments, expected) in [
        (
            "list_annotations",
            json!({ "reconstruction_label": "nowhere" }),
            "nowhere",
        ),
        (
            "get_annotation",
            json!({ "reconstruction_label": "nowhere", "annotation_kind": "edge", "annotation_index": 0 }),
            "nowhere",
        ),
        // list_annotations names no annotation.
        (
            "list_annotations",
            json!({ "annotation_index": 0 }),
            "has no argument \"annotation_index\"",
        ),
    ] {
        let error = refused_call(&mut state, &mut viewer, tool, arguments);
        assert!(error.0.contains(expected), "{tool}: {error}");
    }
    let error = refused_call(
        &mut state,
        &mut viewer,
        "list_annotations",
        json!({ "reconstruction_label": 4 }),
    );
    assert!(error.0.contains("reconstruction_label"), "{error}");
}

/// A value built by hand whose columns disagree in length is listed and read
/// without a panic: an edge has the vertices its columns hold.
#[test]
fn mismatched_columns_are_read_without_a_panic() {
    let mut recon = crate::annotations::edge::fixture::edged_reconstruction();
    let edge = recon.image_set.annotations.edge.as_mut().unwrap();
    edge.vertex_counts[2] = 50;
    edge.labels.truncate(2);
    let mut state = AppState::new();
    state.append_node(crate::scene::SceneNode::demo(recon));
    let mut viewer = Viewer3D::new();
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(listed["annotations"][2]["vertex_count"], 3);
    assert_eq!(listed["annotations"][2]["label"], "");
    let one = call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 2 }),
    );
    assert_eq!(one["vertices"].as_array().map(Vec::len), Some(3));
}

/// The selection block names the selected edge, and `clear_selection` clears
/// it.
#[test]
fn the_selection_block_names_the_selected_edge() {
    let (mut state, id, mut viewer) = edged();
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(scene["selection"]["annotation"], Value::Null);
    state.select_annotation(EdgeRef::new(id, 2));
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(
        scene["selection"]["annotation"],
        json!({
            "reconstruction_label": "edged",
            "annotation_kind": "edge",
            "annotation_index": 2,
        })
    );
    let cleared = call(&mut state, &mut viewer, "clear_selection", json!({}));
    assert_eq!(cleared["selection"]["annotation"], Value::Null);
}

/// After an image is deleted the tools list the edges that are left, each
/// vertex in its image's new index and under the same name, the selection
/// follows its edge, and undo lists the three again.
#[test]
fn the_listing_follows_an_image_delete_and_its_undo() {
    let (mut state, id, mut viewer) = edged();
    state.select_annotation(EdgeRef::new(id, 2));
    call(
        &mut state,
        &mut viewer,
        "delete_camera_image",
        json!({ "reconstruction_label": "edged", "camera_image": 1 }),
    );
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 0, "edge": 2 })
    );
    let rows: Vec<&str> = listed["annotations"]
        .as_array()
        .expect("an array")
        .iter()
        .map(|row| row["row_text"].as_str().unwrap())
        .collect();
    assert_eq!(
        rows,
        [
            "Edge #0  ridge  2 vertices in 2 images",
            "Edge #1  eave  3 vertices in 2 images",
        ]
    );
    let ridge = call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 0 }),
    );
    let places: Vec<(u64, &str)> = ridge["vertices"]
        .as_array()
        .expect("an array")
        .iter()
        .map(|v| {
            (
                v["camera_image"].as_u64().unwrap(),
                v["camera_image_name"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(places, [(0, "image_000.jpg"), (2, "image_003.jpg")]);
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(
        scene["scene"][0]["annotation_counts"],
        json!({ "distance": 0, "edge": 2 })
    );
    assert_eq!(scene["selection"]["annotation"]["annotation_index"], 1);

    call(
        &mut state,
        &mut viewer,
        "undo",
        json!({ "reconstruction_label": "edged" }),
    );
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 0, "edge": 3 })
    );
    assert_eq!(listed["annotations"][1]["label"], "sill");
}

/// After the images are sorted by name the tools list every edge at its row,
/// each vertex under the same image name at that image's new index.
#[test]
fn the_listing_follows_an_image_sort() {
    let demo = sfmtool_core::SfmrReconstruction::demo(64);
    let order: Vec<u32> = (0..demo.image_count() as u32).rev().collect();
    let reversed = demo.subset_by_image_indices(&order, false).unwrap();
    let mut state = AppState::new();
    state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("edged.sfmr"),
        crate::annotations::edge::fixture::with_edges(reversed),
    ));
    let mut viewer = Viewer3D::new();
    let places = |state: &mut AppState, viewer: &mut Viewer3D| -> Vec<(u64, String)> {
        let sill = call(
            state,
            viewer,
            "get_annotation",
            json!({ "annotation_kind": "edge", "annotation_index": 1 }),
        );
        assert_eq!(sill["label"], "sill");
        sill["vertices"]
            .as_array()
            .expect("an array")
            .iter()
            .map(|v| {
                (
                    v["camera_image"].as_u64().unwrap(),
                    v["camera_image_name"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    };
    assert_eq!(
        places(&mut state, &mut viewer),
        [
            (1, "image_006.jpg".to_string()),
            (2, "image_005.jpg".to_string())
        ]
    );
    call(
        &mut state,
        &mut viewer,
        "sort_camera_images_by_name",
        json!({ "reconstruction_label": "edged" }),
    );
    assert_eq!(
        places(&mut state, &mut viewer),
        [
            (6, "image_006.jpg".to_string()),
            (5, "image_005.jpg".to_string())
        ]
    );
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 0, "edge": 3 })
    );
}

/// `put_annotation_on_bench` puts a stored edge on the bench as one version
/// and names its item; `get_bench` lists the item with its origin and
/// counts, and `get_annotation` with `item` gives its vertices as the item
/// holds them. A second put pushes no version and says so.
#[test]
fn a_stored_edge_goes_on_the_bench_and_is_read_there() {
    let (mut state, _, mut viewer) = editable();
    let put = call(
        &mut state,
        &mut viewer,
        "put_annotation_on_bench",
        json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": 1 }),
    );
    assert_eq!(put["item"], "edge #1");
    assert_eq!(put["changed"], true);
    assert_eq!(put["label"], "Put edge #1 on the bench");

    let bench = call(
        &mut state,
        &mut viewer,
        "get_bench",
        json!({ "reconstruction_label": "edged" }),
    );
    assert_eq!(bench["focused_item"], "edge #1");
    let entry = json!({
        "item": "edge #1",
        "kind": "annotation",
        "focused": true,
        "annotation_kind": "edge",
        "origin": { "annotation_index": 1 },
        "label": "sill",
        "counts": { "vertices": 2, "camera_images": 2 },
    });
    assert_eq!(bench["items"], json!([entry]));

    let read = call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "item": "edge #1" }),
    );
    assert_eq!(read["reconstruction_label"], "edged");
    assert_eq!(read["origin"], json!({ "annotation_index": 1 }));
    assert_eq!(read["item"], "edge #1");
    assert_eq!(read["kind"], "annotation");
    assert_eq!(read["vertex_count"], 2);
    assert_eq!(read["camera_image_count"], 2);
    // Each vertex is alone in its image, so no tangent is offered for it.
    let no_offer = json!({ "tangent": null, "from": null, "reason": NO_NEIGHBOUR });
    assert_eq!(
        read["vertices"],
        json!([
            {
                "vertex": 0,
                "camera_image": 1,
                "camera_image_name": "image_001.jpg",
                "pixel": [13.0, 20.0],
                "tangent": SLANTED,
                "surface_left": false,
                "surface_right": true,
                "position_unit": null,
                "resolution": null,
                "refusal": nothing_on_the_right(),
                "offered_tangent": no_offer,
            },
            {
                "vertex": 1,
                "camera_image": 2,
                "camera_image_name": "image_002.jpg",
                "pixel": [14.0, 20.0],
                "tangent": SLANTED,
                "surface_left": false,
                "surface_right": true,
                "position_unit": null,
                "resolution": null,
                "refusal": nothing_on_the_right(),
                "offered_tangent": no_offer,
            },
        ])
    );
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(scene["selection"]["annotation"]["annotation_index"], 1);

    let again = call(
        &mut state,
        &mut viewer,
        "put_annotation_on_bench",
        json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": 1 }),
    );
    assert_eq!(again["item"], "edge #1");
    assert_eq!(again["changed"], false);
    assert!(put["serial"].is_string(), "{put}");
    assert_eq!(again["serial"], put["serial"]);
    assert_eq!(
        again["report"],
        "Put edge #1 on the bench: no effect, it is on the bench already as edge #1, now the \
         focused item"
    );
}

/// `create_bench_edge` starts an edge with one vertex, answers with the
/// vertex as the item holds it, and the item is listed with no origin; its
/// commit is refused in core's sentence, since a stored edge has two.
#[test]
fn a_new_edge_is_started_listed_and_not_yet_committable() {
    let (mut state, _, mut viewer) = editable();
    let made = call(
        &mut state,
        &mut viewer,
        "create_bench_edge",
        json!({
            "reconstruction_label": "edged",
            "camera_image": "image_002.jpg",
            "pixel": [14.6, 20.2],
            "tangent": [3, 4],
            "surface_left": false,
            "surface_right": true,
        }),
    );
    assert_eq!(made["item"], "edge from image_002@15,20");
    assert_eq!(made["changed"], true);
    assert_eq!(made["camera_image"], 2);
    assert_eq!(made["pixel"], json!([14.6, 20.2]));
    assert_eq!(made["tangent"], json!([0.6f32, 0.8f32]));
    assert_eq!(made["surface_left"], false);
    assert_eq!(made["surface_right"], true);

    let bench = call(
        &mut state,
        &mut viewer,
        "get_bench",
        json!({ "reconstruction_label": "edged" }),
    );
    assert_eq!(
        bench["items"],
        json!([{
            "item": "edge from image_002@15,20",
            "kind": "annotation",
            "focused": true,
            "annotation_kind": "edge",
            "origin": null,
            "label": "edge 1",
            "counts": { "vertices": 1, "camera_images": 1 },
        }])
    );
    let read = call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "item": "edge from image_002@15,20" }),
    );
    assert_eq!(
        read["vertices"],
        json!([{
            "vertex": 0,
            "camera_image": 2,
            "camera_image_name": "image_002.jpg",
            "pixel": [14.6, 20.2],
            "tangent": [0.6f32, 0.8f32],
            "surface_left": false,
            "surface_right": true,
            "position_unit": null,
            "resolution": null,
            "refusal": nothing_on_the_right(),
            "offered_tangent": { "tangent": null, "from": null, "reason": NO_NEIGHBOUR },
        }])
    );
    // Naming no item commits the focused one.
    let refused = refused_call(
        &mut state,
        &mut viewer,
        "commit_bench_annotation",
        json!({ "reconstruction_label": "edged" }),
    );
    assert_eq!(
        refused.0,
        "Cannot commit edge from image_002@15,20: a stored edge has at least 2 vertices, and \
         this one has 1."
    );
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 0, "edge": 3 })
    );
}

/// `delete_annotation` deletes a stored edge as one version, an item whose
/// row it was is listed with no origin, and `commit_bench_annotation` then
/// appends the edge again and names the row written; a second commit writes
/// nothing. `discard_bench_item` takes the item off the bench.
#[test]
fn an_edge_is_deleted_committed_back_and_its_item_discarded() {
    let (mut state, _, mut viewer) = editable();
    call(
        &mut state,
        &mut viewer,
        "put_annotation_on_bench",
        json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": 0 }),
    );
    let deleted = call(
        &mut state,
        &mut viewer,
        "delete_annotation",
        json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": 0 }),
    );
    assert_eq!(deleted["changed"], true);
    assert_eq!(deleted["label"], "Deleted edge #0 in edged");
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 0, "edge": 2 })
    );
    assert_eq!(listed["annotations"][0]["label"], "sill");
    let bench = call(
        &mut state,
        &mut viewer,
        "get_bench",
        json!({ "reconstruction_label": "edged" }),
    );
    assert_eq!(bench["items"][0]["origin"], Value::Null);

    let committed = call(
        &mut state,
        &mut viewer,
        "commit_bench_annotation",
        json!({ "reconstruction_label": "edged", "item": "edge #0" }),
    );
    assert_eq!(committed["item"], "edge #0");
    assert_eq!(committed["changed"], true);
    assert_eq!(committed["label"], "Added edge #2 in edged");
    assert_eq!(
        committed["annotation"],
        json!({ "annotation_kind": "edge", "annotation_index": 2, "replaced": false })
    );
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(
        listed["annotations"][2]["row_text"],
        "Edge #2  ridge  3 vertices in 3 images"
    );
    let again = call(
        &mut state,
        &mut viewer,
        "commit_bench_annotation",
        json!({ "reconstruction_label": "edged", "item": "edge #0" }),
    );
    assert_eq!(again["changed"], false);
    assert_eq!(
        again["annotation"],
        json!({ "annotation_kind": "edge", "annotation_index": 2, "replaced": true })
    );

    // Undo takes the commit back, and the item's origin names no row again.
    call(
        &mut state,
        &mut viewer,
        "undo",
        json!({ "reconstruction_label": "edged" }),
    );
    let bench = call(
        &mut state,
        &mut viewer,
        "get_bench",
        json!({ "reconstruction_label": "edged" }),
    );
    assert_eq!(bench["items"][0]["origin"], Value::Null);

    call(
        &mut state,
        &mut viewer,
        "discard_bench_item",
        json!({ "reconstruction_label": "edged", "item": "edge #0" }),
    );
    let bench = call(
        &mut state,
        &mut viewer,
        "get_bench",
        json!({ "reconstruction_label": "edged" }),
    );
    assert_eq!(bench["items"], json!([]));
    assert_eq!(bench["focused_item"], Value::Null);
}

/// A call the bench tools cannot run is refused with a sentence, never a
/// panic: a row past the rows, an image or pixel outside, a tangent that is
/// no direction, both flags clear, a missing or mistyped argument, and an
/// item that is missing or of another kind.
#[test]
fn the_annotation_bench_tools_refuse_what_they_cannot_do() {
    let (mut state, id, mut viewer) = editable();
    let versions = state.node(id).unwrap().history.versions().len();
    for tool in ["put_annotation_on_bench", "delete_annotation"] {
        for (arguments, expected) in [
            (
                json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": 3 }),
                "edged stores 3 edge annotations, so there is no annotation_index 3",
            ),
            (
                json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": u64::MAX }),
                "annotation_index",
            ),
            (
                json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": "0" }),
                "annotation_index",
            ),
            (
                json!({ "reconstruction_label": "edged", "annotation_kind": "edge" }),
                "needs annotation_index.",
            ),
            (
                json!({ "reconstruction_label": "edged", "annotation_index": 0 }),
                "needs annotation_kind.",
            ),
            (
                json!({ "annotation_kind": "edge", "annotation_index": 0 }),
                "reconstruction_label",
            ),
            (
                json!({ "reconstruction_label": "nowhere", "annotation_kind": "edge", "annotation_index": 0 }),
                "nowhere",
            ),
            (
                json!({
                    "reconstruction_label": "edged",
                    "annotation_index": 0,
                    "annotation_kind": "corner",
                }),
                "does not know the annotation_kind \"corner\"",
            ),
        ] {
            let error = refused_call(&mut state, &mut viewer, tool, arguments.clone());
            assert!(error.0.contains(expected), "{tool} {arguments}: {error}");
        }
    }

    let good = json!({
        "reconstruction_label": "edged",
        "camera_image": 2,
        "pixel": [14.6, 20.2],
        "tangent": [1.0, 0.0],
        "surface_left": true,
        "surface_right": false,
    });
    for (key, value, expected) in [
        ("camera_image", json!(99), "99"),
        (
            "pixel",
            json!([1920.0, 20.0]),
            "Cannot start an edge there: vertex 0's pixel (1920, 20) is outside image 2, which \
             is [0, 1920) x [0, 1080).",
        ),
        ("pixel", json!([1.0]), "pixel"),
        ("pixel", json!("here"), "pixel"),
        (
            "tangent",
            json!([0.0, 0.0]),
            "Cannot start an edge there: vertex 0's tangent (0, 0) is not a direction: it must \
             be finite and not zero.",
        ),
        ("tangent", json!([1.0, 0.0, 0.0]), "tangent"),
        ("tangent", json!(["a", "b"]), "tangent"),
        ("tangent", json!(1.0), "tangent"),
        (
            "surface_left",
            json!(false),
            "Cannot start an edge there: vertex 0 has neither side flag set: a vertex states a \
             surface to the left of the edge, to the right, or both.",
        ),
        ("surface_left", json!("yes"), "surface_left"),
        ("surface_right", json!(1), "surface_right"),
    ] {
        let mut arguments = good.clone();
        arguments[key] = value;
        let error = refused_call(
            &mut state,
            &mut viewer,
            "create_bench_edge",
            arguments.clone(),
        );
        assert!(error.0.contains(expected), "{arguments}: {error}");
    }
    for missing in [
        "reconstruction_label",
        "camera_image",
        "pixel",
        "tangent",
        "surface_left",
        "surface_right",
    ] {
        let mut arguments = good.clone();
        arguments.as_object_mut().unwrap().remove(missing);
        let error = refused_call(&mut state, &mut viewer, "create_bench_edge", arguments);
        assert!(error.0.contains(missing), "{missing}: {error}");
    }
    assert_eq!(state.node(id).unwrap().history.versions().len(), versions);

    // An item that is missing, and one of another kind.
    let none_focused = refused_call(
        &mut state,
        &mut viewer,
        "commit_bench_annotation",
        json!({ "reconstruction_label": "edged" }),
    );
    assert!(
        none_focused
            .0
            .starts_with("No item on edged's bench is focused."),
        "{none_focused}"
    );
    let track = call(
        &mut state,
        &mut viewer,
        "create_bench_track",
        json!({ "reconstruction_label": "edged", "point": 0 }),
    );
    let track = track["item"].as_str().unwrap().to_string();
    for (tool, arguments, expected) in [
        (
            "commit_bench_annotation",
            json!({ "reconstruction_label": "edged", "item": 7 }),
            "item".to_string(),
        ),
        (
            "get_annotation",
            json!({ "item": track }),
            format!("{track} is a track, not an annotation."),
        ),
        (
            "commit_bench_annotation",
            json!({ "reconstruction_label": "edged", "item": track }),
            format!("{track} is a track, not an annotation."),
        ),
        (
            "set_bench_annotation_label",
            json!({ "reconstruction_label": "edged", "item": track, "label": "rim" }),
            format!("{track} is a track, not an annotation."),
        ),
        (
            "get_annotation",
            json!({ "item": "nope" }),
            "Nothing on edged's bench is called nope.".to_string(),
        ),
        (
            "get_annotation",
            json!({}),
            "Name a stored annotation with annotation_kind and annotation_index, or an item on the \
             bench with item."
                .to_string(),
        ),
    ] {
        let error = refused_call(&mut state, &mut viewer, tool, arguments.clone());
        assert!(error.0.contains(&expected), "{tool} {arguments}: {error}");
    }
    // And the reads of a track and of a distance say what an edge item is.
    call(
        &mut state,
        &mut viewer,
        "put_annotation_on_bench",
        json!({ "reconstruction_label": "edged", "annotation_kind": "edge", "annotation_index": 0 }),
    );
    let error = refused_call(
        &mut state,
        &mut viewer,
        "get_bench_track",
        json!({ "reconstruction_label": "edged", "track": "edge #0" }),
    );
    assert_eq!(
        error.0,
        "edge #0 is an edge, not a track. Read it with get_annotation and item."
    );
    let error = refused_call(
        &mut state,
        &mut viewer,
        "get_distance_endpoint_views",
        json!({ "reconstruction_label": "edged", "item": "edge #0", "endpoint": "a" }),
    );
    assert!(
        error.0.contains("edge #0 is an edge, not a distance."),
        "{error}"
    );
}

/// `list_annotations` gives the distances and then the edges, each numbered
/// within its kind, and counts both kinds.
#[test]
fn list_annotations_gives_the_distances_and_then_the_edges() {
    let (mut state, _, mut viewer) = measured_and_edged();
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 5, "edge": 3 })
    );
    let named: Vec<Value> = listed["annotations"]
        .as_array()
        .expect("an array")
        .iter()
        .map(|row| json!([row["annotation_kind"], row["annotation_index"]]))
        .collect();
    let distances = (0..5).map(|index| json!(["distance", index]));
    let edges = (0..3).map(|index| json!(["edge", index]));
    assert_eq!(named, distances.chain(edges).collect::<Vec<_>>());
}

// ── `select_annotation` and the one selection ────────────────────────────

/// A reconstruction that stores five measurements and three edges.
fn measured_and_edged() -> (AppState, crate::scene::ReconId, Viewer3D) {
    let (state, id) = crate::annotations::edge::fixture::measured_and_edged_state();
    (state, id, Viewer3D::new())
}

/// The selection block names the focused edge item's selected vertex as
/// `vertex`, null with none selected.
#[test]
fn the_selection_block_names_the_selected_vertex() {
    let (mut state, id, mut viewer) = measured_and_edged();
    let edge = EdgeRef::new(id, 1);
    state.put_annotation_on_bench(edge).unwrap();
    let mut selected = |state: &mut AppState| {
        call(state, &mut viewer, "get_scene", json!({}))["selection"]["vertex"].clone()
    };
    assert_eq!(selected(&mut state), Value::Null);
    state.click_item_vertex(id, 1, crate::click::Click::Select);
    assert_eq!(selected(&mut state), 1);
}

/// `select_annotation` selects the edge as a row click does and answers the
/// selection block. It replaces a selected distance and its endpoint, and a
/// distance replaces the selected edge: the block names the one selected
/// annotation with its kind. `clear_selection` clears either.
#[test]
fn select_annotation_selects_the_edge_and_replaces_a_selected_measurement() {
    let (mut state, id, mut viewer) = measured_and_edged();
    let reply = call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "distance", "annotation_index": 4, "vertex": 0 }),
    );
    assert_eq!(
        reply["selection"]["annotation"],
        json!({
            "reconstruction_label": "measured",
            "annotation_kind": "distance",
            "annotation_index": 4,
        }),
        "test setup"
    );
    assert_eq!(reply["selection"]["vertex"], 0, "test setup");
    let image = reply["selection"]["camera_image"].clone();
    assert_eq!(image["index"], 1, "test setup");
    let rows_before = state.action_log.entries().count();

    let reply = call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "reconstruction_label": "measured", "annotation_kind": "edge", "annotation_index": 1 }),
    );
    assert_eq!(
        reply["selection"]["annotation"],
        json!({
            "reconstruction_label": "measured",
            "annotation_kind": "edge",
            "annotation_index": 1,
        })
    );
    assert_eq!(reply["selection"]["vertex"], Value::Null);
    assert_eq!(
        reply["selection"]["camera_image"], image,
        "selecting an edge moved the image"
    );
    assert_eq!(state.selected_edge(), Some(EdgeRef::new(id, 1)));
    let rows: Vec<String> = state
        .action_log
        .entries()
        .skip(rows_before)
        .map(|e| e.text.clone())
        .collect();
    assert_eq!(
        rows,
        ["Selected edge #1 in measured"],
        "one row for the edge, and none for the measurement it replaced"
    );
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(scene["selection"], reply["selection"]);

    // The label defaults to the selected reconstruction.
    let reply = call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 2 }),
    );
    assert_eq!(reply["selection"]["annotation"]["annotation_index"], 2);

    let reply = call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "distance", "annotation_index": 0 }),
    );
    assert_eq!(
        reply["selection"]["annotation"],
        json!({
            "reconstruction_label": "measured",
            "annotation_kind": "distance",
            "annotation_index": 0,
        })
    );

    call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 0 }),
    );
    assert!(state.selected_edge().is_some(), "test setup");
    let reply = call(&mut state, &mut viewer, "clear_selection", json!({}));
    assert_eq!(reply["selection"]["annotation"], Value::Null);
    for gone in ["measurement", "measurement_endpoint", "edge_vertex"] {
        assert_eq!(reply["selection"].get(gone), None, "{gone}");
    }
}

/// `select_annotation` naming a vertex selects the edge, the vertex and the
/// image it is in, as a click on the vertex's row in Annotation View does. One
/// the edge does not have is refused with the count, in the same words as a
/// distance's, and selects nothing.
#[test]
fn a_selection_tool_selects_a_vertex_the_annotation_has() {
    let (mut state, id, mut viewer) = measured_and_edged();
    let vertices =
        crate::annotations::edge::edge_rows(&state.node(id).unwrap().recon().image_set.annotations)
            .remove(1)
            .vertices;
    let last = vertices.len() - 1;
    let reply = call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 1, "vertex": last }),
    );
    assert_eq!(reply["selection"]["annotation"]["annotation_kind"], "edge");
    assert_eq!(reply["selection"]["annotation"]["annotation_index"], 1);
    assert_eq!(reply["selection"]["vertex"], last);
    assert_eq!(
        reply["selection"]["camera_image"]["index"],
        vertices[last].image
    );

    for (tool, arguments, expected) in [
        (
            "select_annotation",
            json!({ "annotation_kind": "edge", "annotation_index": 0, "vertex": 60 }),
            "edge #0 has 3 vertices, so there is no vertex 60".to_string(),
        ),
        (
            "select_annotation",
            json!({ "annotation_kind": "distance", "annotation_index": 0, "vertex": 2 }),
            "distance #0 has 2 vertices, so there is no vertex 2".to_string(),
        ),
        (
            "select_annotation",
            json!({ "annotation_kind": "distance", "annotation_index": 0, "vertex": "a" }),
            "select_annotation wants vertex to be a whole number, zero or more".to_string(),
        ),
        (
            "select_annotation",
            json!({ "annotation_kind": "distance", "annotation_index": 0, "endpoint": "a" }),
            "has no argument \"endpoint\"".to_string(),
        ),
    ] {
        let error = refused_call(&mut state, &mut viewer, tool, arguments.clone());
        assert!(error.0.contains(&expected), "{tool} {arguments}: {error}");
        assert_eq!(state.selected_edge(), Some(EdgeRef::new(id, 1)));
        assert_eq!(state.selected_annotation_vertex(), Some(last));
    }

    // With the edge's item focused the vertices are the item's.
    state.set_annotation_auto_commit(false);
    state.put_annotation_on_bench(EdgeRef::new(id, 0)).unwrap();
    let remove = EdgeStep::RemoveVertex { vertex: 0 };
    for held in ["edge #0 has 2 vertices,", "edge #0 has 1 vertex,"] {
        state.step_bench_edge(id, "edge #0", &remove).unwrap();
        let error = refused_call(
            &mut state,
            &mut viewer,
            "select_annotation",
            json!({ "annotation_kind": "edge", "annotation_index": 0, "vertex": 2 }),
        );
        assert!(error.0.contains(held), "{error}");
    }
}

/// Selecting an edge unfocuses a focused distance item, and an edge item
/// that came from another edge, and keeps the item that came
/// from the edge it selects.
#[test]
fn select_annotation_unfocuses_an_item_it_is_not_the_origin_of() {
    let (mut state, id, mut viewer) = measured_and_edged();
    call(
        &mut state,
        &mut viewer,
        "put_annotation_on_bench",
        json!({ "reconstruction_label": "measured", "annotation_kind": "distance", "annotation_index": 0 }),
    );
    assert_eq!(
        state.focused_item_label(id),
        Some("distance #0"),
        "test setup"
    );
    call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 1 }),
    );
    assert_eq!(state.focused_item_label(id), None);

    call(
        &mut state,
        &mut viewer,
        "put_annotation_on_bench",
        json!({ "reconstruction_label": "measured", "annotation_kind": "edge", "annotation_index": 1 }),
    );
    assert_eq!(state.focused_item_label(id), Some("edge #1"), "test setup");
    call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 1 }),
    );
    assert_eq!(state.focused_item_label(id), Some("edge #1"));
    call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 0 }),
    );
    assert_eq!(state.focused_item_label(id), None);
}

/// `select_annotation` answers a sentence, and selects nothing, for an index
/// that is negative, fractional, too large for a number, past the rows, null
/// or of another type, for a kind or a reconstruction it does not know, and
/// for an argument it does not have; it refuses the same index of either kind
/// in the same words.
#[test]
fn select_annotation_refuses_what_it_cannot_select_and_changes_nothing() {
    let (mut state, id, mut viewer) = measured_and_edged();
    let selected = EdgeRef::new(id, 0);
    state.select_annotation(selected);
    for (arguments, expected) in [
        (
            json!({ "annotation_kind": "edge", "annotation_index": -1 }),
            "select_annotation wants annotation_index to be a whole number, zero or more",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": 1.5 }),
            "select_annotation wants annotation_index to be a whole number, zero or more",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": 1e30 }),
            "select_annotation wants annotation_index to be a whole number, zero or more",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": "1" }),
            "select_annotation wants annotation_index to be a whole number, zero or more",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": [1] }),
            "select_annotation wants annotation_index to be a whole number, zero or more",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": null }),
            "select_annotation needs annotation_index.",
        ),
        (
            json!({ "annotation_kind": "edge" }),
            "select_annotation needs annotation_index.",
        ),
        (
            json!({ "annotation_index": 1 }),
            "select_annotation needs annotation_kind.",
        ),
        (json!({}), "select_annotation needs annotation_kind."),
        (
            json!({ "annotation_kind": "edge", "annotation_index": u64::MAX }),
            "measured stores 3 edge annotations, so there is no annotation_index \
             18446744073709551615",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": 3 }),
            "measured stores 3 edge annotations, so there is no annotation_index 3",
        ),
        (
            json!({ "annotation_index": 1, "annotation_kind": "corner" }),
            "does not know the annotation_kind \"corner\"",
        ),
        (
            json!({ "annotation_index": 1, "annotation_kind": 7 }),
            "select_annotation wants annotation_kind to be",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": 1, "reconstruction_label": "nowhere" }),
            "No loaded reconstruction is labelled \"nowhere\"",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": 1, "reconstruction_label": 4 }),
            "select_annotation wants reconstruction_label to be",
        ),
        (
            json!({ "annotation_kind": "edge", "annotation_index": 1, "endpoint": "a" }),
            "has no argument \"endpoint\"",
        ),
    ] {
        let error = refused_call(
            &mut state,
            &mut viewer,
            "select_annotation",
            arguments.clone(),
        );
        assert!(error.0.contains(expected), "{arguments}: {error}");
        assert_eq!(
            state.selected_edge(),
            Some(selected),
            "{arguments} changed the selection"
        );
    }

    // A bad index of either kind is refused in the same form.
    for index in [json!(-1), json!(1.5), json!("1"), json!(null), json!(9)] {
        let edge = refused_call(
            &mut state,
            &mut viewer,
            "select_annotation",
            json!({ "annotation_kind": "edge", "annotation_index": index }),
        );
        let distance = refused_call(
            &mut state,
            &mut viewer,
            "select_annotation",
            json!({ "annotation_kind": "distance", "annotation_index": index }),
        );
        assert_eq!(
            edge.0,
            distance
                .0
                .replace("5 distance annotations", "3 edge annotations"),
            "{index}"
        );
    }
}

/// A reconstruction that stores no annotation refuses every index with the
/// count, and so does one whose columns disagree in length, past the edges
/// its columns hold.
#[test]
fn select_annotation_on_a_reconstruction_with_no_annotations_is_refused() {
    let (mut state, _, mut viewer) = measured_and_edged();
    let none = state.append_node(crate::scene::SceneNode::demo(
        sfmtool_core::SfmrReconstruction::demo(8),
    ));
    let label = state.node(none).unwrap().label.clone();
    let before = state.selected_recon;
    let error = refused_call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "reconstruction_label": label, "annotation_kind": "edge", "annotation_index": 0 }),
    );
    assert_eq!(
        error.0,
        format!("{label} stores 0 edge annotations, so there is no annotation_index 0")
    );
    assert_eq!(
        state.selected_recon, before,
        "a refusal moved the selection"
    );
    assert_eq!(state.selected_edge(), None);

    let mut recon = crate::annotations::edge::fixture::edged_reconstruction();
    let edge = recon.image_set.annotations.edge.as_mut().unwrap();
    edge.vertex_counts[2] = 50;
    edge.labels.truncate(2);
    let odd = state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("odd.sfmr"),
        recon,
    ));
    let reply = call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "reconstruction_label": "odd", "annotation_kind": "edge", "annotation_index": 2 }),
    );
    assert_eq!(reply["selection"]["annotation"]["annotation_index"], 2);
    assert_eq!(state.selected_edge(), Some(EdgeRef::new(odd, 2)));
    let error = refused_call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "reconstruction_label": "odd", "annotation_kind": "edge", "annotation_index": 3 }),
    );
    assert!(error.0.contains("odd stores 3 edge annotations"), "{error}");
}

/// A selection pushes no version, so `select_annotation` is taken while a
/// background task holds the node, for either kind, and a refusal then is
/// still its own sentence.
#[test]
fn select_annotation_is_taken_while_a_task_holds_the_node() {
    use crate::background::{Finished, Operation};
    let (mut state, id, mut viewer) = measured_and_edged();
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    assert!(state.busy_refusal(id).is_some(), "test setup");
    let reply = call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "distance", "annotation_index": 1 }),
    );
    assert_eq!(
        reply["selection"]["annotation"]["annotation_kind"],
        "distance"
    );
    assert_eq!(reply["selection"]["annotation"]["annotation_index"], 1);
    let reply = call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 2 }),
    );
    assert_eq!(reply["selection"]["annotation"]["annotation_kind"], "edge");
    assert_eq!(reply["selection"]["annotation"]["annotation_index"], 2);
    let error = refused_call(
        &mut state,
        &mut viewer,
        "select_annotation",
        json!({ "annotation_kind": "edge", "annotation_index": 3 }),
    );
    assert_eq!(
        error.0,
        "measured stores 3 edge annotations, so there is no annotation_index 3"
    );
    assert_eq!(state.selected_edge(), Some(EdgeRef::new(id, 2)));
}
