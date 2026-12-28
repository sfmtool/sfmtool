// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The annotation tools on the fixture in `crate::annotations::fixture`:
//! `get_scene`'s counts and selection block, `list_annotations` and
//! `get_annotation`, their refusals, and what they list after an image is
//! deleted and after the images are sorted.

use super::*;
use crate::annotations::fixture::{ALONG_X, SLANTED};
use crate::annotations::AnnotationRef;

fn edged() -> (AppState, crate::scene::ReconId, Viewer3D) {
    let (state, id) = crate::annotations::fixture::edged_state();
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
    assert_eq!(scene["scene"][0]["annotation_counts"], json!({ "edge": 3 }));
    assert_eq!(scene["scene"][1]["annotation_counts"], json!({ "edge": 0 }));
}

/// `list_annotations` gives each edge the row the Scene tree draws, with its
/// handle and its counts, and an empty list for a reconstruction that stores
/// no annotations.
#[test]
fn list_annotations_gives_each_row() {
    let (mut state, _, mut viewer) = edged();
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(listed["reconstruction_label"], "edged");
    assert_eq!(listed["annotation_counts"], json!({ "edge": 3 }));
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
            },
            {
                "annotation_kind": "edge",
                "annotation_index": 1,
                "label": "sill",
                "row_text": "Edge #1  sill  2 vertices in 2 images",
                "vertex_count": 2,
                "camera_image_count": 2,
            },
            {
                "annotation_kind": "edge",
                "annotation_index": 2,
                "label": "eave",
                "row_text": "Edge #2  eave  3 vertices in 2 images",
                "vertex_count": 3,
                "camera_image_count": 2,
            },
        ])
    );

    let mut state = AppState::new();
    state.append_node(crate::scene::SceneNode::demo(
        sfmtool_core::SfmrReconstruction::demo(8),
    ));
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(listed["annotation_counts"], json!({ "edge": 0 }));
    assert_eq!(listed["annotations"], json!([]));
}

/// `get_annotation` gives an edge's label and, per vertex, the image, the
/// pixel, the tangent and the two side flags as the file stores them, and no
/// position.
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
            },
            {
                "vertex": 1,
                "camera_image": 2,
                "camera_image_name": "image_002.jpg",
                "pixel": [14.0, 20.0],
                "tangent": SLANTED,
                "surface_left": false,
                "surface_right": true,
            },
        ])
    );

    // The kind defaults to edge, and each vertex keeps its own flags.
    let ridge = call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "annotation_index": 0 }),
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
    assert!(
        vertices
            .iter()
            .all(|v| v.get("position").is_none() && v.get("resolution").is_none()),
        "{ridge}"
    );
}

/// A call the tools cannot answer is refused with a sentence, never a panic:
/// an index past the rows, a reconstruction that stores no annotations, an
/// unknown kind, a missing or mistyped index, and an unknown reconstruction.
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
        json!({ "reconstruction_label": "edged", "annotation_index": 3 }),
    );
    assert_eq!(
        past.0,
        "edged stores 3 edge annotations, so there is no annotation_index 3"
    );
    let none = refused_call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "reconstruction_label": plain_label, "annotation_index": 0 }),
    );
    assert_eq!(
        none.0,
        format!("{plain_label} stores 0 edge annotations, so there is no annotation_index 0")
    );
    let huge = refused_call(
        &mut state,
        &mut viewer,
        "get_annotation",
        json!({ "reconstruction_label": "edged", "annotation_index": u64::MAX }),
    );
    assert!(huge.0.contains("annotation_index"), "{huge}");

    for (arguments, expected) in [
        (
            json!({ "annotation_kind": "corner", "annotation_index": 0 }),
            "does not know the annotation_kind \"corner\"",
        ),
        (json!({}), "annotation_index"),
        (json!({ "annotation_index": "0" }), "annotation_index"),
        (json!({ "annotation_index": -1 }), "annotation_index"),
        (json!({ "annotation_index": 0.5 }), "annotation_index"),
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
            json!({ "reconstruction_label": "nowhere", "annotation_index": 0 }),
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
    let mut recon = crate::annotations::fixture::edged_reconstruction();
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
        json!({ "annotation_index": 2 }),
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
    state.select_annotation(AnnotationRef::edge(id, 2));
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
    state.select_annotation(AnnotationRef::edge(id, 2));
    call(
        &mut state,
        &mut viewer,
        "delete_camera_image",
        json!({ "reconstruction_label": "edged", "camera_image": 1 }),
    );
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(listed["annotation_counts"], json!({ "edge": 2 }));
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
        json!({ "annotation_index": 0 }),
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
    assert_eq!(scene["scene"][0]["annotation_counts"], json!({ "edge": 2 }));
    assert_eq!(scene["selection"]["annotation"]["annotation_index"], 1);

    call(
        &mut state,
        &mut viewer,
        "undo",
        json!({ "reconstruction_label": "edged" }),
    );
    let listed = call(&mut state, &mut viewer, "list_annotations", json!({}));
    assert_eq!(listed["annotation_counts"], json!({ "edge": 3 }));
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
        crate::annotations::fixture::with_edges(reversed),
    ));
    let mut viewer = Viewer3D::new();
    let places = |state: &mut AppState, viewer: &mut Viewer3D| -> Vec<(u64, String)> {
        let sill = call(
            state,
            viewer,
            "get_annotation",
            json!({ "annotation_index": 1 }),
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
    assert_eq!(listed["annotation_counts"], json!({ "edge": 3 }));
}
