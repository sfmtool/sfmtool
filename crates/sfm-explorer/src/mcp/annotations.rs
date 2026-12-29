// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The annotation tools: `list_annotations` and `get_annotation`, which read
//! the annotations a reconstruction stores, as the Scene tree's Annotations
//! rows list them.
//!
//! Both report what the file stores and nothing derived from it: a vertex is
//! its image, its pixel, its tangent and its two side flags, with no 3D
//! position.

use serde_json::{json, Value};
use sfmtool_core::EdgeAnnotationRow;

use super::{resolve_reconstruction, JsonReply, ToolError};
use crate::annotations::{self, AnnotationKind, AnnotationRef};
use crate::scene::SceneNode;
use crate::state::AppState;

/// `list_annotations`: every annotation of every kind of one reconstruction,
/// each as its Scene tree row shows it.
pub(super) fn list_annotations(state: &AppState, reconstruction_label: Option<&str>) -> JsonReply {
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let stored = node.edited().annotations();
    let listed: Vec<Value> = annotations::edge_rows(stored)
        .iter()
        .enumerate()
        .map(|(index, row)| summary(AnnotationRef::edge(id, index), row))
        .collect();
    Ok(json!({
        "reconstruction_label": node.label,
        "annotation_counts": counts(node.edited()),
        "annotations": listed,
    }))
}

/// `get_annotation`: one annotation whole. For an edge, `list_annotations`'
/// fields and then every vertex in order, each with its image, pixel, tangent
/// and side flags as the file stores them.
pub(super) fn get_annotation(
    state: &AppState,
    reconstruction_label: Option<&str>,
    kind: AnnotationKind,
    index: usize,
) -> JsonReply {
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let stored = node.edited().annotations();
    let count = kind.count(stored);
    let row = match kind {
        AnnotationKind::Edge => annotations::edge_rows(stored).into_iter().nth(index),
    };
    let Some(row) = row else {
        return Err(ToolError::new(format!(
            "{} stores {count} {} annotation{}, so there is no annotation_index {index}",
            node.label,
            kind.name(),
            if count == 1 { "" } else { "s" }
        )));
    };
    let mut out = summary(AnnotationRef::edge(id, index), &row);
    let vertices: Vec<Value> = row
        .vertices
        .iter()
        .enumerate()
        .map(|(vertex, v)| vertex_detail(node, vertex, v))
        .collect();
    out.as_object_mut()
        .expect("a summary is an object")
        .insert("vertices".into(), Value::Array(vertices));
    Ok(out)
}

/// A reconstruction's `annotation_counts` block: how many annotations of each
/// kind it stores.
pub(super) fn counts(edited: &sfmtool_core::EditedReconstruction) -> Value {
    let annotations = edited.annotations();
    Value::Object(
        AnnotationKind::ALL
            .into_iter()
            .map(|kind| (kind.name().to_string(), json!(kind.count(annotations))))
            .collect(),
    )
}

/// One edge as `list_annotations` lists it: its kind and index, its label,
/// the Scene tree row's text, and how many vertices it has in how many
/// images.
fn summary(annotation: AnnotationRef, row: &EdgeAnnotationRow) -> Value {
    json!({
        "annotation_kind": annotation.kind.name(),
        "annotation_index": annotation.index(),
        "label": row.label,
        "row_text": annotations::row_text(annotation, row),
        "vertex_count": row.vertices.len(),
        "camera_image_count": annotations::image_count(row),
    })
}

/// One vertex of an edge as `get_annotation` gives it.
fn vertex_detail(node: &SceneNode, vertex: usize, v: &sfmtool_core::EdgeVertex) -> Value {
    json!({
        "vertex": vertex,
        "camera_image": v.image,
        "camera_image_name": node
            .recon()
            .image_set
            .images
            .get(v.image as usize)
            .map(|image| image.name.clone()),
        "pixel": v.xy,
        "tangent": v.tangent_xy,
        "surface_left": v.surface_left,
        "surface_right": v.surface_right,
    })
}
