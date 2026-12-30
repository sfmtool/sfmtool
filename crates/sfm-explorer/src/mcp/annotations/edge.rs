// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The tools of an edge alone, `create_bench_edge` and the step tools of an
//! edge item ([`step_bench_edge`]), each one `AppState` call
//! ([`crate::bench::annotation::edge`]); and what an edge adds to the document
//! every annotation has ([`super::document`]).
//!
//! A vertex is its image, its pixel, its tangent and its two side flags, as
//! the file stores them or the item holds them, with no 3D position. One thing
//! is derived, for a vertex of an item only: the tangent core's
//! `offer_edge_vertex_tangent` offers for it ([`offered_tangent`]).

use serde_json::{json, Map, Value};
use sfmtool_core::bench::{
    offer_edge_vertex_tangent, EdgeSides, EdgeTangentOffer, EditableAnnotation,
};
use sfmtool_core::EdgeAnnotationRow;

use super::super::{resolve_camera_image, resolve_reconstruction, CameraImageSel, JsonReply};
use super::{
    edited_with, insert_annotation, insert_auto_commit, item_target, vertex_place, Detail, Fields,
    StoredFields,
};
use crate::annotations::{edge, EdgeRef};
use crate::bench::annotation::EdgeStep;
use crate::scene::SceneNode;
use crate::state::AppState;

/// Every stored edge of `node`, as `list_annotations` lists it.
pub(super) fn listed(node: &SceneNode) -> Vec<StoredFields> {
    edge::edge_rows(node.edited().annotations())
        .into_iter()
        .enumerate()
        .map(|(index, row)| row_fields(node, index, row, Detail::Listed))
        .collect()
}

/// The stored edge at row `index` of `node`, as `get_annotation` gives it.
pub(super) fn stored(node: &SceneNode, index: usize) -> StoredFields {
    let row = edge::edge_rows(node.edited().annotations())
        .into_iter()
        .nth(index)
        .expect("resolved against the rows");
    row_fields(node, index, row, Detail::Whole)
}

/// One stored edge: its row's text, and each vertex with its tangent and side
/// flags where it is asked for whole.
fn row_fields(
    node: &SceneNode,
    index: usize,
    row: EdgeAnnotationRow,
    detail: Detail,
) -> StoredFields {
    let vertices = row
        .vertices
        .iter()
        .enumerate()
        .map(|(vertex, v)| {
            let mut out = vertex_place(node, vertex, v.image, json!(v.xy));
            if detail == Detail::Whole {
                insert_direction(&mut out, v.tangent_xy, v.surface_left, v.surface_right);
            }
            Value::Object(out)
        })
        .collect();
    StoredFields {
        row_text: edge::row_text(EdgeRef::new(node.id, index), &row),
        fields: Fields {
            images: row.vertices.iter().map(|v| v.image).collect(),
            vertices,
            own: Map::new(),
            label: row.label,
        },
    }
}

/// The edge item `item` of `node`'s bench, as `get_annotation` gives it: its
/// vertices as the item holds them ([`item_vertex`]). A pixel is the item's
/// own `float64`, which a commit narrows to the file's `float32`.
pub(super) fn item(node: &SceneNode, item: &EditableAnnotation) -> Fields {
    Fields {
        label: item.label.clone(),
        images: item
            .as_edge()
            .into_iter()
            .flat_map(|edge| edge.vertices.iter().map(|v| v.image))
            .collect(),
        vertices: (0..item.vertex_count())
            .filter_map(|vertex| item_vertex(node, item, vertex))
            .collect(),
        own: Map::new(),
    }
}

/// Insert a vertex's tangent and side flags.
fn insert_direction(vertex: &mut Map<String, Value>, tangent: [f32; 2], left: bool, right: bool) {
    vertex.insert("tangent".into(), json!(tangent));
    vertex.insert("surface_left".into(), json!(left));
    vertex.insert("surface_right".into(), json!(right));
}

/// Vertex `vertex` of an edge item as `get_annotation` and the step tools give
/// it: a stored vertex's fields, and `offered_tangent`
/// ([`offered_tangent`]). `None` for an index past the vertices.
fn item_vertex(node: &SceneNode, item: &EditableAnnotation, vertex: usize) -> Option<Value> {
    let v = item.as_edge()?.vertices.get(vertex)?;
    let mut out = vertex_place(node, vertex, v.image, json!(v.pixel));
    insert_direction(&mut out, v.tangent, v.sides.left, v.sides.right);
    out.insert("offered_tangent".into(), offered_tangent(item, vertex));
    Some(Value::Object(out))
}

/// The tangent core's `offer_edge_vertex_tangent` offers for vertex `vertex`
/// of an item, worked out from its neighbours in its own image: `tangent`,
/// the unit vector, and `from` (`next_vertex`, `previous_vertex` or
/// `bisector`), with `reason` null; or `tangent` and `from` null and `reason`
/// the sentence that says why there is no offer.
///
/// It is an offer and no part of what the item holds: the vertex's own
/// `tangent` is beside it, and a caller that wants the offer passes it to
/// `set_bench_edge_vertex_tangent`.
fn offered_tangent(edge: &EditableAnnotation, vertex: usize) -> Value {
    match offer_edge_vertex_tangent(edge, vertex) {
        Ok(EdgeTangentOffer::Tangent { tangent, from }) => json!({
            "tangent": tangent,
            "from": from.name(),
            "reason": null,
        }),
        Ok(offer) => json!({ "tangent": null, "from": null, "reason": offer.reason() }),
        Err(refusal) => json!({ "tangent": null, "from": null, "reason": refusal.to_string() }),
    }
}

/// `create_bench_edge`: a new edge item on the node's bench with one vertex,
/// at `pixel` of the camera image named with the tangent and the side flags
/// given, focused ([`AppState::start_edge`]). The reply names the item,
/// carries the vertex as the item holds it, the tangent normalised, and says
/// what became of the commit ([`insert_auto_commit`]).
pub(in crate::mcp) fn create_bench_edge(
    state: &mut AppState,
    reconstruction_label: &str,
    selector: &CameraImageSel,
    pixel: [f64; 2],
    tangent: [f64; 2],
    sides: EdgeSides,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let image = resolve_camera_image(state, id, selector)?;
    let (mut reply, started) = edited_with(state, id, |state| {
        state.start_edge(image, pixel, tangent, sides)
    })?;
    let item = started.label;
    let held = state
        .bench_edge(id, &item)
        .and_then(|edge| edge.as_edge()?.vertices.first().copied());
    insert_auto_commit(&mut reply, state, &started.commit);
    reply.insert("item".into(), json!(item));
    reply.insert("camera_image".into(), json!(image.index()));
    reply.insert("pixel".into(), json!(pixel));
    reply.insert("tangent".into(), json!(held.map(|v| v.tangent)));
    reply.insert("surface_left".into(), json!(sides.left));
    reply.insert("surface_right".into(), json!(sides.right));
    Ok(Value::Object(reply))
}

/// One step tool of an edge item
/// ([`AppState::step_bench_edge`]), on the item named or the focused
/// one.
///
/// The reply is the edit reply (`changed` false and a `report` where the item
/// already held what was asked for), with `item`, the annotation's own label
/// as `annotation_label`, `vertex_count`, and, for a step that adds or
/// changes one vertex, that vertex as the item holds it after the call
/// ([`item_vertex`]), and what became of the commit
/// ([`insert_auto_commit`]). A vertex added with no `tangent` given carries
/// `tangent_from`, which neighbours its tangent was worked out from, and one
/// added with a tangent carries `tangent_from: "argument"`.
pub(in crate::mcp) fn step_bench_edge(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    step: EdgeStep,
) -> JsonReply {
    let (id, item) = item_target(state, reconstruction_label, named)?;
    let (mut reply, done) =
        edited_with(state, id, |state| state.step_bench_edge(id, &item, &step))?;
    insert_annotation(&mut reply, state, id, &item)?;
    insert_auto_commit(&mut reply, state, &done.commit);
    let node = state.node(id).expect("resolved by the target");
    let vertex = done
        .vertex
        .and_then(|vertex| item_vertex(node, state.bench_edge(id, &item)?, vertex));
    if let Some(vertex) = vertex {
        reply.insert("vertex".into(), vertex);
    }
    if matches!(step, EdgeStep::AddVertex { .. }) {
        let from = done.tangent_from.map_or("argument", |from| from.name());
        reply.insert("tangent_from".into(), json!(from));
    }
    Ok(Value::Object(reply))
}

/// `add_bench_edge_vertex`: one more vertex on an edge item, at `pixel` of
/// the camera image named, at the end or at the index `vertex`
/// ([`EdgeStep::AddVertex`]).
#[allow(clippy::too_many_arguments)]
pub(in crate::mcp) fn add_bench_edge_vertex(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    vertex: Option<usize>,
    selector: &CameraImageSel,
    pixel: [f64; 2],
    tangent: Option<[f64; 2]>,
    sides: Option<EdgeSides>,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let image = resolve_camera_image(state, id, selector)?.index() as u32;
    let step = EdgeStep::AddVertex {
        vertex,
        image,
        pixel,
        tangent,
        sides,
    };
    step_bench_edge(state, reconstruction_label, named, step)
}

/// `set_bench_edge_vertex`: move vertex `vertex` of an edge item to `pixel`
/// of the camera image named ([`EdgeStep::MoveVertex`]).
pub(in crate::mcp) fn set_bench_edge_vertex(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    vertex: usize,
    selector: &CameraImageSel,
    pixel: [f64; 2],
    tangent: Option<[f64; 2]>,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let image = resolve_camera_image(state, id, selector)?.index() as u32;
    let step = EdgeStep::MoveVertex {
        vertex,
        image,
        pixel,
        tangent,
    };
    step_bench_edge(state, reconstruction_label, named, step)
}
