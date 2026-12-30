// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The annotation tools: `list_annotations` and `get_annotation`, which read
//! the annotations a reconstruction stores, as the Scene tree's Annotations
//! rows list them, and an annotation item on the bench; `select_annotation`,
//! which selects a stored annotation as a click on its row does; and the
//! ones that edit, `put_annotation_on_bench`, `create_bench_edge`, the eight step
//! tools of an item ([`step_bench_annotation`]), `commit_bench_annotation`
//! and `delete_annotation`, each one `AppState` call
//! ([`crate::bench::annotation`]).
//!
//! The reads report what the file stores, or what an item holds: a vertex is
//! its image, its pixel, its tangent and its two side flags, with no 3D
//! position. One thing is derived, for a vertex of an item only: the tangent
//! core's `offer_edge_vertex_tangent` offers for it ([`offered_tangent`]).

use serde_json::{json, Value};
use sfmtool_core::bench::{
    offer_edge_vertex_tangent, BenchItem, EdgeSides, EdgeTangentOffer, EditableAnnotation,
};
use sfmtool_core::EdgeAnnotationRow;

use super::{edit, render, resolve_reconstruction, JsonReply, ToolError};
use crate::annotations::{distinct_images, edge, AnnotationRef, EdgeRef};
use crate::bench::annotation::{AnnotationCommitted, AnnotationItem, EdgeStep};
use crate::bench::another_kind_of_item;
use crate::scene::{ReconId, SceneNode};
use crate::state::AppState;
use distance::insert_auto_commit;
use sfmtool_core::bench::AnnotationKind;

pub(super) mod distance;

/// `list_annotations`: every annotation of every kind of one reconstruction,
/// each as its Scene tree row shows it.
pub(super) fn list_annotations(state: &AppState, reconstruction_label: Option<&str>) -> JsonReply {
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let stored = node.edited().annotations();
    let listed: Vec<Value> = edge::edge_rows(stored)
        .iter()
        .enumerate()
        .map(|(index, row)| summary(EdgeRef::new(id, index), row))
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
///
/// Naming an `item` instead gives an annotation item on the bench as it
/// stands there ([`item_detail`]).
pub(super) fn get_annotation(
    state: &AppState,
    reconstruction_label: Option<&str>,
    kind: AnnotationKind,
    index: Option<usize>,
    item: Option<&str>,
) -> JsonReply {
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let index = match (index, item) {
        (_, Some(item)) => return item_detail(state, id, item),
        (Some(index), None) => index,
        (None, None) => {
            return Err(ToolError::new(
                "Name a stored annotation with annotation_index, or an item on the bench with \
                 item.",
            ))
        }
    };
    let annotation = resolve_annotation(state, id, kind, index)?;
    let node = state.node(id).expect("just resolved");
    let row = match kind {
        AnnotationKind::Edge => edge::edge_rows(node.edited().annotations())
            .into_iter()
            .nth(index)
            .expect("resolved against the rows"),
    };
    let mut out = summary(annotation, &row);
    let vertices: Vec<Value> = row
        .vertices
        .iter()
        .enumerate()
        .map(|(vertex, v)| {
            vertex_detail(
                node,
                vertex,
                v.image,
                json!(v.xy),
                v.tangent_xy,
                v.surface_left,
                v.surface_right,
            )
        })
        .collect();
    out.as_object_mut()
        .expect("a summary is an object")
        .insert("vertices".into(), Value::Array(vertices));
    Ok(out)
}

/// `select_annotation`: select a stored edge as a click on its Scene tree row
/// does, or, naming a vertex, that vertex as a click on its row in Annotation
/// View does, including the reveal of its pixel in Image Detail.
pub(super) fn select_annotation(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
    kind: AnnotationKind,
    index: usize,
    vertex: Option<usize>,
) -> JsonReply {
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let annotation = resolve_annotation(state, id, kind, index)?;
    select(state, annotation.into(), vertex)
}

/// Select `annotation`, of either kind, or its vertex `vertex` where one is
/// named, and answer the `selection` block. A vertex it does not have is
/// refused and selects nothing.
pub(super) fn select(
    state: &mut AppState,
    annotation: AnnotationRef,
    vertex: Option<usize>,
) -> JsonReply {
    match vertex {
        Some(vertex) => {
            let count = state.vertex_count(annotation).unwrap_or(0);
            if vertex >= count {
                return Err(ToolError::new(format!(
                    "{} has {count} {}, so there is no vertex {vertex}",
                    annotation.lower_title(),
                    if count == 1 { "vertex" } else { "vertices" }
                )));
            }
            state.select_vertex(annotation, vertex);
        }
        None => state.select_annotation(annotation),
    }
    render::selection_reply(state)
}

/// The annotation `kind` `index` names in node `id`, or a refusal that says
/// how many there are.
fn resolve_annotation(
    state: &AppState,
    id: ReconId,
    kind: AnnotationKind,
    index: usize,
) -> Result<EdgeRef, ToolError> {
    let node = state.node(id).expect("resolved by the caller");
    let count = kind.count(node.edited().annotations());
    if index >= count {
        return Err(ToolError::new(format!(
            "{} stores {count} {} annotation{}, so there is no annotation_index {index}",
            node.label,
            kind.name(),
            if count == 1 { "" } else { "s" }
        )));
    }
    Ok(match kind {
        AnnotationKind::Edge => EdgeRef::new(id, index),
    })
}

/// The annotation item called `item` on node `id`'s bench, or the sentence
/// that says what the label names instead.
fn bench_edge<'a>(
    state: &'a AppState,
    id: ReconId,
    item: &str,
) -> Result<&'a EditableAnnotation, ToolError> {
    let node = state.node(id).expect("resolved by the caller");
    match node.history.current_bench().get(item) {
        Some(BenchItem::Annotation(annotation)) => Ok(annotation),
        Some(other) => Err(ToolError::new(another_kind_of_item(item, other, "an edge"))),
        None => Err(ToolError::new(format!(
            "Nothing on {}'s bench is called {item}.",
            node.label
        ))),
    }
}

/// `get_bench`'s entry for an annotation item: its kind, the row its origin
/// names at the cursor (null where its commit would append one), its own
/// label, and how many vertices it has in how many images. `get_annotation`
/// with `item` reads it whole.
pub(super) fn bench_entry(
    state: &AppState,
    id: ReconId,
    item: &str,
    annotation: &EditableAnnotation,
) -> Value {
    let origin = state
        .node(id)
        .and_then(|node| AnnotationItem::Edge(annotation).origin_in(node));
    json!({
        "item": item,
        "kind": "annotation",
        "focused": state.focused_item_label(id) == Some(item),
        "annotation_kind": annotation.kind().name(),
        "origin": origin.map(|row| json!({ "annotation_index": row.index() })),
        "label": annotation.label,
        "counts": {
            "vertices": annotation.vertex_count(),
            "camera_images": item_image_count(annotation),
        },
    })
}

/// How many different images the vertices of an annotation item are in.
fn item_image_count(annotation: &EditableAnnotation) -> usize {
    distinct_images(
        annotation
            .as_edge()
            .into_iter()
            .flat_map(|edge| edge.vertices.iter().map(|v| v.image)),
    )
}

/// `get_annotation` naming an item: the annotation item called `item` on node
/// `id`'s bench, as it stands there.
///
/// `get_bench`'s entry for it, with the reconstruction's label, and for an
/// edge its `vertices` in the shape a stored edge's have, each with the
/// tangent offered for it ([`item_vertex`]). A pixel is the item's own
/// `float64`, which a commit narrows to the file's `float32`.
fn item_detail(state: &AppState, id: ReconId, item: &str) -> JsonReply {
    let node = state.node(id).expect("resolved by the caller");
    let annotation = bench_edge(state, id, item)?;
    let mut out = bench_entry(state, id, item, annotation);
    let vertices: Vec<Value> = (0..annotation.vertex_count())
        .filter_map(|vertex| item_vertex(node, annotation, vertex))
        .collect();
    let object = out.as_object_mut().expect("an entry is an object");
    object.insert("reconstruction_label".into(), json!(node.label));
    object.insert("vertices".into(), Value::Array(vertices));
    Ok(out)
}

/// `put_annotation_on_bench`: the Annotations row's double-click without the
/// raise of Annotation View ([`AppState::put_annotation_on_bench`]).
pub(super) fn put_annotation_on_bench(
    state: &mut AppState,
    reconstruction_label: &str,
    kind: AnnotationKind,
    index: usize,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let annotation = resolve_annotation(state, id, kind, index)?;
    let mut put = None;
    let mut reply = edit::edited(state, id, |state| {
        state
            .put_annotation_on_bench(annotation)
            .map(|done| put = Some(done))
    })?;
    let put = put.expect("a put that succeeded named its item");
    let object = reply.as_object_mut().expect("an edit reply is an object");
    if !put.made {
        // The focus pushes no version, so without this the only sentence in
        // the reply would be the `label` of the version the node stands at,
        // which an earlier step wrote; `put_measurement_on_bench` answers the
        // same.
        object.insert(
            "report".into(),
            json!(format!(
                "Put {} on the bench: no effect, it is on the bench already as {}, now the \
                 focused item",
                annotation.lower_title(),
                put.label
            )),
        );
    }
    object.insert("item".into(), json!(put.label));
    Ok(reply)
}

/// `create_bench_edge`: a new edge item on the node's bench with one vertex,
/// at `pixel` of the camera image named with the tangent and the side flags
/// given, focused ([`AppState::start_edge`]). The reply names the item,
/// carries the vertex as the item holds it, the tangent normalised, and says
/// what became of the commit ([`insert_auto_commit`]).
pub(super) fn create_bench_edge(
    state: &mut AppState,
    reconstruction_label: &str,
    selector: &super::CameraImageSel,
    pixel: [f64; 2],
    tangent: [f64; 2],
    sides: EdgeSides,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let image = super::resolve_camera_image(state, id, selector)?;
    let mut started = None;
    let mut reply = edit::edited(state, id, |state| {
        state
            .start_edge(image, pixel, tangent, sides)
            .map(|done| started = Some(done))
    })?;
    let started = started.expect("a start that succeeded named its item");
    let item = started.label;
    let held = state
        .bench_edge(id, &item)
        .and_then(|annotation| annotation.as_edge()?.vertices.first().copied());
    let on = state.annotation_auto_commit;
    let object = reply.as_object_mut().expect("an edit reply is an object");
    insert_auto_commit(object, on, &started.commit, committed_row);
    object.insert("item".into(), json!(item));
    object.insert("camera_image".into(), json!(image.index()));
    object.insert("pixel".into(), json!(pixel));
    object.insert("tangent".into(), json!(held.map(|v| v.tangent)));
    object.insert("surface_left".into(), json!(sides.left));
    object.insert("surface_right".into(), json!(sides.right));
    Ok(reply)
}

/// Vertex `vertex` of an annotation item as `get_annotation` and the step
/// tools give it: a stored vertex's fields ([`vertex_detail`]), the pixel the
/// item's own `float64`, and `offered_tangent` ([`offered_tangent`]). `None`
/// for an index past the vertices.
fn item_vertex(node: &SceneNode, annotation: &EditableAnnotation, vertex: usize) -> Option<Value> {
    let v = annotation.as_edge()?.vertices.get(vertex)?;
    let mut out = vertex_detail(
        node,
        vertex,
        v.image,
        json!(v.pixel),
        v.tangent,
        v.sides.left,
        v.sides.right,
    );
    out.as_object_mut().expect("a vertex is an object").insert(
        "offered_tangent".into(),
        offered_tangent(annotation, vertex),
    );
    Some(out)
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
fn offered_tangent(annotation: &EditableAnnotation, vertex: usize) -> Value {
    match offer_edge_vertex_tangent(annotation, vertex) {
        Ok(EdgeTangentOffer::Tangent { tangent, from }) => json!({
            "tangent": tangent,
            "from": from.name(),
            "reason": null,
        }),
        Ok(offer) => json!({ "tangent": null, "from": null, "reason": offer.reason() }),
        Err(refusal) => json!({ "tangent": null, "from": null, "reason": refusal.to_string() }),
    }
}

/// One step tool of an annotation item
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
pub(super) fn step_bench_annotation(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    step: EdgeStep,
) -> JsonReply {
    let (id, item) = annotation_target(state, reconstruction_label, named)?;
    let mut done = None;
    let mut reply = edit::edited(state, id, |state| {
        state
            .step_bench_edge(id, &item, &step)
            .map(|step| done = Some(step))
    })?;
    let done = done.expect("a step that succeeded said what it did");
    let node = state.node(id).expect("resolved by the target");
    let annotation = bench_edge(state, id, &item)?;
    let on = state.annotation_auto_commit;
    let object = reply.as_object_mut().expect("an edit reply is an object");
    insert_auto_commit(object, on, &done.commit, committed_row);
    object.insert("item".into(), json!(item));
    object.insert("annotation_label".into(), json!(annotation.label));
    object.insert("vertex_count".into(), json!(annotation.vertex_count()));
    if let Some(vertex) = done.vertex.and_then(|v| item_vertex(node, annotation, v)) {
        object.insert("vertex".into(), vertex);
    }
    if matches!(step, EdgeStep::AddVertex { .. }) {
        let from = done.tangent_from.map_or("argument", |from| from.name());
        object.insert("tangent_from".into(), json!(from));
    }
    Ok(reply)
}

/// `add_bench_edge_vertex`: one more vertex on an edge item, at `pixel` of
/// the camera image named, at the end or at the index `vertex`
/// ([`EdgeStep::AddVertex`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn add_bench_edge_vertex(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    vertex: Option<usize>,
    selector: &super::CameraImageSel,
    pixel: [f64; 2],
    tangent: Option<[f64; 2]>,
    sides: Option<EdgeSides>,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let image = super::resolve_camera_image(state, id, selector)?.index() as u32;
    let step = EdgeStep::AddVertex {
        vertex,
        image,
        pixel,
        tangent,
        sides,
    };
    step_bench_annotation(state, reconstruction_label, named, step)
}

/// `set_bench_edge_vertex`: move vertex `vertex` of an edge item to `pixel`
/// of the camera image named ([`EdgeStep::MoveVertex`]).
pub(super) fn set_bench_edge_vertex(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    vertex: usize,
    selector: &super::CameraImageSel,
    pixel: [f64; 2],
    tangent: Option<[f64; 2]>,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let image = super::resolve_camera_image(state, id, selector)?.index() as u32;
    let step = EdgeStep::MoveVertex {
        vertex,
        image,
        pixel,
        tangent,
    };
    step_bench_annotation(state, reconstruction_label, named, step)
}

/// `set_bench_annotation_label`: the label field of Annotation View's edited
/// mode ([`AppState::set_bench_annotation_label`]), on the item named or the
/// focused one. The reply names the item, carries the annotation's label as it
/// stands after the call, and says what became of the commit
/// ([`insert_auto_commit`]).
pub(super) fn set_bench_annotation_label(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    label: &str,
) -> JsonReply {
    let (id, item) = annotation_target(state, reconstruction_label, named)?;
    let mut step = None;
    let mut reply = edit::edited(state, id, |state| {
        state
            .set_bench_annotation_label(id, &item, label)
            .map(|done| step = Some(done))
    })?;
    let step = step.expect("a step that succeeded said what it did");
    let on = state.annotation_auto_commit;
    let count = bench_edge(state, id, &item)?.vertex_count();
    let object = reply.as_object_mut().expect("an edit reply is an object");
    insert_auto_commit(object, on, &step.commit, committed_row);
    object.insert("item".into(), json!(item));
    object.insert("annotation_label".into(), json!(label));
    object.insert("vertex_count".into(), json!(count));
    Ok(reply)
}

/// The node an annotation item tool names, and the item: the one named, or
/// the focused item where none is.
fn annotation_target(
    state: &AppState,
    reconstruction_label: &str,
    named: Option<&str>,
) -> Result<(ReconId, String), ToolError> {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let item = match named {
        Some(item) => item.to_string(),
        None => state
            .focused_item_label(id)
            .map(str::to_string)
            .ok_or_else(|| {
                ToolError::new(format!(
                    "No item on {reconstruction_label}'s bench is focused. Name one with item, \
                     focus one with focus_bench_item, or put one on with \
                     put_annotation_on_bench."
                ))
            })?,
    };
    Ok((id, item))
}

/// `commit_bench_annotation`: write an annotation item into the
/// reconstruction ([`AppState::commit_bench_annotation`]), the item named or
/// the focused item when none is. The reply names the item and the row
/// written.
pub(super) fn commit_bench_annotation(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
) -> JsonReply {
    let (id, item) = annotation_target(state, reconstruction_label, named)?;
    let mut committed = None;
    let mut reply = edit::edited(state, id, |state| {
        state
            .commit_bench_annotation(id, &item)
            .map(|done| committed = Some(done))
    })?;
    let committed = committed.expect("a commit that succeeded named its row");
    let object = reply.as_object_mut().expect("an edit reply is an object");
    object.insert("item".into(), json!(item));
    object.insert("annotation".into(), committed_row(&committed));
    Ok(reply)
}

/// The row a commit wrote, or that already held the item: its kind, its
/// index, and whether it was replaced rather than appended.
pub(super) fn committed_row(committed: &AnnotationCommitted) -> Value {
    json!({
        "annotation_kind": committed.annotation.kind().name(),
        "annotation_index": committed.annotation.index(),
        "replaced": committed.replaced,
    })
}

/// `delete_annotation`: *Delete* in an Annotations row's menu
/// ([`AppState::delete_annotation`]).
pub(super) fn delete_annotation(
    state: &mut AppState,
    reconstruction_label: &str,
    kind: AnnotationKind,
    index: usize,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let annotation = resolve_annotation(state, id, kind, index)?;
    edit::edited(state, id, |state| state.delete_annotation(annotation))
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
fn summary(annotation: EdgeRef, row: &EdgeAnnotationRow) -> Value {
    json!({
        "annotation_kind": annotation.kind().name(),
        "annotation_index": annotation.index(),
        "label": row.label,
        "row_text": edge::row_text(annotation, row),
        "vertex_count": row.vertices.len(),
        "camera_image_count": distinct_images(
            row.vertices.iter().map(|vertex| vertex.image),
        ),
    })
}

/// One vertex of an edge as `get_annotation` gives it, of a stored edge or of
/// an item.
fn vertex_detail(
    node: &SceneNode,
    vertex: usize,
    image: u32,
    pixel: Value,
    tangent: [f32; 2],
    surface_left: bool,
    surface_right: bool,
) -> Value {
    json!({
        "vertex": vertex,
        "camera_image": image,
        "camera_image_name": node
            .recon()
            .image_set
            .images
            .get(image as usize)
            .map(|image| image.name.clone()),
        "pixel": pixel,
        "tangent": tangent,
        "surface_left": surface_left,
        "surface_right": surface_right,
    })
}
