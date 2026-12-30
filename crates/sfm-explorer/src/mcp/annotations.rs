// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The annotation tools. Those that do the same for a distance and for an
//! edge are here, each one handler for both kinds: `list_annotations` and
//! `get_annotation`, which read what a reconstruction stores and an annotation
//! item on the bench; `select_annotation`, a click on a row or a vertex; and
//! the ones that edit, `put_annotation_on_bench`, `set_bench_annotation_label`,
//! `commit_bench_annotation`, `delete_annotation` and the two of Auto-Commit,
//! each one `AppState` call ([`crate::bench::annotation`]). The tools that mean
//! something for one kind only are in [`distance`] and [`edge`].
//!
//! **One document shape.** Every annotation is `annotation_kind`, its `label`,
//! `vertex_count`, `camera_image_count` and `vertices`, whatever its kind, with
//! the kind's own fields beside them ([`document`]). A distance's two
//! endpoints are its `vertices`, 0 and 1, since those are the indexes
//! `select_annotation` takes and the `selection` block's `vertex` reports.

use serde_json::{json, Map, Value};

use super::{edit, render, resolve_reconstruction, JsonReply, ToolError};
use crate::annotations::{distinct_images, AnnotationKind, AnnotationRef};
use crate::bench::annotation::{AnnotationCommitted, AnnotationItem, AutoCommit};
use crate::bench::another_kind_of_item;
use crate::scene::{ReconId, SceneNode};
use crate::state::AppState;

pub(super) mod distance;
pub(super) mod edge;

/// How much of each vertex a document gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Detail {
    /// Where it is, as `list_annotations` gives it.
    Listed,
    /// All that is known of it, as `get_annotation` gives it.
    Whole,
}

/// What a kind's own module says of one annotation, stored or on the bench,
/// for [`document`] to put in the one shape.
struct Fields {
    /// The annotation's own label.
    label: String,
    /// The image of each vertex that is placed.
    images: Vec<u32>,
    /// One entry per vertex, `null` for one that is not placed.
    vertices: Vec<Value>,
    /// The fields only this kind has.
    own: Map<String, Value>,
}

/// What a kind's own module says of one stored annotation.
struct StoredFields {
    /// The Scene tree row's text.
    row_text: String,
    fields: Fields,
}

/// `value` as the map every `json!({ .. })` literal is.
fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => unreachable!("a json! object literal"),
    }
}

/// An annotation's document, less what says where it is held: its kind, its
/// label, its vertices with how many there are and in how many images, and the
/// fields of its kind.
fn document(kind: AnnotationKind, fields: Fields) -> Map<String, Value> {
    let mut out = object(json!({
        "annotation_kind": kind.name(),
        "label": fields.label,
        "vertex_count": fields.vertices.len(),
        "camera_image_count": distinct_images(fields.images),
    }));
    out.extend(fields.own);
    out.insert("vertices".into(), Value::Array(fields.vertices));
    out
}

/// A stored annotation's document: [`document`] with its index and its row's
/// text.
fn stored_document(kind: AnnotationKind, index: usize, stored: StoredFields) -> Value {
    let mut out = document(kind, stored.fields);
    out.insert("annotation_index".into(), json!(index));
    out.insert("row_text".into(), json!(stored.row_text));
    Value::Object(out)
}

/// The fields every placed vertex has, of either kind: its index in the
/// annotation, its camera image and its pixel there.
fn vertex_place(node: &SceneNode, vertex: usize, image: u32, pixel: Value) -> Map<String, Value> {
    object(json!({
        "vertex": vertex,
        "camera_image": image,
        "camera_image_name": node
            .recon()
            .image_set
            .images
            .get(image as usize)
            .map(|image| image.name.clone()),
        "pixel": pixel,
    }))
}

/// `list_annotations`: every annotation of every kind of one reconstruction,
/// in the Scene tree's order, each with what its row there shows.
pub(super) fn list_annotations(state: &AppState, reconstruction_label: Option<&str>) -> JsonReply {
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let listed: Vec<Value> = AnnotationKind::ALL
        .into_iter()
        .flat_map(|kind| {
            let stored = match kind {
                AnnotationKind::Distance => distance::listed(node),
                AnnotationKind::Edge => edge::listed(node),
            };
            stored
                .into_iter()
                .enumerate()
                .map(move |(index, stored)| stored_document(kind, index, stored))
        })
        .collect();
    Ok(json!({
        "reconstruction_label": node.label,
        "world_space_unit": node.recon().metadata.world_space_unit,
        "annotation_counts": counts(node.edited()),
        "annotations": listed,
    }))
}

/// `get_annotation`: one annotation whole, a stored one named by its kind and
/// index, or the annotation item `item` on the bench as it stands there, with
/// the steps on it that no commit has written.
///
/// An item's document has `item`, `kind`, `focused` and `origin`, the fields
/// that head its entry in `get_bench`, where a stored annotation's has
/// `annotation_index` and `row_text`; the rest is the same.
pub(super) fn get_annotation(
    state: &AppState,
    reconstruction_label: Option<&str>,
    stored: Option<(AnnotationKind, usize)>,
    item: Option<&str>,
) -> JsonReply {
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let mut out = match (stored, item) {
        (_, Some(label)) => {
            let item = bench_item(node, label)?;
            let fields = match item {
                AnnotationItem::Distance(item) => distance::item(node, item),
                AnnotationItem::Edge(item) => edge::item(node, item),
            };
            let mut out = document(item.kind(), fields);
            out.extend(item_head(state, node, label, item));
            Value::Object(out)
        }
        (Some((kind, index)), None) => {
            resolve_annotation(state, id, kind, index)?;
            let stored = match kind {
                AnnotationKind::Distance => distance::stored(node, index),
                AnnotationKind::Edge => edge::stored(node, index),
            };
            stored_document(kind, index, stored)
        }
        (None, None) => {
            return Err(ToolError::new(
                "Name a stored annotation with annotation_kind and annotation_index, or an \
                 item on the bench with item.",
            ))
        }
    };
    out.as_object_mut()
        .expect("a document is an object")
        .insert("reconstruction_label".into(), json!(node.label));
    Ok(out)
}

/// The annotation item called `label` on `node`'s bench, or the sentence that
/// says what the label names instead.
fn bench_item<'a>(node: &'a SceneNode, label: &str) -> Result<AnnotationItem<'a>, ToolError> {
    let item = named_item(node, label)?;
    AnnotationItem::of(item)
        .ok_or_else(|| ToolError::new(another_kind_of_item(label, item, "an annotation")))
}

/// The item called `label` on `node`'s bench, of any kind.
fn named_item<'a>(
    node: &'a SceneNode,
    label: &str,
) -> Result<&'a sfmtool_core::bench::BenchItem, ToolError> {
    node.history.current_bench().get(label).ok_or_else(|| {
        ToolError::new(format!(
            "Nothing on {}'s bench is called {label}.",
            node.label
        ))
    })
}

/// What heads an annotation item in `get_bench` and in `get_annotation`: its
/// bench label, its kinds, whether it is focused, the row its origin names at
/// the cursor (`null` where its commit would append one), and its own label.
fn item_head(
    state: &AppState,
    node: &SceneNode,
    label: &str,
    item: AnnotationItem<'_>,
) -> Map<String, Value> {
    object(json!({
        "item": label,
        "kind": "annotation",
        "focused": state.focused_item_label(node.id) == Some(label),
        "annotation_kind": item.kind().name(),
        "origin": item
            .origin_in(node)
            .map(|row| json!({ "annotation_index": row.index() })),
        "label": item.label(),
    }))
}

/// `get_bench`'s entry for an annotation item: [`item_head`], and how many
/// vertices it has in how many images, with how many of a distance's two are
/// placed. `get_annotation` with `item` reads it whole.
pub(super) fn bench_entry(
    state: &AppState,
    node: &SceneNode,
    label: &str,
    item: AnnotationItem<'_>,
) -> Value {
    let images: Vec<u32> = match item {
        AnnotationItem::Distance(item) => item
            .as_distance()
            .into_iter()
            .flat_map(|d| d.endpoints.iter().flatten().map(|e| e.image))
            .collect(),
        AnnotationItem::Edge(item) => item
            .as_edge()
            .into_iter()
            .flat_map(|edge| edge.vertices.iter().map(|v| v.image))
            .collect(),
    };
    let mut counts = object(json!({
        "vertices": item.vertex_count(),
        "camera_images": distinct_images(images),
    }));
    if let AnnotationItem::Distance(item) = item {
        counts.insert("placed_endpoints".into(), json!(item.placed_endpoints()));
    }
    let mut out = item_head(state, node, label, item);
    out.insert("counts".into(), Value::Object(counts));
    Value::Object(out)
}

/// `select_annotation`: select a stored annotation as a click on its Scene
/// tree row does, or, naming a vertex, that vertex as a click on its block or
/// row in Annotation View does, including the reveal of its pixel in Image
/// Detail. It answers the `selection` block. A vertex the annotation does not
/// have is refused and selects nothing.
pub(super) fn select_annotation(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
    kind: AnnotationKind,
    index: usize,
    vertex: Option<usize>,
) -> JsonReply {
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let annotation = resolve_annotation(state, id, kind, index)?;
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
/// how many of that kind there are.
fn resolve_annotation(
    state: &AppState,
    id: ReconId,
    kind: AnnotationKind,
    index: usize,
) -> Result<AnnotationRef, ToolError> {
    let node = state.node(id).expect("resolved by the caller");
    let count = kind.count(node.edited());
    if index >= count {
        return Err(ToolError::new(format!(
            "{} stores {count} {} annotation{}, so there is no annotation_index {index}",
            node.label,
            kind.name(),
            if count == 1 { "" } else { "s" }
        )));
    }
    Ok(AnnotationRef::new(id, kind, index))
}

/// `put_annotation_on_bench`: the row's double-click without the raise of
/// Annotation View or the framing of a distance
/// ([`AppState::put_annotation_on_bench`]).
pub(super) fn put_annotation_on_bench(
    state: &mut AppState,
    reconstruction_label: &str,
    kind: AnnotationKind,
    index: usize,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let annotation = resolve_annotation(state, id, kind, index)?;
    let (mut reply, put) =
        edited_with(state, id, |state| state.put_annotation_on_bench(annotation))?;
    if !put.made {
        // The focus pushes no version, so without this the only sentence in
        // the reply would be the `label` of the version the node stands at,
        // which an earlier step wrote; `create_bench_track` answers the same.
        reply.insert(
            "report".into(),
            json!(format!(
                "Put {} on the bench: no effect, it is on the bench already as {}, now the \
                 focused item",
                annotation.lower_title(),
                put.label
            )),
        );
    }
    reply.insert("item".into(), json!(put.label));
    Ok(Value::Object(reply))
}

/// `set_bench_annotation_label`: the label field of Annotation View's edited
/// mode ([`AppState::set_bench_annotation_label`]), on the item named or the
/// focused one. The reply names the item, carries the annotation's label as it
/// stands after the call and its number of vertices, and says what became of
/// the commit ([`insert_auto_commit`]).
pub(super) fn set_bench_annotation_label(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    label: &str,
) -> JsonReply {
    let (id, item) = item_target(state, reconstruction_label, named)?;
    let (mut reply, step) = edited_with(state, id, |state| {
        state.set_bench_annotation_label(id, &item, label)
    })?;
    insert_annotation(&mut reply, state, id, &item)?;
    insert_auto_commit(&mut reply, state, &step.commit);
    Ok(Value::Object(reply))
}

/// `commit_bench_annotation`: Annotation View's *Commit*
/// ([`AppState::commit_bench_annotation`]) on the item named, or on the
/// focused item when none is. The reply names the item and the row written.
pub(super) fn commit_bench_annotation(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
) -> JsonReply {
    let (id, item) = item_target(state, reconstruction_label, named)?;
    let (mut reply, committed) =
        edited_with(state, id, |state| state.commit_bench_annotation(id, &item))?;
    reply.insert("item".into(), json!(item));
    reply.insert("annotation".into(), committed_row(&committed));
    Ok(Value::Object(reply))
}

/// `delete_annotation`: *Delete* in a row's menu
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

/// `get_annotation_auto_commit`: whether Annotation View's Auto-Commit is
/// ticked, no arguments.
pub(super) fn get_annotation_auto_commit(state: &AppState) -> JsonReply {
    Ok(auto_commit(state))
}

/// `set_annotation_auto_commit`: tick or clear Annotation View's Auto-Commit,
/// through the call the checkbox makes
/// ([`AppState::set_annotation_auto_commit`]), so it writes the checkbox's row
/// and a tick commits what the focused item holds uncommitted. The reply is
/// the document, with `committed` naming the row that commit wrote, or `null`;
/// a refusal of that commit is the tool's error, the setting still changed.
pub(super) fn set_annotation_auto_commit(state: &mut AppState, enabled: bool) -> JsonReply {
    let committed = match state.set_annotation_auto_commit(enabled) {
        Some(Ok(done)) => committed_row(&done),
        Some(Err(why)) => return Err(ToolError::new(why)),
        None => Value::Null,
    };
    let mut reply = auto_commit(state);
    reply
        .as_object_mut()
        .expect("the document is an object")
        .insert("committed".into(), committed);
    Ok(reply)
}

/// The document both Auto-Commit tools answer with, read back off the state.
fn auto_commit(state: &AppState) -> Value {
    json!({
        "annotation_auto_commit": {
            "enabled": state.annotation_auto_commit,
        }
    })
}

/// `edit` made on node `id`, with the edit reply ([`edit::edited`]) as a map
/// for the tool's own fields, and what `edit` returned.
fn edited_with<T>(
    state: &mut AppState,
    id: ReconId,
    edit: impl FnOnce(&mut AppState) -> Result<T, String>,
) -> Result<(Map<String, Value>, T), ToolError> {
    let mut done = None;
    let reply = edit::edited(state, id, |state| edit(state).map(|made| done = Some(made)))?;
    Ok((
        object(reply),
        done.expect("an edit that succeeded returned what it did"),
    ))
}

/// The row a commit wrote, or that already held the item: its kind, its
/// index, and whether it was replaced rather than appended.
fn committed_row(committed: &AnnotationCommitted) -> Value {
    json!({
        "annotation_kind": committed.annotation.kind().name(),
        "annotation_index": committed.annotation.index(),
        "replaced": committed.replaced,
    })
}

/// What the reply of a step tool, on an item of either kind, says of the
/// commit Auto-Commit makes with the step: `auto_commit`, whether the setting
/// is ticked; `committed`, the row the item was committed under
/// ([`committed_row`]), or `null` where it was not; and `commit_refused`, the
/// sentence, where the commit was refused and the step stands on the bench
/// alone.
fn insert_auto_commit(reply: &mut Map<String, Value>, state: &AppState, commit: &AutoCommit) {
    let committed = commit.committed().map(committed_row);
    reply.insert("auto_commit".into(), json!(state.annotation_auto_commit));
    reply.insert("committed".into(), json!(committed));
    if let AutoCommit::Refused(why) = commit {
        reply.insert("commit_refused".into(), json!(why));
    }
}

/// What the reply of a step tool says of the item it was made on: `item`,
/// the annotation's own label as `annotation_label` (`label` is the
/// version's), and `vertex_count`.
fn insert_annotation(
    reply: &mut Map<String, Value>,
    state: &AppState,
    id: ReconId,
    label: &str,
) -> Result<(), ToolError> {
    let node = state.node(id).expect("resolved by the target");
    let item = bench_item(node, label)?;
    reply.insert("item".into(), json!(label));
    reply.insert("annotation_label".into(), json!(item.label()));
    reply.insert("vertex_count".into(), json!(item.vertex_count()));
    Ok(())
}

/// The node an annotation item tool names, and the item: the one named, or
/// the focused item where none is.
fn item_target(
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

/// A reconstruction's `annotation_counts` block: how many annotations of each
/// kind it stores.
pub(super) fn counts(edited: &sfmtool_core::EditedReconstruction) -> Value {
    Value::Object(
        AnnotationKind::ALL
            .into_iter()
            .map(|kind| (kind.name().to_string(), json!(kind.count(edited))))
            .collect(),
    )
}
