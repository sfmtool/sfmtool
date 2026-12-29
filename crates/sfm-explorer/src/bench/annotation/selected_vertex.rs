// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The selected vertex of the focused edge item: which one, the clicks that
//! select it, and how it keeps naming the same vertex while the edge under it
//! changes. See `specs/gui/bench.md` § "The selected vertex".

use sfmtool_core::bench::{self, EditableAnnotation, EditableEdgeVertex, ItemId};

use crate::action_log::Kind;
use crate::bench::annotation::AnnotationStep;
use crate::bench::FocusedItem;
use crate::click::Click;
use crate::scene::{ImageRef, ReconId};
use crate::state::AppState;

#[cfg(test)]
mod tests;

/// The selected vertex of an edge item, held in
/// [`AppState::selected_vertex`]. It names its item by [`ItemId`], so a
/// rename keeps it, and it counts only while that item is the focused one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectedVertex {
    /// The node whose bench holds the item, and the item.
    pub(crate) item: FocusedItem,
    /// The vertex, by its index in the edge.
    pub(crate) vertex: usize,
}

/// The vertices of an annotation item, which is an edge.
fn vertices(item: &EditableAnnotation) -> &[EditableEdgeVertex] {
    item.as_edge().map_or(&[], |edge| &edge.vertices)
}

/// Where a step that changes the item puts the vertex at index `vertex` of an
/// edge of `count` vertices, or `None` where the step removes it.
pub(super) fn after_step(step: &AnnotationStep, count: usize, vertex: usize) -> Option<usize> {
    match step {
        AnnotationStep::AddVertex { vertex: added, .. } => {
            Some(vertex + usize::from(added.unwrap_or(count) <= vertex))
        }
        AnnotationStep::RemoveVertex { vertex: removed } => {
            (*removed != vertex).then(|| vertex - usize::from(*removed < vertex))
        }
        AnnotationStep::Reverse => Some(count - 1 - vertex),
        AnnotationStep::MoveVertex { .. }
        | AnnotationStep::SetVertexTangent { .. }
        | AnnotationStep::SetVertexSides { .. }
        | AnnotationStep::SetSides(_)
        | AnnotationStep::SetLabel(_) => Some(vertex),
    }
}

/// Where the vertex at index `vertex` of `old` is in `new`, the same item at
/// another version, or `None` where the two do not say.
///
/// `one_step` says that one version lies between them, as after an undo or a
/// redo. That version is one step, so two edges of one length hold the same
/// vertices in the same places, or in the opposite places where one is the
/// other reversed; and where the lengths differ, the vertices that the two
/// have in common at the start and at the end keep their places, and what lies
/// between them was added or taken out. Across several versions only an edge
/// with the same vertices keeps its selected vertex.
pub(super) fn after_move(
    old: &EditableAnnotation,
    new: &EditableAnnotation,
    vertex: usize,
    one_step: bool,
) -> Option<usize> {
    let (old_vertices, new_vertices) = (vertices(old), vertices(new));
    if old_vertices == new_vertices {
        return Some(vertex);
    }
    if !one_step {
        return None;
    }
    let (from, to) = (old_vertices.len(), new_vertices.len());
    if from == to {
        let reversed = vertices(&bench::reverse_edge(old)) == new_vertices;
        return Some(if reversed { from - 1 - vertex } else { vertex });
    }
    let same = |(a, b): &(&EditableEdgeVertex, &EditableEdgeVertex)| a == b;
    let start = old_vertices
        .iter()
        .zip(new_vertices)
        .take_while(same)
        .count();
    let end = old_vertices[start..]
        .iter()
        .rev()
        .zip(new_vertices[start..].iter().rev())
        .take_while(same)
        .count();
    if vertex < start {
        Some(vertex)
    } else if vertex >= from - end {
        Some(to - (from - vertex))
    } else {
        None
    }
}

impl AppState {
    /// The selected vertex of the edge item focused on `id`'s bench, by its
    /// index, or `None` where none is selected or no edge is focused there.
    pub(crate) fn selected_edge_vertex(&self, id: ReconId) -> Option<usize> {
        let (_, selected) = self.selected_vertex_item()?;
        (selected.item.node == id).then_some(selected.vertex)
    }

    /// The item the selected vertex is of, as the bench holds it, and the
    /// selected vertex, where its item is the focused one and holds it.
    pub(crate) fn selected_vertex_item(
        &self,
    ) -> Option<(std::sync::Arc<EditableAnnotation>, SelectedVertex)> {
        let selected = self
            .selected_vertex
            .filter(|selected| self.focused_item() == Some(&selected.item))?;
        let bench = self.bench(selected.item.node)?;
        let item = bench.annotation(bench.label_of(selected.item.item)?)?;
        (selected.vertex < item.vertex_count()).then(|| (item.clone(), selected))
    }

    /// Select vertex `vertex` of the edge item focused on `id`'s bench: the
    /// vertex's image, with its pixel for Image Detail to reveal, then the
    /// vertex, as [`Self::select_item_endpoint`] does for a measurement item's
    /// endpoint. A vertex whose image is past the image set selects the vertex
    /// alone, and one the edge does not have selects nothing.
    ///
    /// It is a selection and not a step: it pushes no version, and writes one
    /// `Selection` row where it changes which vertex is selected.
    pub(crate) fn select_item_vertex(&mut self, id: ReconId, vertex: usize) {
        let Some(label) = self.focused_annotation_label(id).map(str::to_string) else {
            return;
        };
        let Some(held) = self
            .bench_annotation(id, &label)
            .and_then(|item| vertices(item).get(vertex).copied())
        else {
            return;
        };
        let image = ImageRef::new(id, held.image as usize);
        let in_set = self
            .node(id)
            .is_some_and(|node| image.index() < node.recon().image_set.images.len());
        if in_set {
            self.reveal_in_image(image, held.pixel.map(|v| v as f32));
        }
        if self.selected_edge_vertex(id) != Some(vertex) {
            self.selected_vertex = self
                .focused_item()
                .copied()
                .map(|item| SelectedVertex { item, vertex });
            self.action_log.record_run(
                Kind::Selection,
                "edge vertex",
                format!("Selected vertex {vertex} of {label}"),
            );
        }
    }

    /// A click on vertex `vertex` of the edge item focused on `id`'s bench, on
    /// its mark in Image Detail or its row in Annotation View (G1): a click
    /// selects it ([`Self::select_item_vertex`]), and a Ctrl-click on the
    /// vertex already selected deselects the vertex alone, keeping its image
    /// selected and the item focused.
    pub(crate) fn click_item_vertex(&mut self, id: ReconId, vertex: usize, click: Click) {
        if click.toggles() && self.selected_edge_vertex(id) == Some(vertex) {
            self.selected_vertex = None;
            self.action_log.record(Kind::Selection, "Deselected vertex");
        } else {
            self.select_item_vertex(id, vertex);
        }
    }

    /// Where the selected vertex goes when image `removed` of `id` is deleted:
    /// its index less the vertices before it in that image, which the delete
    /// drops, and none for a vertex in it. Read before the delete.
    pub(crate) fn selected_vertex_after_deleting_image(
        &self,
        id: ReconId,
        removed: u32,
    ) -> Option<SelectedVertex> {
        let Some((item, selected)) = self.selected_vertex_item() else {
            return self.selected_vertex;
        };
        if selected.item.node != id {
            return Some(selected);
        }
        let vertices = vertices(&item);
        let dropped = |v: &&EditableEdgeVertex| v.image == removed;
        (vertices[selected.vertex].image != removed).then(|| SelectedVertex {
            vertex: selected.vertex - vertices[..selected.vertex].iter().filter(dropped).count(),
            ..selected
        })
    }

    /// Carry the selected vertex across a move of `id`'s cursor, from `before`,
    /// what [`Self::selected_vertex_item`] gave in the version left, to the
    /// version landed on; `one_step` where one version lies between them
    /// ([`after_move`]). A vertex the two versions do not follow is deselected.
    pub(crate) fn follow_selected_vertex(
        &mut self,
        id: ReconId,
        before: Option<(std::sync::Arc<EditableAnnotation>, SelectedVertex)>,
        one_step: bool,
    ) {
        let Some((old, selected)) = before.filter(|(_, selected)| selected.item.node == id) else {
            return;
        };
        let item: ItemId = selected.item.item;
        let vertex = self
            .bench(id)
            .and_then(|bench| bench.annotation(bench.label_of(item)?))
            .and_then(|new| after_move(&old, new, selected.vertex, one_step));
        self.selected_vertex = vertex.map(|vertex| SelectedVertex { vertex, ..selected });
    }
}
