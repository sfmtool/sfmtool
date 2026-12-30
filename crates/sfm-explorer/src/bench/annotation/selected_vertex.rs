// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The selected vertex of an annotation of either kind: which one, the clicks
//! that select it, and how it keeps naming the same vertex while the
//! annotation under it changes. A distance's vertices are its two endpoints,
//! 0 and 1 in stored order. See `specs/gui/bench.md` § "The selected vertex".

use sfmtool_core::bench::{EditableAnnotation, ItemKind};
use sfmtool_core::EdgeVertex;

use crate::action_log::Kind;
use crate::annotations::{self, AnnotationRef, EdgeRef};
use crate::bench::annotation::AnnotationStep;
use crate::bench::FocusedItem;
use crate::click::Click;
use crate::measurements::{EndpointSide, RowEndpoint};
use crate::scene::{ImageRef, ReconId};
use crate::state::AppState;

#[cfg(test)]
mod tests;

/// The annotation a selected vertex is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VertexOwner {
    /// The selected stored annotation.
    Stored(AnnotationRef),
    /// The focused annotation item, named by its ID, so a rename keeps it.
    Item(FocusedItem),
}

impl VertexOwner {
    /// The node the annotation is of.
    pub(crate) fn recon(self) -> ReconId {
        match self {
            Self::Stored(annotation) => annotation.recon(),
            Self::Item(item) => item.node,
        }
    }
}

/// The selected vertex, held in [`AppState::selected_vertex`]. It counts only
/// while its owner is the annotation a vertex can be selected in
/// ([`AppState::vertex_owner`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectedVertex {
    pub(crate) of: VertexOwner,
    /// The vertex, by its index in the annotation.
    pub(crate) vertex: usize,
}

/// The vertices of an annotation as the file would store them, so that a
/// stored row and the item put on the bench from it compare as equal.
#[derive(Debug, Clone, PartialEq)]
enum Vertices {
    /// A distance's two endpoints, `None` for one not placed. No step adds,
    /// removes or reorders them.
    Distance([Option<RowEndpoint>; 2]),
    /// An edge's vertices, in its order.
    Edge(Vec<EdgeVertex>),
}

impl Vertices {
    /// The vertices of an annotation item that is an edge.
    fn of_edge_item(item: &EditableAnnotation) -> Self {
        let vertices = item.as_edge().map_or(&[][..], |edge| &edge.vertices);
        Self::Edge(
            vertices
                .iter()
                .map(|v| EdgeVertex {
                    image: v.image,
                    xy: v.pixel.map(|p| p as f32),
                    tangent_xy: v.tangent,
                    surface_left: v.sides.left,
                    surface_right: v.sides.right,
                })
                .collect(),
        )
    }

    fn count(&self) -> usize {
        match self {
            Self::Distance(endpoints) => endpoints.len(),
            Self::Edge(vertices) => vertices.len(),
        }
    }

    /// The image and pixel of vertex `vertex`, or `None` where it is not
    /// placed or there is no such vertex.
    fn place(&self, vertex: usize) -> Option<(usize, [f32; 2])> {
        match self {
            Self::Distance(endpoints) => {
                let endpoint = endpoints.get(vertex).copied().flatten()?;
                Some((endpoint.image as usize, endpoint.pixel.map(|p| p as f32)))
            }
            Self::Edge(vertices) => {
                let vertex = vertices.get(vertex)?;
                Some((vertex.image as usize, vertex.xy))
            }
        }
    }

    /// `endpoint A` or `vertex 2`, as the Action Log names it.
    fn name(&self, vertex: usize) -> String {
        match self {
            Self::Distance(_) => format!("endpoint {}", EndpointSide::BOTH[vertex].letter()),
            Self::Edge(_) => format!("vertex {vertex}"),
        }
    }

    /// The [`crate::action_log::ActionLog::record_run`] run its selections
    /// fold into.
    fn run(&self) -> &'static str {
        match self {
            Self::Distance(_) => "measurement endpoint",
            Self::Edge(_) => "edge vertex",
        }
    }
}

/// What happened to an annotation between two readings of its vertices.
#[derive(Debug, Clone, Copy)]
pub(crate) enum VertexMove<'a> {
    /// This step was made on it.
    Step(&'a AnnotationStep),
    /// This image was deleted, and with it the vertices of an edge in it.
    ImageDeleted(u32),
    /// One version lies between them, as after an undo or a redo.
    OneVersion,
    /// Anything else, such as a jump over several versions, or a change from
    /// a stored annotation to the item put on the bench from it.
    Other,
}

/// The selected vertex with its annotation's vertices, read before a change
/// that [`AppState::follow_selected_vertex`] then carries it across.
#[derive(Debug, Clone)]
pub(crate) struct HeldVertex {
    selected: SelectedVertex,
    vertices: Vertices,
    /// Whether the selected stored annotation was the focused item's origin.
    origin_selected: bool,
}

impl HeldVertex {
    /// The node the annotation is of.
    pub(crate) fn recon(&self) -> ReconId {
        self.selected.of.recon()
    }

    /// Whether it is a vertex of the item `item`, so that a step on the item
    /// is one on what holds the vertex.
    pub(super) fn is_of_item(&self, item: FocusedItem) -> bool {
        self.selected.of == VertexOwner::Item(item)
    }

    /// Whether it is a vertex of the stored edge `row`, which has the vertices
    /// `item` holds, so that a step on the item committed to the row is one on
    /// what holds the vertex.
    pub(super) fn is_of_row(&self, row: EdgeRef, item: &EditableAnnotation) -> bool {
        self.selected.of == VertexOwner::Stored(row.into())
            && self.vertices == Vertices::of_edge_item(item)
    }
}

/// Where a step that changes the item puts the vertex at index `vertex` of an
/// edge of `count` vertices, or `None` where the step removes it.
fn after_step(step: &AnnotationStep, count: usize, vertex: usize) -> Option<usize> {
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

/// `edge` traversed the other way, as core's `reverse_edge` makes it.
fn reversed(edge: &[EdgeVertex]) -> Vec<EdgeVertex> {
    edge.iter()
        .rev()
        .map(|v| EdgeVertex {
            tangent_xy: v.tangent_xy.map(|t| -t),
            surface_left: v.surface_right,
            surface_right: v.surface_left,
            ..*v
        })
        .collect()
}

/// Where the vertex at index `vertex` of the edge `old` is in `new`, the same
/// edge with one version between them, or `None` where the two do not say.
///
/// That version is one step, so two edges of one length hold the same
/// vertices in the same places, or in the opposite places where one is the
/// other reversed; and where the lengths differ, the vertices that the two
/// have in common at the start and at the end keep their places, and what lies
/// between them was added or taken out.
fn after_one_version(old: &[EdgeVertex], new: &[EdgeVertex], vertex: usize) -> Option<usize> {
    let (from, to) = (old.len(), new.len());
    if from == to {
        let turned = reversed(old) == new;
        return Some(if turned { from - 1 - vertex } else { vertex });
    }
    let same = |(a, b): &(&EdgeVertex, &EdgeVertex)| a == b;
    let start = old.iter().zip(new).take_while(same).count();
    let end = old[start..]
        .iter()
        .rev()
        .zip(new[start..].iter().rev())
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

/// Where the vertex at index `vertex` of `old` is in `new`, the same
/// annotation after `change`, or `None` where it is gone or the two do not
/// say. A distance's endpoints keep their indexes whatever happened.
fn after_move(
    old: &Vertices,
    new: &Vertices,
    vertex: usize,
    change: VertexMove<'_>,
) -> Option<usize> {
    let (old, new) = match (old, new) {
        (Vertices::Distance(_), Vertices::Distance(_)) => return Some(vertex),
        (Vertices::Edge(old), Vertices::Edge(new)) => (old, new),
        _ => return None,
    };
    let to = match change {
        VertexMove::Step(step) => after_step(step, old.len(), vertex),
        VertexMove::ImageDeleted(image) => (old[vertex].image != image).then(|| {
            vertex
                - old[..vertex]
                    .iter()
                    .filter(|before| before.image == image)
                    .count()
        }),
        _ if old == new => Some(vertex),
        VertexMove::OneVersion => after_one_version(old, new, vertex),
        VertexMove::Other => None,
    };
    to.filter(|&vertex| vertex < new.len())
}

impl AppState {
    /// The annotation a vertex can be selected in: the focused item where it
    /// is an annotation, and the selected stored annotation otherwise.
    pub(crate) fn vertex_owner(&self) -> Option<VertexOwner> {
        if self.focused_annotation_item() {
            self.focused_item().copied().map(VertexOwner::Item)
        } else {
            self.selected_annotation.map(VertexOwner::Stored)
        }
    }

    /// The vertices of `of`, or `None` where the version on screen does not
    /// hold it.
    fn vertices_of(&self, of: VertexOwner) -> Option<Vertices> {
        match of {
            VertexOwner::Stored(AnnotationRef::Measurement(measurement)) => {
                let row = self.distance_row(measurement)?;
                let endpoints = EndpointSide::BOTH.map(|side| row.endpoint(side));
                Some(Vertices::Distance(endpoints))
            }
            VertexOwner::Stored(AnnotationRef::Edge(edge)) => {
                let stored = self.node(edge.recon)?.edited().annotations();
                let row = annotations::edge_rows(stored)
                    .into_iter()
                    .nth(edge.index())?;
                Some(Vertices::Edge(row.vertices))
            }
            VertexOwner::Item(item) => {
                let bench = self.bench(item.node)?;
                let label = bench.label_of(item.item)?;
                if let Some(measurement) = bench.measurement(label) {
                    return Some(Vertices::Distance(measurement.as_distance()?.endpoints));
                }
                bench.annotation(label).map(|a| Vertices::of_edge_item(a))
            }
        }
    }

    /// The vertices one can be selected of by naming the stored annotation
    /// `annotation`: the focused item's where it came from that row, and the
    /// row's otherwise. `None` where the version on screen does not hold it.
    fn selectable_vertices(&self, annotation: AnnotationRef) -> Option<Vertices> {
        let row = self.vertices_of(VertexOwner::Stored(annotation))?;
        if self.focused_annotation_origin() == Some(annotation) {
            return self.vertices_of(self.vertex_owner()?);
        }
        Some(row)
    }

    /// How many vertices [`Self::select_vertex`] can select for `annotation`,
    /// or `None` where the version on screen does not hold it.
    #[cfg(feature = "mcp")]
    pub(crate) fn vertex_count(&self, annotation: impl Into<AnnotationRef>) -> Option<usize> {
        Some(self.selectable_vertices(annotation.into())?.count())
    }

    /// The selected vertex and the annotation it is of, or `None` where none
    /// is selected.
    pub(crate) fn selected_vertex_and_owner(&self) -> Option<SelectedVertex> {
        self.selected_vertex
            .filter(|selected| self.vertex_owner() == Some(selected.of))
    }

    /// The index of the selected vertex in the annotation it is of, the
    /// focused item or the selected stored annotation, or `None` where none is
    /// selected.
    pub(crate) fn selected_annotation_vertex(&self) -> Option<usize> {
        Some(self.selected_vertex_and_owner()?.vertex)
    }

    /// The selected vertex of the annotation item focused on `id`'s bench, by
    /// its index, or `None` where none is selected or no annotation is focused
    /// there.
    pub(crate) fn selected_item_vertex(&self, id: ReconId) -> Option<usize> {
        let selected = self.selected_vertex_and_owner()?;
        matches!(selected.of, VertexOwner::Item(item) if item.node == id).then_some(selected.vertex)
    }

    /// Select vertex `vertex` of the stored annotation `annotation`, as a
    /// click on its block or row in Annotation View does: the annotation, then
    /// the vertex's image, with its pixel for Image Detail to reveal
    /// ([`Self::reveal_in_image`]), then the vertex. The selected point is
    /// left alone, as a Track View row click leaves the track's point alone.
    ///
    /// A vertex that is not placed, or whose image is past the image set, is
    /// selected with no image. Where `annotation` is the focused item's
    /// origin, the item is what is shown, so the vertex selected is the item's
    /// at that index. An annotation the version on screen does not hold, and a
    /// vertex it does not have, select nothing.
    pub(crate) fn select_vertex(&mut self, annotation: impl Into<AnnotationRef>, vertex: usize) {
        let annotation = annotation.into();
        let holds = self
            .selectable_vertices(annotation)
            .is_some_and(|vertices| vertex < vertices.count());
        if holds {
            self.select_annotation(annotation);
            self.select_owner_vertex(vertex);
        }
    }

    /// Select vertex `vertex` of the annotation item focused on `id`'s bench,
    /// as [`Self::select_vertex`] selects a stored annotation's.
    ///
    /// It is a selection and not a step: it pushes no version, and writes one
    /// `Selection` row where it changes which vertex is selected.
    pub(crate) fn select_item_vertex(&mut self, id: ReconId, vertex: usize) {
        if matches!(self.vertex_owner(), Some(VertexOwner::Item(item)) if item.node == id) {
            self.select_owner_vertex(vertex);
        }
    }

    /// Select vertex `vertex` of the annotation [`Self::vertex_owner`] gives:
    /// its image and a reveal of its pixel, then the vertex.
    fn select_owner_vertex(&mut self, vertex: usize) {
        let Some(of) = self.vertex_owner() else {
            return;
        };
        let Some(vertices) = self.vertices_of(of).filter(|v| vertex < v.count()) else {
            return;
        };
        if let Some((image, pixel)) = vertices.place(vertex) {
            let in_set = self
                .node(of.recon())
                .is_some_and(|node| image < node.recon().image_set.images.len());
            if in_set {
                self.reveal_in_image(ImageRef::new(of.recon(), image), pixel);
            }
        }
        let next = SelectedVertex { of, vertex };
        if self.selected_vertex == Some(next) {
            return;
        }
        self.selected_vertex = Some(next);
        let name = vertices.name(vertex);
        let text = match of {
            VertexOwner::Stored(annotation) => format!(
                "Selected {name} of {} in {}",
                annotation.lower_title(),
                self.label_of(annotation.recon())
            ),
            VertexOwner::Item(item) => format!(
                "Selected {name} of {}",
                self.focused_item_label(item.node).unwrap_or_default()
            ),
        };
        self.action_log
            .record_run(Kind::Selection, vertices.run(), text);
    }

    /// Drop the vertex selection alone, keeping its image and its annotation
    /// selected and a focused item focused.
    pub(crate) fn deselect_vertex(&mut self) {
        let Some(selected) = self.selected_vertex_and_owner() else {
            return;
        };
        self.selected_vertex = None;
        let distance = match selected.of {
            VertexOwner::Stored(annotation) => matches!(annotation, AnnotationRef::Measurement(_)),
            VertexOwner::Item(_) => self.focused_item_kind() == Some(ItemKind::Measurement),
        };
        let text = if distance {
            "Deselected endpoint"
        } else {
            "Deselected vertex"
        };
        self.action_log.record(Kind::Selection, text);
    }

    /// A click on vertex `vertex` of the stored annotation `annotation` (G1):
    /// a click selects it ([`Self::select_vertex`]). A Ctrl-click on the
    /// vertex already selected deselects the vertex alone
    /// ([`Self::deselect_vertex`]).
    pub(crate) fn click_vertex(
        &mut self,
        annotation: impl Into<AnnotationRef>,
        vertex: usize,
        click: Click,
    ) {
        let annotation = annotation.into();
        if click.toggles()
            && self.selected_annotation == Some(annotation)
            && self.selected_annotation_vertex() == Some(vertex)
        {
            self.deselect_vertex();
        } else {
            self.select_vertex(annotation, vertex);
        }
    }

    /// A click on vertex `vertex` of the annotation item focused on `id`'s
    /// bench, on its mark in the 3D view or Image Detail or its block or row
    /// in Annotation View (G1), as [`Self::click_vertex`] takes one on a
    /// stored annotation's.
    pub(crate) fn click_item_vertex(&mut self, id: ReconId, vertex: usize, click: Click) {
        if click.toggles() && self.selected_item_vertex(id) == Some(vertex) {
            self.deselect_vertex();
        } else {
            self.select_item_vertex(id, vertex);
        }
    }

    /// Drop a selected vertex whose annotation is no longer the one a vertex
    /// can be selected in: what every change of the selected annotation ends
    /// with. It writes no row.
    pub(crate) fn settle_selected_vertex(&mut self) {
        self.selected_vertex = self.selected_vertex_and_owner();
    }

    /// The selected vertex and its annotation's vertices as they stand, for
    /// [`Self::follow_selected_vertex`] to carry across a change.
    pub(crate) fn held_vertex(&self) -> Option<HeldVertex> {
        let selected = self.selected_vertex_and_owner()?;
        let vertices = self.vertices_of(selected.of)?;
        (selected.vertex < vertices.count()).then(|| HeldVertex {
            selected,
            vertices,
            origin_selected: self.selected_annotation.is_some()
                && self.selected_annotation == self.focused_annotation_origin(),
        })
    }

    /// Carry the selected vertex across `change`, from `before`, what
    /// [`Self::held_vertex`] gave ahead of it. It writes no row.
    ///
    /// It stays on the item, or on the selected annotation, which must have
    /// changed only by following its row or by being cleared. It goes from a
    /// stored annotation to the item that has it for its origin, where that
    /// was focused, and back, where the item was unfocused. A vertex the two
    /// readings do not follow ([`VertexMove`]) is deselected.
    pub(crate) fn follow_selected_vertex(
        &mut self,
        before: Option<HeldVertex>,
        change: VertexMove<'_>,
    ) {
        let Some(before) = before else {
            self.settle_selected_vertex();
            return;
        };
        self.selected_vertex = self
            .vertex_owner()
            .filter(|&of| match (before.selected.of, of) {
                (VertexOwner::Item(was), VertexOwner::Item(is)) => was == is,
                (VertexOwner::Item(_), VertexOwner::Stored(_)) => before.origin_selected,
                (VertexOwner::Stored(_), VertexOwner::Stored(_)) => true,
                (VertexOwner::Stored(was), VertexOwner::Item(_)) => {
                    self.focused_annotation_origin() == Some(was)
                }
            })
            .and_then(|of| {
                let now = self.vertices_of(of)?;
                let vertex = after_move(&before.vertices, &now, before.selected.vertex, change)?;
                Some(SelectedVertex { of, vertex })
            });
    }
}
