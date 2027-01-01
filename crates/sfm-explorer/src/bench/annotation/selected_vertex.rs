// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The selected vertex of an annotation of either kind: which one, the clicks
//! that select it, and how it keeps naming the same vertex while the
//! annotation under it changes. A distance's vertices are its two endpoints,
//! 0 and 1 in stored order. See `specs/gui/bench.md` § "The selected vertex".

use sfmtool_core::bench::{EditableAnnotation, ImageDeletion, ItemId, ItemKind};
use sfmtool_core::reconstruction::EdgeSubsetReport;
use sfmtool_core::EdgeVertex;

use crate::action_log::Kind;
use crate::annotations::distance::{EndpointSide, RowEndpoint};
use crate::annotations::{edge, AnnotationRef, EdgeRef};
use crate::bench::annotation::{AnnotationItem, EdgeStep};
use crate::bench::FocusedItem;
use crate::click::Click;
use crate::scene::{ImageRef, ReconId, SceneNode};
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
    /// The vertices of an annotation item.
    fn of(item: AnnotationItem<'_>) -> Option<Self> {
        match item {
            AnnotationItem::Distance(item) => Some(Self::Distance(item.as_distance()?.endpoints)),
            AnnotationItem::Edge(item) => Some(Self::of_edge_item(item)),
        }
    }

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
    Step(&'a EdgeStep),
    /// An image was deleted, and each vertex of an edge in it moved to another
    /// image or was removed, as these say of the stored edges and of the items
    /// on the bench. A distance's endpoint moved or was cleared at its own index.
    ImageDeleted {
        edges: &'a EdgeSubsetReport,
        bench: &'a ImageDeletion,
    },
    /// One version lies between them, as after an undo or a redo. It is one
    /// step on what holds the vertex, except where it committed an item that
    /// held other vertices than its row
    /// ([`AppState::follow_selected_vertex`] tells the two apart).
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
    /// The name of the photograph the vertex is in, which an image index alone
    /// does not say across a version that renumbers the images.
    photograph: Option<String>,
    /// [`AppState::items_ahead_of`] what the vertex is of.
    ahead: Vec<ItemId>,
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

    /// Whether it is a vertex of the stored row the item `item` of `node` came
    /// from, which has the vertices `item` holds, so that a step on the item
    /// committed to the row is one on what holds the vertex.
    pub(super) fn is_of_row_behind(&self, node: &SceneNode, item: AnnotationItem<'_>) -> bool {
        let (VertexOwner::Stored(row), Some(vertices)) = (self.selected.of, Vertices::of(item))
        else {
            return false;
        };
        item.origin_in(node) == Some(row) && self.vertices == vertices
    }
}

/// Where a step that changes the item puts the vertex at index `vertex` of an
/// edge of `count` vertices, or `None` where the step removes it.
fn after_step(step: &EdgeStep, count: usize, vertex: usize) -> Option<usize> {
    match step {
        EdgeStep::AddVertex { vertex: added, .. } => {
            Some(vertex + usize::from(added.unwrap_or(count) <= vertex))
        }
        EdgeStep::RemoveVertex { vertex: removed } => {
            (*removed != vertex).then(|| vertex - usize::from(*removed < vertex))
        }
        EdgeStep::Reverse => Some(count - 1 - vertex),
        EdgeStep::MoveVertex { .. }
        | EdgeStep::SetVertexImage { .. }
        | EdgeStep::SwitchVertex { .. }
        | EdgeStep::SetVertexTangent { .. }
        | EdgeStep::SetVertexSides { .. }
        | EdgeStep::SetSides(_) => Some(vertex),
    }
}

/// `vertex` as core's `reverse_edge` leaves it.
fn turned(vertex: &EdgeVertex) -> EdgeVertex {
    EdgeVertex {
        tangent_xy: vertex.tangent_xy.map(|t| -t),
        surface_left: vertex.surface_right,
        surface_right: vertex.surface_left,
        ..*vertex
    }
}

/// The one vertex of `new` that equals the vertex at index `vertex` of `old`,
/// as it is or [`turned`], or `None` where there is none, or where either edge
/// has several, which do not say which of them it is.
fn matching(old: &[EdgeVertex], new: &[EdgeVertex], vertex: usize) -> Option<usize> {
    let (held, held_turned) = (&old[vertex], turned(&old[vertex]));
    let only = |edge: &[EdgeVertex]| {
        let mut equal = (0..edge.len()).filter(|&i| edge[i] == *held || edge[i] == held_turned);
        equal.next().filter(|_| equal.next().is_none())
    };
    only(old).and(only(new))
}

/// Where the vertex at index `vertex` of the edge `old` is in `new`, the same
/// edge after or before one step on it, or `None` where the two do not say.
///
/// A step that keeps the count keeps every vertex in its place, or reverses
/// the edge; one that changes it leaves the other vertices as they were, so
/// the vertex is the one that equals it ([`matching`]).
fn across_one_step(old: &[EdgeVertex], new: &[EdgeVertex], vertex: usize) -> Option<usize> {
    if old.len() != new.len() {
        return matching(old, new, vertex);
    }
    let reversed = old.iter().rev().map(turned).eq(new.iter().copied());
    Some(if reversed {
        old.len() - 1 - vertex
    } else {
        vertex
    })
}

/// Where the vertex at index `vertex` of `old` is in `new`, the same
/// annotation after `change`, or `None` where it is gone or the two do not
/// say. A distance's endpoints keep their indexes whatever happened to it.
///
/// `of` is what holds the vertex before the change. `one_step` says whether a
/// [`VertexMove::OneVersion`] is one step; a version that carries several says
/// only where a vertex none of them changed is.
fn after_move(
    of: VertexOwner,
    old: &Vertices,
    new: &Vertices,
    vertex: usize,
    change: VertexMove<'_>,
    one_step: bool,
) -> Option<usize> {
    let (old, new) = match (old, new) {
        (Vertices::Distance(_), Vertices::Distance(_)) => return Some(vertex),
        (Vertices::Edge(old), Vertices::Edge(new)) => (old, new),
        _ => return None,
    };
    let to = match change {
        VertexMove::Step(step) => after_step(step, old.len(), vertex),
        VertexMove::ImageDeleted { edges, bench } => {
            let places = match of {
                VertexOwner::Stored(AnnotationRef::Edge(edge)) => {
                    Some(edges.vertex_places.get(edge.index())?.as_deref()?)
                }
                VertexOwner::Stored(AnnotationRef::Distance(_)) => None,
                VertexOwner::Item(item) => bench.vertex_map(item.item),
            };
            // An edge the delete did not reach keeps its vertices in place.
            places.map_or(Some(vertex), |places| places.get(vertex).copied().flatten())
        }
        _ if old == new => Some(vertex),
        VertexMove::OneVersion if one_step => across_one_step(old, new, vertex),
        VertexMove::OneVersion => matching(old, new, vertex),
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
            VertexOwner::Stored(AnnotationRef::Distance(measurement)) => {
                let row = self.distance_row(measurement)?;
                let endpoints = EndpointSide::BOTH.map(|side| row.endpoint(side));
                Some(Vertices::Distance(endpoints))
            }
            VertexOwner::Stored(AnnotationRef::Edge(edge)) => {
                let stored = self.node(edge.recon)?.edited().annotations();
                let row = edge::edge_rows(stored).into_iter().nth(edge.index())?;
                Some(Vertices::Edge(row.vertices))
            }
            VertexOwner::Item(item) => {
                let bench = self.bench(item.node)?;
                Vertices::of(AnnotationItem::of(bench.get(bench.label_of(item.item)?)?)?)
            }
        }
    }

    /// The items on the bench that came from the stored edge `of` and hold
    /// other vertices than it does: what a commit would write to it, which may
    /// be several steps. Empty for a distance and for an item.
    fn items_ahead_of(&self, of: VertexOwner) -> Vec<ItemId> {
        let VertexOwner::Stored(of_row @ AnnotationRef::Edge(edge)) = of else {
            return Vec::new();
        };
        let (Some(node), Some(row)) = (self.node(edge.recon), self.vertices_of(of)) else {
            return Vec::new();
        };
        let bench = node.history.current_bench();
        bench
            .entries()
            .iter()
            .filter_map(|entry| {
                let item = entry.item.as_annotation()?;
                let ahead = AnnotationItem::Edge(item).origin_in(node) == Some(of_row)
                    && Vertices::of_edge_item(item) != row;
                ahead.then_some(entry.id)
            })
            .collect()
    }

    /// The name of the photograph vertex `vertex` of `vertices` is in.
    fn vertex_photograph(
        &self,
        recon: ReconId,
        vertices: &Vertices,
        vertex: usize,
    ) -> Option<String> {
        let (image, _) = vertices.place(vertex)?;
        let images = &self.node(recon)?.recon().image_set.images;
        Some(images.get(image)?.name.clone())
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
        let Some((of, vertices)) = self.owner_vertices(vertex) else {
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
        self.mark_vertex_selected(vertex);
    }

    /// The annotation [`Self::vertex_owner`] gives with its vertices, or `None`
    /// where there is none or it has no vertex `vertex`.
    fn owner_vertices(&self, vertex: usize) -> Option<(VertexOwner, Vertices)> {
        let of = self.vertex_owner()?;
        let vertices = self.vertices_of(of).filter(|v| vertex < v.count())?;
        Some((of, vertices))
    }

    /// Select vertex `vertex` of the annotation [`Self::vertex_owner`] gives,
    /// and leave the selected image as it is.
    fn mark_vertex_selected(&mut self, vertex: usize) {
        let Some((of, vertices)) = self.owner_vertices(vertex) else {
            return;
        };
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
            VertexOwner::Stored(annotation) => matches!(annotation, AnnotationRef::Distance(_)),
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

    /// A click in Image Detail on vertex `vertex` of an edge as it projects into
    /// a photograph other than its own (G1): of the stored edge `edge`, or for
    /// `None` of the edge item focused on `id`'s bench. It selects and deselects
    /// what [`Self::click_vertex`] and [`Self::click_item_vertex`] do, and
    /// leaves the selected image, which is the photograph clicked in, selected.
    pub(crate) fn click_projected_vertex(
        &mut self,
        id: ReconId,
        edge: Option<EdgeRef>,
        vertex: usize,
        click: Click,
    ) {
        let selected = match edge {
            Some(edge) => (self.selected_annotation == Some(edge.into()))
                .then(|| self.selected_annotation_vertex())
                .flatten(),
            None => self.selected_item_vertex(id),
        };
        if click.toggles() && selected == Some(vertex) {
            self.deselect_vertex();
            return;
        }
        if let Some(edge) = edge {
            self.select_annotation(edge);
        }
        if self.vertex_owner().is_some_and(|of| of.recon() == id) {
            self.mark_vertex_selected(vertex);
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
            photograph: self.vertex_photograph(selected.of.recon(), &vertices, selected.vertex),
            ahead: self.items_ahead_of(selected.of),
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
    ///
    /// One version is one step on an item. On a stored edge it is one step
    /// too, unless it committed an item that was ahead of the row, by any
    /// number of steps; the items ahead of the row then differ between its two
    /// sides. Between a stored annotation and an item it says nothing, since
    /// the two may already have differed.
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
                let was = before.selected;
                let owner_kept = matches!(
                    (was.of, of),
                    (VertexOwner::Item(_), VertexOwner::Item(_))
                        | (VertexOwner::Stored(_), VertexOwner::Stored(_))
                );
                // The delete discarded the item with every endpoint it had, so
                // the row it came from is there with others.
                let discarded = matches!(change, VertexMove::ImageDeleted { .. }) && !owner_kept;
                if discarded && matches!(now, Vertices::Distance(_)) {
                    return None;
                }
                let change = match change {
                    // What the delete says of the item is not of the row, and
                    // an item it discarded has no word in it.
                    VertexMove::OneVersion | VertexMove::ImageDeleted { .. } if !owner_kept => {
                        VertexMove::Other
                    }
                    change => change,
                };
                let one_step = before.ahead == self.items_ahead_of(of);
                let vertex =
                    after_move(was.of, &before.vertices, &now, was.vertex, change, one_step)?;
                // One image index that names two photographs, across a version
                // that renumbers them, is not one vertex; but a delete says
                // itself where it moved a vertex, and across one step that
                // keeps the count each vertex keeps its place, also where the
                // step is a delete, or its undo, that moved it to another image.
                let followed = match change {
                    VertexMove::ImageDeleted { .. } => true,
                    VertexMove::OneVersion => one_step && before.vertices.count() == now.count(),
                    _ => false,
                };
                let image = |vertices: &Vertices, vertex| vertices.place(vertex).map(|p| p.0);
                let other_photograph = !followed
                    && matches!(now, Vertices::Edge(_))
                    && image(&before.vertices, was.vertex) == image(&now, vertex)
                    && before.photograph != self.vertex_photograph(of.recon(), &now, vertex);
                (!other_photograph).then_some(SelectedVertex { of, vertex })
            });
    }
}
