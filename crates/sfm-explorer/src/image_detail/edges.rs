// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The edges Image Detail draws: a mark at each vertex in the image shown, a
//! line between two consecutive vertices that are both in it, and at each
//! vertex its tangent as an arrow and a tick toward each flagged side.
//!
//! What is drawn is built from the state only when it changes
//! ([`EdgeLayerCache`]), grouped by image, so a frame reads the vertices of
//! the image shown in place and copies nothing. The marks' and lines' sizes,
//! colours and drawing, and the press, are [`crate::measurement_marks`]'s,
//! shared with the measurements. The focused item's marks and the tips of its
//! arrows are handles: a drag of one moves the vertex or turns its tangent
//! ([`EdgeLayer::drag_step`]). See `specs/gui/annotation-view.md`
//! § "Drawing edges".

use std::collections::HashMap;
use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};
use sfmtool_core::bench::EditableAnnotation;

use crate::annotations::{self, AnnotationRef, EdgeRef};
use crate::bench::annotation::{AnnotationStep, VertexOwner};
use crate::bench::ViewOnlyStep;
use crate::measurement_marks::{
    self, MeasurementGesture, Press, Role, Target, VertexTarget, EMPHASISED_LINE_WIDTH, HALO,
    HALO_EXTRA_WIDTH, ITEM_LINE_WIDTH, LINE_REACH, LINE_WIDTH, MARK_RADIUS, MARK_REACH,
    OTHER_OPACITY, SELECTED_MARK_SCALE, STORED_RGB,
};
use crate::scene::{ImageRef, ReconId};
use crate::state::AppState;

use super::measurements::Placement;

#[cfg(test)]
mod tests;

/// Length of a tangent's arrow from its vertex to its tip, in panel points.
/// It carries no value: every arrow has this length.
const TANGENT_LENGTH: f32 = 26.0;

/// Length of the arrow's head along the tangent, in panel points.
const HEAD_LENGTH: f32 = 9.0;

/// Half the width of the arrow's head, in panel points.
const HEAD_HALF_WIDTH: f32 = 4.5;

/// Length of a flagged side's tick from the ring of its vertex's mark, in
/// panel points, so that a larger mark hides none of it.
const TICK_LENGTH: f32 = 10.0;

/// One edge the panel draws.
#[derive(Debug, Clone, PartialEq)]
struct DrawnEdge {
    /// The stored row, or `None` for the focused item.
    stored: Option<EdgeRef>,
    role: Role,
    /// What hovering a mark or a line shows.
    hover: String,
    color: Color32,
    /// Its lines' width.
    width: f32,
}

/// One vertex of a drawn edge, in its image's pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DrawnVertex {
    /// Its index in the edge.
    index: usize,
    pixel: [f64; 2],
    tangent: [f32; 2],
    left: bool,
    right: bool,
}

impl DrawnVertex {
    /// The unit direction of its tangent on screen, or `None` where the
    /// tangent has no length, which only a value built by hand holds.
    ///
    /// The panel shows the photograph upright and at one scale on both axes,
    /// so a direction in its pixels is the same direction on screen.
    fn along(&self) -> Option<Vec2> {
        let [tx, ty] = self.tangent;
        let length = tx.hypot(ty);
        (length.is_finite() && length > f32::EPSILON).then(|| Vec2::new(tx, ty) / length)
    }

    /// What a press on its mark in `image`, or on its arrow's tip with `tip`,
    /// names.
    fn target(&self, image: ImageRef, tip: bool) -> VertexTarget {
        VertexTarget {
            index: self.index,
            image,
            pixel: self.pixel,
            tip,
        }
    }
}

/// The vertices one edge has in one image, in the edge's order; never empty.
#[derive(Debug, Clone, PartialEq)]
struct EdgeInImage {
    /// Its index in the layer's `drawn`.
    drawn: usize,
    vertices: Vec<DrawnVertex>,
}

impl EdgeInImage {
    /// The pairs of consecutive vertices of the edge that are both in this
    /// image: its lines. Two that are neighbours here but not in the edge,
    /// because the vertices between them are in other images, are no line.
    fn lines(&self) -> impl Iterator<Item = [&DrawnVertex; 2]> {
        self.vertices
            .windows(2)
            .filter(|pair| pair[1].index == pair[0].index + 1)
            .map(|pair| [&pair[0], &pair[1]])
    }
}

/// The edges of one node the panel draws, by the image their vertices are in,
/// each image's in the order they are drawn: the others, then the selected
/// one, then the focused item on top.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct EdgeLayer {
    drawn: Vec<DrawnEdge>,
    images: HashMap<u32, Vec<EdgeInImage>>,
    /// The focused item's label on the bench, where its marks and the tips of
    /// its arrows are handles: on a bench that takes steps.
    handles: Option<String>,
    /// The selected vertex, whose mark is drawn larger, and the edge it is of
    /// as [`DrawnEdge::stored`] names it: `None` for the focused item.
    selected_vertex: Option<(Option<EdgeRef>, usize)>,
}

/// The one of `vertices` nearest to a pointer within [`MARK_REACH`], each
/// given with its distance in panel points. Of several at one place, `selected`
/// is taken, and otherwise the last, which is drawn over the others.
fn nearest<'a>(
    vertices: impl Iterator<Item = (&'a DrawnVertex, f32)>,
    selected: Option<usize>,
) -> Option<&'a DrawnVertex> {
    vertices
        .filter(|(_, distance)| *distance <= MARK_REACH)
        .min_by(|(a, a_distance), (b, b_distance)| {
            let is_selected = |v: &DrawnVertex| selected == Some(v.index);
            a_distance
                .total_cmp(b_distance)
                .then_with(|| is_selected(b).cmp(&is_selected(a)))
                .then_with(|| b.index.cmp(&a.index))
        })
        .map(|(vertex, _)| vertex)
}

impl EdgeLayer {
    /// Add `edge` with `vertices`, each with its image. A vertex whose pixel
    /// is not finite, which only a value built by hand holds, is left out,
    /// and so are its lines.
    fn push(&mut self, edge: DrawnEdge, vertices: impl Iterator<Item = (u32, DrawnVertex)>) {
        let drawn = self.drawn.len();
        self.drawn.push(edge);
        for (image, vertex) in vertices {
            if !vertex.pixel.iter().all(|v| v.is_finite()) {
                continue;
            }
            let edges = self.images.entry(image).or_default();
            match edges.last_mut() {
                Some(last) if last.drawn == drawn => last.vertices.push(vertex),
                _ => edges.push(EdgeInImage {
                    drawn,
                    vertices: vec![vertex],
                }),
            }
        }
    }

    /// What the panel draws of node `id`'s edges, with its *Show all edges*
    /// `show_all`: the selected edge where the node is visible, every stored
    /// edge as well with `show_all` on, and the focused edge item, which the
    /// bench's layers draw whatever the node's eye says.
    fn build(state: &AppState, id: ReconId, show_all: bool) -> Self {
        let mut layer = Self::default();
        let Some(node) = state.node(id) else {
            return layer;
        };
        let selected = state.selected_edge().filter(|a| a.recon == id);
        if crate::scene::is_visible(node, state.solo) && (show_all || selected.is_some()) {
            let [r, g, b] = node.tint.rgb().unwrap_or(STORED_RGB);
            let color = Color32::from_rgb(r, g, b);
            let rows = annotations::edge_rows(node.edited().annotations());
            let mut add = |index: usize, role: Role, color: Color32, width: f32| {
                let edge = EdgeRef::new(id, index);
                let row = &rows[index];
                layer.push(
                    DrawnEdge {
                        stored: Some(edge),
                        role,
                        hover: annotations::row_text(edge, row),
                        color,
                        width,
                    },
                    row.vertices.iter().enumerate().map(|(index, v)| {
                        let vertex = DrawnVertex {
                            index,
                            pixel: v.xy.map(f64::from),
                            tangent: v.tangent_xy,
                            left: v.surface_left,
                            right: v.surface_right,
                        };
                        (v.image, vertex)
                    }),
                );
            };
            let selected = selected.map(EdgeRef::index);
            if show_all {
                let dimmed = color.gamma_multiply(OTHER_OPACITY);
                for index in (0..rows.len()).filter(|&index| selected != Some(index)) {
                    add(index, Role::Other, dimmed, LINE_WIDTH);
                }
            }
            if let Some(index) = selected.filter(|&index| index < rows.len()) {
                let width = if show_all {
                    EMPHASISED_LINE_WIDTH
                } else {
                    LINE_WIDTH
                };
                add(index, Role::Selected, color, width);
            }
        }
        if let Some((label, item)) = focused_item(state, id) {
            let vertices = item.as_edge().map_or(&[][..], |edge| &edge.vertices);
            layer.push(
                DrawnEdge {
                    stored: None,
                    role: Role::Item,
                    hover: format!(
                        "{label}  {}  {}",
                        item.label,
                        annotations::count_text(vertices.iter().map(|v| v.image))
                    ),
                    color: crate::bench::verdict_color(sfmtool_core::bench::Verdict::In),
                    width: ITEM_LINE_WIDTH,
                },
                vertices.iter().enumerate().map(|(index, v)| {
                    let vertex = DrawnVertex {
                        index,
                        pixel: v.pixel,
                        tangent: v.tangent,
                        left: v.sides.left,
                        right: v.sides.right,
                    };
                    (v.image, vertex)
                }),
            );
        }
        layer.read_selection(state, id);
        layer
    }

    /// Read which vertex is selected and whether the focused item has handles.
    fn read_selection(&mut self, state: &AppState, id: ReconId) {
        self.selected_vertex =
            state
                .selected_vertex_and_owner()
                .and_then(|selected| match selected.of {
                    VertexOwner::Stored(AnnotationRef::Edge(edge)) if edge.recon == id => {
                        Some((Some(edge), selected.vertex))
                    }
                    VertexOwner::Item(item) if item.node == id => Some((None, selected.vertex)),
                    _ => None,
                });
        self.handles = state
            .focused_edge_label(id)
            .filter(|_| {
                state
                    .bench_edit_refusal(id, ViewOnlyStep::AnnotationEdit)
                    .is_none()
            })
            .map(str::to_string);
    }

    /// The selected vertex of the drawn edge `stored`, the focused item for
    /// `None`, where it is one of that edge's.
    fn selected_in(&self, stored: Option<EdgeRef>) -> Option<usize> {
        self.selected_vertex
            .filter(|(of, _)| *of == stored)
            .map(|(_, vertex)| vertex)
    }

    /// The edges with a vertex in the image at `at`, in draw order.
    fn in_image(&self, at: &Placement) -> &[EdgeInImage] {
        u32::try_from(at.image.index())
            .ok()
            .and_then(|image| self.images.get(&image))
            .map_or(&[], Vec::as_slice)
    }

    /// The edge a press at `pos` takes by a vertex's mark: the topmost edge
    /// with a mark there, by the nearest of its marks. The focused item, drawn
    /// over every other edge, takes its press as a stored edge does (G7).
    pub(super) fn mark_target(&self, at: &Placement, pos: Pos2) -> Option<Target> {
        self.in_image(at).iter().rev().find_map(|edge| {
            let stored = self.drawn[edge.drawn].stored;
            let marks = edge
                .vertices
                .iter()
                .map(|v| (v, at.to_panel(v.pixel).distance(pos)));
            nearest(marks, self.selected_in(stored)).map(|vertex| Target::Edge {
                edge: stored,
                vertex: Some(vertex.target(at.image, false)),
            })
        })
    }

    /// The vertex of the focused item whose arrow a press at `pos` takes by
    /// its tip, the nearest one. A stored edge's arrows take no press.
    pub(super) fn tip_target(&self, at: &Placement, pos: Pos2) -> Option<Target> {
        let tips = self.item_in_image(at)?.vertices.iter().filter_map(|v| {
            let tip = at.to_panel(v.pixel) + v.along()? * TANGENT_LENGTH;
            Some((v, tip.distance(pos)))
        });
        nearest(tips, self.selected_in(None)).map(|vertex| Target::Edge {
            edge: None,
            vertex: Some(vertex.target(at.image, true)),
        })
    }

    /// The focused item's vertices in the image at `at`: it is drawn last.
    fn item_in_image(&self, at: &Placement) -> Option<&EdgeInImage> {
        self.in_image(at)
            .last()
            .filter(|edge| self.drawn[edge.drawn].stored.is_none())
    }

    /// The vertex of the focused item `target` names, as it stands: `None`
    /// where the item no longer has that vertex at that pixel of the image
    /// shown, as after a step made over MCP while the button is down or a menu
    /// is open.
    fn item_vertex(&self, at: &Placement, target: &VertexTarget) -> Option<DrawnVertex> {
        let vertices = &self.item_in_image(at)?.vertices;
        let place = vertices
            .binary_search_by_key(&target.index, |v| v.index)
            .ok()?;
        Some(vertices[place]).filter(|v| target.image == at.image && v.pixel == target.pixel)
    }

    /// Whether the focused item still has the vertex `target` names, as
    /// [`EdgeLayer::item_vertex`] finds it.
    pub(super) fn holds_vertex(&self, at: &Placement, target: &VertexTarget) -> bool {
        self.item_vertex(at, target).is_some()
    }

    /// Whether `target` is one of the focused item's handles.
    pub(super) fn is_handle(&self, target: &Target) -> bool {
        let of_a_vertex = matches!(
            target,
            Target::Edge {
                edge: None,
                vertex: Some(_)
            }
        );
        of_a_vertex && self.handles.is_some()
    }

    /// The radius the mark of vertex `index` of the drawn edge `stored`, the
    /// focused item for `None`, is drawn at, the selected one's larger.
    fn mark_radius(&self, stored: Option<EdgeRef>, index: usize) -> f32 {
        if self.selected_in(stored) == Some(index) {
            MARK_RADIUS * SELECTED_MARK_SCALE
        } else {
            MARK_RADIUS
        }
    }

    /// The vertex `press` drags, as it would be left by a release where the
    /// pointer is: a mark's at the pixel under it, held inside the image, and
    /// an arrow tip's with its tangent toward it. `None` for a press that
    /// drags no vertex of the item, an abandoned one, a Ctrl drag, and an
    /// arrow's tip held inside the vertex's mark, where it points nowhere.
    fn dragged(&self, press: &Press, at: &Placement) -> Option<DrawnVertex> {
        if !press.moved
            || press.cancelled
            || press.click.toggles()
            || !self.is_handle(&press.target)
        {
            return None;
        }
        let Target::Edge {
            vertex: Some(target),
            ..
        } = &press.target
        else {
            return None;
        };
        let held = self.item_vertex(at, target)?;
        if !target.tip {
            return Some(DrawnVertex {
                pixel: at.to_image(press.to),
                ..held
            });
        }
        let toward = press.to - at.to_panel(held.pixel);
        (toward.length() > self.mark_radius(None, target.index)).then_some(DrawnVertex {
            tangent: [toward.x, toward.y],
            ..held
        })
    }

    /// The step a release of `press` makes on the focused item: the vertex
    /// moved to its [`EdgeLayer::dragged`] pixel, or its tangent turned.
    pub(super) fn drag_step(&self, press: &Press, at: &Placement) -> Option<MeasurementGesture> {
        let vertex = self.dragged(press, at)?;
        let tip = matches!(&press.target, Target::Edge { vertex: Some(v), .. } if v.tip);
        let step = if tip {
            AnnotationStep::SetVertexTangent {
                vertex: vertex.index,
                tangent: vertex.tangent.map(f64::from),
            }
        } else {
            AnnotationStep::MoveVertex {
                vertex: vertex.index,
                image: u32::try_from(at.image.index()).ok()?,
                pixel: vertex.pixel,
                tangent: None,
            }
        };
        Some(MeasurementGesture::EditEdge {
            node: at.image.recon,
            item: self.handles.clone()?,
            step,
        })
    }

    /// The topmost edge a press at `pos` takes by a line.
    pub(super) fn line_target(&self, at: &Placement, pos: Pos2) -> Option<Target> {
        self.in_image(at).iter().rev().find_map(|edge| {
            edge.lines()
                .any(|[a, b]| {
                    let (a, b) = (at.to_panel(a.pixel), at.to_panel(b.pixel));
                    crate::bench::distance_to_segment(a, b, pos) <= LINE_REACH
                })
                .then(|| Target::Edge {
                    edge: self.drawn[edge.drawn].stored,
                    vertex: None,
                })
        })
    }

    /// The hover text of stored edge `edge`, or of the focused item for
    /// `None`.
    pub(super) fn hover_text(&self, edge: Option<EdgeRef>) -> Option<&str> {
        self.drawn
            .iter()
            .find(|d| d.stored == edge)
            .map(|d| d.hover.as_str())
    }

    /// Draw the edges in the image at `at`: each edge's lines, then, with
    /// `vertex_annotations`, its vertices' arrows and ticks, then its marks.
    /// The focused item's arrows and ticks are drawn whatever
    /// `vertex_annotations` says, since the arrows are handles, and the vertex
    /// `press` drags is drawn as a release would leave it. What is outside the
    /// panel is passed over.
    pub(super) fn draw(
        &self,
        painter: &egui::Painter,
        at: &Placement,
        vertex_annotations: bool,
        press: Option<&Press>,
    ) {
        let dragged = press.and_then(|press| self.dragged(press, at));
        // Past the farthest anything reaches from its vertex.
        let near = at
            .panel_rect
            .expand(TANGENT_LENGTH + 2.0 * HALO_EXTRA_WIDTH);
        for edge in self.in_image(at) {
            let drawn = &self.drawn[edge.drawn];
            let item = drawn.stored.is_none();
            let dragged = dragged.filter(|_| item);
            let shown = |v: &DrawnVertex| dragged.filter(|d| d.index == v.index).unwrap_or(*v);
            for [a, b] in edge.lines() {
                let (a, b) = (at.to_panel(shown(a).pixel), at.to_panel(shown(b).pixel));
                if measurement_marks::segment_meets_rect(a, b, near) {
                    measurement_marks::paint_line(painter, [a, b], drawn.width, drawn.color);
                }
            }
            let radius = |v: &DrawnVertex| self.mark_radius(drawn.stored, v.index);
            let in_view = || {
                edge.vertices
                    .iter()
                    .map(shown)
                    .map(|v| (v, at.to_panel(v.pixel)))
                    .filter(|(_, pos)| near.contains(*pos))
            };
            if vertex_annotations || item {
                for (vertex, pos) in in_view() {
                    if let Some(shapes) = VertexShapes::of(&vertex, pos, radius(&vertex)) {
                        shapes.draw(painter, drawn);
                    }
                }
            }
            for (vertex, pos) in in_view() {
                measurement_marks::paint_mark(
                    painter,
                    pos,
                    radius(&vertex),
                    drawn.width,
                    drawn.color,
                );
            }
        }
    }
}

/// A vertex's arrow and ticks, in panel points.
#[derive(Debug, Clone, Copy, PartialEq)]
struct VertexShapes {
    /// The arrow's shaft, from the mark's ring to the head.
    shaft: [Pos2; 2],
    /// The arrow's head, its tip first.
    head: [Pos2; 3],
    /// The tick toward the left, where there is a surface there.
    left: Option<[Pos2; 2]>,
    /// The tick toward the right, where there is a surface there.
    right: Option<[Pos2; 2]>,
}

impl VertexShapes {
    /// The arrow and ticks of `vertex`, whose mark has its centre at `pos` and
    /// the radius `radius`: a tick is measured from the ring, and the arrow's
    /// tip, a handle, from the vertex. `None` where its tangent is no direction.
    ///
    /// With `y` down, a driver heading along `(tx, ty)` has `(-ty, tx)` on the
    /// right and `(ty, -tx)` on the left
    /// (`specs/formats/sfmr-file-format.md` § "Annotations").
    fn of(vertex: &DrawnVertex, pos: Pos2, radius: f32) -> Option<Self> {
        let along = vertex.along()?;
        let right = Vec2::new(-along.y, along.x);
        let tip = pos + along * TANGENT_LENGTH;
        let back = tip - along * HEAD_LENGTH;
        let tick = |side: Vec2| [pos + side * radius, pos + side * (radius + TICK_LENGTH)];
        Some(Self {
            shaft: [pos + along * radius, back],
            head: [
                tip,
                back + right * HEAD_HALF_WIDTH,
                back - right * HEAD_HALF_WIDTH,
            ],
            left: vertex.left.then(|| tick(-right)),
            right: vertex.right.then(|| tick(right)),
        })
    }

    /// Draw them in `drawn`'s colour and width.
    fn draw(&self, painter: &egui::Painter, drawn: &DrawnEdge) {
        for line in [Some(self.shaft), self.left, self.right]
            .into_iter()
            .flatten()
        {
            measurement_marks::paint_line(painter, line, drawn.width, drawn.color);
        }
        painter.add(egui::Shape::convex_polygon(
            self.head.to_vec(),
            drawn.color,
            Stroke::new(HALO_EXTRA_WIDTH / 2.0, HALO),
        ));
    }
}

/// The edge item focused on node `id`'s bench, with its label there.
fn focused_item(state: &AppState, id: ReconId) -> Option<(&str, &Arc<EditableAnnotation>)> {
    let label = state.focused_edge_label(id)?;
    Some((label, state.bench_annotation(id, label)?))
}

/// Everything [`EdgeLayer::build`] reads: the layer is built again only when
/// this changes, and never for a pan, a zoom or another image of the node.
#[derive(Debug, Clone)]
struct EdgeLayerKey {
    node: ReconId,
    show_all: bool,
    visible: bool,
    /// The version's document serial, which the stored edges follow.
    document: Option<crate::document::VersionSerial>,
    tint: Option<crate::scene::NodeTint>,
    selected: Option<EdgeRef>,
    /// The focused item by its label, which a rename changes without
    /// replacing the `Arc`, and its `Arc`, which a step on it replaces.
    item: Option<(String, Arc<EditableAnnotation>)>,
}

impl EdgeLayerKey {
    fn of(state: &AppState, id: ReconId, show_all: bool) -> Self {
        let node = state.node(id);
        Self {
            node: id,
            show_all,
            visible: node.is_some_and(|node| crate::scene::is_visible(node, state.solo)),
            document: node.map(|node| node.history.current_version().document_serial),
            tint: node.map(|node| node.tint),
            selected: state.selected_edge().filter(|a| a.recon == id),
            item: focused_item(state, id).map(|(label, item)| (label.to_string(), item.clone())),
        }
    }
}

impl PartialEq for EdgeLayerKey {
    fn eq(&self, other: &Self) -> bool {
        let same_item = match (&self.item, &other.item) {
            (Some((label, item)), Some((other_label, other_item))) => {
                label == other_label && Arc::ptr_eq(item, other_item)
            }
            (None, None) => true,
            _ => false,
        };
        same_item
            && self.node == other.node
            && self.show_all == other.show_all
            && self.visible == other.visible
            && self.document == other.document
            && self.tint == other.tint
            && self.selected == other.selected
    }
}

/// The panel's edges and the key they were built on, as
/// [`crate::measurement_marks::MeasurementLayerCache`] is for the
/// measurements.
#[derive(Debug, Default)]
pub(crate) struct EdgeLayerCache {
    key: Option<EdgeLayerKey>,
    layer: EdgeLayer,
    /// How many times the layer has been built, for the test that an
    /// unchanged key builds nothing.
    #[cfg(test)]
    builds: usize,
}

impl EdgeLayerCache {
    /// Bring the layer up to date for node `id`, the reconstruction the panel
    /// shows, with *Show all edges* `show_all`. Which vertex is selected and
    /// whether the item has handles are read on every frame, so neither builds
    /// the layer again.
    pub(crate) fn update(&mut self, state: &AppState, id: ReconId, show_all: bool) {
        let key = EdgeLayerKey::of(state, id, show_all);
        if self.key.as_ref() != Some(&key) {
            self.layer = EdgeLayer::build(state, id, show_all);
            self.key = Some(key);
            #[cfg(test)]
            {
                self.builds += 1;
            }
            return;
        }
        self.layer.read_selection(state, id);
    }

    /// The layer as last built.
    pub(super) fn layer(&self) -> &EdgeLayer {
        &self.layer
    }
}
