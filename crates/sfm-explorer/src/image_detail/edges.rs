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
//! shared with the measurements. See `specs/gui/annotation-view.md`
//! § "Drawing edges".

use std::collections::HashMap;
use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};
use sfmtool_core::bench::EditableAnnotation;

use crate::annotations::{self, AnnotationRef};
use crate::measurement_marks::{
    self, Role, Target, EMPHASISED_LINE_WIDTH, HALO, HALO_EXTRA_WIDTH, ITEM_LINE_WIDTH, LINE_REACH,
    LINE_WIDTH, MARK_RADIUS, MARK_REACH, OTHER_OPACITY, STORED_RGB,
};
use crate::scene::ReconId;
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

/// Length of a flagged side's tick from its vertex, in panel points.
const TICK_LENGTH: f32 = 15.0;

/// One edge the panel draws.
#[derive(Debug, Clone, PartialEq)]
struct DrawnEdge {
    /// The stored row, or `None` for the focused item.
    stored: Option<AnnotationRef>,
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
        let selected = state.selected_annotation().filter(|a| a.recon == id);
        if crate::scene::is_visible(node, state.solo) && (show_all || selected.is_some()) {
            let [r, g, b] = node.tint.rgb().unwrap_or(STORED_RGB);
            let color = Color32::from_rgb(r, g, b);
            let rows = annotations::edge_rows(node.edited().annotations());
            let mut add = |index: usize, role: Role, color: Color32, width: f32| {
                let edge = AnnotationRef::edge(id, index);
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
            let selected = selected.map(AnnotationRef::index);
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
        layer
    }

    /// The edges with a vertex in the image at `at`, in draw order.
    fn in_image(&self, at: &Placement) -> &[EdgeInImage] {
        u32::try_from(at.image.index())
            .ok()
            .and_then(|image| self.images.get(&image))
            .map_or(&[], Vec::as_slice)
    }

    /// The vertex whose mark `pos` is on, the nearest of the topmost edge
    /// `takes` accepts, with its edge.
    fn vertex_at(
        &self,
        at: &Placement,
        pos: Pos2,
        takes: impl Fn(&DrawnEdge) -> bool,
    ) -> Option<(&DrawnEdge, &DrawnVertex)> {
        self.in_image(at).iter().rev().find_map(|edge| {
            let drawn = &self.drawn[edge.drawn];
            if !takes(drawn) {
                return None;
            }
            edge.vertices
                .iter()
                .map(|v| (v, at.to_panel(v.pixel).distance(pos)))
                .filter(|(_, distance)| *distance <= MARK_REACH)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(vertex, _)| (drawn, vertex))
        })
    }

    /// The topmost edge `takes` accepts with a line `pos` is on.
    fn line_at(
        &self,
        at: &Placement,
        pos: Pos2,
        takes: impl Fn(&DrawnEdge) -> bool,
    ) -> Option<&DrawnEdge> {
        self.in_image(at).iter().rev().find_map(|edge| {
            let drawn = &self.drawn[edge.drawn];
            let on = takes(drawn)
                && edge.lines().any(|[a, b]| {
                    let (a, b) = (at.to_panel(a.pixel), at.to_panel(b.pixel));
                    crate::bench::distance_to_segment(a, b, pos) <= LINE_REACH
                });
            on.then_some(drawn)
        })
    }

    /// The focused item where `pos` is on one of its marks or lines.
    fn item_at(&self, at: &Placement, pos: Pos2) -> Option<&DrawnEdge> {
        let item = |d: &DrawnEdge| d.role == Role::Item;
        self.vertex_at(at, pos, item)
            .map(|(drawn, _)| drawn)
            .or_else(|| self.line_at(at, pos, item))
    }

    /// Which edges a press at `pos` can take: the stored ones.
    ///
    /// The focused item takes none, since it has no handle and a click on it
    /// would change nothing, so the press goes to what is under it. The
    /// stored edge it came from is usually drawn right under it and is the
    /// selected one, so where the item is at `pos` that edge takes none
    /// either, or the item's marks would still hold the photograph.
    fn takes_press(&self, at: &Placement, pos: Pos2) -> impl Fn(&DrawnEdge) -> bool {
        let on_item = self.item_at(at, pos).is_some();
        move |d| d.stored.is_some() && !(on_item && d.role == Role::Selected)
    }

    /// The stored edge a press at `pos` takes by a vertex's mark.
    pub(super) fn mark_target(&self, at: &Placement, pos: Pos2) -> Option<Target> {
        let (drawn, vertex) = self.vertex_at(at, pos, self.takes_press(at, pos))?;
        Some(Target::Edge {
            edge: drawn.stored?,
            vertex: Some((at.image, vertex.pixel)),
        })
    }

    /// The stored edge a press at `pos` takes by a line.
    pub(super) fn line_target(&self, at: &Placement, pos: Pos2) -> Option<Target> {
        let drawn = self.line_at(at, pos, self.takes_press(at, pos))?;
        Some(Target::Edge {
            edge: drawn.stored?,
            vertex: None,
        })
    }

    /// The hover text of stored edge `edge`.
    pub(super) fn hover_text(&self, edge: AnnotationRef) -> Option<&str> {
        self.drawn
            .iter()
            .find(|d| d.stored == Some(edge))
            .map(|d| d.hover.as_str())
    }

    /// The focused item's hover text where `pos` is on it.
    pub(super) fn item_hover_text(&self, at: &Placement, pos: Pos2) -> Option<&str> {
        self.item_at(at, pos).map(|d| d.hover.as_str())
    }

    /// Draw the edges in the image at `at`: each edge's lines, then, with
    /// `vertex_annotations`, its vertices' arrows and ticks, then its marks.
    /// What is outside the panel is passed over.
    pub(super) fn draw(&self, painter: &egui::Painter, at: &Placement, vertex_annotations: bool) {
        // Past the farthest anything reaches from its vertex.
        let near = at
            .panel_rect
            .expand(TANGENT_LENGTH + 2.0 * HALO_EXTRA_WIDTH);
        for edge in self.in_image(at) {
            let drawn = &self.drawn[edge.drawn];
            for [a, b] in edge.lines() {
                let (a, b) = (at.to_panel(a.pixel), at.to_panel(b.pixel));
                if measurement_marks::segment_meets_rect(a, b, near) {
                    measurement_marks::paint_line(painter, [a, b], drawn.width, drawn.color);
                }
            }
            let in_view = || {
                edge.vertices
                    .iter()
                    .map(|v| (v, at.to_panel(v.pixel)))
                    .filter(|(_, pos)| near.contains(*pos))
            };
            if vertex_annotations {
                for (vertex, pos) in in_view() {
                    if let Some(shapes) = VertexShapes::of(vertex, pos) {
                        shapes.draw(painter, drawn);
                    }
                }
            }
            for (_, pos) in in_view() {
                measurement_marks::paint_mark(painter, pos, MARK_RADIUS, drawn.width, drawn.color);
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
    /// The arrow and ticks of `vertex`, whose mark is at `pos`, or `None`
    /// where its tangent is no direction, which only a value built by hand
    /// holds.
    ///
    /// The panel shows the photograph upright and at one scale on both axes,
    /// so a direction in its pixels is the same direction on screen. With `y`
    /// down, a driver heading along `(tx, ty)` has `(-ty, tx)` on the right
    /// and `(ty, -tx)` on the left
    /// (`specs/formats/sfmr-file-format.md` § "Annotations").
    fn of(vertex: &DrawnVertex, pos: Pos2) -> Option<Self> {
        let [tx, ty] = vertex.tangent;
        let length = tx.hypot(ty);
        if !length.is_finite() || length <= f32::EPSILON {
            return None;
        }
        let along = Vec2::new(tx, ty) / length;
        let right = Vec2::new(-along.y, along.x);
        let tip = pos + along * TANGENT_LENGTH;
        let back = tip - along * HEAD_LENGTH;
        let tick = |side: Vec2| [pos + side * MARK_RADIUS, pos + side * TICK_LENGTH];
        Some(Self {
            shaft: [pos + along * MARK_RADIUS, back],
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
    let label = state.focused_annotation_label(id)?;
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
    selected: Option<AnnotationRef>,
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
            selected: state.selected_annotation().filter(|a| a.recon == id),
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
    /// shows, with *Show all edges* `show_all`.
    pub(crate) fn update(&mut self, state: &AppState, id: ReconId, show_all: bool) {
        let key = EdgeLayerKey::of(state, id, show_all);
        if self.key.as_ref() == Some(&key) {
            return;
        }
        self.layer = EdgeLayer::build(state, id, show_all);
        self.key = Some(key);
        #[cfg(test)]
        {
            self.builds += 1;
        }
    }

    /// The layer as last built.
    pub(super) fn layer(&self) -> &EdgeLayer {
        &self.layer
    }
}
