// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The edges the 3D view draws: a mark at each vertex that has a position, a
//! line between two consecutive vertices that both have one, and at each vertex
//! its tangent as an arrow and a small surface on each flagged side.
//!
//! The marks, the lines, their sizes and colours and the press are the
//! measurements' ([`crate::measurement_marks`], [`super::measurements`]), and
//! so is the way they are drawn: instances of the overlay ribbon store that
//! nothing about the camera changes. The layer is built, and the vertices'
//! cached readings are read, only when what it is drawn from changes
//! ([`EdgeLayerCache`]). See `specs/gui/annotation-view.md` § "Edges in the 3D
//! view".

use std::sync::Arc;

use eframe::egui::{Color32, Pos2, Rect};
use nalgebra::Point3;
use sfmtool_core::bench::EditableAnnotation;

use crate::annotations::edge::reading::VertexReading;
use crate::annotations::edge::shape::VertexShape;
use crate::annotations::{edge, EdgeRef};
use crate::bench::annotation::{SelectedVertex, VertexOwner};
use crate::bench::geometry::BARB_TAN_ANGLE;
use crate::measurement_marks::{
    self, NodeKey, Role, Target, VertexTarget, EMPHASISED_LINE_WIDTH, HALO, HALO_EXTRA_WIDTH,
    ITEM_LINE_WIDTH, LINE_REACH, LINE_WIDTH, MARK_DOT_RADIUS, MARK_RADIUS, OTHER_OPACITY,
    SELECTED_MARK_SCALE, STORED_RGB,
};
use crate::scene::{ImageRef, ReconId, SceneNode};
use crate::scene_renderer::OverlayInstance;
use crate::state::AppState;

use super::measurements::{encoded_rgba, homogeneous, FLAGS};
use super::{Viewer3D, ViewportCamera};

#[cfg(test)]
mod tests;

/// Length of an arrow's head as a fraction of the arrow's length.
const HEAD_LENGTH: f64 = 0.35;

/// How opaque the small surface of a flagged side is, times its edge's own
/// opacity.
const SIDE_OPACITY: f32 = 0.35;

/// One vertex of a drawn edge that has a finite position.
#[derive(Debug, Clone, PartialEq)]
struct DrawnVertex {
    /// Its index in the edge.
    index: usize,
    image: ImageRef,
    /// Its pixel, which is what the edge stores.
    pixel: [f64; 2],
    /// Its position in the shared world space.
    position: Point3<f64>,
    /// Its arrow and its flagged sides' surfaces; nothing with *Edge vertex
    /// annotations* off.
    shape: VertexShape,
}

/// One edge the view draws.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct DrawnEdge {
    /// The stored row, or `None` for the focused item.
    stored: Option<EdgeRef>,
    role: Role,
    /// `Edge #2`, or the item's label on the bench: the indicator's label.
    pub(super) title: String,
    /// What hovering a mark or a line shows.
    hover: String,
    pub(super) color: Color32,
    /// Its lines' width.
    width: f32,
    /// The vertex drawn larger, by its index in the edge.
    selected_vertex: Option<usize>,
    /// Its vertices that have a finite position, in the edge's order.
    vertices: Vec<DrawnVertex>,
}

impl DrawnEdge {
    /// The positions of its vertices, in the shared world space.
    pub(super) fn world_points(&self) -> Vec<Point3<f64>> {
        self.vertices.iter().map(|v| v.position).collect()
    }

    /// The pairs of consecutive vertices of the edge that both have a position:
    /// its lines. The edge is broken at a vertex with none.
    fn lines(&self) -> impl Iterator<Item = [&DrawnVertex; 2]> {
        self.vertices
            .windows(2)
            .filter(|pair| pair[1].index == pair[0].index + 1)
            .map(|pair| [&pair[0], &pair[1]])
    }

    /// The radius the mark of vertex `index` is drawn at.
    fn mark_radius(&self, index: usize) -> f32 {
        if self.selected_vertex == Some(index) {
            MARK_RADIUS * SELECTED_MARK_SCALE
        } else {
            MARK_RADIUS
        }
    }

    /// Whether any part of its marks and lines is inside `rect` as `camera`
    /// sees it.
    pub(super) fn in_view(&self, camera: &ViewportCamera, rect: Rect) -> bool {
        self.vertices.iter().any(|v| {
            camera
                .project_homogeneous(v.position.coords, 1.0, rect)
                .is_some_and(|pos| rect.contains(pos))
        }) || self.lines().any(|[a, b]| {
            camera
                .project_line_clipped(&a.position, &b.position, rect)
                .is_some_and(|(a, b)| measurement_marks::segment_meets_rect(a, b, rect))
        })
    }
}

/// The edges the view draws, in the order they are drawn: the others, then the
/// selected one, then the focused item on top.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct EdgeLayer {
    drawn: Vec<DrawnEdge>,
}

impl EdgeLayer {
    /// The selected edge, where it is drawn: what the off-screen indicator
    /// follows.
    pub(super) fn selected(&self) -> Option<&DrawnEdge> {
        self.drawn.iter().find(|d| d.role == Role::Selected)
    }

    /// The hover text of `target`, where it is an edge's.
    pub(super) fn hover_text(&self, target: &Target) -> Option<&str> {
        let Target::Edge { edge, .. } = target else {
            return None;
        };
        self.drawn
            .iter()
            .find(|d| d.stored == *edge)
            .map(|d| d.hover.as_str())
    }

    /// The mark `pos` lands on, the nearest of the topmost edge's with one
    /// there, as `camera` sees them in `rect`.
    pub(super) fn hit_mark(
        &self,
        camera: &ViewportCamera,
        rect: Rect,
        pos: Pos2,
    ) -> Option<Target> {
        self.drawn.iter().rev().find_map(|edge| {
            let marks = edge.vertices.iter().filter_map(|v| {
                let at = camera.project_homogeneous(v.position.coords, 1.0, rect)?;
                Some((v, v.index, at.distance(pos)))
            });
            let vertex = measurement_marks::nearest_vertex(marks, edge.selected_vertex)?;
            Some(Target::Edge {
                edge: edge.stored,
                vertex: Some(VertexTarget {
                    index: vertex.index,
                    image: vertex.image,
                    pixel: vertex.pixel,
                    tip: false,
                    projected: false,
                }),
            })
        })
    }

    /// The topmost edge with a line `pos` lands on.
    pub(super) fn hit_line(
        &self,
        camera: &ViewportCamera,
        rect: Rect,
        pos: Pos2,
    ) -> Option<Target> {
        let hit = self.drawn.iter().rev().find(|edge| {
            edge.lines().any(|[a, b]| {
                camera
                    .project_line_clipped(&a.position, &b.position, rect)
                    .is_some_and(|(a, b)| {
                        crate::bench::distance_to_segment(a, b, pos) <= LINE_REACH
                    })
            })
        })?;
        Some(Target::Edge {
            edge: hit.stored,
            vertex: None,
        })
    }

    /// What the view draws of `state`, with its *Show all edges* `show_all` and
    /// its *Edge vertex annotations* `annotated`.
    ///
    /// The selected edge where its reconstruction is visible, every stored edge
    /// of every visible reconstruction with `show_all` on, and the focused edge
    /// item, which is drawn whatever the node's eye says.
    fn build(state: &AppState, show_all: bool, annotated: bool) -> Self {
        let selected_vertex = state.selected_vertex_and_owner();
        let mut others = Vec::new();
        let mut last = Vec::new();
        for node in &state.scene {
            let selected = state.selected_edge().filter(|e| e.recon == node.id);
            if !crate::scene::is_visible(node, state.solo) || !(show_all || selected.is_some()) {
                continue;
            }
            let rows = edge::edge_rows(node.edited().annotations());
            if rows.is_empty() {
                continue;
            }
            let readings = node.edge_readings();
            let [r, g, b] = node.tint.rgb().unwrap_or(STORED_RGB);
            let color = Color32::from_rgb(r, g, b);
            for (index, (row, readings)) in rows.iter().zip(readings.iter()).enumerate() {
                let edge = EdgeRef::new(node.id, index);
                let is_selected = selected == Some(edge);
                if !is_selected && !show_all {
                    continue;
                }
                let (role, color, width) = match (is_selected, show_all) {
                    (true, true) => (Role::Selected, color, EMPHASISED_LINE_WIDTH),
                    (true, false) => (Role::Selected, color, LINE_WIDTH),
                    (false, _) => (Role::Other, color.gamma_multiply(OTHER_OPACITY), LINE_WIDTH),
                };
                let vertices = row
                    .vertices
                    .iter()
                    .map(|v| (v.image, v.xy.map(f64::from), v.tangent_xy.map(f64::from)));
                let drawn = DrawnEdge {
                    stored: Some(edge),
                    role,
                    title: edge.title(),
                    hover: edge::row_text(edge, row),
                    color,
                    width,
                    selected_vertex: selected_vertex
                        .filter(|v| v.of == VertexOwner::Stored(edge.into()))
                        .map(|v| v.vertex),
                    vertices: drawn_vertices(node, vertices, readings, annotated),
                };
                if is_selected {
                    last.push(drawn);
                } else {
                    others.push(drawn);
                }
            }
        }
        last.extend(Self::item(state, annotated));
        others.append(&mut last);
        Self { drawn: others }
    }

    /// The focused edge item, or `None` with none focused.
    fn item(state: &AppState, annotated: bool) -> Option<DrawnEdge> {
        let (id, label, item) = focused_item(state)?;
        let node = state.node(id)?;
        let vertices = item
            .as_edge()?
            .vertices
            .iter()
            .map(|v| (v.image, v.pixel, v.tangent.map(f64::from)));
        Some(DrawnEdge {
            stored: None,
            role: Role::Item,
            title: label.to_string(),
            hover: edge::item_text(label, item),
            color: crate::bench::verdict_color(sfmtool_core::bench::Verdict::In),
            width: ITEM_LINE_WIDTH,
            selected_vertex: state.selected_item_vertex(id),
            vertices: drawn_vertices(node, vertices, &node.edge_item_readings(item), annotated),
        })
    }
}

/// Those of an edge's `vertices`, each an image, a pixel and a tangent, that
/// have a finite position by `readings`, one for each in the same order.
fn drawn_vertices(
    node: &SceneNode,
    vertices: impl Iterator<Item = (u32, [f64; 2], [f64; 2])>,
    readings: &[VertexReading],
    annotated: bool,
) -> Vec<DrawnVertex> {
    vertices
        .zip(readings)
        .enumerate()
        .filter_map(|(index, ((image, pixel, tangent), reading))| {
            let reading = reading.as_ref().ok()?;
            let position = Point3::from(reading.position().finite()?);
            let transform = node.transform();
            let shape = if annotated {
                VertexShape::of(node.edited(), image, pixel, tangent, reading, transform)
            } else {
                VertexShape::default()
            };
            Some(DrawnVertex {
                index,
                image: ImageRef::new(node.id, image as usize),
                pixel,
                position: transform.apply_to_point(&position),
                shape,
            })
        })
        .collect()
}

/// The focused edge item, with its node and its label on the bench there.
fn focused_item(state: &AppState) -> Option<(ReconId, &str, &Arc<EditableAnnotation>)> {
    let id = state.focused_item()?.node;
    let label = state.focused_edge_label(id)?;
    Some((id, label, state.bench_edge(id, label)?))
}

/// Everything [`EdgeLayer::build`] reads.
#[derive(Debug, Clone)]
struct EdgeLayerKey {
    show_all: bool,
    annotated: bool,
    selected: Option<EdgeRef>,
    selected_vertex: Option<SelectedVertex>,
    /// The focused item's node, its label, which a rename changes without
    /// replacing the `Arc`, and its `Arc`, which a step on it replaces.
    item: Option<(ReconId, String, Arc<EditableAnnotation>)>,
    nodes: Vec<NodeKey>,
}

impl EdgeLayerKey {
    fn of(state: &AppState, show_all: bool, annotated: bool) -> Self {
        let item = focused_item(state)
            .map(|(node, label, item)| (node, label.to_string(), Arc::clone(item)));
        Self {
            show_all,
            annotated,
            selected: state.selected_edge(),
            selected_vertex: state.selected_vertex_and_owner(),
            nodes: state.drawn_node_keys(item.as_ref().map(|(node, ..)| *node)),
            item,
        }
    }
}

impl PartialEq for EdgeLayerKey {
    fn eq(&self, other: &Self) -> bool {
        let same_item = match (&self.item, &other.item) {
            (Some((node, label, item)), Some((other_node, other_label, other_item))) => {
                node == other_node && label == other_label && Arc::ptr_eq(item, other_item)
            }
            (None, None) => true,
            _ => false,
        };
        same_item
            && self.show_all == other.show_all
            && self.annotated == other.annotated
            && self.selected == other.selected
            && self.selected_vertex == other.selected_vertex
            && self.nodes == other.nodes
    }
}

/// The view's edges, the key they were built on, and what of them the scene
/// pass has yet to be given.
#[derive(Debug, Default)]
pub(crate) struct EdgeLayerCache {
    key: Option<EdgeLayerKey>,
    layer: EdgeLayer,
    /// The instances of `layer`, from when it is built until `app.rs` takes
    /// them ([`Self::take_upload`]).
    upload: Option<Vec<OverlayInstance>>,
}

impl EdgeLayerCache {
    /// Bring the layer up to date with the HUD's two options for edges, and
    /// build its instances with it. Builds nothing where nothing it is drawn
    /// from has changed, as for a move of the camera.
    pub(crate) fn update(&mut self, state: &AppState) {
        let (show_all, annotated) = (state.show_all_edges, state.show_edge_vertex_annotations);
        let key = EdgeLayerKey::of(state, show_all, annotated);
        if self.key.as_ref() == Some(&key) {
            return;
        }
        self.layer = EdgeLayer::build(state, show_all, annotated);
        self.upload = Some(instances(&self.layer));
        self.key = Some(key);
    }

    /// Draw no edges: the 3D view has no node to show. The next
    /// [`Self::update`] builds them again.
    pub(crate) fn clear(&mut self) {
        if self.key.take().is_some() {
            self.layer = EdgeLayer::default();
            self.upload = Some(Vec::new());
        }
    }

    /// The instances to write into the overlay ribbon store, or `None` while
    /// what it holds is current.
    pub(crate) fn take_upload(&mut self) -> Option<Vec<OverlayInstance>> {
        self.upload.take()
    }

    /// The layer as last built.
    pub(super) fn layer(&self) -> &EdgeLayer {
        &self.layer
    }
}

/// `layer` as the scene pass draws it, in draw order: every flagged side's
/// surface, every halo, every stroke, then every dot.
///
/// The marks and the lines are a measurement's, cut and flagged alike
/// ([`super::measurements::instances`]). An arrow is a segment from its vertex
/// to its tip, started at the mark's ring, and two barbs, which the pass turns
/// to face the eye. Its length is the scene's, so from afar it falls inside
/// the ring, where neither it nor its barbs are drawn.
pub(super) fn instances(layer: &EdgeLayer) -> Vec<OverlayInstance> {
    let halo = encoded_rgba(HALO);
    let mut surfaces = Vec::new();
    let mut halos = Vec::new();
    let mut strokes = Vec::new();
    let mut dots = Vec::new();
    for edge in &layer.drawn {
        let color = encoded_rgba(edge.color);
        let half = edge.width / 2.0;
        let halo_half = (edge.width + HALO_EXTRA_WIDTH) / 2.0;
        let ring_edge = |v: &DrawnVertex| edge.mark_radius(v.index) + half;
        for [a, b] in edge.lines() {
            let line = |color, half| {
                OverlayInstance::segment(
                    homogeneous(&a.position),
                    homogeneous(&b.position),
                    color,
                    half,
                    FLAGS,
                )
                .inset(ring_edge(a), ring_edge(b))
            };
            halos.push(line(halo, halo_half));
            strokes.push(line(color, half));
        }
        for v in &edge.vertices {
            let at = homogeneous(&v.position);
            for side in v.shape.sides.iter().flatten() {
                surfaces.push(OverlayInstance::parallelogram(
                    homogeneous(&side.corner),
                    homogeneous(&(side.corner + side.along)),
                    (side.out).cast::<f32>().into(),
                    encoded_rgba(edge.color.gamma_multiply(SIDE_OPACITY)),
                    FLAGS,
                ));
            }
            if let Some([foot, tip]) = &v.shape.arrow {
                let back = homogeneous(&(tip + (foot - tip) * HEAD_LENGTH));
                let (foot, tip) = (homogeneous(foot), homogeneous(tip));
                let ring = ring_edge(v);
                for (pieces, color, half) in
                    [(&mut halos, halo, halo_half), (&mut strokes, color, half)]
                {
                    pieces.push(
                        OverlayInstance::segment(foot, tip, color, half, FLAGS).inset(ring, 0.0),
                    );
                    for angle in [BARB_TAN_ANGLE, -BARB_TAN_ANGLE] {
                        pieces.push(
                            OverlayInstance::barb(tip, back, angle as f32, color, half, FLAGS)
                                .hidden_under(ring * HEAD_LENGTH as f32),
                        );
                    }
                }
            }
            let radius = edge.mark_radius(v.index);
            halos.push(OverlayInstance::ring(at, halo, radius, halo_half, FLAGS));
            strokes.push(OverlayInstance::ring(at, color, radius, half, FLAGS));
            dots.push(OverlayInstance::disc(at, color, MARK_DOT_RADIUS, FLAGS));
        }
    }
    [surfaces, halos, strokes, dots].concat()
}

impl Viewer3D {
    /// The finite points of the selected annotation where it is drawn, a
    /// distance or an edge: what a click on the off-screen indicator frames.
    pub(super) fn selected_annotation_points(&self) -> Vec<Point3<f64>> {
        let distance = self.measurements.layer().selected();
        distance
            .map(|d| d.world_points())
            .or_else(|| self.edges.layer().selected().map(|e| e.world_points()))
            .unwrap_or_default()
    }
}
