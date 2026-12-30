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
//! ([`EdgeLayer::drag_step`]). A vertex whose neighbour in the edge is in
//! another image has a sign, a click on which shows that image. See
//! `specs/gui/annotation-view.md` § "Drawing edges".

use std::collections::HashMap;
use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};
use sfmtool_core::bench::{EdgeSides, EditableAnnotation};
use sfmtool_core::SfmrImage;

use crate::annotations::{edge, AnnotationRef, EdgeRef};
use crate::bench::annotation::{EdgeStep, VertexOwner};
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
pub(super) mod tests;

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

/// How far beyond a vertex the sign of its next vertex in another image is,
/// along the tangent, in panel points: past the arrow's tip and its reach.
const NEXT_SIGN_DISTANCE: f32 = 44.0;

/// How far behind a vertex the sign of the vertex before it is, in panel
/// points: past the selected mark's ring.
const PREVIOUS_SIGN_DISTANCE: f32 = 28.0;

/// Half the side of a sign's ground, and how far from its centre the pointer
/// takes it on each axis, in panel points.
const SIGN_HALF_SIZE: f32 = 9.0;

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
    /// The vertex before it and the one after it, each where it is in another
    /// image: what its signs name.
    elsewhere: [Option<Neighbour>; 2],
}

/// A vertex next to a drawn one in the edge and in another image than it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Neighbour {
    /// Its index in the edge.
    index: usize,
    image: u32,
    pixel: [f64; 2],
}

/// The vertices before and after vertex `index` of an edge whose vertices are
/// at `places`, each an image and a pixel, where they are in another image.
fn elsewhere(places: &[(u32, [f64; 2])], index: usize) -> [Option<Neighbour>; 2] {
    [index.checked_sub(1), index.checked_add(1)].map(|neighbour| {
        let index_there = neighbour?;
        let &(image, pixel) = places.get(index_there)?;
        let shown = image != places[index].0 && pixel.iter().all(|v| v.is_finite());
        shown.then_some(Neighbour {
            index: index_there,
            image,
            pixel,
        })
    })
}

/// A sign at a drawn vertex: which neighbour it names, the one before the
/// vertex or the one after it, and where it is in the panel.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Sign {
    next: bool,
    neighbour: Neighbour,
    pos: Pos2,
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

    /// Its signs, its mark's centre at `pos` in a panel body `panel`: the next
    /// vertex's beyond its arrow and the previous one's behind it, each turned
    /// about the vertex to where the whole of it is in the panel and off the
    /// other, and none for a vertex out of the panel.
    fn signs(&self, pos: Pos2, panel: egui::Rect) -> impl Iterator<Item = Sign> {
        let along = self.along().unwrap_or(Vec2::X);
        let mut taken: Option<Pos2> = None;
        let place = move |toward: Vec2, distance: f32, taken: Option<Pos2>| {
            let inside = panel.shrink(SIGN_HALF_SIZE);
            // Each way round in steps of 22.5 degrees, the smaller turns first.
            let turned = (0..16).map(|step: i32| {
                let steps = if step % 2 == 0 {
                    step / 2
                } else {
                    -(step + 1) / 2
                };
                let turn = egui::emath::Rot2::from_angle(steps as f32 * std::f32::consts::PI / 8.0);
                pos + turn * toward * distance
            });
            let clear = |at: &Pos2| {
                taken.is_none_or(|other| (other - *at).abs().max_elem() > 2.0 * SIGN_HALF_SIZE)
            };
            turned
                .clone()
                .find(|at| inside.contains(*at) && clear(at))
                .or_else(|| turned.clone().find(clear))
                .unwrap_or(pos + toward * distance)
        };
        let [previous, next] = self.elsewhere;
        [
            (true, next, along, NEXT_SIGN_DISTANCE),
            (false, previous, -along, PREVIOUS_SIGN_DISTANCE),
        ]
        .into_iter()
        .filter(move |_| panel.contains(pos))
        .filter_map(move |(next, neighbour, toward, distance)| {
            let neighbour = neighbour?;
            let pos = place(toward, distance, taken);
            taken = Some(pos);
            Some(Sign {
                next,
                neighbour,
                pos,
            })
        })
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
    /// The names of the images the signs name.
    names: HashMap<u32, String>,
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
    /// Add `edge` with `vertices`, each with its image, an image of
    /// `images`. A vertex whose pixel is not finite, which only a value built
    /// by hand holds, is left out, and so are its lines.
    fn push(
        &mut self,
        images: &[SfmrImage],
        edge: DrawnEdge,
        vertices: impl Iterator<Item = (u32, DrawnVertex)>,
    ) {
        let drawn = self.drawn.len();
        self.drawn.push(edge);
        for (image, vertex) in vertices {
            for neighbour in vertex.elsewhere.iter().flatten() {
                if let Some(shown) = images.get(neighbour.image as usize) {
                    self.names
                        .entry(neighbour.image)
                        .or_insert_with(|| shown.name.clone());
                }
            }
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
        let images = &node.recon().image_set.images;
        let selected = state.selected_edge().filter(|a| a.recon == id);
        if crate::scene::is_visible(node, state.solo) && (show_all || selected.is_some()) {
            let [r, g, b] = node.tint.rgb().unwrap_or(STORED_RGB);
            let color = Color32::from_rgb(r, g, b);
            let rows = edge::edge_rows(node.edited().annotations());
            let mut add = |index: usize, role: Role, color: Color32, width: f32| {
                let edge = EdgeRef::new(id, index);
                let row = &rows[index];
                let places: Vec<_> = (row.vertices.iter())
                    .map(|v| (v.image, v.xy.map(f64::from)))
                    .collect();
                layer.push(
                    images,
                    DrawnEdge {
                        stored: Some(edge),
                        role,
                        hover: edge::row_text(edge, row),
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
                            elsewhere: elsewhere(&places, index),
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
            let places: Vec<_> = vertices.iter().map(|v| (v.image, v.pixel)).collect();
            layer.push(
                images,
                DrawnEdge {
                    stored: None,
                    role: Role::Item,
                    hover: format!(
                        "{label}  {}  {}",
                        item.label,
                        edge::count_text(vertices.iter().map(|v| v.image))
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
                        elsewhere: elsewhere(&places, index),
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

    /// The sign a press at `pos` takes, the topmost edge's.
    pub(super) fn sign_target(&self, at: &Placement, pos: Pos2) -> Option<Target> {
        self.in_image(at).iter().rev().find_map(|edge| {
            let stored = self.drawn[edge.drawn].stored;
            let sign = edge
                .vertices
                .iter()
                .flat_map(|v| v.signs(at.to_panel(v.pixel), at.panel_rect))
                .filter(|sign| self.names.contains_key(&sign.neighbour.image))
                .find(|sign| {
                    let off = (pos - sign.pos).abs();
                    off.x <= SIGN_HALF_SIZE && off.y <= SIGN_HALF_SIZE
                })?;
            Some(Target::EdgeSign {
                edge: stored,
                neighbour: VertexTarget {
                    index: sign.neighbour.index,
                    image: ImageRef::new(at.image.recon, sign.neighbour.image as usize),
                    pixel: sign.neighbour.pixel,
                    tip: false,
                },
            })
        })
    }

    /// The hover text of a sign that names `neighbour`.
    pub(super) fn sign_text(&self, neighbour: &VertexTarget) -> Option<String> {
        let image = u32::try_from(neighbour.image.index()).ok()?;
        Some(format!(
            "The edge goes on in {}, at vertex {}. Click to show it.",
            self.names.get(&image)?,
            neighbour.index
        ))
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
            EdgeStep::SetVertexTangent {
                vertex: vertex.index,
                tangent: vertex.tangent.map(f64::from),
            }
        } else {
            EdgeStep::MoveVertex {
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
    /// `vertex_annotations` says, since the arrows are handles, and so are the
    /// signs of the vertices in other images, which are controls. The vertex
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
                        shapes.draw(painter, drawn.width, drawn.color);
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
                for sign in vertex.signs(pos, at.panel_rect) {
                    if self.names.contains_key(&sign.neighbour.image) {
                        paint_sign(painter, sign.pos, drawn.color);
                    }
                }
            }
        }
    }
}

/// Paint the sign of a vertex in another image: two pictures, one over the
/// other, on a dark ground. Nothing in it is a ring or an arrow, which the
/// vertices are drawn with.
fn paint_sign(painter: &egui::Painter, pos: Pos2, color: Color32) {
    let square =
        |centre: Pos2, half: f32| egui::Rect::from_center_size(centre, Vec2::splat(2.0 * half));
    let stroke = Stroke::new(1.5, color);
    painter.rect_filled(square(pos, SIGN_HALF_SIZE), 3.0, SIGN_GROUND);
    let behind = square(pos + Vec2::new(-2.0, -2.0), 3.5);
    painter.rect_stroke(behind, 0.0, stroke, egui::StrokeKind::Middle);
    painter.rect_filled(square(pos + Vec2::new(2.0, 2.0), 4.0), 0.0, color);
}

/// The ground a sign is painted on.
const SIGN_GROUND: Color32 = Color32::from_rgba_premultiplied(20, 20, 24, 215);

/// A vertex to be added, as [`draw_new_vertex`] draws it in the panel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct NewVertexDrawing {
    /// Where its mark's centre is.
    pub(super) pos: Pos2,
    /// The last vertex's mark, where it is in the image shown, which the line
    /// comes from.
    pub(super) from: Option<Pos2>,
    /// Its tangent, or `None` where it has none yet: no arrow is drawn, and
    /// the ticks are at the left and the right of the panel, as for an edge
    /// that runs up it.
    pub(super) tangent: Option<[f32; 2]>,
    /// The sides its ticks are drawn on.
    pub(super) sides: EdgeSides,
    /// How opaque it is.
    pub(super) opacity: f32,
}

/// Draw a vertex to be added as it would be drawn once added to the focused
/// item.
pub(super) fn draw_new_vertex(painter: &egui::Painter, new: &NewVertexDrawing) {
    let color =
        crate::bench::verdict_color(sfmtool_core::bench::Verdict::In).gamma_multiply(new.opacity);
    if let Some(from) = new.from {
        measurement_marks::paint_line(painter, [from, new.pos], ITEM_LINE_WIDTH, color);
    }
    let vertex = DrawnVertex {
        index: 0,
        pixel: [0.0; 2],
        tangent: new.tangent.unwrap_or([0.0, -1.0]),
        left: new.sides.left,
        right: new.sides.right,
        elsewhere: [None; 2],
    };
    if let Some(shapes) = VertexShapes::of(&vertex, new.pos, MARK_RADIUS) {
        if new.tangent.is_some() {
            shapes.draw(painter, ITEM_LINE_WIDTH, color);
        } else {
            shapes.draw_ticks(painter, ITEM_LINE_WIDTH, color);
        }
    }
    measurement_marks::paint_mark(painter, new.pos, MARK_RADIUS, ITEM_LINE_WIDTH, color);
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

    /// Draw them, `width` wide and in `color`.
    fn draw(&self, painter: &egui::Painter, width: f32, color: Color32) {
        measurement_marks::paint_line(painter, self.shaft, width, color);
        self.draw_ticks(painter, width, color);
        painter.add(egui::Shape::convex_polygon(
            self.head.to_vec(),
            color,
            Stroke::new(HALO_EXTRA_WIDTH / 2.0, HALO),
        ));
    }

    /// Draw the ticks alone.
    fn draw_ticks(&self, painter: &egui::Painter, width: f32, color: Color32) {
        for tick in [self.left, self.right].into_iter().flatten() {
            measurement_marks::paint_line(painter, tick, width, color);
        }
    }
}

/// The edge item focused on node `id`'s bench, with its label there.
fn focused_item(state: &AppState, id: ReconId) -> Option<(&str, &Arc<EditableAnnotation>)> {
    let label = state.focused_edge_label(id)?;
    Some((label, state.bench_edge(id, label)?))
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
