// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The edges Image Detail draws: a mark at each vertex in the image shown, a
//! line between two consecutive vertices that are both in it, and at each
//! vertex its tangent as an arrow and a tick toward each flagged side. Vertices
//! of other images are drawn fainter where they project ([`projected`]).
//!
//! What is drawn is built from the state only when it changes
//! ([`EdgeLayerCache`]), grouped by image, so a frame reads the vertices of
//! the image shown in place and copies nothing. What is projected is worked out
//! again when the layer is, and for another image. The marks' and lines' sizes,
//! colours and drawing, and the press, are [`crate::measurement_marks`]'s,
//! shared with the measurements. The focused item's marks and the tips of its
//! arrows are handles: a drag of one moves the vertex or turns its tangent
//! ([`EdgeLayer::drag_step`]). A vertex whose neighbour in the edge is in
//! another image and not drawn where it projects has a sign, a click on which
//! shows that image. See
//! `specs/gui/annotation-view.md` § "Drawing edges".

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};
use sfmtool_core::bench::{EdgeSides, EditableAnnotation};
use sfmtool_core::reconstruction::measurement_endpoint::{
    edge_vertex_views, MeasurementEndpointOptions,
};
use sfmtool_core::{EdgeVertex, EditedReconstruction, ImageSet, SfmrImage};

use crate::annotation_view::{vertex_switch_refusal, NO_DIRECTION};
use crate::annotations::{edge, AnnotationRef, EdgeRef};
use crate::bench::annotation::{EdgeStep, VertexOwner};
use crate::bench::ViewOnlyStep;
use crate::measurement_marks::{
    self, nearest_vertex, MeasurementGesture, Press, Role, Target, VertexTarget,
    EMPHASISED_LINE_WIDTH, HALO, HALO_EXTRA_WIDTH, ITEM_LINE_WIDTH, LINE_REACH, LINE_WIDTH,
    MARK_RADIUS, OTHER_OPACITY, PROJECTED_OPACITY, SELECTED_MARK_SCALE, STORED_RGB,
};
use crate::scene::{ImageRef, ReconId};
use crate::state::AppState;

use super::measurements::Placement;

mod projected;
#[cfg(test)]
pub(super) mod tests;

use projected::{PlacedVertex, ProjectedEdge, ProjectedEdges, ProjectedLine, ProjectedVertex};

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
    /// Every vertex it has, in its order, whatever image each is in.
    vertices: Vec<PlacedVertex>,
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
            projected: false,
        }
    }

    /// Its signs, its mark's centre at `pos` in a panel body `panel`: the next
    /// vertex's beyond its arrow and the previous one's behind it, each turned
    /// about the vertex to where the whole of it is in the panel and off the
    /// other, and none for a vertex out of the panel.
    fn signs(&self, pos: Pos2, panel: egui::Rect) -> impl Iterator<Item = Sign> + use<> {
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

/// What one drawn edge has in the image shown.
#[derive(Debug, Clone, Copy)]
struct Here<'a> {
    /// Its index in the layer's `drawn`.
    drawn: usize,
    /// Its vertices in that image, where it has any.
    own: Option<&'a EdgeInImage>,
    /// Its vertices and lines of other images there, where it has any.
    projected: Option<&'a ProjectedEdge>,
}

impl<'a> Here<'a> {
    fn vertices(&self) -> &'a [DrawnVertex] {
        self.own.map_or(&[], |own| &own.vertices)
    }

    fn lines(&self) -> impl Iterator<Item = [&'a DrawnVertex; 2]> {
        self.own.into_iter().flat_map(EdgeInImage::lines)
    }

    fn projected_vertices(&self) -> &'a [ProjectedVertex] {
        self.projected.map_or(&[], |edge| &edge.vertices)
    }

    fn projected_lines(&self) -> &'a [ProjectedLine] {
        self.projected.map_or(&[], |edge| &edge.lines)
    }

    /// The signs of `vertex`, one of its own here, at `pos` in `panel`: of the
    /// neighbours that are not drawn where they project.
    fn signs(
        &self,
        vertex: &DrawnVertex,
        pos: Pos2,
        panel: egui::Rect,
    ) -> impl Iterator<Item = Sign> {
        let shown = |index| self.projected.is_some_and(|e| e.vertex(index).is_some());
        let elsewhere = vertex
            .elsewhere
            .map(|neighbour| neighbour.filter(|n| !shown(n.index)));
        DrawnVertex {
            elsewhere,
            ..*vertex
        }
        .signs(pos, panel)
    }
}

/// What *Move Vertex to This Image* makes of a vertex ([`EdgeLayer::move_here`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct MovedHere {
    /// The vertex in the image shown.
    pub(super) vertex: EdgeVertex,
    /// Whether it would read another point there than it does, or none.
    pub(super) elsewhere: bool,
}

/// A vertex and the image it would be put in, with what that makes of it.
type MoveAsked = ((ImageRef, VertexTarget), Result<MovedHere, String>);

/// The edges of one node the panel draws, by the image their vertices are in,
/// each image's in the order they are drawn: the others, then the selected
/// one, then the focused item on top.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct EdgeLayer {
    drawn: Vec<DrawnEdge>,
    images: HashMap<u32, Vec<EdgeInImage>>,
    /// What of them is projected into the image shown.
    projected: ProjectedEdges,
    /// The last answer of [`EdgeLayer::move_here`], and what it was asked.
    move_here: RefCell<Option<MoveAsked>>,
    /// The focused item's label on the bench, where its marks and the tips of
    /// its arrows are handles: on a bench that takes steps.
    handles: Option<String>,
    /// The selected vertex, whose mark is drawn larger, and the edge it is of
    /// as [`DrawnEdge::stored`] names it: `None` for the focused item.
    selected_vertex: Option<(Option<EdgeRef>, usize)>,
    /// The names of the images the signs name.
    names: HashMap<u32, String>,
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
            let readings = (!rows.is_empty()).then(|| node.edge_readings());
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
                        vertices: (row.vertices.iter().enumerate())
                            .map(|(i, v)| {
                                let readings = readings.as_ref().and_then(|r| r.get(index));
                                let reading = readings.and_then(|readings| readings.get(i));
                                PlacedVertex::new(*v, v.xy.map(f64::from), reading)
                            })
                            .collect(),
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
            let readings = node.edge_item_readings(item);
            let vertices = item.as_edge().map_or(&[][..], |edge| &edge.vertices);
            let places: Vec<_> = vertices.iter().map(|v| (v.image, v.pixel)).collect();
            layer.push(
                images,
                DrawnEdge {
                    stored: None,
                    role: Role::Item,
                    hover: edge::item_text(label, item),
                    color: crate::bench::verdict_color(sfmtool_core::bench::Verdict::In),
                    width: ITEM_LINE_WIDTH,
                    vertices: (vertices.iter().enumerate())
                        .map(|(i, v)| PlacedVertex::new(v.into(), v.pixel, readings.get(i)))
                        .collect(),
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

    /// What is projected into the image at `at`, in draw order.
    fn projected_into(&self, at: &Placement) -> &[ProjectedEdge] {
        if self.projected.image == Some(at.image) {
            &self.projected.edges
        } else {
            &[]
        }
    }

    /// The edges with anything in the image at `at`, in draw order.
    fn edges_at(&self, at: &Placement) -> Vec<Here<'_>> {
        let (mut own, mut projected) = (
            self.in_image(at).iter().peekable(),
            self.projected_into(at).iter().peekable(),
        );
        let mut edges = Vec::with_capacity(own.len().max(projected.len()));
        loop {
            let next = [
                own.peek().map(|e| e.drawn),
                projected.peek().map(|e| e.drawn),
            ];
            let Some(drawn) = next.into_iter().flatten().min() else {
                return edges;
            };
            edges.push(Here {
                drawn,
                own: own.next_if(|e| e.drawn == drawn),
                projected: projected.next_if(|e| e.drawn == drawn),
            });
        }
    }

    /// The edge a press at `pos` takes by a vertex's mark: the topmost edge
    /// with a mark there, by the vertex of the image shown whose ring `pos` is
    /// in, and otherwise by the nearest of its marks, projected ones among them.
    /// The focused item, drawn over every other edge, takes its press as a
    /// stored edge does (G7).
    pub(super) fn mark_target(&self, at: &Placement, pos: Pos2) -> Option<Target> {
        self.edges_at(at).into_iter().rev().find_map(|edge| {
            let stored = self.drawn[edge.drawn].stored;
            let selected = self.selected_in(stored);
            let own = edge.vertices().iter().map(|v| {
                let distance = at.to_panel(v.pixel).distance(pos);
                (v.target(at.image, false), v.index, distance)
            });
            let projected = edge.projected_vertices().iter().map(|v| {
                let distance = at.to_panel(v.pixel).distance(pos);
                (projected_target(at.image.recon, v), v.index, distance)
            });
            let in_ring = own
                .clone()
                .filter(|(_, index, distance)| *distance <= self.mark_radius(stored, *index));
            let vertex = nearest_vertex(in_ring, selected)
                .or_else(|| nearest_vertex(own.chain(projected), selected))?;
            Some(Target::Edge {
                edge: stored,
                vertex: Some(vertex),
            })
        })
    }

    /// The vertex of the focused item whose arrow a press at `pos` takes by
    /// its tip, the nearest one. A stored edge's arrows take no press.
    pub(super) fn tip_target(&self, at: &Placement, pos: Pos2) -> Option<Target> {
        let tips = self.item_in_image(at)?.vertices.iter().filter_map(|v| {
            let tip = at.to_panel(v.pixel) + v.along()? * TANGENT_LENGTH;
            Some((v, v.index, tip.distance(pos)))
        });
        nearest_vertex(tips, self.selected_in(None)).map(|vertex| Target::Edge {
            edge: None,
            vertex: Some(vertex.target(at.image, true)),
        })
    }

    /// The sign a press at `pos` takes, the topmost edge's.
    pub(super) fn sign_target(&self, at: &Placement, pos: Pos2) -> Option<Target> {
        self.edges_at(at).into_iter().rev().find_map(|edge| {
            let stored = self.drawn[edge.drawn].stored;
            let sign = edge
                .vertices()
                .iter()
                .flat_map(|v| edge.signs(v, at.to_panel(v.pixel), at.panel_rect))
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
                    projected: false,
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

    /// The hover text of the projected mark of `vertex`, one of the drawn edge
    /// `edge`, the focused item for `None`.
    pub(super) fn projected_text(
        &self,
        edge: Option<EdgeRef>,
        vertex: &VertexTarget,
    ) -> Option<String> {
        let image = u32::try_from(vertex.image.index()).ok()?;
        let drawn = self.drawn.iter().find(|d| d.stored == edge)?;
        let name = self.names.get(&image)?;
        Some(format!(
            "{}\nVertex {}, placed in {name}",
            drawn.hover, vertex.index
        ))
    }

    /// Where vertex `index` of the focused item projects in the image at `at`,
    /// where it is drawn there and in another image.
    pub(super) fn projected_item_vertex(&self, at: &Placement, index: usize) -> Option<Pos2> {
        let edge = self.projected_item(at)?;
        Some(at.to_panel(edge.vertex(index)?.pixel))
    }

    /// What of the focused item is projected into the image at `at`.
    fn projected_item(&self, at: &Placement) -> Option<&ProjectedEdge> {
        self.projected_into(at)
            .last()
            .filter(|edge| self.drawn[edge.drawn].stored.is_none())
    }

    /// The vertex of the focused item that `target` names by its projected mark,
    /// put in the image shown, `image`, at the same place on the
    /// surface: the offer of *Switch image…* for that image, the first of them
    /// that keeps the point the vertex reads. `Err` says why there is none.
    /// Worked out once for a vertex and an image, since it reads the
    /// observations of each patch the vertex can read.
    pub(super) fn move_here(
        &self,
        edited: &EditedReconstruction,
        image: ImageRef,
        target: &VertexTarget,
    ) -> Result<MovedHere, String> {
        let mut kept = self.move_here.borrow_mut();
        let asked = (image, *target);
        match &*kept {
            Some((of, moved)) if *of == asked => moved.clone(),
            _ => {
                let moved = self.find_move_here(edited, image, target);
                *kept = Some((asked, moved.clone()));
                moved
            }
        }
    }

    fn find_move_here(
        &self,
        edited: &EditedReconstruction,
        image: ImageRef,
        target: &VertexTarget,
    ) -> Result<MovedHere, String> {
        let index = target.index;
        let held = self.drawn.iter().find(|drawn| drawn.stored.is_none());
        let Some(held) = held.and_then(|item| item.vertices.get(index)) else {
            return Err(format!("The edge being edited has no vertex {index}."));
        };
        let views = edge_vertex_views(edited, &held.vertex, &MeasurementEndpointOptions::default());
        let views = match views {
            Ok(views) => views,
            Err(refusal) => {
                let why = vertex_switch_refusal(None, index, &Err(refusal));
                return Err(why.unwrap_or_default());
            }
        };
        let here: Vec<_> = (views.iter())
            .filter(|offer| offer.view.image as usize == image.index())
            .collect();
        let moved = here.iter().filter_map(|offer| {
            Some(MovedHere {
                vertex: offer.moved?,
                elsewhere: offer.view.resolves_elsewhere(),
            })
        });
        match moved.min_by_key(|moved| moved.elsewhere) {
            Some(moved) => Ok(moved),
            None if here.is_empty() => Err(format!(
                "No patch that vertex {index} can read has an observation in this photograph, so \
                 Switch image\u{2026} does not offer it."
            )),
            None => Err(NO_DIRECTION.to_string()),
        }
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
    /// [`EdgeLayer::item_vertex`] finds it, or for a projected one at that
    /// pixel of its own image and drawn in the image at `at`.
    pub(super) fn holds_vertex(&self, at: &Placement, target: &VertexTarget) -> bool {
        if !target.projected {
            return self.item_vertex(at, target).is_some();
        }
        self.projected_item(at)
            .and_then(|edge| edge.vertex(target.index))
            .is_some_and(|v| projected_target(at.image.recon, v) == *target)
    }

    /// Whether `target` is one of the focused item's handles. A projected mark
    /// is none: its vertex is a pixel of another image.
    pub(super) fn is_handle(&self, target: &Target) -> bool {
        let of_a_vertex = matches!(
            target,
            Target::Edge {
                edge: None,
                vertex: Some(vertex)
            } if !vertex.projected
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
        let near = |a: [f64; 2], b: [f64; 2]| {
            crate::bench::distance_to_segment(at.to_panel(a), at.to_panel(b), pos) <= LINE_REACH
        };
        self.edges_at(at).into_iter().rev().find_map(|edge| {
            let own = || edge.lines().any(|[a, b]| near(a.pixel, b.pixel));
            let projected = || {
                let mut runs = edge.projected_lines().iter().flat_map(|line| &line.runs);
                runs.any(|run| run.windows(2).any(|chord| near(chord[0], chord[1])))
            };
            (own() || projected()).then(|| Target::Edge {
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
    /// signs of the vertices in other images, which are controls. What is
    /// projected is drawn first, at [`PROJECTED_OPACITY`] and with neither
    /// arrows nor ticks, and a projected mark has no dot. The vertex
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
        for edge in self.edges_at(at) {
            let drawn = &self.drawn[edge.drawn];
            let item = drawn.stored.is_none();
            let dragged = dragged.filter(|_| item);
            let shown = |v: &DrawnVertex| dragged.filter(|d| d.index == v.index).unwrap_or(*v);
            let faint = Faint::of(drawn);
            for line in edge.projected_lines() {
                match dragged.and_then(|held| line.dragged(&held, at)) {
                    Some(held) => faint.line(painter, at, near, &held),
                    None => {
                        for run in &line.runs {
                            faint.line(painter, at, near, run);
                        }
                    }
                }
            }
            for [a, b] in edge.lines() {
                let (a, b) = (at.to_panel(shown(a).pixel), at.to_panel(shown(b).pixel));
                if measurement_marks::segment_meets_rect(a, b, near) {
                    measurement_marks::paint_line(painter, [a, b], drawn.width, drawn.color);
                }
            }
            let radius = |v: &DrawnVertex| self.mark_radius(drawn.stored, v.index);
            let in_view = || {
                edge.vertices()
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
            for vertex in edge.projected_vertices() {
                let pos = at.to_panel(vertex.pixel);
                if near.contains(pos) {
                    faint.mark(painter, pos, self.mark_radius(drawn.stored, vertex.index));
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
                for sign in edge.signs(&vertex, pos, at.panel_rect) {
                    if self.names.contains_key(&sign.neighbour.image) {
                        paint_sign(painter, sign.pos, drawn.color);
                    }
                }
            }
        }
    }
}

/// What a press on the projected mark of `vertex`, one of node `recon`'s, names.
fn projected_target(recon: ReconId, vertex: &ProjectedVertex) -> VertexTarget {
    VertexTarget {
        index: vertex.index,
        image: ImageRef::new(recon, vertex.own_image as usize),
        pixel: vertex.own_pixel,
        tip: false,
        projected: true,
    }
}

impl ProjectedLine {
    /// The line while `held`, one of its ends, is dragged: straight from it to
    /// where the other end is drawn, as far as the photograph goes, and nothing
    /// where that does not project. `None` where `held` is not one of its ends,
    /// or is still at its place, as while its arrow's tip is dragged.
    fn dragged(&self, held: &DrawnVertex, at: &Placement) -> Option<Vec<[f64; 2]>> {
        let (end, other) = match held.index.checked_sub(self.first)? {
            0 => (self.ends[0], self.ends[1]),
            1 => (self.ends[1], self.ends[0]),
            _ => return None,
        };
        if end == Some(held.pixel) {
            return None;
        }
        let size = [at.image_size.x, at.image_size.y].map(f64::from);
        let line = other.and_then(|other| projected::clipped(held.pixel, other, size));
        Some(line.map_or_else(Vec::new, Vec::from))
    }
}

/// How what is projected of an edge is painted: in its colour, fainter, over as
/// much fainter a halo.
struct Faint {
    width: f32,
    color: Color32,
    halo: Color32,
}

impl Faint {
    fn of(drawn: &DrawnEdge) -> Self {
        Self {
            width: drawn.width,
            color: drawn.color.gamma_multiply(PROJECTED_OPACITY),
            halo: HALO.gamma_multiply(PROJECTED_OPACITY),
        }
    }

    /// The line through `pixels`, where any of it is in `near`.
    fn line(&self, painter: &egui::Painter, at: &Placement, near: egui::Rect, pixels: &[[f64; 2]]) {
        let points: Vec<Pos2> = pixels.iter().map(|&pixel| at.to_panel(pixel)).collect();
        let mut chords = points.windows(2);
        if !chords.any(|c| measurement_marks::segment_meets_rect(c[0], c[1], near)) {
            return;
        }
        let halo = Stroke::new(self.width + HALO_EXTRA_WIDTH, self.halo);
        let stroke = Stroke::new(self.width, self.color);
        if let [a, b] = points[..] {
            painter.line_segment([a, b], halo);
            painter.line_segment([a, b], stroke);
        } else {
            painter.line(points.clone(), halo);
            painter.line(points, stroke);
        }
    }

    /// A ring with no dot.
    fn mark(&self, painter: &egui::Painter, pos: Pos2, radius: f32) {
        painter.circle_stroke(
            pos,
            radius,
            Stroke::new(self.width + HALO_EXTRA_WIDTH, self.halo),
        );
        painter.circle_stroke(pos, radius, Stroke::new(self.width, self.color));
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
    /// The last vertex's mark, where it is drawn in the image shown, which the
    /// line comes from.
    pub(super) from: Option<Pos2>,
    /// Whether that mark is projected, which draws the line fainter.
    pub(super) from_projected: bool,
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
        let faint = if new.from_projected {
            PROJECTED_OPACITY
        } else {
            1.0
        };
        let color = color.gamma_multiply(faint);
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

/// Draw at `pos` the arrow along `tangent` and the ticks toward `sides` that the
/// focused edge item's vertices have, from `radius` points outward: how an edge
/// runs at a vertex, for a picture of the vertex in another panel.
pub(crate) fn draw_along_edge(
    painter: &egui::Painter,
    pos: Pos2,
    radius: f32,
    tangent: [f32; 2],
    sides: EdgeSides,
) {
    let vertex = DrawnVertex {
        index: 0,
        pixel: [0.0; 2],
        tangent,
        left: sides.left,
        right: sides.right,
        elsewhere: [None; 2],
    };
    if let Some(shapes) = VertexShapes::of(&vertex, pos, radius) {
        let color = crate::bench::verdict_color(sfmtool_core::bench::Verdict::In);
        shapes.draw(painter, ITEM_LINE_WIDTH, color);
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
/// this changes, and never for a pan, a zoom or another image of the node. The
/// readings of the vertices follow the document's serial and the item.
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
    /// How many times [`Self::project`] has projected.
    #[cfg(test)]
    projections: usize,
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

    /// Project the vertices of other images into `image`, which the panel draws,
    /// where that is not done yet: once for each build of the layer and each
    /// image shown. The layer follows the document's serial, so a pose, a lens
    /// or a position that changes builds it, and this, again.
    pub(super) fn project(&mut self, image_set: &ImageSet, image: ImageRef) {
        let of_node = self.key.as_ref().is_some_and(|key| key.node == image.recon);
        if !of_node || self.layer.projected.image == Some(image) {
            return;
        }
        self.layer.projected = ProjectedEdges::of(&self.layer, image_set, image);
        #[cfg(test)]
        {
            self.projections += 1;
        }
    }

    /// The layer as last built.
    pub(super) fn layer(&self) -> &EdgeLayer {
        &self.layer
    }
}
