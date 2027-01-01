// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An edge on the bench: starting a new one from its first vertex, and the
//! steps that edit its vertices ([`AppState::step_bench_edge`]). What an edge
//! shares with a distance, such as its label and its commit, is in
//! [`super`].
//!
//! See `specs/gui/bench.md` § "Annotation items". The pure steps are core's
//! (`sfmtool_core::bench::annotation`,
//! `specs/core/bench/editable-annotation.md`).

use std::sync::Arc;

use sfmtool_core::bench::{self, BenchItem, EdgeSides, EdgeTangentSource, EditableAnnotation};
use sfmtool_core::EdgeVertex;

use super::adding::add_with_offer;
use super::{AnnotationItem, AutoCommit};
use crate::action_log::Kind;
use crate::bench::{another_kind_of_item, ViewOnlyStep};
use crate::scene::ReconId;
use crate::state::AppState;

/// One editing step on an edge item
/// ([`AppState::step_bench_edge`]): one of core's steps on an editable
/// edge, with what the caller gave for it.
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum EdgeStep {
    /// One more vertex (core's `add_edge_vertex`).
    AddVertex {
        /// The index the vertex takes: `None` for the end of the edge, and
        /// `k` from 1 for a place between vertices `k - 1` and `k`.
        vertex: Option<usize>,
        /// The vertex's image.
        image: u32,
        /// Its pixel in that image.
        pixel: [f64; 2],
        /// Its tangent, or `None` for the one core's
        /// `offer_edge_vertex_tangent` offers for the vertex in its place.
        tangent: Option<[f64; 2]>,
        /// Its side flags, or `None` for those of the vertex before it.
        sides: Option<EdgeSides>,
    },
    /// A vertex moved to a pixel of an image (core's `set_edge_vertex`).
    MoveVertex {
        /// The vertex.
        vertex: usize,
        /// The image it moves to.
        image: u32,
        /// The pixel it moves to.
        pixel: [f64; 2],
        /// Its tangent there, which a move to another image needs.
        tangent: Option<[f64; 2]>,
    },
    /// A vertex put in another image at the pixel it has (core's
    /// `set_edge_vertex_image`, which works its tangent there out).
    SetVertexImage {
        /// The vertex.
        vertex: usize,
        /// The image.
        image: u32,
    },
    /// A vertex moved to the same place in another photograph, as Annotation
    /// View's *Switch image…* offers it (core's `edge_vertex_views`): its image,
    /// its pixel and its tangent together (core's `set_edge_vertex`), and its side
    /// flags where that photograph shows the surface mirrored
    /// (`set_edge_vertex_sides`).
    SwitchVertex {
        /// The vertex.
        vertex: usize,
        /// The vertex as it is in the other photograph.
        to: EdgeVertex,
    },
    /// A vertex's tangent (core's `set_edge_vertex_tangent`).
    SetVertexTangent {
        /// The vertex.
        vertex: usize,
        /// The direction, of any length but zero.
        tangent: [f64; 2],
    },
    /// A vertex's two side flags (core's `set_edge_vertex_sides`).
    SetVertexSides {
        /// The vertex.
        vertex: usize,
        /// The flags.
        sides: EdgeSides,
    },
    /// The side flags of every vertex (core's `set_edge_sides`).
    SetSides(EdgeSides),
    /// The vertices in the opposite order (core's `reverse_edge`).
    Reverse,
    /// One vertex taken out (core's `remove_edge_vertex`).
    RemoveVertex {
        /// The vertex.
        vertex: usize,
    },
}

/// What a step on an edge item did ([`AppState::step_bench_edge`]).
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EdgeStepDone {
    /// Whether a version was pushed, rather than the item already holding
    /// what the step asked for.
    pub(crate) changed: bool,
    /// The vertex the step added or changed, by its index after the step.
    /// `None` for a step on the whole item and for a removed vertex.
    pub(crate) vertex: Option<usize>,
    /// For a vertex added with no tangent given, which neighbours its tangent
    /// was worked out from.
    pub(crate) tangent_from: Option<EdgeTangentSource>,
    /// What became of the commit Auto-Commit makes with the step. `NotAsked`
    /// for a step that pushed no version.
    pub(crate) commit: AutoCommit,
}

/// The new edge [`AppState::start_edge`] put on the bench.
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EdgeStarted {
    /// The new item's label on the bench.
    pub(crate) label: String,
    /// What became of the commit Auto-Commit makes with the start: refused
    /// while the setting is ticked, since a stored edge has at least two
    /// vertices.
    pub(crate) commit: AutoCommit,
}

/// The side flags as an Action Log row names them: `left`, `right` or `left
/// and right`.
fn sides_text(sides: EdgeSides) -> &'static str {
    match (sides.left, sides.right) {
        (true, true) => "left and right",
        (true, false) => "left",
        (false, true) => "right",
        (false, false) => "neither side",
    }
}

/// Whether two edge items would be stored as the same row: the same
/// label and the same vertices, each pixel compared as the `float32` the file
/// holds.
fn same_as_stored(a: &EditableAnnotation, b: &EditableAnnotation) -> bool {
    let (Some(a_edge), Some(b_edge)) = (a.as_edge(), b.as_edge()) else {
        return false;
    };
    let stored = |p: [f64; 2]| [p[0] as f32, p[1] as f32];
    a.label == b.label
        && a_edge.vertices.len() == b_edge.vertices.len()
        && a_edge.vertices.iter().zip(&b_edge.vertices).all(|(v, w)| {
            v.image == w.image
                && stored(v.pixel) == stored(w.pixel)
                && v.tangent == w.tangent
                && v.sides == w.sides
        })
}

/// The sentence a refused side flags step on vertex `vertex` of `label` gives.
fn sides_refused(label: &str, vertex: usize, refusal: &bench::EdgeStepRefusal) -> String {
    format!("Cannot set the sides of vertex {vertex} of {label}: {refusal}.")
}

/// The sentence a refused removal of vertex `vertex` of `label` gives.
fn removal_refused(label: &str, vertex: usize, refusal: &bench::EdgeStepRefusal) -> String {
    format!("Cannot remove vertex {vertex} of {label}: {refusal}.")
}

impl AppState {
    /// The label the focused item carries on `id`'s bench when it is an edge,
    /// or `None`.
    pub(crate) fn focused_edge_label(&self, id: ReconId) -> Option<&str> {
        let label = self.focused_item_label(id)?;
        self.bench_edge(id, label).map(|_| label)
    }

    /// The edge called `label` on `id`'s bench, at that node's cursor.
    pub(crate) fn bench_edge(&self, id: ReconId, label: &str) -> Option<&Arc<EditableAnnotation>> {
        self.bench(id)?.annotation(label)
    }

    /// Put a new edge on `image`'s node's bench with one vertex, at `pixel`
    /// of that image with the tangent `tangent` and the side flags `sides`,
    /// and focus it: the first vertex drawn in Image Detail
    /// ([`Self::place_vertex`]), and the wire's `create_bench_edge`.
    ///
    /// One version (`Put edge from IMG_0042@142,198 on the bench`), pushed as
    /// every step on an item is ([`Self::push_annotation_version`]), through
    /// core's `start_edge`, which mints the item's label from the image stem
    /// and the rounded pixel with the collision suffix where another item
    /// holds it, and holds the tangent normalised. The item has no origin, so
    /// its commit appends a row. A stored edge has at least two vertices, so
    /// with Auto-Commit ticked the commit is refused and the first vertex
    /// stays on the bench alone; the step that adds the second appends the
    /// row.
    /// Focusing it selects its node and clears the selected annotation, since
    /// it has no row. Refused while a background task holds the node and on a
    /// view-only bench, and, in core's sentence, for an image past the image
    /// set, a pixel outside its image, a tangent that is zero or not finite,
    /// and a pair of flags with neither set. The item's label and what became
    /// of the commit come back.
    pub(crate) fn start_edge(
        &mut self,
        image: crate::scene::ImageRef,
        pixel: [f64; 2],
        tangent: [f64; 2],
        sides: EdgeSides,
    ) -> Result<EdgeStarted, String> {
        let id = image.recon;
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::NewEdge) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let node = &self.scene[index];
        let (next, label) = bench::start_edge(
            node.history.current_bench(),
            node.edited(),
            image.index() as u32,
            pixel,
            tangent,
            sides,
        )
        .map_err(|e| format!("Cannot start an edge there: {e}."))?;
        let text = format!("Put {label} on the bench");
        let commit = self.push_annotation_version(index, next, &label, text)?;
        self.focus_put_item(id, &label);
        Ok(EdgeStarted { label, commit })
    }

    /// Make one editing step on the edge item `label` on `id`'s bench: a
    /// gesture in Image Detail or Annotation View ([`Self::edit_edge`],
    /// [`Self::place_vertex`]), and the wire's
    /// `add_bench_edge_vertex`, `set_bench_edge_vertex`,
    /// `set_bench_edge_vertex_tangent`, `set_bench_edge_vertex_sides`,
    /// `set_bench_edge_sides`, `reverse_bench_edge` and
    /// `remove_bench_edge_vertex`.
    ///
    /// The step is core's, from the item to the next with nothing else
    /// changed, and is one version (`Added vertex 2 of edge #1 at
    /// image_002.jpg (14.0, 20.0)`), so an undo takes it back and a redo makes
    /// it again. While Auto-Commit is clear it is a bench step, which leaves
    /// the reconstruction alone; while it is ticked the item is committed with
    /// the step in that version ([`Self::push_annotation_version`]), and the
    /// row written is selected, as *Commit* selects it. The item keeps its
    /// bench label and its place, and stays focused where it was, and the
    /// selected vertex goes where the step puts it, or is deselected where the
    /// step removes it.
    ///
    /// A vertex added with no tangent takes the one core's
    /// `offer_edge_vertex_tangent` offers for it in its place, and is refused
    /// with the offer's reason where there is none. A step that leaves the
    /// item as the file would store it pushes no version and writes the
    /// no-effect row.
    ///
    /// Refused while a background task holds the node, on a view-only bench,
    /// for a label that names no item or an item of another kind, and, in
    /// core's sentence, for what the step refuses. A camera model proposal
    /// refuses the commit and not the step, which then stands on the bench
    /// alone.
    pub(crate) fn step_bench_edge(
        &mut self,
        id: ReconId,
        label: &str,
        step: &EdgeStep,
    ) -> Result<EdgeStepDone, String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::AnnotationEdit) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let node = &self.scene[index];
        let bench = Arc::clone(node.history.current_bench());
        let item = match bench.get(label) {
            Some(BenchItem::Annotation(item)) => Arc::clone(item),
            Some(other) => return Err(another_kind_of_item(label, other, "an edge")),
            None => return Err(format!("Nothing on the bench is called {label}.")),
        };
        let edited = node.edited();
        let place = |image: u32, pixel: [f64; 2]| {
            format!(
                "{} ({:.1}, {:.1})",
                crate::annotations::distance::image_name(node.recon(), image),
                pixel[0],
                pixel[1]
            )
        };
        let mut done = EdgeStepDone {
            changed: true,
            vertex: None,
            tangent_from: None,
            commit: AutoCommit::NotAsked,
        };
        // The item after the step, the step's row, and what the no-effect row
        // says where the step leaves the item as it is (empty for a step that
        // always changes it).
        let (next, text, already) = match step {
            EdgeStep::AddVertex {
                vertex,
                image,
                pixel,
                tangent,
                sides,
            } => {
                let at = vertex.unwrap_or(item.vertex_count());
                let refused =
                    |e: bench::EdgeStepRefusal| format!("Cannot add a vertex to {label}: {e}.");
                let mut text = format!("Added vertex {at} of {label} at {}", place(*image, *pixel));
                let next = match tangent {
                    Some(tangent) => {
                        bench::add_edge_vertex(edited, &item, at, *image, *pixel, *tangent, *sides)
                            .map_err(refused)?
                    }
                    None => {
                        let added = add_with_offer(edited, &item, at, *image, *pixel, *sides)
                            .map_err(refused)?;
                        let (next, from) = added.map_err(|offer| {
                            format!(
                                "Cannot add a vertex to {label} with no tangent given: {}. Pass \
                                 tangent, the edge's direction at the vertex as [dx, dy] in its \
                                 image's pixel axes.",
                                offer.reason().unwrap_or_default()
                            )
                        })?;
                        done.tangent_from = Some(from);
                        text.push_str(match from {
                            EdgeTangentSource::NextVertex => {
                                ", its tangent worked out from the vertex after it"
                            }
                            EdgeTangentSource::PreviousVertex => {
                                ", its tangent worked out from the vertex before it"
                            }
                            EdgeTangentSource::Bisector => {
                                ", its tangent worked out from the vertices before and after it"
                            }
                        });
                        next
                    }
                };
                done.vertex = Some(at);
                (next, text, "")
            }
            EdgeStep::MoveVertex {
                vertex,
                image,
                pixel,
                tangent,
            } => {
                let next = bench::set_edge_vertex(edited, &item, *vertex, *image, *pixel, *tangent)
                    .map_err(|e| {
                        let hint = match e {
                            bench::EdgeStepRefusal::TangentNeeded { .. } => {
                                " Pass tangent, as [dx, dy] in that image's pixel axes."
                            }
                            _ => "",
                        };
                        format!("Cannot move vertex {vertex} of {label}: {e}.{hint}")
                    })?;
                done.vertex = Some(*vertex);
                let text = format!(
                    "Moved vertex {vertex} of {label} to {}",
                    place(*image, *pixel)
                );
                (next, text, "the vertex is there already")
            }
            EdgeStep::SetVertexImage { vertex, image } => {
                let next = bench::set_edge_vertex_image(edited, &item, *vertex, *image)
                    .map_err(|e| format!("Cannot move vertex {vertex} of {label}: {e}."))?;
                done.vertex = Some(*vertex);
                let held = next.as_edge().and_then(|edge| edge.vertices.get(*vertex));
                let pixel = held.map_or([0.0; 2], |v| v.pixel);
                let text = format!(
                    "Moved vertex {vertex} of {label} to {}",
                    place(*image, pixel)
                );
                (next, text, "the vertex is there already")
            }
            EdgeStep::SwitchVertex { vertex, to } => {
                let refused = |e| format!("Cannot move vertex {vertex} of {label}: {e}.");
                let sides = EdgeSides {
                    left: to.surface_left,
                    right: to.surface_right,
                };
                let tangent = Some(to.tangent_xy.map(f64::from));
                let pixel = to.xy.map(f64::from);
                let next = bench::set_edge_vertex(edited, &item, *vertex, to.image, pixel, tangent)
                    .and_then(|next| bench::set_edge_vertex_sides(&next, *vertex, sides))
                    .map_err(refused)?;
                done.vertex = Some(*vertex);
                let from = item.as_edge().and_then(|edge| edge.vertices.get(*vertex));
                let name =
                    |image: u32| crate::annotations::distance::image_name(node.recon(), image);
                let text = format!(
                    "Moved vertex {vertex} of {label} from {} to {}",
                    name(from.map_or(to.image, |v| v.image)),
                    name(to.image)
                );
                (next, text, "the vertex is there already")
            }
            EdgeStep::SetVertexTangent { vertex, tangent } => {
                let next =
                    bench::set_edge_vertex_tangent(&item, *vertex, *tangent).map_err(|e| {
                        format!("Cannot set the tangent of vertex {vertex} of {label}: {e}.")
                    })?;
                done.vertex = Some(*vertex);
                let held = next
                    .as_edge()
                    .and_then(|edge| edge.vertices.get(*vertex))
                    .map_or([0.0; 2], |v| v.tangent);
                let text = format!(
                    "Set the tangent of vertex {vertex} of {label} to ({:.3}, {:.3})",
                    held[0], held[1]
                );
                (next, text, "it has that tangent already")
            }
            EdgeStep::SetVertexSides { vertex, sides } => {
                let next = bench::set_edge_vertex_sides(&item, *vertex, *sides)
                    .map_err(|e| sides_refused(label, *vertex, &e))?;
                done.vertex = Some(*vertex);
                let text = format!(
                    "Set the sides of vertex {vertex} of {label} to {}",
                    sides_text(*sides)
                );
                (next, text, "it has those sides already")
            }
            EdgeStep::SetSides(sides) => {
                let next = bench::set_edge_sides(&item, *sides)
                    .map_err(|e| format!("Cannot set the sides of {label}: {e}."))?;
                let text = format!("Set the sides of {label} to {}", sides_text(*sides));
                (next, text, "every vertex has those sides already")
            }
            EdgeStep::Reverse => (bench::reverse_edge(&item), format!("Reversed {label}"), ""),
            EdgeStep::RemoveVertex { vertex } => {
                let next = bench::remove_edge_vertex(&item, *vertex)
                    .map_err(|e| removal_refused(label, *vertex, &e))?;
                (next, format!("Removed vertex {vertex} of {label}"), "")
            }
        };
        if !already.is_empty() && same_as_stored(&item, &next) {
            self.no_effect(format!("{text}: no effect, {already}"));
            done.changed = false;
            return Ok(done);
        }
        let next = BenchItem::Annotation(Arc::new(next));
        done.commit = self.push_annotation_step(index, &bench, label, next, text, Some(step))?;
        Ok(done)
    }

    /// Make `step` on the edge item `label` on `id`'s bench, as a gesture
    /// asked: a drag of a vertex's mark or arrow and *Remove Vertex* in Image
    /// Detail, and the controls and the menu of a vertex's block in Annotation
    /// View. One [`Self::step_bench_edge`]; a refusal is
    /// one failed `Bench` row in the step's words, since a gesture has no
    /// caller to hand it back to.
    pub(crate) fn edit_edge(&mut self, id: ReconId, label: &str, step: &EdgeStep) {
        if let Err(why) = self.step_bench_edge(id, label, step) {
            self.action_log.fail(Kind::Bench, why);
        }
    }

    /// Why removing a vertex of the edge item `label` on `id`'s bench is
    /// refused, whichever vertex it is, or `None`: what refuses every step on
    /// it, and then core's refusal of an edge's only vertex. What greys Image
    /// Detail's *Remove Vertex*, in the step's own sentence.
    pub(crate) fn remove_vertex_refusal(&self, id: ReconId, label: &str) -> Option<String> {
        self.bench_edit_refusal(id, ViewOnlyStep::AnnotationEdit)
            .or_else(|| {
                let item = self.bench_edge(id, label)?;
                if item.vertex_count() > 1 {
                    return None;
                }
                bench::remove_edge_vertex(item, 0)
                    .err()
                    .map(|e| removal_refused(label, 0, &e))
            })
    }

    /// Whether the annotation item `label` on `id`'s bench is a new edge that
    /// still has one vertex: no stored row is behind it, and what refuses its
    /// commit is its number of vertices rather than a proposal, a task or a
    /// view-only bench. That is the ordinary state of an edge being built, so
    /// Annotation View does not draw its refusal in the error colour.
    pub(crate) fn edge_awaits_second_vertex(&self, id: ReconId, label: &str) -> bool {
        if self
            .bench_edit_refusal(id, ViewOnlyStep::AnnotationCommit)
            .or_else(|| self.proposal_refusal(id))
            .is_some()
        {
            return false;
        }
        let Some(node) = self.node(id) else {
            return false;
        };
        let Some(item) = node.history.current_bench().annotation(label) else {
            return false;
        };
        AnnotationItem::Edge(item).origin_in(node).is_none()
            && matches!(
                bench::commit_annotation_preconditions(node.edited(), item, None),
                Err(bench::AnnotationCommitRefusal::TooFewVertices { .. })
            )
    }
}
