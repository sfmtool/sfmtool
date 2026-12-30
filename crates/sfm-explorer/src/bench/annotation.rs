// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Annotations on the bench: putting a stored edge on, starting a new one
//! from its first vertex, the steps that edit an item
//! ([`AppState::step_bench_annotation`]), following an item's origin, the
//! commit that writes the item back, and the direct delete of a stored one.
//!
//! See `specs/gui/bench.md` § "Annotation items". The item and its pure steps
//! are core's (`sfmtool_core::bench::annotation`,
//! `specs/core/bench/editable-annotation.md`); what this module adds is what
//! [`crate::bench::annotation::distance`] adds for a measurement: the version each
//! step is pushed as, its Action Log row, and following the origin through
//! the node's version graph.

use std::sync::Arc;

use sfmtool_core::bench::{
    self, BenchItem, EdgeSides, EdgeTangentOffer, EdgeTangentSource, EditableAnnotation,
};

use crate::action_log::{version_step_text, Kind};
use crate::annotations::EdgeRef;
use crate::bench::annotation::distance::{lower_first, AutoCommit};
use crate::bench::FocusedItem;
use crate::bench::ViewOnlyStep;
use crate::document::AnnotationMap;
use crate::scene::{ReconId, SceneNode};
use crate::state::edits::version_before;
use crate::state::AppState;

pub(crate) mod distance;
mod selected_vertex;

pub(crate) use selected_vertex::{SelectedVertex, VertexMove, VertexOwner};

#[cfg(test)]
mod tests;

/// What putting a stored annotation on the bench left
/// ([`AppState::put_annotation_on_bench`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PutAnnotation {
    /// The label of the annotation's item: the one the step put on, or the
    /// one already on the bench from that row.
    pub(crate) label: String,
    /// Whether the step put the item on, rather than finding it there.
    pub(crate) made: bool,
}

/// The row an annotation commit wrote, in the version the commit produced.
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AnnotationCommitted {
    /// The row written, or the row that already held the item where the
    /// commit wrote nothing.
    pub(crate) annotation: EdgeRef,
    /// Whether a stored row was replaced, rather than one appended.
    pub(crate) replaced: bool,
    /// Whether a version was pushed.
    pub(crate) changed: bool,
}

/// One editing step on an annotation item
/// ([`AppState::step_bench_annotation`]): one of core's steps on an editable
/// edge, with what the caller gave for it.
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AnnotationStep {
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
    /// The annotation's own label (core's `set_annotation_label`).
    SetLabel(String),
}

/// What a step on an annotation item did ([`AppState::step_bench_annotation`]).
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AnnotationStepDone {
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
    pub(crate) commit: AutoCommit<AnnotationCommitted>,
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
    pub(crate) commit: AutoCommit<AnnotationCommitted>,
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

/// Whether two annotation items would be stored as the same row: the same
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

/// A commit refusal in the panel's and the wire's words.
fn commit_refused(label: &str, refusal: &bench::AnnotationCommitRefusal) -> String {
    format!("Cannot commit {label}: {refusal}.")
}

/// The sentence a step asked for an edge names a track with.
pub(crate) fn a_track_not_an_annotation(label: &str) -> String {
    format!("{label} is a track, not an annotation.")
}

/// The sentence a step asked for an edge names a measurement item with: both
/// are annotations, and the measurement tools are the ones that take a
/// distance.
pub(crate) fn a_measurement_not_an_edge(label: &str) -> String {
    format!("{label} is a measurement, not an edge: the measurement tools take it.")
}

impl AppState {
    /// The label the focused item carries on `id`'s bench when it is an
    /// annotation, or `None`: what Annotation View shows with its toolbar.
    pub(crate) fn focused_edge_label(&self, id: ReconId) -> Option<&str> {
        let label = self.focused_item_label(id)?;
        self.bench(id)?.annotation(label).map(|_| label)
    }

    /// The annotation called `label` on `id`'s bench, at that node's cursor.
    pub(crate) fn bench_annotation(
        &self,
        id: ReconId,
        label: &str,
    ) -> Option<&Arc<EditableAnnotation>> {
        self.bench(id)?.annotation(label)
    }

    /// The row the annotation item's origin names in the version `node`
    /// stands at, or `None` when it has no origin or the row is gone.
    ///
    /// The origin names a version by the serial the viewer minted for it and
    /// a row of one kind in it, so the walk is the node's own version graph
    /// over each step's annotation map
    /// ([`crate::document::History::follow_annotation`]), the way a
    /// measurement item's origin is followed over the measurement maps
    /// ([`Self::resolved_measurement_origin`]).
    pub(crate) fn resolved_annotation_origin(
        &self,
        node: &SceneNode,
        item: &EditableAnnotation,
    ) -> Option<u32> {
        let origin = item.origin?;
        let from = node
            .history
            .all_serials()
            .into_iter()
            .find(|serial| serial.as_u64() == origin.version)?;
        let to = node.history.current_version().serial;
        let index = node
            .history
            .follow_annotation(from, to, origin.kind, origin.index)
            .ok()?;
        ((index as usize) < origin.kind.count(node.edited().annotations())).then_some(index)
    }

    /// The focused annotation item's origin followed to the cursor, as a
    /// stored annotation of the item's node, or `None` when no annotation is
    /// focused, it has no origin, or its row is gone.
    ///
    /// While an annotation item is focused, the selected annotation is this
    /// or none.
    pub(crate) fn focused_edge_origin(&self) -> Option<EdgeRef> {
        let focused = *self.focused_item()?;
        let node = self.node(focused.node)?;
        let bench = node.history.current_bench();
        let item = bench.annotation(bench.label_of(focused.item)?)?;
        let index = self.resolved_annotation_origin(node, item)?;
        Some(EdgeRef {
            recon: focused.node,
            index,
        })
    }

    /// The label of the item on `annotation`'s node's bench that came from
    /// that stored annotation: its origin, followed to the cursor, is that
    /// row. `None` when no item did.
    pub(crate) fn bench_item_from_annotation(&self, annotation: EdgeRef) -> Option<String> {
        let node = self.node(annotation.recon)?;
        node.history
            .current_bench()
            .entries()
            .iter()
            .find(|entry| match &entry.item {
                BenchItem::Annotation(item) => {
                    item.kind() == annotation.kind()
                        && self.resolved_annotation_origin(node, item) == Some(annotation.index)
                }
                BenchItem::Track(_) | BenchItem::Measurement(_) => false,
            })
            .map(|entry| entry.label.clone())
    }

    /// Put the stored annotation `annotation` on its node's bench and focus
    /// it: a double-click on its Annotations row, *Edit on Bench* in the
    /// row's menu, and the wire's `put_annotation_on_bench`.
    ///
    /// The annotation is selected first. Where an item on the bench already
    /// came from that row, that item is focused and no version is pushed, so
    /// that case is not refused while the node is busy, and its focus writes
    /// the `Editing` row. Otherwise the item is put on in one version (`Put
    /// edge #2 on the bench`), labelled by its kind and row with the
    /// collision suffix where another item holds that, and focused with no
    /// row of its own.
    ///
    /// Allowed on a view-only bench, as putting a measurement on one is.
    pub(crate) fn put_annotation_on_bench(
        &mut self,
        annotation: EdgeRef,
    ) -> Result<PutAnnotation, String> {
        let index = self.node_index(annotation.recon)?;
        if !self.holds_annotation(annotation) {
            let node = &self.scene[index];
            let count = annotation.kind().count(node.edited().annotations());
            return Err(format!(
                "{} stores {count} {} annotation{}, so there is no {}.",
                node.label,
                annotation.kind().name(),
                if count == 1 { "" } else { "s" },
                annotation.lower_title()
            ));
        }
        self.select_annotation(annotation);
        if let Some(label) = self.bench_item_from_annotation(annotation) {
            self.focus_bench_item(annotation.recon, &label)?;
            return Ok(PutAnnotation { label, made: false });
        }
        if let Some(why) = self.busy_refusal(annotation.recon) {
            return Err(why);
        }
        let node = &self.scene[index];
        let serial = node.history.current_version().serial;
        let (next, label) = bench::put_annotation(
            node.history.current_bench(),
            node.edited(),
            annotation.kind(),
            annotation.index,
            serial.as_u64(),
        )
        .map_err(|e| format!("Cannot put that annotation on the bench: {e}"))?;
        let title = annotation.lower_title();
        let text = if label == title {
            format!("Put {title} on the bench")
        } else {
            format!("Put {title} on the bench as {label}")
        };
        self.push_bench_step(index, next, text);
        self.focus_put_item(annotation.recon, &label);
        Ok(PutAnnotation { label, made: true })
    }

    /// Put a new edge on `image`'s node's bench with one vertex, at `pixel`
    /// of that image with the tangent `tangent` and the side flags `sides`,
    /// and focus it: the wire's `create_bench_edge`.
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
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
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

    /// Push `next_bench`, a step on the annotation item `label` at node
    /// `index` labelled `text`, as the node's next version, as
    /// [`Self::push_measurement_version`] does for a measurement item.
    ///
    /// With Auto-Commit clear, a bench step ([`Self::push_bench_step`]). With
    /// it ticked, the item as the step leaves it is committed in the same
    /// version: one version, labelled `<step> and committed edge #2 in dino`
    /// (or `and added edge #4 in dino`), one `Edit` row, the node dirty, so
    /// one undo takes back both. The item's origin is re-seated on the row
    /// written, at the version the commit was computed from, which the step
    /// left as it was. Where the commit is refused (a camera model proposal
    /// open on the node, or one of core's refusals, such as that of an edge
    /// of one vertex), the step is pushed alone and the sentence comes back;
    /// where the row already holds the item, the step is pushed alone and the
    /// row comes back.
    fn push_annotation_version(
        &mut self,
        index: usize,
        next_bench: bench::Bench,
        label: &str,
        text: String,
    ) -> Result<AutoCommit<AnnotationCommitted>, String> {
        if !self.measurement_auto_commit {
            self.push_bench_step(index, next_bench, text);
            return Ok(AutoCommit::NotAsked);
        }
        let id = self.scene[index].id;
        let item = match next_bench.get(label) {
            Some(BenchItem::Annotation(item)) => Arc::clone(item),
            _ => return Err(format!("Nothing on the bench is called {label}.")),
        };
        let node = &self.scene[index];
        let origin = self.resolved_annotation_origin(node, &item);
        let commit = match self.proposal_refusal(id) {
            Some(why) => Err(why),
            None => bench::commit_annotation(node.edited(), &item, origin)
                .map_err(|e| commit_refused(label, &e)),
        };
        let commit = match commit {
            Ok(commit) => commit,
            Err(why) => {
                self.push_bench_step(index, next_bench, text);
                return Ok(AutoCommit::Refused(why));
            }
        };
        let done = AnnotationCommitted {
            annotation: EdgeRef {
                recon: id,
                index: commit.index,
            },
            replaced: commit.replaced,
            changed: commit.wrote,
        };
        if !commit.wrote {
            self.push_bench_step(index, next_bench, text);
            return Ok(AutoCommit::Committed(done));
        }
        let text = format!("{text} and {}", lower_first(&commit.label(&node.label)));
        self.push_annotation_commit(index, &next_bench, label, &item, commit, text)?;
        Ok(AutoCommit::Committed(done))
    }

    /// Push `commit`, computed from the version node `index` stands at, as
    /// one ordinary edit labelled `text`: the value it wrote and `bench` with
    /// `item`, the annotation called `label` on it, re-seated on the row
    /// written, in one version with one `Edit` row.
    fn push_annotation_commit(
        &mut self,
        index: usize,
        bench: &bench::Bench,
        label: &str,
        item: &EditableAnnotation,
        commit: bench::AnnotationCommit,
        text: String,
    ) -> Result<(), String> {
        let node = &mut self.scene[index];
        let id = node.id;
        let serial = node.history.current_version().serial;
        let seated = item.with_origin(serial.as_u64(), commit.index);
        let next_bench = bench
            .replace(label, BenchItem::Annotation(Arc::new(seated)))
            .map_err(|e| format!("Cannot install that commit: {e}"))?;
        let pushed = node.history.push_pair(
            Some(commit.value),
            Arc::new(next_bench),
            None,
            crate::document::PointMap::Removed(Vec::new()),
            text.clone(),
            None,
        );
        let parent = version_before(node, pushed);
        self.action_log
            .record(Kind::Edit, version_step_text(&text, parent, pushed));
        self.settle_focused_item(id);
        Ok(())
    }

    /// Whether the annotation item `label` on `id`'s bench holds something
    /// its row does not: its origin names no row at the cursor, the row
    /// differs from it as the file would store it, or it could not be stored
    /// at all. What shows Annotation View's *Commit* while Auto-Commit is
    /// ticked, as [`Self::measurement_uncommitted`] does for a measurement
    /// item.
    pub(crate) fn annotation_uncommitted(&self, id: ReconId, label: &str) -> bool {
        let Some(node) = self.node(id) else {
            return false;
        };
        let Some(item) = node.history.current_bench().annotation(label) else {
            return false;
        };
        let origin = self.resolved_annotation_origin(node, item);
        bench::commit_annotation(node.edited(), item, origin).map_or(true, |commit| commit.wrote)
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
        self.resolved_annotation_origin(node, item).is_none()
            && matches!(
                bench::commit_annotation_preconditions(node.edited(), item, None),
                Err(bench::AnnotationCommitRefusal::TooFewVertices { .. })
            )
    }

    /// Make one editing step on the annotation item `label` on `id`'s bench:
    /// a gesture in Image Detail or the label field in Annotation View
    /// ([`Self::edit_annotation`]), and the wire's
    /// `add_bench_edge_vertex`, `set_bench_edge_vertex`,
    /// `set_bench_edge_vertex_tangent`, `set_bench_edge_vertex_sides`,
    /// `set_bench_edge_sides`, `reverse_bench_edge`,
    /// `remove_bench_edge_vertex` and `set_bench_annotation_label`.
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
    pub(crate) fn step_bench_annotation(
        &mut self,
        id: ReconId,
        label: &str,
        step: &AnnotationStep,
    ) -> Result<AnnotationStepDone, String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::AnnotationEdit) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let node = &self.scene[index];
        let bench = Arc::clone(node.history.current_bench());
        let item = match bench.get(label) {
            Some(BenchItem::Annotation(item)) => Arc::clone(item),
            Some(BenchItem::Track(_)) => return Err(a_track_not_an_annotation(label)),
            Some(BenchItem::Measurement(_)) => return Err(a_measurement_not_an_edge(label)),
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
        let mut done = AnnotationStepDone {
            changed: true,
            vertex: None,
            tangent_from: None,
            commit: AutoCommit::NotAsked,
        };
        // The item after the step, the step's row, and what the no-effect row
        // says where the step leaves the item as it is (empty for a step that
        // always changes it).
        let (next, text, already) = match step {
            AnnotationStep::AddVertex {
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
                        // The offer is worked out for a vertex of an item, so
                        // the vertex is placed first, with a tangent that is
                        // replaced before anything holds the item.
                        let placed = bench::add_edge_vertex(
                            edited,
                            &item,
                            at,
                            *image,
                            *pixel,
                            [1.0, 0.0],
                            *sides,
                        )
                        .map_err(refused)?;
                        let offer =
                            bench::offer_edge_vertex_tangent(&placed, at).map_err(refused)?;
                        let EdgeTangentOffer::Tangent { tangent, from } = offer else {
                            return Err(format!(
                                "Cannot add a vertex to {label} with no tangent given: {}. Pass \
                                 tangent, the edge's direction at the vertex as [dx, dy] in its \
                                 image's pixel axes.",
                                offer.reason().unwrap_or_default()
                            ));
                        };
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
                        bench::set_edge_vertex_tangent(&placed, at, tangent.map(f64::from))
                            .map_err(refused)?
                    }
                };
                done.vertex = Some(at);
                (next, text, "")
            }
            AnnotationStep::MoveVertex {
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
            AnnotationStep::SetVertexTangent { vertex, tangent } => {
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
            AnnotationStep::SetVertexSides { vertex, sides } => {
                let next = bench::set_edge_vertex_sides(&item, *vertex, *sides)
                    .map_err(|e| sides_refused(label, *vertex, &e))?;
                done.vertex = Some(*vertex);
                let text = format!(
                    "Set the sides of vertex {vertex} of {label} to {}",
                    sides_text(*sides)
                );
                (next, text, "it has those sides already")
            }
            AnnotationStep::SetSides(sides) => {
                let next = bench::set_edge_sides(&item, *sides)
                    .map_err(|e| format!("Cannot set the sides of {label}: {e}."))?;
                let text = format!("Set the sides of {label} to {}", sides_text(*sides));
                (next, text, "every vertex has those sides already")
            }
            AnnotationStep::Reverse => {
                (bench::reverse_edge(&item), format!("Reversed {label}"), "")
            }
            AnnotationStep::RemoveVertex { vertex } => {
                let next = bench::remove_edge_vertex(&item, *vertex)
                    .map_err(|e| removal_refused(label, *vertex, &e))?;
                (next, format!("Removed vertex {vertex} of {label}"), "")
            }
            AnnotationStep::SetLabel(to) => {
                let next = bench::set_annotation_label(&item, to)
                    .map_err(|e| format!("Cannot set the label of {label}: {e}."))?;
                let text = format!("Set the label of {label} to \"{to}\"");
                (next, text, "it has that label already")
            }
        };
        if !already.is_empty() && same_as_stored(&item, &next) {
            self.no_effect(format!("{text}: no effect, {already}"));
            done.changed = false;
            return Ok(done);
        }
        let next_bench = bench
            .replace(label, BenchItem::Annotation(Arc::new(next)))
            .map_err(|e| format!("Cannot install that step: {e}"))?;
        // The selected vertex follows the step where it is of this item, or
        // of the stored row the item came from, where that holds the item's
        // vertices and the step is committed to it.
        let vertex = self.held_vertex();
        let of_item = bench.id(label).is_some_and(|item| {
            let item = FocusedItem { node: id, item };
            vertex.as_ref().is_some_and(|held| held.is_of_item(item))
        });
        let of_row = self
            .resolved_annotation_origin(&self.scene[index], &item)
            .is_some_and(|row| {
                let row = EdgeRef::new(id, row as usize);
                vertex
                    .as_ref()
                    .is_some_and(|held| held.is_of_row(row, &item))
            });
        done.commit = self.push_annotation_version(index, next_bench, label, text)?;
        let change = if of_item || (of_row && done.commit.committed().is_some()) {
            VertexMove::Step(step)
        } else {
            VertexMove::Other
        };
        self.follow_selected_vertex(vertex, change);
        if let Some(committed) = done.commit.committed() {
            self.select_annotation(committed.annotation);
        }
        Ok(done)
    }

    /// Make `step` on the annotation item `label` on `id`'s bench, as a
    /// gesture asked: a drag of a vertex's mark or arrow, *Remove Vertex* and
    /// the side toggles in Image Detail, and the label field in Annotation
    /// View. One [`Self::step_bench_annotation`]; a refusal is one failed
    /// `Bench` row in the step's words, since a gesture has no caller to hand
    /// it back to.
    pub(crate) fn edit_annotation(&mut self, id: ReconId, label: &str, step: &AnnotationStep) {
        if let Err(why) = self.step_bench_annotation(id, label, step) {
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
                let item = self.bench_annotation(id, label)?;
                if item.vertex_count() > 1 {
                    return None;
                }
                bench::remove_edge_vertex(item, 0)
                    .err()
                    .map(|e| removal_refused(label, 0, &e))
            })
    }

    /// Why committing the annotation `label` on `id`'s bench is refused, or
    /// `None`: the node busy or a camera model proposal open on it, a
    /// view-only bench, and then core's refusal of the item it would commit
    /// (`commit_annotation_preconditions`).
    ///
    /// What greys Annotation View's *Commit* for an annotation item, so the
    /// button and the step give one sentence.
    pub(crate) fn annotation_commit_refusal(&self, id: ReconId, label: &str) -> Option<String> {
        if let Some(why) = self
            .bench_edit_refusal(id, ViewOnlyStep::AnnotationCommit)
            .or_else(|| self.proposal_refusal(id))
        {
            return Some(why);
        }
        let node = self.node(id)?;
        let Some(item) = node.history.current_bench().annotation(label) else {
            return Some(format!("Nothing on the bench is called {label}."));
        };
        let origin = self.resolved_annotation_origin(node, item);
        bench::commit_annotation_preconditions(node.edited(), item, origin)
            .err()
            .map(|e| commit_refused(label, &e))
    }

    /// Write the annotation called `label` into the node's reconstruction:
    /// *Commit* in Annotation View's toolbar, and the wire's
    /// `commit_bench_annotation`.
    ///
    /// The item's origin is followed to the cursor first: where it names a
    /// row, that row is replaced, and where it names none (the item has no
    /// origin, or its row was deleted), a row is appended. It is one ordinary
    /// edit, as a measurement's commit is: one version stating the value and
    /// the bench, one Action Log row of kind `Edit`, and the node marked
    /// dirty. The value shares the base's points, tracks and patch bitmaps
    /// ([`sfmtool_core::EditedReconstruction::with_annotations`]), and no
    /// point index moves.
    ///
    /// The item stays on the bench, its origin re-seated on the row written,
    /// which is selected. A replaced row is seated at the version the commit
    /// was computed from, by the row it held there; an appended one by the
    /// row it takes, which that version's identity map carries forward. A
    /// commit onto a row that already holds exactly what the item holds
    /// pushes no version and writes the no-effect row, and the row is still
    /// selected.
    ///
    /// Refused while a background task or a camera model proposal holds the
    /// node, on a view-only bench, for a label that names no item or an item
    /// of another kind, and, in core's sentence, for what
    /// `commit_annotation` refuses.
    pub(crate) fn commit_bench_annotation(
        &mut self,
        id: ReconId,
        label: &str,
    ) -> Result<AnnotationCommitted, String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::AnnotationCommit) {
            return Err(why);
        }
        if let Some(why) = self.proposal_refusal(id) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let node = &self.scene[index];
        let bench = Arc::clone(node.history.current_bench());
        let item = match bench.get(label) {
            Some(BenchItem::Annotation(item)) => Arc::clone(item),
            Some(BenchItem::Track(_)) => return Err(a_track_not_an_annotation(label)),
            Some(BenchItem::Measurement(_)) => return Err(a_measurement_not_an_edge(label)),
            None => return Err(format!("Nothing on the bench is called {label}.")),
        };
        let origin = self.resolved_annotation_origin(node, &item);
        let node_label = node.label.clone();
        let commit = bench::commit_annotation(node.edited(), &item, origin)
            .map_err(|e| commit_refused(label, &e))?;
        let done = AnnotationCommitted {
            annotation: EdgeRef {
                recon: id,
                index: commit.index,
            },
            replaced: commit.replaced,
            changed: commit.wrote,
        };
        let text = commit.label(&node_label);
        let vertex = self.held_vertex();
        if commit.wrote {
            self.push_annotation_commit(index, &bench, label, &item, commit, text)?;
        } else {
            self.no_effect(text);
        }
        self.follow_selected_vertex(vertex, VertexMove::Other);
        self.select_annotation(done.annotation);
        Ok(done)
    }

    /// Delete the stored annotation `annotation`: *Delete* in an Annotations
    /// row's menu, and the wire's `delete_annotation`.
    ///
    /// A direct edit of the reconstruction, as deleting a measurement is, not
    /// a bench step: one version (`Deleted edge #2 in dino`), one `Edit` row,
    /// and the node marked dirty, refused while a background task or a camera
    /// model proposal holds the node. It is allowed on a view-only bench,
    /// since it edits no item. The rows after it move down by one, and the
    /// version carries that as its annotation map, which the selected
    /// annotation follows here and every annotation item's origin follows
    /// through the version graph. An item whose origin was the deleted row
    /// stays on the bench with no row to replace, so committing it adds the
    /// annotation back.
    pub(crate) fn delete_annotation(&mut self, annotation: EdgeRef) -> Result<(), String> {
        let index = self.node_index(annotation.recon)?;
        if let Some(why) = self.edit_refusal(annotation.recon) {
            return Err(why);
        }
        let node = &self.scene[index];
        let (value, rows) =
            bench::delete_annotation(node.edited(), annotation.kind(), annotation.index)
                .map_err(|e| format!("Cannot delete that annotation: {e}"))?;
        let text = format!("Deleted {} in {}", annotation.lower_title(), node.label);
        let node = &mut self.scene[index];
        let bench = Arc::clone(node.history.current_bench());
        let serial = node.history.push_renumbering(
            Some(value),
            bench,
            None,
            crate::document::PointMap::Removed(Vec::new()),
            AnnotationMap::of(annotation.kind(), rows).into(),
            text.clone(),
            None,
        );
        let parent = version_before(node, serial);
        self.follow_annotation_step(annotation.recon, serial, false);
        self.action_log
            .record(Kind::Edit, version_step_text(&text, parent, serial));
        Ok(())
    }
}
