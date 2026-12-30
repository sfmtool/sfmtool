// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Annotations on the bench: putting a stored one on, following an item's
//! origin, setting its label, the commit that writes the item back,
//! Annotation View's Auto-Commit that makes that commit with each step, and
//! the direct delete of a stored one. Each does the same for a distance and
//! for an edge, so each is one call here, which reads core's two item types
//! through an [`AnnotationItem`]. What only one kind has is in [`distance`]
//! and [`edge`], the vertex a click selected in [`selected_vertex`].
//!
//! See `specs/gui/bench.md` § "Annotation items" and
//! `specs/gui/annotation-view.md`. The items and their pure steps are core's
//! (`sfmtool_core::bench::measurement`, `sfmtool_core::bench::annotation`);
//! what this module adds is what the rest of [`crate::bench`] adds for a
//! track: the version each step is pushed as, its Action Log row, and
//! following the origin through the node's version graph.

use std::sync::Arc;

use sfmtool_core::bench::{self, Bench, BenchItem, EditableAnnotation, EditableMeasurement};
use sfmtool_core::EditedReconstruction;

use crate::action_log::{version_step_text, Kind};
use crate::annotations::{AnnotationRef, DistanceRef, EdgeRef};
use crate::bench::{another_kind_of_item, FocusedItem, ViewOnlyStep};
use crate::document::{AnnotationMap, MeasurementMap, PointMap, StoredRowMaps};
use crate::scene::{ReconId, SceneNode};
use crate::state::edits::version_before;
use crate::state::AppState;

pub(crate) mod distance;
pub(crate) mod edge;
mod selected_vertex;

pub(crate) use edge::EdgeStep;
pub(crate) use selected_vertex::{SelectedVertex, VertexMove, VertexOwner};

#[cfg(test)]
mod tests;

/// An annotation item on a bench, of either kind. Core holds the two kinds as
/// two types, each with functions of its own that do the same thing, and this
/// is where the viewer picks between them.
#[derive(Debug, Clone, Copy)]
pub(crate) enum AnnotationItem<'a> {
    /// A distance.
    Distance(&'a EditableMeasurement),
    /// An edge.
    Edge(&'a EditableAnnotation),
}

/// What committing an item would write ([`AnnotationItem::commit`]).
struct ItemCommit {
    /// The reconstruction with the row written.
    value: EditedReconstruction,
    /// The row written, and whether that changes anything.
    done: AnnotationCommitted,
    /// The sentence the log records: `Committed distance #2 in dino`.
    text: String,
}

impl<'a> AnnotationItem<'a> {
    /// `item` where it is an annotation, and `None` for a track.
    pub(crate) fn of(item: &'a BenchItem) -> Option<Self> {
        match item {
            BenchItem::Measurement(item) => Some(Self::Distance(item)),
            BenchItem::Annotation(item) => Some(Self::Edge(item)),
            BenchItem::Track(_) => None,
        }
    }

    /// The item called `label` on `bench`, or the sentence that says the label
    /// names nothing or a track.
    fn called(bench: &'a Bench, label: &str) -> Result<Self, String> {
        let item = bench
            .get(label)
            .ok_or_else(|| format!("Nothing on the bench is called {label}."))?;
        Self::of(item).ok_or_else(|| another_kind_of_item(label, item, "an annotation"))
    }

    /// Its kind.
    #[cfg(feature = "mcp")]
    pub(crate) fn kind(self) -> crate::annotations::AnnotationKind {
        match self {
            Self::Distance(_) => crate::annotations::AnnotationKind::Distance,
            Self::Edge(_) => crate::annotations::AnnotationKind::Edge,
        }
    }

    /// The annotation's own label, the one the file stores.
    pub(crate) fn label(self) -> &'a str {
        match self {
            Self::Distance(item) => &item.label,
            Self::Edge(item) => &item.label,
        }
    }

    /// How many vertices it has: a distance's two endpoints, placed or not.
    #[cfg(feature = "mcp")]
    pub(crate) fn vertex_count(self) -> usize {
        match self {
            Self::Distance(_) => crate::annotations::distance::EndpointSide::BOTH.len(),
            Self::Edge(item) => item.vertex_count(),
        }
    }

    /// The stored annotation the item's origin names in the version `node`
    /// stands at, or `None` when it has no origin or the row is gone.
    ///
    /// The origin names a version by the serial the viewer minted for it and a
    /// row of one kind in it, so the walk is the node's own version graph over
    /// each step's map of that kind's rows
    /// ([`crate::document::History::follow_measurement`],
    /// [`crate::document::History::follow_annotation`]), the way a track's
    /// origin is followed over the point maps
    /// ([`AppState::resolved_origin`]).
    pub(crate) fn origin_in(self, node: &SceneNode) -> Option<AnnotationRef> {
        let version = match self {
            Self::Distance(item) => item.origin?.version,
            Self::Edge(item) => item.origin?.version,
        };
        let history = &node.history;
        let from = history
            .all_serials()
            .into_iter()
            .find(|serial| serial.as_u64() == version)?;
        let to = history.current_version().serial;
        let row: AnnotationRef = match self {
            Self::Distance(item) => {
                let origin = item.origin?;
                let row = history.follow_measurement(from, to, origin.kind, origin.index);
                DistanceRef::new(node.id, row.ok()? as usize).into()
            }
            Self::Edge(item) => {
                let origin = item.origin?;
                let row = history.follow_annotation(from, to, origin.kind, origin.index);
                EdgeRef::new(node.id, row.ok()? as usize).into()
            }
        };
        (row.index() < row.kind().count(node.edited())).then_some(row)
    }

    /// The item with its origin on row `row` of the version `version`.
    fn seated_on(self, version: u64, row: AnnotationRef) -> BenchItem {
        let index = row.index() as u32;
        match self {
            Self::Distance(item) => {
                BenchItem::Measurement(Arc::new(item.with_origin(version, index)))
            }
            Self::Edge(item) => BenchItem::Annotation(Arc::new(item.with_origin(version, index))),
        }
    }

    /// The item with its own label set to `to`, or core's refusal of it.
    fn relabelled(self, to: &str) -> Result<BenchItem, String> {
        match self {
            Self::Distance(item) => bench::set_measurement_label(item, to)
                .map(|item| BenchItem::Measurement(Arc::new(item)))
                .map_err(|e| e.to_string()),
            Self::Edge(item) => bench::set_annotation_label(item, to)
                .map(|item| BenchItem::Annotation(Arc::new(item)))
                .map_err(|e| e.to_string()),
        }
    }

    /// The item written into the version `node` stands at, onto its origin's
    /// row or a new one, or core's refusal of it.
    fn commit(self, node: &SceneNode) -> Result<ItemCommit, String> {
        let origin = self.origin_in(node).map(|row| row.index() as u32);
        let commit = |value, annotation, replaced, changed, text| ItemCommit {
            value,
            done: AnnotationCommitted {
                annotation,
                replaced,
                changed,
            },
            text,
        };
        match self {
            Self::Distance(item) => bench::commit_measurement(node.edited(), item, origin)
                .map(|c| {
                    let row = DistanceRef::new(node.id, c.index as usize);
                    let text = c.label(&node.label);
                    commit(c.value, row.into(), c.replaced, c.wrote, text)
                })
                .map_err(|e| e.to_string()),
            Self::Edge(item) => bench::commit_annotation(node.edited(), item, origin)
                .map(|c| {
                    let row = EdgeRef::new(node.id, c.index as usize);
                    let text = c.label(&node.label);
                    commit(c.value, row.into(), c.replaced, c.wrote, text)
                })
                .map_err(|e| e.to_string()),
        }
    }

    /// Core's refusal of [`Self::commit`], asked without building the value.
    fn commit_refusal(self, node: &SceneNode) -> Option<String> {
        let origin = self.origin_in(node).map(|row| row.index() as u32);
        match self {
            Self::Distance(item) => {
                bench::commit_measurement_preconditions(node.edited(), item, origin)
                    .err()
                    .map(|e| e.to_string())
            }
            Self::Edge(item) => bench::commit_annotation_preconditions(node.edited(), item, origin)
                .err()
                .map(|e| e.to_string()),
        }
    }
}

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
    pub(crate) annotation: AnnotationRef,
    /// Whether a stored row was replaced, rather than one appended.
    pub(crate) replaced: bool,
    /// Whether a version was pushed.
    pub(crate) changed: bool,
}

/// What became of the commit Annotation View's **Auto-Commit** makes with a
/// step on an annotation item (`specs/gui/annotation-view.md` §
/// "Auto-Commit").
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AutoCommit {
    /// No commit was made: Auto-Commit is clear, or the step pushed no
    /// version.
    NotAsked,
    /// The row holds the item: the row the commit wrote in the step's own
    /// version, or, where the step brought the item back to what its row
    /// holds, that row, with nothing written (`changed: false`).
    Committed(AnnotationCommitted),
    /// The commit was refused, in this sentence, and the step stands on the
    /// bench alone.
    Refused(String),
}

impl AutoCommit {
    /// The row the item was committed under, or `None`.
    pub(crate) fn committed(&self) -> Option<&AnnotationCommitted> {
        match self {
            AutoCommit::Committed(done) => Some(done),
            AutoCommit::NotAsked | AutoCommit::Refused(_) => None,
        }
    }
}

/// What a step on an annotation item left
/// ([`AppState::set_bench_annotation_label`],
/// [`AppState::set_bench_distance_endpoint`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AnnotationStepped {
    /// Whether a version was pushed, rather than the item already holding
    /// what the step asked for.
    pub(crate) changed: bool,
    /// What became of the commit Auto-Commit makes with the step. `NotAsked`
    /// for a step that pushed no version.
    pub(crate) commit: AutoCommit,
}

/// The label of Annotation View's checkbox that commits each step on an
/// annotation item with it, and of its Action Log rows.
pub(crate) const AUTO_COMMIT_LABEL: &str = "Auto-Commit";

/// `text` with its first letter in lower case: a commit's sentence
/// (`Committed distance #2 in dino`) where it follows a step's in one label.
fn lower_first(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_lowercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// A commit refusal in the panel's and the wire's words.
fn commit_refused(label: &str, refusal: &str) -> String {
    format!("Cannot commit {label}: {refusal}.")
}

/// Annotation View's ticked box refused with no annotation selected and no
/// annotation item to go back to: the ways in.
pub(crate) fn nothing_to_edit() -> String {
    "Nothing to edit: select an annotation, double-click a row in the \
     Scene tree's Annotations group, or double-click an item in its Bench Measurements or \
     Bench Annotations group."
        .to_string()
}

impl AppState {
    /// The label the focused item carries on `id`'s bench when it is an
    /// annotation, of either kind, or `None`: what Annotation View shows with
    /// its toolbar.
    pub(crate) fn focused_annotation_label(&self, id: ReconId) -> Option<&str> {
        let label = self.focused_item_label(id)?;
        self.bench_annotation(id, label).map(|_| label)
    }

    /// The annotation called `label` on `id`'s bench, of either kind, at that
    /// node's cursor.
    pub(crate) fn bench_annotation(&self, id: ReconId, label: &str) -> Option<AnnotationItem<'_>> {
        AnnotationItem::of(self.bench(id)?.get(label)?)
    }

    /// The focused annotation item's origin followed to the cursor, or `None`
    /// when no annotation item is focused, it has no origin, or its row is
    /// gone.
    ///
    /// While an annotation item is focused, the selected annotation is this or
    /// none.
    pub(crate) fn focused_annotation_origin(&self) -> Option<AnnotationRef> {
        let focused = *self.focused_item()?;
        let node = self.node(focused.node)?;
        let bench = node.history.current_bench();
        AnnotationItem::of(bench.get(bench.label_of(focused.item)?)?)?.origin_in(node)
    }

    /// The label of the item on `annotation`'s node's bench that came from
    /// that stored annotation: its origin, followed to the cursor, is that
    /// row. `None` when no item did.
    pub(crate) fn bench_item_from_annotation(
        &self,
        annotation: impl Into<AnnotationRef>,
    ) -> Option<String> {
        let annotation = annotation.into();
        let node = self.node(annotation.recon())?;
        node.history
            .current_bench()
            .entries()
            .iter()
            .find(|entry| {
                AnnotationItem::of(&entry.item).and_then(|item| item.origin_in(node))
                    == Some(annotation)
            })
            .map(|entry| entry.label.clone())
    }

    /// Put the stored annotation `annotation` on its node's bench and focus
    /// it: a double-click on its row in the Scene tree, *Edit on Bench* in the
    /// row's menu, ticking Annotation View's *Edit* box, and the wire's
    /// `put_annotation_on_bench`.
    ///
    /// The annotation is selected first. Where an item on the bench already
    /// came from that row, that item is focused and no version is pushed, so
    /// that case is not refused while the node is busy, and its focus writes
    /// the `Editing` row. Otherwise the item is put on in one version (`Put
    /// distance #2 on the bench`), labelled by its kind and row with the
    /// collision suffix where another item holds that, and focused with no
    /// row of its own.
    ///
    /// Allowed on a view-only bench: putting an annotation on the bench is how
    /// it is viewed there, and every step that edits it is refused.
    pub(crate) fn put_annotation_on_bench(
        &mut self,
        annotation: impl Into<AnnotationRef>,
    ) -> Result<PutAnnotation, String> {
        let annotation = annotation.into();
        let id = annotation.recon();
        let index = self.node_index(id)?;
        if !self.holds_annotation(annotation) {
            let node = &self.scene[index];
            let count = annotation.kind().count(node.edited());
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
            self.focus_bench_item(id, &label)?;
            return Ok(PutAnnotation { label, made: false });
        }
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let node = &self.scene[index];
        let serial = node.history.current_version().serial.as_u64();
        let (bench, edited) = (node.history.current_bench(), node.edited());
        let put = match annotation {
            AnnotationRef::Distance(row) => {
                bench::put_measurement(bench, edited, row.kind(), row.index, serial)
                    .map_err(|e| e.to_string())
            }
            AnnotationRef::Edge(row) => {
                bench::put_annotation(bench, edited, row.kind(), row.index, serial)
                    .map_err(|e| e.to_string())
            }
        };
        let (next, label) =
            put.map_err(|e| format!("Cannot put that annotation on the bench: {e}"))?;
        let title = annotation.lower_title();
        let text = if label == title {
            format!("Put {title} on the bench")
        } else {
            format!("Put {title} on the bench as {label}")
        };
        self.push_bench_step(index, next, text);
        self.focus_put_item(id, &label);
        Ok(PutAnnotation { label, made: true })
    }

    /// Push `next_bench`, a step on the annotation item `label` at node
    /// `index` labelled `text`, as the node's next version.
    ///
    /// With Auto-Commit clear, a bench step ([`Self::push_bench_step`]). With
    /// it ticked, the item as the step leaves it is committed in the same
    /// version, which states the value and the bench as *Commit* does: one
    /// version, labelled `<step> and committed distance #2 in dino` (or `and
    /// added edge #4 in dino`), one `Edit` row, the node dirty, so one undo
    /// takes back both. The item's origin is re-seated on the row written, at
    /// the version the commit was computed from, which the step left as it
    /// was. Where the commit is refused (a camera model proposal open on the
    /// node, or one of core's refusals, such as that of an edge of one
    /// vertex), the step is pushed alone and the sentence comes back; where
    /// the row already holds the item, the step is pushed alone and the row
    /// comes back.
    fn push_annotation_version(
        &mut self,
        index: usize,
        next_bench: Bench,
        label: &str,
        text: String,
    ) -> Result<AutoCommit, String> {
        if !self.annotation_auto_commit {
            self.push_bench_step(index, next_bench, text);
            return Ok(AutoCommit::NotAsked);
        }
        let node = &self.scene[index];
        let item = AnnotationItem::called(&next_bench, label)?;
        let commit = match self.proposal_refusal(node.id) {
            Some(why) => Err(why),
            None => item.commit(node).map_err(|e| commit_refused(label, &e)),
        };
        let commit = match commit {
            Ok(commit) => commit,
            Err(why) => {
                self.push_bench_step(index, next_bench, text);
                return Ok(AutoCommit::Refused(why));
            }
        };
        let done = commit.done;
        if done.changed {
            let text = format!("{text} and {}", lower_first(&commit.text));
            self.push_annotation_commit(index, &next_bench, label, commit.value, done, text)?;
        } else {
            self.push_bench_step(index, next_bench, text);
        }
        Ok(AutoCommit::Committed(done))
    }

    /// Push a commit computed from the version node `index` stands at, as one
    /// ordinary edit labelled `text`: the value it wrote and `bench` with the
    /// item `label` re-seated on the row written, in one version with one
    /// `Edit` row.
    fn push_annotation_commit(
        &mut self,
        index: usize,
        bench: &Bench,
        label: &str,
        value: EditedReconstruction,
        done: AnnotationCommitted,
        text: String,
    ) -> Result<(), String> {
        let node = &mut self.scene[index];
        let id = node.id;
        let serial = node.history.current_version().serial.as_u64();
        let seated = AnnotationItem::called(bench, label)?.seated_on(serial, done.annotation);
        let next_bench = bench
            .replace(label, seated)
            .map_err(|e| format!("Cannot install that commit: {e}"))?;
        let pushed = node.history.push_pair(
            Some(value),
            Arc::new(next_bench),
            None,
            PointMap::Removed(Vec::new()),
            text.clone(),
            None,
        );
        let parent = version_before(node, pushed);
        self.action_log
            .record(Kind::Edit, version_step_text(&text, parent, pushed));
        self.settle_focused_item(id);
        Ok(())
    }

    /// Replace the annotation `label` on `bench`, node `index`'s, with `next`,
    /// as one step labelled `text`, committed with it while Auto-Commit is
    /// ticked ([`Self::push_annotation_version`]). The item keeps its ID. The
    /// row a commit wrote is selected, as *Commit* selects it.
    ///
    /// The selected vertex follows the step, `step` where it is one that can
    /// move an edge's vertices, if it is of this item, or of the stored row
    /// the item came from, where that holds the item's vertices and the step
    /// is committed to it.
    fn push_annotation_step(
        &mut self,
        index: usize,
        bench: &Bench,
        label: &str,
        next: BenchItem,
        text: String,
        step: Option<&EdgeStep>,
    ) -> Result<AutoCommit, String> {
        let next_bench = bench
            .replace(label, next)
            .map_err(|e| format!("Cannot install that step: {e}"))?;
        let node = &self.scene[index];
        let vertex = self.held_vertex();
        let (of_item, of_row) = vertex.as_ref().map_or((false, false), |held| {
            let of_item = bench.id(label).is_some_and(|item| {
                held.is_of_item(FocusedItem {
                    node: node.id,
                    item,
                })
            });
            let of_row = AnnotationItem::called(bench, label)
                .is_ok_and(|item| held.is_of_row_behind(node, item));
            (of_item, of_row)
        });
        let commit = self.push_annotation_version(index, next_bench, label, text)?;
        let change = match step {
            Some(step) if of_item || (of_row && commit.committed().is_some()) => {
                VertexMove::Step(step)
            }
            _ => VertexMove::Other,
        };
        self.follow_selected_vertex(vertex, change);
        if let Some(done) = commit.committed() {
            self.select_annotation(done.annotation);
        }
        Ok(commit)
    }

    /// Set the annotation's own label of the item `label` on `id`'s bench to
    /// `to`: the label field in Annotation View's edited mode, and the wire's
    /// `set_bench_annotation_label`.
    ///
    /// One step (`Set the label of distance #2 to "paw width"`), which leaves
    /// the reconstruction alone while Auto-Commit is clear and is committed
    /// with the item while it is ticked ([`Self::push_annotation_version`]). A
    /// label the item holds already pushes no version and writes the no-effect
    /// row. Refused while a background task holds the node, on a view-only
    /// bench, for a label that names no annotation item, and for a label the
    /// file does not store, in core's sentence.
    pub(crate) fn set_bench_annotation_label(
        &mut self,
        id: ReconId,
        label: &str,
        to: &str,
    ) -> Result<AnnotationStepped, String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::AnnotationEdit) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let bench = Arc::clone(self.scene[index].history.current_bench());
        let item = AnnotationItem::called(&bench, label)?;
        let text = format!("Set the label of {label} to \"{to}\"");
        if item.label() == to {
            self.no_effect(format!("{text}: no effect, it has that label already"));
            return Ok(AnnotationStepped {
                changed: false,
                commit: AutoCommit::NotAsked,
            });
        }
        let next = item
            .relabelled(to)
            .map_err(|e| format!("Cannot set the label of {label}: {e}."))?;
        let commit = self.push_annotation_step(index, &bench, label, next, text, None)?;
        Ok(AnnotationStepped {
            changed: true,
            commit,
        })
    }

    /// Whether the annotation item `label` on `id`'s bench holds something its
    /// row does not: its origin names no row at the cursor, the row differs
    /// from it as the file would store it, or it could not be stored at all.
    /// What shows Annotation View's *Commit* while Auto-Commit is ticked.
    pub(crate) fn annotation_uncommitted(&self, id: ReconId, label: &str) -> bool {
        let (Some(node), Some(item)) = (self.node(id), self.bench_annotation(id, label)) else {
            return false;
        };
        item.commit(node).map_or(true, |commit| commit.done.changed)
    }

    /// Tick (`true`) or clear Annotation View's **Auto-Commit**: the checkbox,
    /// and the wire's `set_annotation_auto_commit`.
    ///
    /// A change writes one `Display` row (`Auto-Commit on`, `Auto-Commit
    /// off`), and the value it holds already writes none. Ticking it commits
    /// the focused annotation item at once where it holds something its row
    /// does not and its commit is not refused, as *Commit* would
    /// ([`Self::commit_bench_annotation`]), so that while the box is ticked
    /// the row holds what the panel shows; that commit comes back. An edge of
    /// one vertex stays on the bench, since its commit is refused. Clearing it
    /// commits nothing.
    pub(crate) fn set_annotation_auto_commit(
        &mut self,
        on: bool,
    ) -> Option<Result<AnnotationCommitted, String>> {
        if on == self.annotation_auto_commit {
            return None;
        }
        self.annotation_auto_commit = on;
        let state = if on { "on" } else { "off" };
        self.action_log.record_run(
            Kind::Display,
            AUTO_COMMIT_LABEL,
            format!("{AUTO_COMMIT_LABEL} {state}"),
        );
        if !on {
            return None;
        }
        let id = self.focused_item()?.node;
        let label = self.focused_annotation_label(id)?.to_string();
        if !self.annotation_uncommitted(id, &label)
            || self.annotation_commit_refusal(id, &label).is_some()
        {
            return None;
        }
        Some(self.commit_bench_annotation(id, &label))
    }

    /// Tick (`true`) or clear Annotation View's *Edit* box on `id`.
    ///
    /// Ticked, the selected annotation of `id` is put on the bench and focused
    /// ([`Self::put_annotation_on_bench`]); with none selected, the most
    /// recently focused annotation item still on a bench is focused, and with
    /// none of those the tick is refused naming the ways in. Cleared, the item
    /// is unfocused and stays on the bench, as clearing Track View's box
    /// leaves a track.
    pub(crate) fn set_annotation_editing(&mut self, id: ReconId, on: bool) -> Result<(), String> {
        if !on {
            self.unfocus_bench_item();
            return Ok(());
        }
        let selected = self
            .selected_annotation
            .filter(|selected| selected.recon() == id);
        if let Some(annotation) = selected {
            return self.put_annotation_on_bench(annotation).map(|_| ());
        }
        let (node, label) = self
            .most_recent_annotation_item()
            .ok_or_else(nothing_to_edit)?;
        self.focus_bench_item(node, &label)
    }

    /// Why committing the annotation `label` on `id`'s bench is refused, or
    /// `None`: the node busy or a camera model proposal open on it, a
    /// view-only bench, and then core's refusal of the item it would commit.
    ///
    /// What greys Annotation View's *Commit*, so the button and the step give
    /// one sentence.
    pub(crate) fn annotation_commit_refusal(&self, id: ReconId, label: &str) -> Option<String> {
        if let Some(why) = self
            .bench_edit_refusal(id, ViewOnlyStep::AnnotationCommit)
            .or_else(|| self.proposal_refusal(id))
        {
            return Some(why);
        }
        let node = self.node(id)?;
        match AnnotationItem::called(node.history.current_bench(), label) {
            Ok(item) => item
                .commit_refusal(node)
                .map(|why| commit_refused(label, &why)),
            Err(why) => Some(why),
        }
    }

    /// Write the annotation called `label` into the node's reconstruction:
    /// *Commit* in Annotation View's toolbar, and the wire's
    /// `commit_bench_annotation`.
    ///
    /// The item's origin is followed to the cursor first: where it names a
    /// row, that row is replaced, and where it names none (the item has no
    /// origin, or its row was deleted), a row is appended. It is one ordinary
    /// edit, as a track's commit is: one version stating the value and the
    /// bench, one Action Log row of kind `Edit`, and the node marked dirty.
    /// The value shares the base's points, tracks and patch bitmaps
    /// ([`sfmtool_core::EditedReconstruction::with_measurements`],
    /// [`sfmtool_core::EditedReconstruction::with_annotations`]), and no point
    /// index moves.
    ///
    /// The item stays on the bench and focused, its origin re-seated on the
    /// row written, which is selected. A replaced row is seated at the version
    /// the commit was computed from, by the row it held there; an appended one
    /// by the row it takes, which that version's identity map carries forward.
    /// A commit onto a row that already holds exactly what the item holds
    /// pushes no version and writes the no-effect row, and the row is still
    /// selected.
    ///
    /// Refused while a background task or a camera model proposal holds the
    /// node, on a view-only bench, for a label that names no annotation item,
    /// and, in core's sentence, for what core refuses to store.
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
        let commit = AnnotationItem::called(&bench, label)?
            .commit(node)
            .map_err(|e| commit_refused(label, &e))?;
        let done = commit.done;
        let vertex = self.held_vertex();
        if done.changed {
            self.push_annotation_commit(index, &bench, label, commit.value, done, commit.text)?;
        } else {
            self.no_effect(commit.text);
        }
        self.follow_selected_vertex(vertex, VertexMove::Other);
        self.select_annotation(done.annotation);
        Ok(done)
    }

    /// Delete the stored annotation `annotation`: *Delete* in its Scene tree
    /// row's menu, and the wire's `delete_annotation`.
    ///
    /// A direct edit of the reconstruction, as deleting a point is, not a
    /// bench step: one version (`Deleted distance #2 in dino`), one `Edit`
    /// row, and the node marked dirty, refused while a background task or a
    /// camera model proposal holds the node. It is allowed on a view-only
    /// bench, since it edits no item. The rows of its kind after it move down
    /// by one, and the version carries that as its map of that kind's rows,
    /// which the selected annotation follows here and every annotation item's
    /// origin follows through the version graph. An item whose origin was the
    /// deleted row stays on the bench with no row to replace, so committing it
    /// adds the annotation back.
    pub(crate) fn delete_annotation(
        &mut self,
        annotation: impl Into<AnnotationRef>,
    ) -> Result<(), String> {
        let annotation = annotation.into();
        let id = annotation.recon();
        let index = self.node_index(id)?;
        if let Some(why) = self.edit_refusal(id) {
            return Err(why);
        }
        let node = &self.scene[index];
        let deleted: Result<(EditedReconstruction, StoredRowMaps), String> = match annotation {
            AnnotationRef::Distance(row) => {
                bench::delete_measurement(node.edited(), row.kind(), row.index)
                    .map(|(value, rows)| (value, MeasurementMap::of(row.kind(), rows).into()))
                    .map_err(|e| e.to_string())
            }
            AnnotationRef::Edge(row) => {
                bench::delete_annotation(node.edited(), row.kind(), row.index)
                    .map(|(value, rows)| (value, AnnotationMap::of(row.kind(), rows).into()))
                    .map_err(|e| e.to_string())
            }
        };
        let (value, rows) = deleted.map_err(|e| format!("Cannot delete that annotation: {e}"))?;
        let text = format!("Deleted {} in {}", annotation.lower_title(), node.label);
        let node = &mut self.scene[index];
        let bench = Arc::clone(node.history.current_bench());
        let serial = node.history.push_renumbering(
            Some(value),
            bench,
            None,
            PointMap::Removed(Vec::new()),
            rows,
            text.clone(),
            None,
        );
        let parent = version_before(node, serial);
        self.follow_annotation_step(id, serial, false);
        self.action_log
            .record(Kind::Edit, version_step_text(&text, parent, serial));
        Ok(())
    }
}
