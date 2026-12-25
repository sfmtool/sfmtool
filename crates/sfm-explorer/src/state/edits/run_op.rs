// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! One op of `sfmtool-ops` run on a loaded reconstruction, as the node's next
//! version: the one path of the Scene tree's entries, the settings dialog and
//! the MCP tools of every op it takes. No op is named here.
//!
//! See `specs/ops.md` § "The surfaces". The op gives its refusal, its run, the
//! map from the input's points to the next version's, and its text; what the
//! viewer adds is the queue, the version and the Action Log's row.

use std::sync::Arc;

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_ops::{
    edits_one_reconstruction, DynOp, DynRun, ObjectValue, OpContext, OpError, OpReads, OutputValue,
    Photographs, ReconstructionOutput,
};
use sfmtool_params::serde_json::{json, Value};

use crate::action_log::Kind;
use crate::background::{Finished, Job, Operation};
use crate::document::PointMap;
use crate::scene::{ReconId, SceneNode};
use crate::state::{AppState, NOT_LOADED};

#[cfg(test)]
pub(crate) mod tests;
mod values;

pub(crate) use values::OpRun;

/// What a finished run gives the frame that installs it as a version.
pub(crate) struct RanOp {
    /// The next value, which becomes the version's base, and the map from the
    /// input's points to its own; `None` for a run that left its input
    /// unchanged.
    pub(crate) next: Option<(sfmtool_core::SfmrReconstruction, PointMap)>,
    /// The version's label, as the Edit History panel lists it: the op's for a
    /// run that has a next value, and the whole sentence for one that has none,
    /// so that the row says the run changed nothing.
    pub(crate) version_label: String,
    /// The Action Log sentence, up to the serials.
    pub(crate) text: String,
    /// What the run reported, which is kept with the version.
    pub(crate) run: OpRun,
}

/// An op with settings it takes, whatever it runs on.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ConfiguredOp {
    op: &'static dyn DynOp,
    params: Value,
}

impl ConfiguredOp {
    /// `op` with the settings `params` gives and its defaults for the rest.
    ///
    /// # Errors
    ///
    /// The op's refusal of the settings ([`DynOp::check_params`]).
    pub(crate) fn new(op: &'static dyn DynOp, params: Value) -> Result<Self, OpError> {
        op.check_params(&params)?;
        Ok(Self { op, params })
    }

    /// `op` at its defaults.
    pub(crate) fn at_defaults(op: &'static dyn DynOp) -> Self {
        let params = json!({});
        Self { op, params }
    }

    /// The op's id.
    #[cfg(any(test, feature = "mcp"))]
    pub(crate) fn id(&self) -> &'static str {
        self.op.id()
    }
}

/// The background operation `op` runs as, or why this path takes `op` on no
/// reconstruction, by what the op declares.
pub(crate) fn operation_of(op: &dyn DynOp) -> Result<Operation, &'static str> {
    if !edits_one_reconstruction(op) {
        return Err("The operation does not run on one reconstruction.");
    }
    Operation::of_op(op.id()).ok_or("The viewer has no queue for the operation.")
}

/// Why the viewer cannot prepare what a run reads besides its reconstruction,
/// or `None` when [`AppState::op_job`] prepares all of it: the photographs, so
/// far. A resource that the job learns to prepare comes off this list.
fn unprepared(reads: OpReads) -> Option<&'static str> {
    reads
        .sift_index
        .then_some("The operation reads the SIFT index, which the viewer does not give it yet.")
}

/// Why `op` cannot run on `node`, or `None` when it can.
///
/// `busy` comes first, since an operation already running on the node is the
/// reason that is still true a moment later. The rest are the op's own
/// refusals ([`DynOp::check`]) asked before the gesture, then a resource the
/// run reads at its settings ([`DynOp::run_reads`]) that the viewer does not
/// prepare. Whether each photograph can be read is not asked here, since it
/// reads files and the menu asks this every frame it is open; the job refuses
/// it on the worker.
pub(crate) fn op_refusal(
    node: &SceneNode,
    busy: Option<&str>,
    op: &ConfiguredOp,
) -> Option<String> {
    if let Some(why) = busy {
        return Some(why.to_string());
    }
    if let Err(why) = operation_of(op.op) {
        return Some(why.to_string());
    }
    let checked = op.op.check(&[input_of(node)], &op.params);
    match checked.and_then(|()| op.op.run_reads(&op.params)) {
        Ok(reads) => unprepared(reads).map(str::to_string),
        Err(error) => Some(sentence(&error)),
    }
}

/// The value at `node`'s cursor, as the op's input.
fn input_of(node: &SceneNode) -> ObjectValue {
    ObjectValue::new(node.history.current().clone())
}

/// `error` as a sentence.
fn sentence(error: &OpError) -> String {
    let text = error.to_string();
    let mut rest = text.chars();
    let first = rest.next().map(|c| c.to_uppercase().to_string());
    format!("{}{}.", first.unwrap_or_default(), rest.as_str())
}

/// What a finished `run` of `op` on the node called `label` gives the frame
/// that installs it.
fn landed(op: &'static dyn DynOp, run: DynRun, label: &str) -> Finished {
    let version_label = run.text.label.with_name(label);
    let text = format!("{version_label}: {}", run.text.outcome);
    let (next, version_label) = match run.outputs.into_iter().next() {
        // The output holds no pending edit, and nothing else holds it, so its
        // base comes out without a copy.
        Some(OutputValue::Reconstruction(ReconstructionOutput::Next {
            reconstruction,
            map,
        })) => {
            let base = Arc::unwrap_or_clone(reconstruction).base;
            (Some((Arc::unwrap_or_clone(base), map)), version_label)
        }
        _ => (None, text.clone()),
    };
    Finished::RanOp(Box::new(RanOp {
        next,
        version_label,
        text,
        run: OpRun::new(op, run.values),
    }))
}

impl AppState {
    /// Start `op` on `id` on a worker thread, and answer with the task's id.
    ///
    /// **Nothing is logged here** but a refusal to begin: the entry is the
    /// outcome's, written by [`AppState::poll_background_tasks`] on the frame
    /// the answer lands, which also moves the selection, the bench's origins
    /// and the point ids through the op's map. Every run that finishes makes a
    /// version, also one that changed nothing, whose version shares the
    /// reconstruction of the one before it.
    ///
    /// # Errors
    ///
    /// The refusal, in the words that grey the menu entry.
    pub(crate) fn start_op(&mut self, id: ReconId, op: &ConfiguredOp) -> Result<u64, String> {
        let started = self
            .op_job(id, op)
            .and_then(|(operation, job)| self.start_background_task(operation, id, job));
        if let Err(message) = &started {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        started
    }

    /// The run of `op` on `id`, and the operation it runs as.
    ///
    /// The job owns what it reads: a clone of the value at the cursor, whose
    /// `base` is the `Arc` the node goes on drawing, the settings, and where
    /// the photographs the run reads are to come from
    /// ([`ViewSources`](super::ViewSources)). It prepares on the worker what
    /// the op says a run at these settings reads ([`DynOp::run_reads`]).
    pub(crate) fn op_job(
        &self,
        id: ReconId,
        op: &ConfiguredOp,
    ) -> Result<(Operation, Job), String> {
        let node = self.node(id).ok_or(NOT_LOADED)?;
        let label = node.label.clone();
        let operation = operation_of(op.op)?;
        let refused =
            move |label: &str, why: String| format!("{} of {label} refused: {why}", operation.name);
        if let Some(why) = op_refusal(node, self.busy_refusal(id).as_deref(), op) {
            return Err(refused(&label, why));
        }
        let reads = op.op.run_reads(&op.params);
        let reads = reads.map_err(|error| refused(&label, sentence(&error)))?;
        let photographs = reads.photographs.map(|scope| {
            let images = scope.images(node.history.current());
            self.view_sources_for(id, &images)
        });
        let photographs = photographs
            .transpose()
            .map_err(|why| refused(&label, why))?;
        let input = input_of(node);
        let op = op.clone();
        let job: Job = Box::new(move |progress| {
            // The decode counts its images to the end of the range it is
            // handed, so it gets a share of the bar and the run the rest,
            // which is where the time of a run over every point goes.
            let share = if photographs.is_some() { 1.0 } else { 0.0 };
            let [p_decode, p_run] = progress.split([share, 9.0]);
            let decoded = match photographs.map(|sources| sources.decode(&p_decode)) {
                Some(Err(_)) if progress.is_cancelled() => return Finished::Cancelled,
                Some(Err(why)) => return Finished::Failed(refused(&label, why)),
                Some(Ok(decoded)) => Some(decoded),
                None => None,
            };
            let images = decoded.as_ref().map(|decoded| decoded.views());
            let pool = RegionPool::for_kernel_call();
            // Each resource the job prepares goes into the context here, and a
            // run that reads another one was refused by `unprepared`.
            let mut context = OpContext::new();
            if let Some(images) = &images {
                let pool = &pool;
                context = context.with_photographs(Photographs { images, pool });
            }
            let ran = op.op.run(&[input], &op.params, &context, &p_run);
            if images.is_some() {
                super::note_region_reads(&p_run, &pool);
            }
            match ran {
                Ok(run) => landed(op.op, run, &label),
                Err(OpError::Cancelled) => Finished::Cancelled,
                Err(error) => Finished::Failed(refused(&label, sentence(&error))),
            }
        });
        Ok((operation, job))
    }
}
