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

use sfmtool_core::bench::FillSurfaceGapsError;
use sfmtool_ops::{
    edits_one_reconstruction, replaced_reconstruction, DynOp, DynRun, ObjectValue, OpContext,
    OpError, Replaced,
};
use sfmtool_params::serde_json::{json, Value};

use crate::action_log::Kind;
use crate::background::{Finished, Job, TaskDescription};
use crate::document::PointMap;
use crate::scene::{ReconId, SceneNode};
use crate::state::{AppState, NOT_LOADED};

mod refusals;
#[cfg(test)]
pub(crate) mod tests;
mod values;

pub(crate) use refusals::OpRefusals;
pub(crate) use values::OpRun;

/// What a finished run gives the frame that installs it as a version.
pub(crate) struct RanOp {
    /// The next value, which becomes the version's base, and the map from the
    /// input's points to its own; `None` for a run that left its input
    /// unchanged.
    pub(crate) next: Option<(sfmtool_core::SfmrReconstruction, PointMap)>,
    /// The version's label, as the Edit History panel lists it: the op's for a
    /// run that changed something, and the whole sentence for one that changed
    /// nothing, so that the row says so.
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
    pub(crate) fn id(&self) -> &'static str {
        self.op.id()
    }
}

/// What a background task that runs `op` is, or why this path takes `op` on no
/// reconstruction, by what the op declares.
pub(crate) fn operation_of(op: &dyn DynOp) -> Result<TaskDescription, &'static str> {
    if !edits_one_reconstruction(op) {
        return Err("The operation does not run on one reconstruction.");
    }
    TaskDescription::of_op(op)
}

/// Why `op` cannot run on `node`, or `None` when it can.
///
/// `busy` is [`AppState::edit_refusal`]'s answer for the node, a busy node or an
/// open camera model proposal. It comes first, since it is the reason that is
/// still true a moment later. The rest are the op's own
/// refusals ([`DynOp::check`]) asked before the gesture. Whether each
/// photograph can be read is not asked here, since it reads files and the menu
/// asks this every frame it is open; the job refuses it on the worker. A node
/// with no SIFT index is no refusal either: the run builds it, and where it
/// cannot, the op is told and decides what a run without one does.
///
/// The op checks once for a reconstruction and settings, and the node keeps
/// the answer ([`OpRefusals`]). The reasons before it are asked every time,
/// since `busy` changes while the reconstruction does not.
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
    node.op_refusals.ask(node, op)
}

/// The value at `node`'s cursor, as the op's input.
fn input_of(node: &SceneNode) -> ObjectValue {
    ObjectValue::new(node.history.current().clone())
}

/// `error` as a sentence.
pub(crate) fn sentence(error: &impl std::fmt::Display) -> String {
    let text = error.to_string();
    let mut rest = text.chars();
    let first = rest.next().map(|c| c.to_uppercase().to_string());
    format!("{}{}.", first.unwrap_or_default(), rest.as_str())
}

/// Why the op refused, or failed on, the reconstruction called `label`, as a
/// sentence: `error`'s own, with `label` in the place of "the reconstruction"
/// where the error is about what that reconstruction holds, and the entry of the
/// Scene tree that gives it what it lacks where there is one.
fn sentence_about(error: &OpError, label: &str) -> String {
    let instead = match error {
        OpError::FillSurfaceGaps(FillSurfaceGapsError::NoKeypoints) => Some(
            "This reconstruction's observations are .sift feature indexes with no inline \
             keypoints, and a fill-in is written with a keypoint per observation. Convert to \
             Embedded Patches first.",
        ),
        OpError::FillSurfaceGaps(FillSurfaceGapsError::NoPatchFrames) => Some(
            "This reconstruction's points carry no patch frame, so there is no patch to fill \
             between.",
        ),
        OpError::FillSurfaceGaps(FillSurfaceGapsError::NoPatchSurfaces) => Some(
            "This reconstruction holds no patch surfaces. Convert to Patch Surfaces, then run \
             Refine All Normals \u{25b8} Masked Plane, which measures them.",
        ),
        _ => None,
    };
    if let Some(sentence) = instead {
        return sentence.to_string();
    }
    let text = match error.with_name(label) {
        Some(text) => format!("{text}."),
        None => sentence(error),
    };
    match error {
        OpError::NoFramesForPatchSurfaces => {
            format!("{text} Convert it with Convert to Embedded Patches first.")
        }
        _ => text,
    }
}

/// What the sentence of a run that changed nothing ends in where the node had
/// pending edits, since its version is then another reconstruction.
const MERGED: &str = "; pending edits merged";

/// What a finished `run` of `op` on the node called `label` gives the frame
/// that installs it.
///
/// # Errors
///
/// [`OpError::UnexpectedOutput`] for a run that gave anything but the next
/// version of the node's reconstruction, or that it is unchanged.
fn landed(op: &'static dyn DynOp, run: DynRun, label: &str) -> Result<Finished, OpError> {
    let mut text = run.text.sentence(label);
    let output = replaced_reconstruction(op, run.outputs)?;
    let changed_nothing = output.changed_nothing();
    let next = match output {
        // The output holds no pending edit, and nothing else holds it, so its
        // base comes out without a copy.
        Replaced::Next { object, maps, .. } => {
            if changed_nothing {
                text.push_str(MERGED);
            }
            let base = Arc::unwrap_or_clone(object).base;
            Some((Arc::unwrap_or_clone(base), maps.points))
        }
        Replaced::Unchanged => None,
    };
    let version_label = if changed_nothing {
        text.clone()
    } else {
        run.text.label.with_name(label)
    };
    Ok(Finished::RanOp(Box::new(RanOp {
        next,
        version_label,
        text,
        run: OpRun::new(op, run.values),
    })))
}

impl AppState {
    /// Start `op` on `id` on a worker thread, and answer with the task's id.
    ///
    /// **Nothing is logged here** but a refusal to begin: the entry is the
    /// outcome's, written by [`AppState::poll_background_tasks`] on the frame
    /// the answer lands, which also moves the selection, the bench's origins
    /// and the point ids through the op's map. Every run that finishes makes a
    /// version, also one that changed nothing. That version is the
    /// reconstruction with its pending edits merged, or, where there are none,
    /// shares the reconstruction of the one before it.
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

    /// The run of `op` on `id`, and what the task that runs it is.
    ///
    /// The job owns what it reads: a clone of the value at the cursor, whose
    /// `base` is the `Arc` the node goes on drawing, the settings, and the cache
    /// of its workspace, through which every op reads its photographs and the SIFT
    /// index inside its run, with the bar and the phases its own. So no photograph
    /// and no file of the index is read on the GUI thread, and a run that waited
    /// behind a build of the index finds it.
    pub(crate) fn op_job(
        &self,
        id: ReconId,
        op: &ConfiguredOp,
    ) -> Result<(TaskDescription, Job), String> {
        let node = self.node(id).ok_or(NOT_LOADED)?;
        let label = node.label.clone();
        let operation = operation_of(op.op)?;
        let refused =
            move |label: &str, why: String| format!("{} of {label} refused: {why}", operation.name);
        if let Some(why) = op_refusal(node, self.edit_refusal(id).as_deref(), op) {
            return Err(refused(&label, why));
        }
        let cache = self.workspace_cache(&node.history.current().base.workspace_dir);
        let input = input_of(node);
        let op = op.clone();
        let job: Job = Box::new(move |progress| {
            let context = OpContext::new(&cache);
            let run = op.op.run(&[input], &op.params, &context, progress);
            match run.and_then(|run| landed(op.op, run, &label)) {
                Ok(finished) => finished,
                Err(OpError::Cancelled) => Finished::Cancelled,
                // In the sentence a photograph that an edit's own job reads gets.
                Err(OpError::WorkspaceCache(error)) => {
                    Finished::Failed(refused(&label, super::refusal_sentence(error)))
                }
                Err(error) => Finished::Failed(refused(&label, sentence_about(&error, &label))),
            }
        });
        Ok((operation, job))
    }
}
