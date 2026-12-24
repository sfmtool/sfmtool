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

use sfmtool_ops::{
    edits_one_reconstruction, DynOp, DynRun, ObjectValue, OpContext, OpError, OpReads, OutputValue,
    ReconstructionOutput,
};
use sfmtool_params::serde_json::{json, Value};

use crate::action_log::Kind;
use crate::background::{Finished, Job, Operation};
use crate::scene::{ReconId, SceneNode};
use crate::state::{AppState, NOT_LOADED};

#[cfg(test)]
mod tests;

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
    if op.reads() != OpReads::NONE {
        return Err("The operation reads photographs, which the viewer does not give it yet.");
    }
    Operation::of_op(op.id()).ok_or("The viewer has no queue for the operation.")
}

/// Why `op` cannot run on `node`, or `None` when it can.
///
/// `busy` comes first, since an operation already running on the node is the
/// reason that is still true a moment later. The rest are the op's own
/// refusals ([`DynOp::check`]) asked before the gesture.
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
    checked.err().map(|error| sentence(&error))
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

/// What a finished `run` on the node called `label` gives the frame that
/// installs it.
fn landed(run: DynRun, label: &str) -> Finished {
    let version_label = run.text.label.with_name(label);
    let text = format!("{version_label}: {}", run.text.outcome);
    match run.outputs.into_iter().next() {
        // The output holds no pending edit, and nothing else holds it, so its
        // base comes out without a copy.
        Some(OutputValue::Reconstruction(ReconstructionOutput::Next {
            reconstruction,
            map,
        })) => Finished::Produced {
            value: Arc::unwrap_or_clone(Arc::unwrap_or_clone(reconstruction).base),
            map,
            version_label,
            text,
        },
        // A version for a run that changed nothing would be a row in the
        // history nobody can tell from one that changed the value.
        _ => Finished::NoChange(text),
    }
}

impl AppState {
    /// Start `op` on `id` on a worker thread, and answer with the task's id.
    ///
    /// **Nothing is logged here** but a refusal to begin: the entry is the
    /// outcome's, written by [`AppState::poll_background_tasks`] on the frame
    /// the answer lands, which also moves the selection, the bench's origins
    /// and the point ids through the op's map.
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
    /// `base` is the `Arc` the node goes on drawing, and the settings.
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
        let input = input_of(node);
        let op = op.clone();
        let job: Job = Box::new(move |progress| {
            // What the op declares in `DynOp::reads` is prepared here, on the
            // worker, and put in the context. `operation_of` refuses an op
            // that reads more than its ports, so there is nothing to prepare.
            let context = OpContext::new();
            match op.op.run(&[input], &op.params, &context, progress) {
                Ok(run) => landed(run, &label),
                Err(OpError::Cancelled) => Finished::Cancelled,
                Err(error) => Finished::Failed(refused(&label, sentence(&error))),
            }
        });
        Ok((operation, job))
    }
}
