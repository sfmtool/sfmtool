// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a background task is, from either of the two things a task runs: an op
//! of `sfmtool-ops`, by what the op declares, or an [`Operation`], a constant
//! for work that is not an op yet.
//!
//! The queues, the Background Tasks panel, the node lock and a cancel read a
//! task's [`TaskDescription`] and nothing else about what it runs
//! (`specs/gui/background-tasks.md` § "Two queues").

use sfmtool_ops::{CostClass, DynOp, ObjectType, Port, PortRole};

use super::{Operation, QueueRule};
use crate::action_log::Kind;

/// What a background task is called and what is claimed about it.
///
/// Whether the task is quiet is not here: that depends on who started the run,
/// not on what it runs ([`AppState::start_quiet_task`](crate::state::AppState::start_quiet_task)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TaskDescription {
    /// What the panel, the refusals and the Action Log call it.
    pub(crate) name: &'static str,
    /// Whether asking it to stop does anything.
    pub(crate) cancellable: bool,
    /// The kind the Action Log row it ends with carries.
    pub(crate) kind: Kind,
    /// Which queue it runs from.
    pub(crate) queue: QueueRule,
    /// Whether it locks its node from the moment it is queued until it lands.
    pub(crate) locks: bool,
}

impl TaskDescription {
    /// The description of a task that runs `op`: its name, its queue and whether
    /// it can be cancelled as the op's [`OpMeta`](sfmtool_ops::OpMeta) declares
    /// them, and its kind and lock by [`kind_and_lock`] of the op's output ports.
    ///
    /// # Errors
    ///
    /// The sentence that says why there is none, for an op whose output ports
    /// give no kind.
    pub(crate) fn of_op(op: &dyn DynOp) -> Result<Self, &'static str> {
        let meta = op.meta();
        let (kind, locks) = kind_and_lock(op.outputs())
            .ok_or("The operation writes no object, so the viewer has no kind of row for it.")?;
        Ok(Self {
            name: meta.task_name,
            cancellable: meta.cancellable,
            kind,
            queue: meta.cost.into(),
            locks,
        })
    }
}

impl From<Operation> for TaskDescription {
    fn from(operation: Operation) -> Self {
        let Operation {
            name,
            cancellable,
            kind,
            queue,
            locks,
        } = operation;
        Self {
            name,
            cancellable,
            kind,
            queue,
            locks,
        }
    }
}

impl From<CostClass> for QueueRule {
    fn from(cost: CostClass) -> Self {
        match cost {
            CostClass::Slow => QueueRule::Slow,
            CostClass::Fast => QueueRule::Fast,
            CostClass::SlowToBuildClusterPatches => QueueRule::SlowToBuildClusterPatches,
        }
    }
}

/// The kind of the Action Log row of a run that writes `outputs`, and whether
/// the run locks its node, by the roles of the ports. `None` where no port
/// writes an object: a run that only measures is a `Query` or a `Display`, and
/// the ports do not say which.
///
/// The next version of a reconstruction is an [`Kind::Edit`], a track on the
/// bench, new or a next version, is [`Kind::Bench`], and a new reconstruction is
/// [`Kind::File`]. A run with several outputs has the first of these that one of
/// them gives. A run locks its node where it pushes a version of it: for each
/// next version, and for a new track, which is put on the node's bench.
pub(super) fn kind_and_lock(outputs: &[Port]) -> Option<(Kind, bool)> {
    let kinds: Vec<Kind> = (outputs.iter())
        .filter_map(|port| match (port.object_type, port.role?) {
            (ObjectType::Reconstruction, PortRole::Replaces(_)) => Some(Kind::Edit),
            (ObjectType::Track, PortRole::Replaces(_) | PortRole::New) => Some(Kind::Bench),
            (ObjectType::Reconstruction, PortRole::New) => Some(Kind::File),
        })
        .collect();
    let kind = [Kind::Edit, Kind::Bench, Kind::File]
        .into_iter()
        .find(|kind| kinds.contains(kind))?;
    Some((kind, kind != Kind::File))
}
