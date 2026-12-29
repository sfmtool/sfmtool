// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The ports of an op that reads one reconstruction and writes its next
//! version.

use std::sync::Arc;

use sfmtool_core::reconstruction::PointMap;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_progress::Progress;

use crate::dyn_op::DynOp;
use crate::error::OpError;
use crate::object::{ObjectType, ObjectValue};
use crate::output::{IndexMaps, OutputValue, Replaced};
use crate::port::{check_count, take, Inputs, Outputs, Port, PortRole};

/// The one reconstruction an op reads.
#[derive(Debug, Clone)]
pub struct ReconstructionInput {
    /// The reconstruction, with any pending point edits.
    pub reconstruction: Arc<EditedReconstruction>,
}

impl Inputs for ReconstructionInput {
    const PORTS: &'static [Port] = &[Port {
        name: "reconstruction",
        object_type: ObjectType::Reconstruction,
        doc: "The reconstruction the operation runs on.",
        role: None,
    }];

    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError> {
        check_count(Self::PORTS, objects)?;
        Ok(Self {
            reconstruction: take(Self::PORTS, objects, 0)?,
        })
    }
}

impl ReconstructionInput {
    /// The input with its pending point edits merged, and the map from the
    /// input's points to that value's.
    pub(crate) fn merged(&self, progress: &Progress<'_>) -> (Arc<SfmrReconstruction>, PointMap) {
        if !self.reconstruction.has_edits() {
            let base = Arc::clone(&self.reconstruction.base);
            return (base, PointMap::Chain(Vec::new()));
        }
        let _phase = progress.phase("materialise");
        let (merged, rows) = self.reconstruction.materialize();
        (Arc::new(merged), PointMap::Rows(rows))
    }

    /// What a run that found nothing to change gives, from what
    /// [`Self::merged`] gave it: the merged value as the next version where the
    /// input has pending edits, and otherwise that the input is unchanged. So
    /// the reconstruction a caller holds after the run has no pending edits,
    /// and the points of the run's values are that reconstruction's either way.
    pub(crate) fn nothing_changed(
        &self,
        merged: Arc<SfmrReconstruction>,
        points: PointMap,
    ) -> Replaced<EditedReconstruction> {
        if !self.reconstruction.has_edits() {
            return Replaced::Unchanged;
        }
        Replaced::Next {
            object: Arc::new(EditedReconstruction::new(merged)),
            maps: ReconstructionMaps { points },
            only_merged: true,
        }
    }
}

/// Refuses the `outputs` of a run of `op` where one of them leaves the caller
/// with a reconstruction that has pending edits: a next version that has some, or
/// "unchanged" of an input that has some. `outputs` has one per port of
/// [`DynOp::outputs`], and `inputs` one per port of [`DynOp::inputs`].
///
/// # Errors
///
/// [`OpError::UnexpectedOutput`], a fault of the op.
pub(crate) fn refuse_pending_edits(
    op: &dyn DynOp,
    inputs: &[ObjectValue],
    outputs: &[OutputValue],
) -> Result<(), OpError> {
    for (port, output) in op.outputs().iter().zip(outputs) {
        let left = match (output, port.role) {
            (OutputValue::Next { object, .. }, _) => Some(object),
            (OutputValue::Unchanged, Some(PortRole::Replaces(name))) => {
                let at = op.inputs().iter().position(|input| input.name == name);
                at.and_then(|at| inputs.get(at))
            }
            _ => None,
        };
        let left = left.and_then(|object| object.get::<EditedReconstruction>());
        if left.is_some_and(EditedReconstruction::has_edits) {
            return Err(OpError::UnexpectedOutput {
                op: op.id(),
                port: port.name,
                got: "a reconstruction with pending edits".to_string(),
            });
        }
    }
    Ok(())
}

/// Whether `op` reads one reconstruction and writes its next version, which is
/// what a caller that holds one reconstruction can run. The op may read
/// photographs besides, through the cache in its context.
pub fn edits_one_reconstruction(op: &dyn DynOp) -> bool {
    let is_reconstruction = |port: &Port| port.object_type == ObjectType::Reconstruction;
    matches!(
        (op.inputs(), op.outputs()),
        ([input], [output])
            if is_reconstruction(input)
                && is_reconstruction(output)
                && output.role == Some(PortRole::Replaces(input.name))
    )
}

/// What a run of `op`, an op that [`edits_one_reconstruction`], did to its
/// reconstruction, from the `outputs` of its [`DynRun`](crate::DynRun). The
/// object is not copied, and the answer holds the one handle to it that
/// `outputs` held.
///
/// # Errors
///
/// [`OpError::UnexpectedOutput`] naming the op and the port for anything but
/// one output that is a next reconstruction with the map of its points, or
/// unchanged; and for an op that does not edit one reconstruction.
pub fn replaced_reconstruction(
    op: &dyn DynOp,
    outputs: Vec<OutputValue>,
) -> Result<Replaced<EditedReconstruction>, OpError> {
    let edits = edits_one_reconstruction(op);
    let mut outputs = outputs.into_iter();
    let got = match (outputs.next(), outputs.next()) {
        (None, _) => "nothing".to_string(),
        (Some(_), Some(_)) => "more than one output".to_string(),
        (Some(OutputValue::Unchanged), None) if edits => return Ok(Replaced::Unchanged),
        (Some(OutputValue::Unchanged), None) => "\"unchanged\"".to_string(),
        (Some(OutputValue::New(objects)), None) => format!("{} new object(s)", objects.len()),
        (
            Some(OutputValue::Next {
                object,
                maps,
                only_merged,
            }),
            None,
        ) => {
            let object_type = object.object_type();
            match (object.get_arc(), maps.into_points()) {
                (Some(object), Some(points)) if edits => {
                    let maps = ReconstructionMaps { points };
                    return Ok(Replaced::Next {
                        object,
                        maps,
                        only_merged,
                    });
                }
                (Some(_), None) => format!("a next {object_type} without the map of its points"),
                _ => format!("a next {object_type}"),
            }
        }
    };
    Err(OpError::UnexpectedOutput {
        op: op.id(),
        port: (op.outputs().first()).map_or(OUTPUT.name, |port| port.name),
        got,
    })
}

/// Where the elements of a reconstruction are in its next version. The points
/// are the one sort of element that has a map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconstructionMaps {
    /// Where each point of the input is: an index of the input as it was
    /// given, pending point edits included, to an index of the next version.
    pub points: PointMap,
}

impl From<ReconstructionMaps> for IndexMaps {
    fn from(maps: ReconstructionMaps) -> Self {
        let ReconstructionMaps { points } = maps;
        IndexMaps::of_points(points)
    }
}

impl Replaced<EditedReconstruction> {
    /// From an index of the input as it was given to the index of the same
    /// element in the reconstruction the run returned, which is also the index
    /// by which the run's values name it. The maps lead every index to itself
    /// for [`Replaced::Unchanged`], since the input stands and has no pending
    /// edits.
    pub fn maps(&self) -> &ReconstructionMaps {
        static IDENTITY: ReconstructionMaps = ReconstructionMaps {
            points: PointMap::Chain(Vec::new()),
        };
        match self {
            Replaced::Unchanged => &IDENTITY,
            Replaced::Next { maps, .. } => maps,
        }
    }

    /// `next`, which has no pending point edits, reached from the input's
    /// points by `points`.
    pub(crate) fn next(next: impl Into<Arc<SfmrReconstruction>>, points: PointMap) -> Self {
        Replaced::Next {
            object: Arc::new(EditedReconstruction::new(next.into())),
            maps: ReconstructionMaps { points },
            only_merged: false,
        }
    }
}

/// The output port of an op that writes the next version of its one
/// reconstruction.
const OUTPUT: Port = Port {
    name: "reconstruction",
    object_type: ObjectType::Reconstruction,
    doc: "The next version of the reconstruction, with no pending edits. A run that changes \
          nothing gives the input with its pending edits merged, or says that the input is \
          unchanged where it has none.",
    role: Some(PortRole::Replaces("reconstruction")),
};

impl Outputs for Replaced<EditedReconstruction> {
    const PORTS: &'static [Port] = &[OUTPUT];

    fn into_values(self) -> Vec<OutputValue> {
        vec![self.into()]
    }
}
