// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The ports of an op that reads one reconstruction and writes its next
//! version.

use std::sync::Arc;

use sfmtool_core::reconstruction::PointMap;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_params::PerPoint;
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
}

/// `values`, which a run that changed nothing measured on its input with the
/// pending point edits merged, under the indexes of the input as it was given.
/// `map` is the one [`ReconstructionInput::merged`] gave.
pub(crate) fn of_the_input<T>(values: PerPoint<T>, map: &PointMap) -> PerPoint<T> {
    values.renumbered(|merged| map.inverse(merged))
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
        (Some(OutputValue::Next { object, maps }), None) => {
            let object_type = object.object_type();
            match (object.get_arc(), maps.into_points()) {
                (Some(object), Some(points)) if edits => {
                    let maps = ReconstructionMaps { points };
                    return Ok(Replaced::Next { object, maps });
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
    /// where the run changed nothing, since the input stands, its pending point
    /// edits still pending; that of a deleted point too, which names no point
    /// there as before.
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
    pub(crate) fn next(next: SfmrReconstruction, points: PointMap) -> Self {
        Replaced::Next {
            object: Arc::new(EditedReconstruction::new(Arc::new(next))),
            maps: ReconstructionMaps { points },
        }
    }
}

/// The output port of an op that writes the next version of its one
/// reconstruction.
const OUTPUT: Port = Port {
    name: "reconstruction",
    object_type: ObjectType::Reconstruction,
    doc: "The next version of the reconstruction, unless the run changed nothing.",
    role: Some(PortRole::Replaces("reconstruction")),
};

impl Outputs for Replaced<EditedReconstruction> {
    const PORTS: &'static [Port] = &[OUTPUT];

    fn into_values(self) -> Vec<OutputValue> {
        vec![self.into()]
    }
}
