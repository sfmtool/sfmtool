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
use crate::object::{ObjectType, ObjectValue, OutputValue};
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

/// What an op did to the one reconstruction it replaces.
#[derive(Debug, Clone)]
pub enum ReconstructionOutput {
    /// The run changed nothing, and the input stands as it was given, its
    /// pending point edits still pending. There is no next version to keep,
    /// and nothing is renumbered: an index the caller holds, and an index in
    /// the run's values, both name the points of the input.
    Unchanged,
    /// The next version of the input.
    Next {
        /// The reconstruction, with no pending point edits.
        reconstruction: Arc<EditedReconstruction>,
        /// Where each point of the input is in it: an index of the input as
        /// it was given, pending point edits included, to an index of
        /// `reconstruction`.
        map: PointMap,
    },
}

impl ReconstructionOutput {
    /// From an index of the input as it was given to the index of the same
    /// point in the reconstruction the run returned, which is also the index
    /// by which the run's values name it. It leads every index to itself where
    /// the run changed nothing, since the input stands; that of a deleted point
    /// too, which names no point there as before.
    pub fn map(&self) -> &PointMap {
        static IDENTITY: PointMap = PointMap::Chain(Vec::new());
        match self {
            ReconstructionOutput::Unchanged => &IDENTITY,
            ReconstructionOutput::Next { map, .. } => map,
        }
    }

    /// `next`, reached from the input's points by `map`.
    pub(crate) fn next(next: SfmrReconstruction, map: PointMap) -> Self {
        ReconstructionOutput::Next {
            reconstruction: Arc::new(EditedReconstruction::new(Arc::new(next))),
            map,
        }
    }
}

impl Outputs for ReconstructionOutput {
    const PORTS: &'static [Port] = &[Port {
        name: "reconstruction",
        object_type: ObjectType::Reconstruction,
        doc: "The next version of the reconstruction, unless the run changed nothing.",
        role: Some(PortRole::Replaces("reconstruction")),
    }];

    fn into_values(self) -> Vec<OutputValue> {
        vec![OutputValue::Reconstruction(self)]
    }
}
