// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Refine All Normals as an op: a member of the [`TrackNormal`] family,
//! chosen by its params, run on each finite point of a reconstruction and
//! committed.

use std::sync::Arc;

use sfmtool_core::bench::{refine_normals_by, RefineNormalsReport};
use sfmtool_core::EditedReconstruction;
use sfmtool_params::{OpChoice, Params};
use sfmtool_progress::Progress;

use crate::error::OpError;
use crate::normal::TrackNormalFamily;
use crate::object::{ObjectType, ObjectValue};
use crate::op::{Op, OpContext, OpMeta};
use crate::port::{check_count, take, Port, PortRole, Ports};
#[cfg(doc)]
use crate::TrackNormal;

/// The params of Refine All Normals.
#[derive(Debug, Clone, PartialEq, Default, Params)]
pub struct RefineAllNormalsOptions {
    /// The normal step each point gets, with its settings.
    pub normal: OpChoice<TrackNormalFamily>,
    /// The points to refine, by index; `None` refines every finite point.
    #[param(advanced)]
    pub point_indexes: Option<Vec<u32>>,
}

/// One reconstruction, as Refine All Normals reads it, or writes its next
/// version.
#[derive(Debug, Clone)]
pub struct ReconstructionPorts {
    /// The reconstruction.
    pub reconstruction: Arc<EditedReconstruction>,
}

impl Ports for ReconstructionPorts {
    const PORTS: &'static [Port] = &[Port {
        name: "reconstruction",
        object_type: ObjectType::Reconstruction,
        doc: "The reconstruction whose normals are refined.",
        role: None,
    }];

    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError> {
        check_count(Self::PORTS, objects)?;
        Ok(Self {
            reconstruction: take(Self::PORTS, objects, 0)?,
        })
    }

    fn into_objects(self) -> Vec<ObjectValue> {
        vec![ObjectValue::from_arc(self.reconstruction)]
    }
}

/// The reconstruction Refine All Normals writes.
#[derive(Debug, Clone)]
pub struct RefinedReconstruction {
    /// The reconstruction with the refined normals, the next version of the
    /// input.
    pub reconstruction: Arc<EditedReconstruction>,
}

impl Ports for RefinedReconstruction {
    const PORTS: &'static [Port] = &[Port {
        name: "reconstruction",
        object_type: ObjectType::Reconstruction,
        doc: "The reconstruction with the refined normals.",
        role: Some(PortRole::Replaces("reconstruction")),
    }];

    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError> {
        check_count(Self::PORTS, objects)?;
        Ok(Self {
            reconstruction: take(Self::PORTS, objects, 0)?,
        })
    }

    fn into_objects(self) -> Vec<ObjectValue> {
        vec![ObjectValue::from_arc(self.reconstruction)]
    }
}

/// Refine All Normals: [`refine_normals_by`] with the member of the
/// [`TrackNormal`] family its params choose.
///
/// A reconstruction with point edits not yet merged is materialised first,
/// and the output is a reconstruction with none.
#[derive(Debug, Clone, Copy, Default)]
pub struct RefineAllNormals;

impl Op for RefineAllNormals {
    const ID: &'static str = "refine_all_normals";
    type Params = RefineAllNormalsOptions;
    type Inputs = ReconstructionPorts;
    type Outputs = RefinedReconstruction;
    type Values = RefineNormalsReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Refine All Normals",
            doc: "Run a normal step on each finite point and commit the turned patch.",
        }
    }

    fn check(_: &ReconstructionPorts, params: &RefineAllNormalsOptions) -> Result<(), OpError> {
        TrackNormalFamily::build(&params.normal)?.check()?;
        Ok(())
    }

    fn run(
        inputs: ReconstructionPorts,
        params: &RefineAllNormalsOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(RefinedReconstruction, RefineNormalsReport), OpError> {
        let step = TrackNormalFamily::build(&params.normal)?;
        let edited = &inputs.reconstruction;
        let materialized;
        let recon = if edited.has_edits() {
            materialized = edited.materialize().0;
            &materialized
        } else {
            &*edited.base
        };
        let (next, report) = refine_normals_by(
            recon,
            ctx.images,
            ctx.pool,
            &*step,
            params.point_indexes.as_deref(),
            progress,
        )?;
        Ok((
            RefinedReconstruction {
                reconstruction: Arc::new(EditedReconstruction::new(Arc::new(next))),
            },
            report,
        ))
    }
}
