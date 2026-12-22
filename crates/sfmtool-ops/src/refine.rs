// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Refine All Normals as an op: a member of the [`TrackNormal`] family,
//! chosen by its params, run on each finite point of a reconstruction and
//! committed.

use std::sync::Arc;

use sfmtool_core::bench::{refine_normals_by, NormalError, RefineNormalsReport, TrackNormal};
use sfmtool_core::EditedReconstruction;
use sfmtool_params::{OpChoice, ParamPath, Params, ParamsError, ParamsErrorKind};
use sfmtool_progress::Progress;

use crate::error::OpError;
use crate::normal::TrackNormalFamily;
use crate::object::{ObjectType, ObjectValue};
use crate::op::{Op, OpContext, OpMeta};
use crate::port::{check_count, take, Port, PortRole, Ports};

/// The params of Refine All Normals.
#[derive(Debug, Clone, PartialEq, Default, Params)]
pub struct RefineAllNormalsOptions {
    /// The normal step each point gets, with its settings.
    pub normal: OpChoice<TrackNormalFamily>,
    /// The points to refine, by their index in the input as it is given,
    /// pending point edits included; `None` refines every finite point. An
    /// index that names no point of the input, one deleted or replaced or
    /// past the last, is refused. The report numbers the points of the
    /// output, which differ where the input has pending edits.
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
/// and the output is a reconstruction with none. So there are two numberings
/// of the points: [`RefineAllNormalsOptions::point_indexes`] are indexes into
/// the input as it is given, and the report's
/// [`index`](sfmtool_core::bench::RefinedNormal::index) is the point's index
/// in the output. They are the same for an input with no pending edits.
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
            doc: "Run a normal step on each finite point and commit the turned patch. \
                  `point_indexes` number the input's points; the report's `index` \
                  numbers the output's, which differ where the input has pending \
                  point edits.",
            good_for: "",
        }
    }

    fn check(
        inputs: &ReconstructionPorts,
        params: &RefineAllNormalsOptions,
    ) -> Result<(), OpError> {
        let step = TrackNormalFamily::build(&params.normal)?;
        check_normal_for_run(&*step).map_err(|e| match e {
            OpError::Params(e) => {
                OpError::Params(e.under(&ParamPath::root().key("normal").key("params")))
            }
            e => e,
        })?;
        check_point_indexes(&inputs.reconstruction, params)
    }

    fn run(
        inputs: ReconstructionPorts,
        params: &RefineAllNormalsOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(RefinedReconstruction, RefineNormalsReport), OpError> {
        let step = TrackNormalFamily::build(&params.normal)?;
        let edited = &inputs.reconstruction;
        check_point_indexes(edited, params)?;
        let materialized;
        let mut point_indexes = params.point_indexes.clone();
        let recon = if edited.has_edits() {
            let (merged, rows) = edited.materialize();
            // Every index names a live point, and each of those has a row.
            if let Some(indexes) = &mut point_indexes {
                for (k, index) in indexes.iter_mut().enumerate() {
                    *index = rows
                        .forward(*index)
                        .ok_or_else(|| no_such_point(k, *index))?;
                }
            }
            materialized = merged;
            &materialized
        } else {
            &*edited.base
        };
        let (next, report) = refine_normals_by(
            recon,
            ctx.images,
            ctx.pool,
            &*step,
            point_indexes.as_deref(),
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

/// Whether a run over many points takes the settings of `step`: the step's own
/// check, with a setting that only one track's step reads refused at its path.
///
/// # Errors
///
/// [`OpError::Params`], as [`ParamsErrorKind::NotRead`], for a setting the run
/// does not read, its path within the step's params; [`OpError::Normal`] for
/// any other refusal.
pub fn check_normal_for_run(step: &dyn TrackNormal) -> Result<(), OpError> {
    step.check_for_run().map_err(|e| match e {
        NormalError::NotReadInARun { setting, reason } => OpError::Params(ParamsError::new(
            ParamPath::root().key(setting),
            ParamsErrorKind::NotRead {
                reason: reason.to_owned(),
            },
        )),
        e => e.into(),
    })
}

/// Refuses a `point_indexes` entry that names no live point of `edited`.
fn check_point_indexes(
    edited: &EditedReconstruction,
    params: &RefineAllNormalsOptions,
) -> Result<(), OpError> {
    let indexes = params.point_indexes.as_deref().unwrap_or_default();
    match indexes.iter().position(|&i| edited.point(i).is_none()) {
        Some(k) => Err(no_such_point(k, indexes[k])),
        None => Ok(()),
    }
}

/// The refusal of `point_indexes[k]`, which holds `point`.
fn no_such_point(k: usize, point: u32) -> OpError {
    OpError::NoSuchPoint {
        path: ParamPath::root().key("point_indexes").index(k),
        port: ReconstructionPorts::PORTS[0].name,
        point,
    }
}
