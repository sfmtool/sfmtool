// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Refine All Normals as an op: a member of the
//! [`TrackNormal`](crate::TrackNormal) family, chosen by its params, run on
//! each finite point of a reconstruction and committed.

use sfmtool_core::bench::{refine_normals_by, refine_normals_preconditions, RefineNormalsReport};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::EditedReconstruction;
use sfmtool_params::{OpChoice, ParamPath, Params};
use sfmtool_progress::Progress;

use crate::context::{OpContext, PhotographScope};
use crate::error::OpError;
use crate::normal::{noun, TrackNormalFamily};
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::photographs::{note_region_reads, read_views};
use crate::port::Inputs;
use crate::reconstruction::{of_the_input, ReconstructionInput};
use crate::text::{OpText, VersionLabel};

mod outcome;

/// The params of Refine All Normals.
#[derive(Debug, Clone, PartialEq, Default, Params)]
pub struct RefineAllNormalsOptions {
    /// The normal step each point gets, with its settings.
    pub normal: OpChoice<TrackNormalFamily>,
    /// The points to refine, by their index in the input as it is given,
    /// pending point edits included. When unset, every finite point. An
    /// index that names no point of the input, one deleted or replaced or
    /// past the last, is refused. The report numbers the points of the
    /// reconstruction the run returns, whose indexes can differ where the
    /// input has pending edits.
    #[param(advanced)]
    pub point_indexes: Option<Vec<u32>>,
}

/// Refine All Normals: [`refine_normals_by`] with the member of the
/// [`TrackNormal`](crate::TrackNormal) family its params choose.
///
/// A reconstruction with point edits not yet merged is materialised first,
/// and the output is a reconstruction with none. So there are two numberings
/// of the points: [`RefineAllNormalsOptions::point_indexes`] are indexes into
/// the input as it is given, and the report's
/// [`points`](RefineNormalsReport::points) go by the indexes of the output.
/// They are the same for an input with no pending edits.
///
/// A run that wrote no point leaves the input unchanged
/// ([`Replaced::Unchanged`]), and its report goes by the indexes of
/// the input as it was given. A point is written where its normal turned away
/// from the stored one, and also where the step discarded the measured patch
/// surface the point held, so a run that turned no normal and discarded a
/// surface writes a next version.
///
/// The run loads the photographs of the images that some point of the input
/// observes, from the cache of its context and before the first point's step, so
/// one that cannot be read fails the run with none of that work done. The images
/// do not depend on `point_indexes`: the masked-plane normal's colour test needs
/// the photograph of every image a point observes.
#[derive(Debug, Clone, Copy, Default)]
pub struct RefineAllNormals;

impl Op for RefineAllNormals {
    const ID: &'static str = "refine_all_normals";
    type Params = RefineAllNormalsOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = RefineNormalsReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Refine All Normals",
            task_name: "Refine all normals",
            doc: "Run a normal step on each finite point and commit the turned patch. A \
                  run that turns no normal and discards no measured patch surface \
                  leaves the reconstruction unchanged. \
                  `point_indexes` number the points of the reconstruction the run is given.",
            good_for: "",
            // The read of the photographs polls the flag between them, and
            // `refine_normals_by` in front of each stage and of each point's
            // step and inside the step.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(params: &RefineAllNormalsOptions) -> Result<(), OpError> {
        Ok(TrackNormalFamily::build(&params.normal)?.check()?)
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        params: &RefineAllNormalsOptions,
    ) -> Result<(), OpError> {
        let step = TrackNormalFamily::build(&params.normal)?;
        refine_normals_preconditions(&inputs.reconstruction, &*step)?;
        check_point_indexes(&inputs.reconstruction, params)
    }

    fn run(
        inputs: ReconstructionInput,
        params: &RefineAllNormalsOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, RefineNormalsReport), OpError> {
        <Self as Op>::check(&inputs, params)?;
        let step = TrackNormalFamily::build(&params.normal)?;
        progress.check_cancel()?;
        let [p_read, p_refine] = progress.split(READ_AND_REFINE);
        let edited = &inputs.reconstruction;
        let images = PhotographScope::Observed.images(edited);
        let read = read_views(ctx, &edited.base, &images, &p_read)?;
        progress.check_cancel()?;
        let (recon, map) = inputs.merged(&p_refine);
        // Every index names a live point, and each of those has a row.
        let point_indexes: Option<Vec<u32>> = (params.point_indexes.as_ref())
            .map(|indexes| {
                let rows = indexes.iter().enumerate();
                rows.map(|(k, &index)| map.forward(index).ok_or_else(|| no_such_point(k, index)))
                    .collect()
            })
            .transpose()?;
        let pool = RegionPool::for_kernel_call();
        let refined = refine_normals_by(
            &recon,
            &read.views(),
            &pool,
            &*step,
            point_indexes.as_deref(),
            &p_refine,
        );
        note_region_reads(&pool, &p_refine);
        let (next, mut report) = refined?;
        // A run that wrote no point has no version to make: a normal that a
        // step turned back to what the point stores counts as none.
        let output = if report.changed() {
            Replaced::next(next, map)
        } else {
            report.points = of_the_input(report.points, &map);
            Replaced::Unchanged
        };
        Ok((output, report))
    }

    fn text(params: &RefineAllNormalsOptions, report: &RefineNormalsReport) -> OpText {
        let id = params.normal.op();
        let title = crate::registry::op(id).map_or(id, |op| op.meta().title);
        OpText {
            label: VersionLabel::around(
                "Refined the normals of",
                format!("with the {}", noun(title)),
            ),
            outcome: outcome::outcome(report),
            sentence: None,
        }
    }
}

/// How a run's progress is divided between reading the photographs and the
/// refinement, as weights for [`Progress::split`]. The refinement runs a step on
/// every point, which is where most of the time goes.
const READ_AND_REFINE: [f32; 2] = [1.0, 9.0];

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
        port: ReconstructionInput::PORTS[0].name,
        point,
    }
}
