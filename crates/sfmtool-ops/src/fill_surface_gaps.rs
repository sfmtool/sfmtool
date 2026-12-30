// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Fill Surface Gaps as an op: a measured patch added between each pair of
//! neighbouring patch surfaces that look like one surface and overlap little.

use sfmtool_core::bench::{
    fill_surface_gaps, fill_surface_gaps_preconditions, FillSurfaceGapsOptions,
    FillSurfaceGapsReport,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::readable::Readable;
use sfmtool_core::reconstruction::PointMap;
use sfmtool_core::EditedReconstruction;
use sfmtool_progress::Progress;

use crate::context::{OpContext, PhotographScope};
use crate::error::OpError;
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::photographs::{note_region_reads, read_views};
use crate::reconstruction::ReconstructionInput;
use crate::text::{counted, reasons, OpText, VersionLabel};

/// Fill Surface Gaps: [`fill_surface_gaps()`] on a reconstruction.
///
/// A reconstruction with point edits not yet merged is materialised first, and
/// the output is a reconstruction with none. Its points are the input's, then the
/// fill-ins, and every index in the report names one of them. A run that writes no
/// fill-in gives the input with its pending edits merged, or leaves it unchanged
/// ([`Replaced::Unchanged`]) where it has none.
///
/// The run loads the photographs of the images that some live point observes from
/// the cache of its context as it starts.
#[derive(Debug, Clone, Copy, Default)]
pub struct FillSurfaceGaps;

impl Op for FillSurfaceGaps {
    const ID: &'static str = "fill_surface_gaps";
    type Params = FillSurfaceGapsOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = FillSurfaceGapsReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Fill Surface Gaps",
            task_name: "Fill surface gaps",
            doc: "Add a patch between each pair of neighbouring measured patch surfaces that \
                  look like one surface and overlap little, measured from the photographs. The \
                  new patches are ordinary points after the points there were, none of which is \
                  moved or removed. Points at infinity are skipped. A run that adds none leaves \
                  the reconstruction unchanged.",
            good_for: "",
            // The read of the photographs polls the flag between them, and
            // `fill_surface_gaps` in front of each stage and of each site and
            // inside the steps that measure one.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(params: &FillSurfaceGapsOptions) -> Result<(), OpError> {
        Ok(params.check()?)
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        _params: &FillSurfaceGapsOptions,
    ) -> Result<(), OpError> {
        Ok(fill_surface_gaps_preconditions(&inputs.reconstruction)?)
    }

    fn run(
        inputs: ReconstructionInput,
        params: &FillSurfaceGapsOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, FillSurfaceGapsReport), OpError> {
        <Self as Op>::check(&inputs, params)?;
        progress.check_cancel()?;
        let [p_read, p_fill] = progress.split(READ_AND_FILL);
        let edited = &inputs.reconstruction;
        let images = PhotographScope::Observed.images(edited);
        let read = read_views(ctx, &edited.base, &images, &p_read)?;
        progress.check_cancel()?;
        let (recon, map) = inputs.merged(&p_fill);
        let pool = RegionPool::for_kernel_call();
        let filled = fill_surface_gaps(&recon, &read.views(), &pool, params, &p_fill);
        note_region_reads(&pool, &p_fill);
        let (next, report) = filled?;
        let output = if report.accepted == 0 {
            inputs.nothing_changed(recon, map)
        } else {
            // Every point of the merged value keeps its index, and the fill-ins
            // follow them.
            let created = (report.fill_ins()).map(|(_, fill_in)| fill_in.point);
            let created = PointMap::Created(created.collect());
            Replaced::next(next, PointMap::Chain(vec![map, created]))
        };
        Ok((output, report))
    }

    fn text(_params: &FillSurfaceGapsOptions, report: &FillSurfaceGapsReport) -> OpText {
        OpText {
            label: VersionLabel::around("Filled the surface gaps of", ""),
            outcome: outcome(report),
            sentence: None,
        }
    }
}

/// How a run's progress is divided between reading the photographs and the
/// fill, as weights for [`Progress::split`]. The fill measures a track per site,
/// which is where most of the time goes.
const READ_AND_FILL: [f32; 2] = [1.0, 9.0];

/// How many fill-ins the outcome names, the ones that agree worst with a
/// neighbour.
const WORST_NAMED: usize = 3;

/// What one run did. It opens with the counts of core's own closing message: the
/// fill-ins written, the sites, the candidate pairs and how many fill-ins agree
/// with both neighbours within the run's bar. After them, each left out where its
/// count is zero: the sites dropped and the pairs refused, by reason, the points
/// that are no neighbour, and the [`WORST_NAMED`] fill-ins that agree worst with a
/// neighbour, by point index; then whether the colour test was not read.
fn outcome(report: &FillSurfaceGapsReport) -> String {
    let mut text = format!(
        "{} written at {} of {}",
        counted(report.accepted, "fill-in", "fill-ins"),
        counted(report.sites.len(), "site", "sites"),
        counted(report.candidate_pairs, "pair", "pairs"),
    );
    if report.accepted > 0 {
        text.push_str(&format!(
            ", {} of them agreeing with both neighbours within {} sigma",
            report.agreeing_with_both,
            Readable(report.noise_bar_sigmas)
        ));
    }
    // A reason in words is its name in the report.
    let words = |(name, count): (&str, usize)| (count, name.replace('_', " "));
    if report.dropped > 0 {
        text.push_str(&format!(
            ", {} dropped ({})",
            counted(report.dropped, "site", "sites"),
            reasons(report.drops.named().map(words))
        ));
    }
    let refused = report.refusals.total();
    if refused > 0 {
        text.push_str(&format!(
            ", {} refused ({})",
            counted(refused, "pair", "pairs"),
            reasons(report.refusals.named().map(words))
        ));
    }
    if report.points_at_infinity > 0 {
        text.push_str(&format!(
            ", {} skipped",
            counted(
                report.points_at_infinity,
                "point at infinity",
                "points at infinity"
            )
        ));
    }
    if report.unmeasured_points > 0 {
        text.push_str(&format!(
            ", {} with no measured patch surface",
            counted(report.unmeasured_points, "point", "points")
        ));
    }
    let worst: Vec<String> = (report.worst_first().into_iter())
        .filter_map(|(_, fill_in)| Some((fill_in.point, fill_in.worst_abs_z()?)))
        .take(WORST_NAMED)
        .map(|(point, z)| format!("point {point} at {z:.1} sigma"))
        .collect();
    if !worst.is_empty() {
        text.push_str(&format!(", worst agreement: {}", worst.join(", ")));
    }
    if let Some(colour_test) = report.colour_test {
        text.push_str(colour_test.sentence_clause());
    }
    text
}
