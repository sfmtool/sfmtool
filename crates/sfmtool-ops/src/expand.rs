// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expand All Track Views as an op: the bench's geometry search, descriptor
//! search, evaluation and commit, run on the track of each point of a
//! reconstruction.

use sfmtool_core::bench::{
    expand_track_views, expand_track_views_preconditions, ExpandTrackViewsOptions,
    ExpandTrackViewsReport, ExpandTrackViewsSkipCounts, SiftIndexAbsent,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::EditedReconstruction;
use sfmtool_progress::Progress;

use crate::context::{OpContext, PhotographScope};
use crate::error::OpError;
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::photographs::{note_region_reads, read_views};
use crate::reconstruction::{of_the_input, ReconstructionInput};
use crate::text::{counted, reasons, OpText, VersionLabel};

/// Expand All Track Views: [`expand_track_views()`] on every point of a
/// reconstruction.
///
/// A reconstruction with point edits not yet merged is materialised first,
/// and the output is a reconstruction with none. A run that adds no
/// observation leaves the input unchanged
/// ([`Replaced::Unchanged`]). The report's
/// [`points`](ExpandTrackViewsReport::points) go by the indexes of the output,
/// or of the input as it was given where that is unchanged.
///
/// The run loads what it reads from the cache of its context, before the first
/// point is searched. Where the index's source is switched on it asks for the
/// SIFT index of the reconstruction's images, which the cache builds where it is
/// missing and may write. That fails, and the run with it, for a reconstruction that
/// records another feature tool than `sfmtool` and has none of its `.sift` files. An
/// index that is absent for a [`SiftIndexAbsent`] reason is not a refusal: the run
/// asks the geometry alone where that is switched on, and asks nothing and changes
/// nothing where it is not, and the report's `sift_index_skipped` says why. With the
/// source switched off the run looks for no index and builds none. Then every run
/// loads the photographs of every image, which the evaluation scores each candidate
/// against whichever source proposed it.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpandAllTrackViews;

impl Op for ExpandAllTrackViews {
    const ID: &'static str = "expand_all_track_views";
    type Params = ExpandTrackViewsOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = ExpandTrackViewsReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Expand All Track Views",
            task_name: "Expand all track views",
            doc: "For each point, find the images that see its patch and that its track does \
                  not observe, and add an observation in each one that the track's thresholds \
                  take in. The images come from the geometry, from the workspace's SIFT index, \
                  or from both. No observation a point has is removed or moved. A run that adds \
                  none leaves the reconstruction unchanged.",
            good_for: "",
            // The build of the SIFT index and the read of the photographs poll
            // the flag, and `expand_track_views` in front of each stage and of
            // each point and inside the point's steps.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(params: &ExpandTrackViewsOptions) -> Result<(), OpError> {
        Ok(params.check()?)
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        _params: &ExpandTrackViewsOptions,
    ) -> Result<(), OpError> {
        Ok(expand_track_views_preconditions(&inputs.reconstruction)?)
    }

    fn run(
        inputs: ReconstructionInput,
        params: &ExpandTrackViewsOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, ExpandTrackViewsReport), OpError> {
        <Self as Op>::check(&inputs, params)?;
        progress.check_cancel()?;
        let edited = &inputs.reconstruction;
        // The index comes first: it can take minutes to build, and a photograph
        // that is not there fails that build as it fails the read.
        let (index, progress) = if params.sift_index.enabled {
            ctx.cache.sift_index_and_rest(&edited.base, progress)?
        } else {
            // The source is switched off, so the expansion does not read this.
            (Err(SiftIndexAbsent::NotBuilt), *progress)
        };
        let [p_read, p_expand] = progress.split(READ_AND_EXPAND);
        let images = PhotographScope::All.images(edited);
        let read = read_views(ctx, &edited.base, &images, &p_read)?;
        progress.check_cancel()?;
        let (recon, map) = inputs.merged(&p_expand);
        let pool = RegionPool::for_kernel_call();
        let sift_index = match &index {
            Ok(index) => Ok(index.source()),
            Err(absent) => Err(*absent),
        };
        let expanded =
            expand_track_views(&recon, &read.views(), &pool, sift_index, params, &p_expand);
        note_region_reads(&pool, &p_expand);
        let (next, mut report) = expanded?;
        let output = if report.added == 0 {
            report.points = of_the_input(report.points, &map);
            Replaced::Unchanged
        } else {
            Replaced::next(next, map)
        };
        Ok((output, report))
    }

    fn text(params: &ExpandTrackViewsOptions, report: &ExpandTrackViewsReport) -> OpText {
        OpText {
            label: VersionLabel::around("Expanded the track views of", ""),
            outcome: outcome(params, report),
            sentence: None,
        }
    }
}

/// How what a run has left of its progress after the SIFT index is divided between
/// reading the photographs and the expansion, as weights for [`Progress::split`].
/// The expansion searches for every point, which is where most of the time goes.
const READ_AND_EXPAND: [f32; 2] = [1.0, 9.0];

/// What one expansion did: the observations added and the points that gained
/// one, out of the points searched and the candidates the sources admitted;
/// then the sources asked, with what each added where both were, and why
/// the SIFT index was not asked where it is switched on and absent; then what
/// the geometry's placement of the candidates did, and the points skipped, by
/// reason, each where there is any.
fn outcome(params: &ExpandTrackViewsOptions, report: &ExpandTrackViewsReport) -> String {
    let mut text = format!(
        "added {} to {} of {} points ({})",
        counted(report.added, "observation", "observations"),
        report.expanded,
        report.searched,
        counted(report.candidates, "candidate", "candidates")
    );
    if params.sift_index.enabled {
        let geometry = params.geometry.enabled;
        match report.sift_index_skipped {
            None if geometry => text.push_str(&format!(
                ": {} from the geometry, {} from the SIFT index and {} from both, which \
                 disagreed on {}",
                report.added_by_geometry,
                report.added_by_sift_index,
                report.added_by_both,
                counted(report.source_disagreements, "candidate", "candidates")
            )),
            None => text.push_str(", all from the SIFT index"),
            Some(why) => {
                let why = match why {
                    SiftIndexAbsent::NotBuilt => "the workspace has no index of these images",
                    SiftIndexAbsent::NoFeatures => "no image has a .sift file",
                    SiftIndexAbsent::NotWritable => "it cannot be written in the workspace",
                };
                text.push_str(if geometry {
                    ", all from the geometry; the SIFT index was not asked: "
                } else {
                    "; no source was asked: the geometry is switched off, and the SIFT index \
                     was not asked: "
                });
                text.push_str(why);
            }
        }
    } else {
        text.push_str(", all from the geometry");
    }
    if let Some(placement) = report.placement_text() {
        text.push_str(&format!("; geometry search: {placement}"));
    }
    if let Some(placement) = report.sift_index_placement_text() {
        text.push_str(&format!("; descriptor search: {placement}"));
    }
    let ExpandTrackViewsSkipCounts {
        no_observations,
        no_patch_frame,
        search_refused,
        evaluation_refused,
        observation_turned_out,
        no_bitmap,
        commit_refused,
    } = report.skipped;
    let skipped = reasons([
        (no_observations, "no observations"),
        (no_patch_frame, "no patch frame"),
        (search_refused, "search refused"),
        (evaluation_refused, "evaluation refused"),
        (observation_turned_out, "observation turned out"),
        (no_bitmap, "no bitmap"),
        (commit_refused, "commit refused"),
    ]);
    if !skipped.is_empty() {
        text.push_str(&format!("; skipped: {skipped}"));
    }
    text
}
