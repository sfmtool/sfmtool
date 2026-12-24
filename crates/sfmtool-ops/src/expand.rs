// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expand All Track Views as an op: the bench's geometry search, evaluation
//! and commit, run on the track of each point of a reconstruction.

use sfmtool_core::bench::{
    expand_track_views, expand_track_views_preconditions, ExpandTrackViewsOptions,
    ExpandTrackViewsReport, ExpandTrackViewsSkipCounts,
};
use sfmtool_progress::Progress;

use crate::context::{AllPhotographs, Photographs};
use crate::error::OpError;
use crate::op::{Op, OpMeta};
use crate::reconstruction::{ReconstructionInput, ReconstructionOutput};
use crate::text::{counted, reasons, OpText, VersionLabel};

/// Expand All Track Views: [`expand_track_views()`] on every point of a
/// reconstruction.
///
/// A reconstruction with point edits not yet merged is materialised first,
/// and the output is a reconstruction with none. The report's
/// [`index`](sfmtool_core::bench::ExpandedTrack::index) is a point's index
/// in the materialised value, to which the output's map leads from the
/// input's. A run that adds no observation leaves the input unchanged
/// ([`ReconstructionOutput::Unchanged`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpandAllTrackViews;

impl Op for ExpandAllTrackViews {
    const ID: &'static str = "expand_all_track_views";
    type Params = ExpandTrackViewsOptions;
    type Inputs = ReconstructionInput;
    type Outputs = ReconstructionOutput;
    type Values = ExpandTrackViewsReport;
    type Resources<'a> = AllPhotographs<'a>;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Expand All Track Views",
            doc: "For each point, find the images that see its patch and that its track does \
                  not observe, and add an observation in each one that the track's thresholds \
                  take in. No observation a point has is removed or moved. The report's \
                  `index` numbers the points of the input with its pending point edits merged, \
                  which are the points of the output where the run added an observation. The \
                  output's map leads from the input's indexes to them, whether or not it did.",
            good_for: "",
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
        AllPhotographs(Photographs { images, pool }): AllPhotographs<'_>,
        progress: &Progress<'_>,
    ) -> Result<(ReconstructionOutput, ExpandTrackViewsReport), OpError> {
        Self::check_params(params)?;
        progress.check_cancel()?;
        let (recon, map) = inputs.merged(progress);
        let (next, report) = expand_track_views(&recon, images, pool, params, progress)?;
        let output = if report.added == 0 {
            ReconstructionOutput::Unchanged { map }
        } else {
            ReconstructionOutput::next(next, map)
        };
        Ok((output, report))
    }

    fn text(_params: &ExpandTrackViewsOptions, report: &ExpandTrackViewsReport) -> OpText {
        OpText {
            label: VersionLabel::around("Expanded the track views of", ""),
            outcome: outcome(report),
        }
    }
}

/// What one expansion did: the observations added and the points that gained
/// one, out of the points searched and the candidates the sources admitted,
/// then the points skipped, by reason, where there are any.
fn outcome(report: &ExpandTrackViewsReport) -> String {
    let mut text = format!(
        "added {} to {} of {} points ({})",
        counted(report.added, "observation", "observations"),
        report.expanded,
        report.searched,
        counted(report.candidates, "candidate", "candidates")
    );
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
