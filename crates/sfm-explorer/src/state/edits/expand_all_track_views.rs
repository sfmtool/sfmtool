// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expand All Track Views: every point of a node given an observation in
//! each image that sees its patch and that its track's thresholds take in,
//! as Track View's *Geometry Search* and *Commit* do for one track with
//! every observation kept, as one version.
//!
//! See `specs/gui/edits/expand-all-track-views.md`. The mechanism is the op
//! [`ExpandAllTrackViews`]; what the viewer adds is the gate the menu entry,
//! the dialog, the wire and the job share ([`expand_refusal`]), the
//! photographs read through the photograph cache on the worker, the fold of
//! the overlay in front of the run, and the Action Log's sentence. It is
//! built the way Refine All Normals is, and shares that entry's gate order
//! and its counting words ([`super::refit_all_points`]).

use std::sync::Arc;

use sfmtool_core::bench::{
    ExpandTrackViewsError, ExpandTrackViewsOptions, ExpandTrackViewsReport,
    ExpandTrackViewsSkipCounts,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::EditedReconstruction;
use sfmtool_ops::{ExpandAllTrackViews, ExpandTrackViewsInputs, Op, OpContext, OpError};

use super::refit_all_points::{counted, whole_value_bench_refusal};
use crate::action_log::Kind;
use crate::background::{Finished, Job, Operation};
use crate::document::PointMap;
use crate::scene::ReconId;
use crate::state::{AppState, NOT_LOADED};

#[cfg(test)]
pub(crate) mod tests;

/// Why the track views of every point of `node` cannot be expanded, or
/// `None` when they can.
///
/// The reasons and their order are Refit All Points'
/// ([`super::refit_refusal`]), asked through the gate the two share: an
/// operation already running on the node (`busy`, with an open camera model
/// proposal's sentence folded in by the Scene tree's menu), observations that
/// carry no inline keypoint, points that carry no patch frame, and no posed
/// image. They are the run's own refusals of a reconstruction
/// ([`ExpandTrackViewsError`]) asked before the gesture. Whether every
/// photograph can be read is not asked here, because it reads files and the
/// menu asks this every frame it is open; the job refuses it on the worker.
/// The settings are not asked about here either: the dialog and the wire
/// check them with the op's own check before they start the job.
pub(crate) fn expand_refusal(node: &crate::scene::SceneNode, busy: Option<&str>) -> Option<String> {
    whole_value_bench_refusal(
        node,
        busy,
        "This reconstruction's observations are .sift feature indexes with no inline \
         keypoints, and an added observation is a keypoint at the projection of its point's \
         patch. Convert to Embedded Patches first.",
        "This reconstruction's points carry no patch frame to project into the images.",
    )
}

/// The points a run skipped, by why, as the sentence says them: each reason
/// with a count over zero, in the order of [`ExpandTrackViewsSkipCounts`].
///
/// The counts are destructured by name, so a reason added to the run does
/// not compile until the sentence has words for it.
fn skipped_by_reason(skipped: &ExpandTrackViewsSkipCounts) -> Vec<String> {
    let ExpandTrackViewsSkipCounts {
        no_observations,
        no_patch_frame,
        search_refused,
        evaluation_refused,
        observation_turned_out,
        no_bitmap,
        commit_refused,
    } = *skipped;
    [
        (no_observations, "with no observations"),
        (no_patch_frame, "with no patch frame"),
        (search_refused, "whose search was refused"),
        (evaluation_refused, "whose evaluation was refused"),
        (
            observation_turned_out,
            "with an observation the evaluation turned out",
        ),
        (no_bitmap, "with no bitmap to commit"),
        (commit_refused, "whose commit was refused"),
    ]
    .into_iter()
    .filter(|(n, _)| *n > 0)
    .map(|(n, words)| format!("{n} {words}"))
    .collect()
}

/// What one run did, as the Action Log says it after the version label: the
/// observations added, the points that gained one out of those searched, the
/// candidates the sources admitted, and the points skipped with why.
///
/// The counts are the report's own totals. The skipped points are left out
/// where there are none, in the shape Refine All Normals' sentence takes.
fn expand_summary(report: &ExpandTrackViewsReport) -> String {
    let mut text = format!(
        "{} added to {} of {} searched, out of {}",
        counted(report.added, "observation", "observations"),
        report.expanded,
        counted(report.searched, "point", "points"),
        counted(report.candidates, "candidate", "candidates"),
    );
    let skipped = report.skipped.total();
    if skipped > 0 {
        text.push_str(&format!(
            ", {} skipped ({})",
            counted(skipped, "point", "points"),
            skipped_by_reason(&report.skipped).join(", ")
        ));
    }
    text
}

/// The sources a run asked and their settings, as the sentence says them
/// after the counts.
fn sources_clause(params: &ExpandTrackViewsOptions) -> String {
    format!(
        ", from the geometry at a minimum relative ZNCC of {}",
        params.geometry.min_relative_zncc
    )
}

impl AppState {
    /// Why expanding the track views of every point of `id` is refused right
    /// now, or `None`.
    ///
    /// [`expand_refusal`]'s question asked of a node this state holds, which
    /// is the form the wire and the job want; the Scene tree's menu and the
    /// dialog ask the free function directly.
    pub(crate) fn expand_refusal(&self, id: ReconId) -> Option<String> {
        let busy = self.busy_refusal(id);
        expand_refusal(self.node(id)?, busy.as_deref())
    }

    /// Start an expansion of the track views of every point of `id` on a
    /// worker thread, at `params`.
    ///
    /// A bulk edit: each point that gains an observation has its track, its
    /// readings and its observation confidences written, and no observation
    /// it had is removed or moved, so the next version is a whole new base.
    /// No point is deleted and none is created, so the indexes do not move,
    /// apart from pending point edits closing up when the job folds the
    /// overlay in.
    ///
    /// Returns as soon as the worker is running, and **nothing is logged
    /// here**: the entry is the outcome's, written by
    /// [`AppState::poll_background_tasks`] on the frame the answer lands. An
    /// `Err` is a refusal to *begin*, logged the way the synchronous edits log
    /// theirs.
    pub(crate) fn start_expand_all_track_views(
        &mut self,
        id: ReconId,
        params: &ExpandTrackViewsOptions,
    ) -> Result<Option<u64>, String> {
        let outcome = match self.expand_all_track_views_job(id, params) {
            Ok(job) => self
                .start_background_task(Operation::EXPAND_ALL_TRACK_VIEWS, id, job)
                .map(Some),
            Err(message) => Err(message),
        };
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        outcome
    }

    /// The expansion itself, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// What crosses to the worker is a clone of the value at the cursor and
    /// the [`ViewSources`](super::ViewSources) of every image, since a
    /// point's search renders its patch in each image that could see it.
    /// The worker reads the photographs (`decode images`; one that cannot be
    /// read fails the run), folds the overlay in where it is not empty
    /// (`materialise`), and runs the op, whose stages nest under the
    /// operation's. A run that adds no observation pushes no version.
    pub(crate) fn expand_all_track_views_job(
        &self,
        id: ReconId,
        params: &ExpandTrackViewsOptions,
    ) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        // The gate is the menu entry's own, so the entry and the edit cannot
        // disagree about when the expansion can run.
        if let Some(why) = self.expand_refusal(id) {
            return Err(format!("Expand all track views of {label} refused: {why}"));
        }
        ExpandAllTrackViews::check_params(params)
            .map_err(|e| format!("Expand all track views of {label} refused: {e}"))?;
        let params = params.clone();
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        let every: Vec<usize> = (0..edited.image_count()).collect();
        let sources = self.view_sources_for(id, &every)?;
        Ok(Box::new(move |progress| {
            let refuse = |why: String| format!("Expand all track views of {label} refused: {why}");
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            // The decode counts its images to the end of the range it is
            // handed, so it gets a share of the bar and the expansion the
            // rest, as for Refit All Points.
            let [p_decode, p_expand] = progress.split([1.0, 9.0]);
            let decoded = match sources.decode(&p_decode) {
                Ok(decoded) => decoded,
                Err(_) if progress.is_cancelled() => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e)),
            };
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }

            // The op folds an overlay in itself, and hands back no map of
            // the fold; folded here, the selection can follow it.
            let (source, mat_map) = if !edited.has_edits() {
                (edited, None)
            } else {
                let _phase = p_expand.phase("materialise");
                let (value, map) = edited.materialize();
                (
                    EditedReconstruction::new(Arc::new(value)),
                    Some(PointMap::Rows(map)),
                )
            };

            let views = decoded.views();
            let pool = RegionPool::for_kernel_call();
            let ctx = OpContext {
                images: &views,
                pool: &pool,
            };
            let inputs = ExpandTrackViewsInputs {
                reconstruction: Arc::new(source),
            };
            let expanded = ExpandAllTrackViews::run(inputs, &params, &ctx, &p_expand);
            super::note_region_reads(&p_expand, &pool);
            let (outputs, report) = match expanded {
                Ok(expanded) => expanded,
                Err(OpError::ExpandTrackViews(ExpandTrackViewsError::Cancelled)) => {
                    return Finished::Cancelled
                }
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };

            let version_label = format!("Expanded the track views of {label}");
            let text = format!(
                "{version_label}: {}{}",
                expand_summary(&report),
                sources_clause(&params)
            );
            if report.added == 0 {
                // A run that adds nothing has run and found nothing to add.
                // A version for it would be a row in the history nobody can
                // tell from one that changed the value.
                return Finished::NoChange(text);
            }
            // The op's output holds no pending edit, and nothing else holds
            // it, so its base comes out without a copy.
            let value = Arc::unwrap_or_clone(Arc::unwrap_or_clone(outputs.reconstruction).base);

            // The expansion moves no index: the identity, stated, after the
            // fold.
            let mut steps = Vec::new();
            steps.extend(mat_map);
            steps.push(PointMap::Removed(Vec::new()));
            Finished::Produced {
                value,
                map: PointMap::Chain(steps),
                version_label,
                text,
            }
        }))
    }
}
