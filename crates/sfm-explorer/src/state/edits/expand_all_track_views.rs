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
//! photographs read through the photograph cache on the worker, the node's
//! SIFT index or why it has none to ask, and the name of the node in the
//! version's label. The label and the Action Log's
//! sentence are the op's ([`Op::text`]), and the op folds the overlay in and
//! says whether the run changed anything. It shares Refine All Normals' gate
//! order ([`super::refit_all_points`]).

use std::sync::Arc;

use sfmtool_core::bench::{
    read_sift_index_keypoints, ExpandTrackViewsOptions, SiftIndexAbsent, SiftIndexSource,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_ops::{
    AllPhotographs, ExpandAllTrackViews, Op, OpError, Photographs, ReconstructionInput,
    ReconstructionOutput, SiftIndex,
};

use super::refit_all_points::whole_value_bench_refusal;
use crate::action_log::Kind;
use crate::background::{Finished, Job, Operation};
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
/// ([`sfmtool_core::bench::ExpandTrackViewsError`]) asked before the gesture.
/// Whether every photograph can be read is not asked here, because it reads
/// files and the menu asks this every frame it is open; the job refuses it on
/// the worker.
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
    /// apart from pending point edits closing up when the op folds the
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
    /// read fails the run) and runs the op, which folds the overlay in where
    /// it is not empty (`materialise`) and whose stages nest under the
    /// operation's. A run whose output the op says is unchanged, one that
    /// added no observation, pushes no version.
    ///
    /// Where the SIFT index's source is switched on, the run is given the
    /// index the node holds open, with every image's `.sift` keypoints read
    /// on the worker, or the reason it has none to ask: no index, or a stale
    /// one. The op runs without it and says so.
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
        // The index as the node holds it now, for a run that reads it.
        let sift_index = params
            .sift_index
            .enabled
            .then(|| match self.sift_index(id) {
                None => Err(SiftIndexAbsent::NoFile),
                Some(index) if index.stale_reason().is_some() => Err(SiftIndexAbsent::Stale),
                Some(index) => Ok(Arc::clone(&index.forest)),
            });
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

            let keypoints = match &sift_index {
                Some(Ok(_)) => match read_sift_index_keypoints(&edited.base) {
                    Ok(keypoints) => keypoints,
                    Err(e) => return Finished::Failed(refuse(e.to_string())),
                },
                _ => Vec::new(),
            };
            let sift_index = sift_index.as_ref().map(|index| match index {
                Ok(forest) => SiftIndex::Present(SiftIndexSource {
                    forest,
                    keypoints: &keypoints,
                }),
                Err(why) => SiftIndex::Absent(*why),
            });
            let views = decoded.views();
            let pool = RegionPool::for_kernel_call();
            let photographs = AllPhotographs(Photographs {
                images: &views,
                pool: &pool,
            });
            let inputs = ReconstructionInput {
                reconstruction: Arc::new(edited),
            };
            let expanded =
                ExpandAllTrackViews::run(inputs, &params, (photographs, sift_index), &p_expand);
            super::note_region_reads(&p_expand, &pool);
            let (output, report) = match expanded {
                Ok(expanded) => expanded,
                Err(OpError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };

            let said = ExpandAllTrackViews::text(&params, &report);
            let version_label = said.label.with_name(&label);
            let text = format!("{version_label}: {}", said.outcome);
            // A run whose output is unchanged has run and found nothing to
            // add. A version for it would be a row in the history nobody can
            // tell from one that changed the value.
            let ReconstructionOutput::Next {
                reconstruction,
                map,
            } = output
            else {
                return Finished::NoChange(text);
            };
            // The op's output holds no pending edit, and nothing else holds
            // it, so its base comes out without a copy.
            let value = Arc::unwrap_or_clone(Arc::unwrap_or_clone(reconstruction).base);
            Finished::Produced {
                value,
                map,
                version_label,
                text,
            }
        }))
    }
}
