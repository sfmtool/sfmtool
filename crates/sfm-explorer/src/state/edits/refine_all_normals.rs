// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Refine All Normals: every finite point of a node turned to the normal a
//! [`NormalStep`] finds, as Track View's button for the step and *Commit* do
//! for one track with every observation kept, as one version.
//!
//! See `specs/gui/edits/refine-all-normals.md`. The mechanism is
//! [`refine_normals_by`]; what the viewer
//! adds is the gate the menu entry, the wire and the job share
//! ([`refine_refusal`]), the photographs read through the photograph cache on
//! the worker, and the fold of the overlay in front of the run. The version's
//! label and the Action Log's sentence are the op's ([`RefineAllNormals`]).
//! It is built the way Refit All Points is, and shares that entry's gate order
//! and its choice of photographs ([`super::refit_all_points`]).

use sfmtool_core::bench::{refine_normals_by, RefineNormalsError};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::SfmrReconstruction;
use sfmtool_ops::{Op, RefineAllNormals};

use super::refit_all_points::{observed_images, whole_value_bench_refusal};
use crate::action_log::Kind;
use crate::background::{Finished, Job, Operation};
use crate::document::PointMap;
use crate::normal_step::NormalStep;
use crate::scene::ReconId;
use crate::state::{AppState, NOT_LOADED};

#[cfg(test)]
pub(crate) mod tests;

/// Why the normals of every point of `node` cannot be refined, or `None`
/// when they can.
///
/// The reasons and their order are Refit All Points'
/// ([`super::refit_refusal`]), asked through the gate the two share: an
/// operation already running on the node (`busy`, with an open camera model
/// proposal's sentence folded in by the Scene tree's menu), observations that
/// carry no inline keypoint, points that carry no patch frame, and no posed
/// image. They are the core run's own refusals ([`RefineNormalsError`]) asked
/// before the gesture. Whether every photograph can be read is not asked
/// here, because it reads files and the menu asks this every frame it is
/// open; the job refuses it on the worker.
pub(crate) fn refine_refusal(node: &crate::scene::SceneNode, busy: Option<&str>) -> Option<String> {
    whole_value_bench_refusal(
        node,
        busy,
        "This reconstruction's observations are .sift feature indexes with no inline \
         keypoints, and refining a normal writes each point's record, keypoints included, \
         as a commit does. \
         Convert to Embedded Patches first.",
        "This reconstruction's points carry no patch frame for a normal step to \
         turn.",
    )
}

impl AppState {
    /// Why refining the normals of every point of `id` is refused right now,
    /// or `None`.
    ///
    /// [`refine_refusal`]'s question asked of a node this state holds, which
    /// is the form the wire and the job want; the Scene tree's menu asks the
    /// free function directly.
    pub(crate) fn refine_refusal(&self, id: ReconId) -> Option<String> {
        let busy = self.busy_refusal(id);
        refine_refusal(self.node(id)?, busy.as_deref())
    }

    /// Start a refinement of the normal of every finite point of `id` on a
    /// worker thread, by `step`.
    ///
    /// A bulk edit: each turned point's patch frame, its patch bitmap and its
    /// readings are written, and no keypoint moves, so the next
    /// version is a whole new base. No point is deleted and none is created,
    /// so the indexes do not move, apart from pending point edits closing up
    /// when the job folds the overlay in.
    ///
    /// Returns as soon as the worker is running, and **nothing is logged
    /// here**: the entry is the outcome's, written by
    /// [`AppState::poll_background_tasks`] on the frame the answer lands. An
    /// `Err` is a refusal to *begin*, logged the way the synchronous edits log
    /// theirs.
    pub(crate) fn start_refine_all_normals(
        &mut self,
        id: ReconId,
        step: NormalStep,
    ) -> Result<Option<u64>, String> {
        let outcome = match self.refine_all_normals_job(id, step) {
            Ok(job) => self
                .start_background_task(Operation::REFINE_ALL_NORMALS, id, job)
                .map(Some),
            Err(message) => Err(message),
        };
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        outcome
    }

    /// The refinement itself, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// What crosses to the worker is a clone of the value at the cursor and
    /// the [`ViewSources`](super::ViewSources) of every image some point
    /// observes, as for Refit All Points. The worker reads the photographs
    /// (`decode images`; one that cannot be read fails the run), folds the
    /// overlay in where it is not empty (`materialise`), and runs the core
    /// refinement with `step`, whose stages nest under the operation's. A run
    /// that wrote no point pushes no version.
    pub(crate) fn refine_all_normals_job(
        &self,
        id: ReconId,
        step: NormalStep,
    ) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        // The gate is the menu entry's own, so the entry and the edit cannot
        // disagree about when the refinement can run.
        if let Some(why) = self.refine_refusal(id) {
            return Err(format!("Refine all normals of {label} refused: {why}"));
        }
        let refuse_step = |e| format!("Refine all normals of {label} refused: {e}");
        let configured = step.configured().map_err(refuse_step)?;
        let options = step.refine_all_options().map_err(refuse_step)?;
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        let sources = self.view_sources_for(id, &observed_images(&edited))?;
        Ok(Box::new(move |progress| {
            let refuse = |why: String| format!("Refine all normals of {label} refused: {why}");
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            // The decode counts its images to the end of the range it is
            // handed, so it gets a share of the bar and the refinement the
            // rest, as for Refit All Points.
            let [p_decode, p_refine] = progress.split([1.0, 9.0]);
            let decoded = match sources.decode(&p_decode) {
                Ok(decoded) => decoded,
                Err(_) if progress.is_cancelled() => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e)),
            };
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }

            let (materialised, mat_map) = if !edited.has_edits() {
                (None, None)
            } else {
                let _phase = p_refine.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(PointMap::Rows(map)))
            };
            let source: &SfmrReconstruction = match materialised.as_ref() {
                Some(value) => value,
                None => &edited.base,
            };

            let views = decoded.views();
            let pool = RegionPool::for_kernel_call();
            let refined = refine_normals_by(source, &views, &pool, &*configured, None, &p_refine);
            super::note_region_reads(&p_refine, &pool);
            let (next, report) = match refined {
                Ok(refined) => refined,
                Err(RefineNormalsError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };

            // The refinement moves no index: the identity, stated, after the
            // fold.
            let mut steps = Vec::new();
            steps.extend(mat_map);
            steps.push(PointMap::Removed(Vec::new()));
            let said = RefineAllNormals::text(&options, &report);
            let version_label = said.label.with_name(&label);
            let text = format!("{version_label}: {}", said.outcome);
            // As the op decides it: a run that wrote no point has no version
            // to make, and the pending point edits stay pending.
            if !report.changed() {
                return Finished::NoChange(text);
            }
            Finished::Produced {
                value: next,
                map: PointMap::Chain(steps),
                version_label,
                text,
            }
        }))
    }
}
