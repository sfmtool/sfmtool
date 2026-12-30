// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Calibrate Images Not Calibrated`, the edit that calibrates the images a
//! node's colour model holds as not calibrated, and what the menu says of the
//! model. `Calibrate Colour Model` and `Drop Colour Model` are ops, which
//! `AppState::start_op` runs.
//!
//! The calibration is a bulk edit through one `SfmrReconstruction` operation,
//! [`calibrate_uncalibrated_images`](SfmrReconstruction::calibrate_uncalibrated_images),
//! run on a worker. It reads the
//! photographs of the images the points observe through the photograph cache,
//! as Refit All Points does, and shares its gate. Every point keeps its index,
//! so the row map is the identity, and the bench is carried along. See
//! `specs/gui/edits/calibrate-colour-model.md` and
//! `specs/core/reconstruction/colour-model.md`.

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::reconstruction::colour_model::{
    ColourCalibrationError, ColourCalibrationOptions, ImageCalibrationOutcome, StoredColourModel,
    UncalibratedImageCalibration, UncalibratedImageReason,
};
use sfmtool_core::SfmrReconstruction;

use super::refit_all_points::{counted, observed_images, whole_value_bench_refusal};
use crate::action_log::Kind;
use crate::background::{Finished, Job, Operation};
use crate::document::PointMap;
use crate::scene::{ReconId, SceneNode};
use crate::state::{AppState, NOT_LOADED};

#[cfg(test)]
pub(crate) mod tests;

/// Why the images of `node` that are not calibrated cannot be calibrated, or
/// `None` when they can.
///
/// The first reasons and their order are Refit All Points' (`busy`, with an open
/// camera model proposal's sentence folded in, observations with no inline
/// keypoint, points with no patch frame, no posed image), asked through the
/// gate the whole-value runs that read photographs share, in sentences that
/// name what a calibration does. Then the core operation's own refusal before it
/// reads anything (`SfmrReconstruction::can_calibrate_uncalibrated_images`, a
/// model with no calibrated image), in its words, then a model with every image
/// calibrated already, which leaves nothing to calibrate. Whether every
/// photograph can be read is not asked here, because it reads files and the menu
/// asks this every frame it is open; the job refuses it on the worker.
pub(crate) fn calibrate_images_not_calibrated_refusal(
    node: &SceneNode,
    busy: Option<&str>,
) -> Option<String> {
    whole_value_bench_refusal(
        node,
        busy,
        "This reconstruction's observations are .sift feature indexes with no inline \
         keypoints, and a colour calibration renders each observation at its keypoint. \
         Convert to Embedded Patches first.",
        "This reconstruction's points carry no patch frame, and a colour calibration \
         renders each point's patch in every image that sees it.",
    )
    .or_else(|| {
        let recon = node.recon();
        if let Err(e) = recon.can_calibrate_uncalibrated_images() {
            return Some(crate::measurement_scale_prompt::sentence(e));
        }
        let model = recon.image_set.colour_model_in_step();
        let images = model.model().images();
        images.iter().all(|record| record.calibrated).then(|| {
            if images.len() == 1 {
                format!("The one image of {} is calibrated already.", node.label)
            } else {
                format!(
                    "Every one of the {} images of {} is calibrated already.",
                    images.len(),
                    node.label
                )
            }
        })
    })
}

/// What the colour model of `node` holds, as one sentence: how many of its
/// images are calibrated, the held-out leftover of the last joint
/// calibration and how many of its cameras have a calibrated response, or
/// that no image is, with the cameras where some camera's response is
/// calibrated. What `Drop Colour Model`'s hover text ends with, so a person
/// reads the model's state where they would drop it.
pub(crate) fn colour_model_state(node: &SceneNode) -> String {
    let model = node.recon().image_set.colour_model_in_step();
    let images = model.model().images();
    let calibrated = images.iter().filter(|record| record.calibrated).count();
    let responses = model.model().response();
    let with_response = responses.iter().filter(|r| r.calibrated).count();
    let cameras = format!(
        "cameras with a calibrated response: {with_response} of {}",
        responses.len()
    );
    match model.calibration() {
        Some(record) if calibrated > 0 => format!(
            "{calibrated} of {} {} calibrated; the last joint calibration's held-out leftover \
             is {}; {cameras}.",
            counted(images.len(), "image", "images"),
            if calibrated == 1 { "is" } else { "are" },
            stops(record.held_out_leftover_stops_rgb)
        ),
        _ if with_response > 0 => format!("No image is calibrated; {cameras}."),
        _ => "No image is calibrated.".to_string(),
    }
}

/// Three per-channel figures in stops, as `R 0.086, G 0.075, B 0.113 stops`,
/// the form `sfm xform --calibrate-colour-model` prints them in.
pub(crate) fn stops(values: [f32; 3]) -> String {
    let [r, g, b] = values;
    format!("R {r:.3}, G {g:.3}, B {b:.3} stops")
}

/// `was` for one, `were` for any other count.
fn was(n: usize) -> &'static str {
    if n == 1 {
        "was"
    } else {
        "were"
    }
}

/// The version label of a calibration of the images that were not
/// calibrated, which calibrated `newly` of them.
pub(crate) fn images_not_calibrated_label(label: &str, newly: usize) -> String {
    if newly == 0 {
        format!("Calibrated no image of {label}")
    } else {
        format!(
            "Calibrated {} of {label} that {} not calibrated",
            counted(newly, "image", "images"),
            was(newly)
        )
    }
}

/// How many images of `report` came to `outcome`.
fn outcome_count(report: &UncalibratedImageCalibration, outcome: ImageCalibrationOutcome) -> usize {
    (report.image_outcomes.iter())
        .filter(|&&o| o == outcome)
        .count()
}

/// What a calibration of the images that were not calibrated did, as the
/// Action Log says it: the version label, then the held-out leftovers the
/// records were judged against, the images left not calibrated, by the
/// reasons the report gives, and the images calibrated already. Each count of
/// zero is left out.
pub(crate) fn images_not_calibrated_text(
    label: &str,
    report: &UncalibratedImageCalibration,
) -> String {
    let newly = outcome_count(report, ImageCalibrationOutcome::NewlyCalibrated);
    let left = outcome_count(report, ImageCalibrationOutcome::NotCalibrated);
    let already = outcome_count(report, ImageCalibrationOutcome::AlreadyCalibrated);
    let mut parts = vec![format!(
        "judged against the held-out leftover {:.3} common and {:.3} chromatic stops",
        report.held_out_leftover_common_stops, report.held_out_leftover_chromatic_stops
    )];
    if left > 0 {
        // The match names every reason, so a reason added to the core does
        // not compile until the sentence has words for it.
        let mut no_view = 0;
        let mut standard_error = 0;
        for reason in report.not_calibrated_reasons.iter().flatten() {
            match reason {
                UncalibratedImageReason::NoComparableView => no_view += 1,
                UncalibratedImageReason::StandardError { .. } => standard_error += 1,
            }
        }
        let mut why = Vec::new();
        if no_view > 0 {
            why.push(format!(
                "{no_view} with no view that can be compared with calibrated views"
            ));
        }
        if standard_error > 0 {
            why.push(format!(
                "{standard_error} whose record's standard error is not below the held-out \
                 leftover"
            ));
        }
        parts.push(format!(
            "{} left not calibrated ({})",
            counted(left, "image", "images"),
            why.join(", ")
        ));
    }
    if already > 0 {
        parts.push(format!(
            "{} calibrated already",
            counted(already, "image", "images")
        ));
    }
    format!(
        "{}: {}",
        images_not_calibrated_label(label, newly),
        parts.join(", ")
    )
}

impl AppState {
    /// Why calibrating the images of `id` that are not calibrated is refused
    /// right now, or `None`: the menu entry's gate asked of a node this state
    /// holds, which is the form the wire and the job want.
    pub(crate) fn calibrate_images_not_calibrated_refusal(&self, id: ReconId) -> Option<String> {
        let Some(node) = self.node(id) else {
            return Some(NOT_LOADED.to_string());
        };
        calibrate_images_not_calibrated_refusal(node, self.edit_refusal(id).as_deref())
    }

    /// Start a calibration of the images of `id` that are not calibrated, as the
    /// node's next version, on a worker, at the calibration's default settings.
    ///
    /// Returns as soon as the worker is running, and the outcome's entry is
    /// written when it lands, as for Refit All Points. An `Err` is a refusal
    /// to begin, logged here.
    pub(crate) fn start_calibrate_images_not_calibrated(
        &mut self,
        id: ReconId,
    ) -> Result<Option<u64>, String> {
        let operation = Operation::CALIBRATE_IMAGES_NOT_CALIBRATED;
        let outcome = self
            .calibrate_images_not_calibrated_job(id)
            .and_then(|job| self.start_background_task(operation, id, job))
            .map(Some);
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        outcome
    }

    /// The calibration, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// What crosses to the worker is a clone of the value at the cursor and
    /// the [`ViewSources`](super::ViewSources) of every image some point
    /// observes, as for Refit All Points. The worker reads the photographs
    /// (`decode images`; one that cannot be read fails the run), folds the
    /// overlay in where it is not empty (`materialise`), and runs the core
    /// operation, whose phases nest under the operation's. An image no point
    /// observes is given no view, which leaves it not calibrated, as it is in
    /// a calibration given its photograph. A run whose stored colour model is
    /// the one the value held pushes no version.
    pub(crate) fn calibrate_images_not_calibrated_job(&self, id: ReconId) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        let refuse = {
            let label = label.clone();
            move |why: String| format!("Calibrate images not calibrated of {label} refused: {why}")
        };
        // The gate is the menu entry's own, so the entry and the edit cannot
        // disagree about when the calibration can run.
        if let Some(why) = self.calibrate_images_not_calibrated_refusal(id) {
            return Err(refuse(why));
        }
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        let sources = self.view_sources_for(id, &observed_images(&edited))?;
        Ok(Box::new(move |progress| {
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            // The decode counts its images to the end of the range it is
            // handed, so it gets a share of the bar and the calibration the
            // rest, as for Refit All Points.
            let [p_decode, p_calibrate] = progress.split([1.0, 9.0]);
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
                let _phase = p_calibrate.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(PointMap::Rows(map)))
            };
            let source: &SfmrReconstruction = materialised.as_ref().unwrap_or(&edited.base);
            let views = decoded.available_views();
            let pool = RegionPool::for_kernel_call();
            let options = ColourCalibrationOptions::default();
            let calibrated =
                source.calibrate_uncalibrated_images(&views, &pool, &options, &p_calibrate);
            super::note_region_reads(&p_calibrate, &pool);
            let (value, report) = match calibrated {
                Ok(calibrated) => calibrated,
                Err(ColourCalibrationError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };
            let newly = outcome_count(&report, ImageCalibrationOutcome::NewlyCalibrated);
            let version_label = images_not_calibrated_label(&label, newly);
            let text = images_not_calibrated_text(&label, &report);
            let held: StoredColourModel = source.image_set.colour_model_in_step().into_owned();
            if value.colour_model() == &held {
                // A calibration that leaves the model as it was has run and
                // found nothing to change; a version for it would be a row in
                // the history nobody can tell from one that changed it.
                return Finished::NoChange(format!("{text}; the colour model is unchanged"));
            }
            Finished::Produced {
                value,
                map: identity_after(mat_map),
                version_label,
                text,
            }
        }))
    }
}

/// The identity, stated, after the fold of a pending overlay where there was
/// one: the calibration keeps every point at its index.
fn identity_after(folded: Option<PointMap>) -> PointMap {
    let mut steps = Vec::new();
    steps.extend(folded);
    steps.push(PointMap::Removed(Vec::new()));
    PointMap::Chain(steps)
}
