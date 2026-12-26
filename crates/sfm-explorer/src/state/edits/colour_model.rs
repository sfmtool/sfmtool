// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Calibrate Colour Model`, `Calibrate Images Not Calibrated` and `Drop
//! Colour Model`: the three edits that replace a node's colour model.
//!
//! Each is a bulk edit through one `SfmrReconstruction` operation,
//! [`calibrate_colour_model`](SfmrReconstruction::calibrate_colour_model),
//! [`calibrate_uncalibrated_images`](SfmrReconstruction::calibrate_uncalibrated_images)
//! and [`drop_colour_model`](SfmrReconstruction::drop_colour_model), run on a
//! worker as `Drop Patch Surfaces` is. The two calibrations read the
//! photographs of the images the points observe through the photograph cache,
//! as Refit All Points does, and share its gate. Every point keeps its index,
//! so the row map is the identity, and the bench is carried along. See
//! `specs/gui/edits/calibrate-colour-model.md`,
//! `specs/gui/edits/drop-colour-model.md` and
//! `specs/core/reconstruction/colour-model.md`.

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::reconstruction::colour_model::{
    ColourCalibration, ColourCalibrationError, ColourCalibrationOptions, DroppedColourModel,
    ImageCalibrationOutcome, StoredColourModel, UncalibratedImageCalibration,
    UncalibratedImageReason, UncalibratedResponseReason, VignettingNotKeptReason,
};
use sfmtool_core::SfmrReconstruction;

use super::patch_surfaces::identity_after;
use super::refit_all_points::{counted, observed_images, whole_value_bench_refusal};
use crate::action_log::Kind;
use crate::background::{Finished, Job, Operation};
use crate::document::PointMap;
use crate::scene::{ReconId, SceneNode};
use crate::state::{AppState, NOT_LOADED};

#[cfg(test)]
pub(crate) mod tests;

/// Which of the two calibrations a run is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColourCalibrationKind {
    /// `Calibrate Colour Model`: every image's record and every camera's
    /// vignetting and response fitted together, replacing the model.
    Joint,
    /// `Calibrate Images Not Calibrated`: only the images the model holds as
    /// not calibrated, against its calibrated records.
    ImagesNotCalibrated,
}

impl ColourCalibrationKind {
    /// The operation a run of this kind goes to the worker as.
    fn operation(self) -> Operation {
        match self {
            Self::Joint => Operation::CALIBRATE_COLOUR_MODEL,
            Self::ImagesNotCalibrated => Operation::CALIBRATE_IMAGES_NOT_CALIBRATED,
        }
    }

    /// The words a refusal of this kind opens with, before ` of <label>`.
    fn verb(self) -> &'static str {
        match self {
            Self::Joint => "Calibrate colour model",
            Self::ImagesNotCalibrated => "Calibrate images not calibrated",
        }
    }
}

/// Why the colour model of `node` cannot be calibrated jointly, or `None`
/// when it can.
///
/// The reasons and their order are Refit All Points' (`busy`, with an open
/// camera model proposal's sentence folded in, observations with no inline
/// keypoint, points with no patch frame, no posed image), asked through the
/// gate the whole-value runs that read photographs share, in sentences that
/// name what a calibration does. The keypoint reason is the core
/// calibration's own refusal asked before the gesture; the other two refuse a
/// run with no patch to render or no pose to render it at, which the core
/// would answer with no image calibrated. Whether every photograph can be read is
/// not asked here, because it reads files and the menu asks this every frame
/// it is open; the job refuses it on the worker.
pub(crate) fn calibrate_colour_model_refusal(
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
}

/// Why the images of `node` that are not calibrated cannot be calibrated, or
/// `None` when they can: [`calibrate_colour_model_refusal`]'s reasons, then
/// the core operation's own refusal before it reads anything
/// (`SfmrReconstruction::can_calibrate_uncalibrated_images`, a model with no
/// calibrated image), in its words, then a model with every image calibrated
/// already, which leaves nothing to calibrate.
pub(crate) fn calibrate_images_not_calibrated_refusal(
    node: &SceneNode,
    busy: Option<&str>,
) -> Option<String> {
    calibrate_colour_model_refusal(node, busy).or_else(|| {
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

/// Why the colour model of `node` cannot be dropped, or `None` when it can:
/// `busy` (with an open camera model proposal's sentence folded in), then a
/// node that holds the identity model, which leaves nothing to drop.
pub(crate) fn drop_colour_model_refusal(node: &SceneNode, busy: Option<&str>) -> Option<String> {
    if let Some(why) = busy {
        return Some(why.to_string());
    }
    is_identity(node).then(|| {
        format!(
            "{} holds the identity colour model: no image is calibrated and no camera has a \
             vignetting curve or a response.",
            node.label
        )
    })
}

/// Whether `node` holds the identity colour model.
fn is_identity(node: &SceneNode) -> bool {
    node.recon().image_set.colour_model_in_step().is_identity()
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

/// Three per-channel figures in stored levels, as `R 3.1, G 2.5, B 3.2
/// stored levels`, the form `sfm xform --calibrate-colour-model` prints them
/// in.
fn levels(values: [f32; 3]) -> String {
    let [r, g, b] = values;
    format!("R {r:.1}, G {g:.1}, B {b:.1} stored levels")
}

/// `was` for one, `were` for any other count.
fn was(n: usize) -> &'static str {
    if n == 1 {
        "was"
    } else {
        "were"
    }
}

/// The version label of a joint calibration of `label`: how many of its
/// images `calibration` calibrated, with the held-out leftover it measured
/// where it calibrated any.
pub(crate) fn joint_label(label: &str, calibration: &ColourCalibration) -> String {
    let images = calibration.model.images().len();
    let calibrated = calibrated_count(calibration);
    if calibrated == 0 {
        format!("Calibrated the colour model of {label}: no image calibrated")
    } else {
        format!(
            "Calibrated the colour model of {label}: {calibrated} of {}, held-out leftover {}",
            counted(images, "image", "images"),
            stops(calibration.held_out_leftover_stops_rgb)
        )
    }
}

/// How many images a joint calibration calibrated.
fn calibrated_count(calibration: &ColourCalibration) -> usize {
    (calibration.model.images().iter())
        .filter(|record| record.calibrated)
        .count()
}

/// What a joint calibration did, as the Action Log says it: the version
/// label, then the held-out leftover in stored levels, the points,
/// observations and rounds it was fitted from, with the words of
/// `sfm xform --calibrate-colour-model` where the fit on every point ended
/// on the most rounds allowed without meeting its tolerance, the points with
/// a view-direction term, the vignetting
/// and the response of each camera in the words of
/// `sfm xform --calibrate-colour-model`'s `Vignetting kept`, `Vignetting not
/// kept`, `Response calibrated` and `Response not calibrated` lines, and the images
/// it left not calibrated. Where it calibrated no image it says the model is the
/// identity model, with no leftover and no response.
pub(crate) fn joint_text(label: &str, calibration: &ColourCalibration) -> String {
    let images = calibration.model.images().len();
    let left = images - calibrated_count(calibration);
    let fitted_from = format!(
        "from {} and {} in {}{}",
        counted(calibration.point_count, "point", "points"),
        counted(calibration.observation_count, "observation", "observations"),
        counted(calibration.rounds, "round", "rounds"),
        if calibration.converged {
            ""
        } else {
            ", the most allowed, without meeting the tolerance"
        },
    );
    if left == images {
        return format!(
            "{}, {fitted_from}; the colour model is the identity model",
            joint_label(label, calibration)
        );
    }
    let mut text = format!(
        "{} and {}, {fitted_from}; view-direction terms: {}; vignetting kept: {}",
        joint_label(label, calibration),
        levels(calibration.held_out_leftover_levels_rgb),
        view_direction_terms(calibration),
        vignetting_kept(calibration),
    );
    if let Some(not_kept) = vignetting_not_kept(calibration) {
        text.push_str(&format!("; vignetting not kept: {not_kept}"));
    }
    text.push_str(&format!(
        "; response calibrated: {}",
        responses_calibrated(calibration)
    ));
    if let Some(not_calibrated) = responses_not_calibrated(calibration) {
        text.push_str(&format!("; response not calibrated: {not_calibrated}"));
    }
    if left > 0 {
        text.push_str(&format!(
            "; {} left not calibrated",
            counted(left, "image", "images")
        ));
    }
    text
}

/// How many of the points a joint calibration used have a view-direction
/// term, with the leftover with the terms and without them, as `at 114 of 253
/// points, leftover 0.055 stops with them and 0.082 without`, or `at no
/// point`.
fn view_direction_terms(calibration: &ColourCalibration) -> String {
    match &calibration.view_direction_term {
        None => "at no point".to_string(),
        Some(figures) => format!(
            "at {} of {}, leftover {:.3} stops with them and {:.3} without",
            figures.point_count,
            counted(calibration.point_count, "point", "points"),
            figures.leftover_stops,
            figures.leftover_without_term_stops
        ),
    }
}

/// The cameras whose vignetting a joint calibration kept, each with the
/// radius its curve was fitted to, as `camera 0 to radius 0.83`, or `by no
/// camera`.
fn vignetting_kept(calibration: &ColourCalibration) -> String {
    let kept: Vec<String> = (calibration.model.vignetting().iter().enumerate())
        .filter(|(_, vignetting)| !vignetting.is_zero())
        .map(|(camera, vignetting)| {
            format!("camera {camera} to radius {:.2}", vignetting.covered_radius)
        })
        .collect();
    if kept.is_empty() {
        "by no camera".to_string()
    } else {
        kept.join(", ")
    }
}

/// The cameras with data whose vignetting a joint calibration did not keep,
/// each with why, as `camera 0 (not determined: …)`, or `None` where there
/// is none. A camera with no data had nothing to fit, so it is left out, as
/// the command's summary leaves it out.
fn vignetting_not_kept(calibration: &ColourCalibration) -> Option<String> {
    let not_kept: Vec<String> = (calibration.camera_vignetting_reasons.iter().enumerate())
        .filter_map(|(camera, reason)| {
            let why = vignetting_reason(reason.as_ref()?)?;
            Some(format!("camera {camera} ({why})"))
        })
        .collect();
    (!not_kept.is_empty()).then(|| not_kept.join(", "))
}

/// Why a camera's vignetting was not kept, as a phrase in the command's
/// words, or `None` for a camera with no data.
fn vignetting_reason(reason: &VignettingNotKeptReason) -> Option<String> {
    // The match names every reason, so a reason added to the core does not
    // compile until the entry has words for it.
    match *reason {
        VignettingNotKeptReason::NoData => None,
        VignettingNotKeptReason::NotConverged => Some(
            "not converged: a fit of its curve did not meet the tolerance in the rounds allowed"
                .to_string(),
        ),
        // Infinite standard errors are those of a camera whose photographs
        // fall in too few of the jackknife's groups to read them from.
        VignettingNotKeptReason::NotDetermined {
            standard_errors_stops_rgb,
            ..
        } if standard_errors_stops_rgb[0] == f32::INFINITY => Some(
            "not determined: its views are in fewer than four groups of photographs, too few \
             to tell a curve from none"
                .to_string(),
        ),
        VignettingNotKeptReason::NotDetermined { p, max_p, .. } => Some(format!(
            "not determined: its curve is not told from none, p {p:.3}, not under the {max_p} \
             needed"
        )),
    }
}

/// The cameras whose response a joint calibration calibrated, each with the
/// stored level its curve was fitted to and its `log2 w` there, as
/// `camera 0 to stored level 236, -1.28 stops there`, or `by no camera`.
fn responses_calibrated(calibration: &ColourCalibration) -> String {
    let calibrated: Vec<String> = (calibration.model.response().iter().enumerate())
        .filter(|(_, response)| response.calibrated)
        .map(|(camera, response)| {
            format!(
                "camera {camera} to stored level {:.0}, {:.2} stops there",
                response.covered_level,
                response.log2_gain(response.covered_level)
            )
        })
        .collect();
    if calibrated.is_empty() {
        "by no camera".to_string()
    } else {
        calibrated.join(", ")
    }
}

/// The cameras with data for a response whose response a joint calibration
/// left not calibrated, each with why, as `camera 0 (not better: …)`, or
/// `None` where there is none. A camera with no data had nothing to fit, so
/// it is left out, as the command's summary leaves it out.
fn responses_not_calibrated(calibration: &ColourCalibration) -> Option<String> {
    let not_calibrated: Vec<String> = (calibration.camera_response_reasons.iter().enumerate())
        .filter_map(|(camera, reason)| {
            let why = response_reason(reason.as_ref()?)?;
            Some(format!("camera {camera} ({why})"))
        })
        .collect();
    (!not_calibrated.is_empty()).then(|| not_calibrated.join(", "))
}

/// Why a camera's response was left not calibrated, as a phrase in the
/// command's words, or `None` for a camera with no data.
fn response_reason(reason: &UncalibratedResponseReason) -> Option<String> {
    // The match names every reason, so a reason added to the core does not
    // compile until the entry has words for it.
    match *reason {
        UncalibratedResponseReason::NoData => None,
        UncalibratedResponseReason::NotConverged => Some(
            "not converged: a fit of its response did not meet the tolerance in the rounds \
             allowed"
                .to_string(),
        ),
        UncalibratedResponseReason::NotIncreasing => Some(
            "not increasing: the curve of a fit of its response is not strictly increasing, \
             so two stored levels would stand for one light"
                .to_string(),
        ),
        UncalibratedResponseReason::NotBetter {
            levels_without,
            levels_with,
        } => Some(format!(
            "not better: held-out leftover {levels_with:.2} stored levels with the response, \
             not below {levels_without:.2} without"
        )),
        // An infinite standard error is that of a camera whose photographs
        // fall in too few of the jackknife's groups to read one from.
        UncalibratedResponseReason::NotDetermined {
            coefficient_standard_error,
            ..
        } if coefficient_standard_error == f32::INFINITY => Some(
            "not determined: its views are in fewer than three groups of photographs, too few \
             for a standard error"
                .to_string(),
        ),
        UncalibratedResponseReason::NotDetermined { z, min_z, .. } => Some(format!(
            "not determined: its coefficient is {z:.2} standard errors from zero, under the \
             {min_z} needed"
        )),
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

/// The Action Log's sentence for a drop of `label`'s colour model, which held
/// what `dropped` says, over `images` images and `cameras` cameras, in the
/// words `sfm xform --drop-colour-model` prints.
pub(crate) fn dropped_text(
    label: &str,
    images: usize,
    cameras: usize,
    dropped: DroppedColourModel,
) -> String {
    format!(
        "Dropped the colour model of {label}: {} of {} {} calibrated, {} of {} had a \
         vignetting curve and {} had a calibrated response",
        dropped.calibrated_images,
        counted(images, "image", "images"),
        was(dropped.calibrated_images),
        dropped.cameras_with_vignetting,
        counted(cameras, "camera", "cameras"),
        dropped.cameras_with_response,
    )
}

impl AppState {
    /// Why calibrating `id`'s colour model as `kind` is refused right now, or
    /// `None`: the menu entry's gate asked of a node this state holds, which
    /// is the form the wire and the job want.
    pub(crate) fn calibrate_colour_model_refusal(
        &self,
        id: ReconId,
        kind: ColourCalibrationKind,
    ) -> Option<String> {
        let Some(node) = self.node(id) else {
            return Some(NOT_LOADED.to_string());
        };
        let busy = self.edit_refusal(id);
        match kind {
            ColourCalibrationKind::Joint => calibrate_colour_model_refusal(node, busy.as_deref()),
            ColourCalibrationKind::ImagesNotCalibrated => {
                calibrate_images_not_calibrated_refusal(node, busy.as_deref())
            }
        }
    }

    /// Why dropping `id`'s colour model is refused right now, or `None`.
    pub(crate) fn drop_colour_model_refusal(&self, id: ReconId) -> Option<String> {
        let Some(node) = self.node(id) else {
            return Some(NOT_LOADED.to_string());
        };
        drop_colour_model_refusal(node, self.edit_refusal(id).as_deref())
    }

    /// Start a calibration of `id`'s colour model as `kind`, as the node's
    /// next version, on a worker, at the calibration's default settings.
    ///
    /// Returns as soon as the worker is running, and the outcome's entry is
    /// written when it lands, as for Refit All Points. An `Err` is a refusal
    /// to begin, logged here.
    pub(crate) fn start_calibrate_colour_model(
        &mut self,
        id: ReconId,
        kind: ColourCalibrationKind,
    ) -> Result<Option<u64>, String> {
        let outcome = self
            .calibrate_colour_model_job(id, kind)
            .and_then(|job| self.start_background_task(kind.operation(), id, job))
            .map(Some);
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        outcome
    }

    /// Start dropping `id`'s colour model, as the node's next version, on a
    /// worker. As [`Self::start_calibrate_colour_model`].
    pub(crate) fn start_drop_colour_model(&mut self, id: ReconId) -> Result<Option<u64>, String> {
        let outcome = self
            .drop_colour_model_job(id)
            .and_then(|job| self.start_background_task(Operation::DROP_COLOUR_MODEL, id, job))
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
    pub(crate) fn calibrate_colour_model_job(
        &self,
        id: ReconId,
        kind: ColourCalibrationKind,
    ) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        let refuse = {
            let label = label.clone();
            let verb = kind.verb();
            move |why: String| format!("{verb} of {label} refused: {why}")
        };
        // The gate is the menu entry's own, so the entry and the edit cannot
        // disagree about when the calibration can run.
        if let Some(why) = self.calibrate_colour_model_refusal(id, kind) {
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
            let calibrated = match kind {
                ColourCalibrationKind::Joint => source
                    .calibrate_colour_model(&views, None, &pool, &options, &p_calibrate)
                    .map(|(value, calibration)| {
                        let text = joint_text(&label, &calibration);
                        (value, joint_label(&label, &calibration), text)
                    }),
                ColourCalibrationKind::ImagesNotCalibrated => source
                    .calibrate_uncalibrated_images(&views, &pool, &options, &p_calibrate)
                    .map(|(value, report)| {
                        let newly =
                            outcome_count(&report, ImageCalibrationOutcome::NewlyCalibrated);
                        (
                            value,
                            images_not_calibrated_label(&label, newly),
                            images_not_calibrated_text(&label, &report),
                        )
                    }),
            };
            super::note_region_reads(&p_calibrate, &pool);
            let (value, version_label, text) = match calibrated {
                Ok(calibrated) => calibrated,
                Err(ColourCalibrationError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };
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

    /// The drop, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through. It
    /// reads no file: the identity model takes the place of the one held.
    pub(crate) fn drop_colour_model_job(&self, id: ReconId) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        if let Some(why) = self.drop_colour_model_refusal(id) {
            return Err(format!("Drop colour model of {label} refused: {why}"));
        }
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        Ok(Box::new(move |progress| {
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let (materialised, mat_map) = if !edited.has_edits() {
                (None, None)
            } else {
                let _phase = progress.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(PointMap::Rows(map)))
            };
            let source: &SfmrReconstruction = materialised.as_ref().unwrap_or(&edited.base);
            let (value, dropped) = source.drop_colour_model();
            let text = dropped_text(&label, value.image_count(), value.camera_count(), dropped);
            Finished::Produced {
                value,
                map: identity_after(mat_map),
                version_label: format!("Dropped the colour model of {label}"),
                text,
            }
        }))
    }
}
