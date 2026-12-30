// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Calibrate Images Not Calibrated as an op: a colour record for each image
//! that the last joint calibration left without one, or that was added since.

use sfmtool_core::reconstruction::colour_model::{
    calibrate_uncalibrated_images_preconditions, ImageCalibrationOutcome,
    UncalibratedImageCalibration, UncalibratedImageCalibrationOptions, UncalibratedImageReason,
};
use sfmtool_core::EditedReconstruction;
use sfmtool_progress::Progress;

use crate::calibrate_colour_model::run_calibration;
use crate::context::OpContext;
use crate::error::OpError;
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::reconstruction::ReconstructionInput;
use crate::text::{counted, reasons, OpText, VersionLabel};

/// Calibrate Images Not Calibrated:
/// [`SfmrReconstruction::calibrate_uncalibrated_images`] on a reconstruction.
///
/// It is for a reconstruction whose colour model a joint calibration
/// ([`CalibrateColourModel`](crate::CalibrateColourModel)) fitted and that has
/// images without a record since, such as ones that were added. The joint
/// calibration fits every record again; this one leaves the records, vignetting
/// and responses that the model holds as they are.
///
/// Pending edits, the photographs read, the point indexes and a run that changes
/// nothing are as Calibrate Colour Model has them. A reconstruction whose every
/// image is calibrated is refused.
///
/// [`SfmrReconstruction::calibrate_uncalibrated_images`]: sfmtool_core::SfmrReconstruction::calibrate_uncalibrated_images
#[derive(Debug, Clone, Copy, Default)]
pub struct CalibrateUncalibratedImages;

impl Op for CalibrateUncalibratedImages {
    const ID: &'static str = "calibrate_uncalibrated_images";
    type Params = UncalibratedImageCalibrationOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = UncalibratedImageCalibration;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Calibrate Images Not Calibrated",
            task_name: "Calibrate images not calibrated",
            doc: "Fit the exposure and colour balance of each image that the colour model holds \
                  as not calibrated, such as one added since Calibrate Colour Model ran, by \
                  comparing its views with the calibrated views of the same points. The records \
                  of the calibrated images and every camera's vignetting and response stay as \
                  they are, where Calibrate Colour Model fits all of them again. An image that \
                  its views do not determine is left not calibrated. Points at infinity take \
                  part. No point is moved or removed.",
            good_for: "",
            // As Calibrate Colour Model: between the photographs, through the
            // render of the tiles and between the images fitted.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(params: &UncalibratedImageCalibrationOptions) -> Result<(), OpError> {
        Ok(params.validate()?)
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        _params: &UncalibratedImageCalibrationOptions,
    ) -> Result<(), OpError> {
        Ok(calibrate_uncalibrated_images_preconditions(
            &inputs.reconstruction,
        )?)
    }

    fn run(
        inputs: ReconstructionInput,
        params: &UncalibratedImageCalibrationOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, UncalibratedImageCalibration), OpError> {
        <Self as Op>::check(&inputs, params)?;
        run_calibration(inputs, ctx, progress, |recon, views, pool, progress| {
            recon.calibrate_uncalibrated_images(views, pool, params, progress)
        })
    }

    fn text(
        _params: &UncalibratedImageCalibrationOptions,
        report: &UncalibratedImageCalibration,
    ) -> OpText {
        let newly = outcome_count(report, ImageCalibrationOutcome::NewlyCalibrated);
        let label = if newly == 0 {
            VersionLabel::exactly("Calibrated no image of ", "")
        } else {
            VersionLabel::exactly(
                format!("Calibrated {} of ", counted(newly, "image", "images")),
                format!(
                    " that {} not calibrated",
                    if newly == 1 { "was" } else { "were" }
                ),
            )
        };
        OpText {
            label,
            outcome: outcome(report),
            sentence: None,
        }
    }

    /// The text of the calibration, and that the model is as it was.
    fn unchanged_text(
        params: &UncalibratedImageCalibrationOptions,
        report: &UncalibratedImageCalibration,
    ) -> OpText {
        Self::text(params, report).and_then("the colour model is unchanged")
    }
}

/// How many images of `report` came to `outcome`.
fn outcome_count(report: &UncalibratedImageCalibration, outcome: ImageCalibrationOutcome) -> usize {
    (report.image_outcomes.iter())
        .filter(|&&o| o == outcome)
        .count()
}

/// What the sentence says after the label: the held-out leftovers the records were
/// judged against, the images left not calibrated by reason, and the images
/// calibrated already. A count of zero is left out.
fn outcome(report: &UncalibratedImageCalibration) -> String {
    let left = outcome_count(report, ImageCalibrationOutcome::NotCalibrated);
    let already = outcome_count(report, ImageCalibrationOutcome::AlreadyCalibrated);
    let mut parts = vec![format!(
        "judged against the held-out leftover {:.3} common and {:.3} chromatic stops",
        report.held_out_leftover_common_stops, report.held_out_leftover_chromatic_stops
    )];
    if left > 0 {
        let mut no_view = 0;
        let mut standard_error = 0;
        // The match names every reason, so a reason added to the core does not
        // compile until the sentence has words for it.
        for reason in report.not_calibrated_reasons.iter().flatten() {
            match reason {
                UncalibratedImageReason::NoComparableView => no_view += 1,
                UncalibratedImageReason::StandardError { .. } => standard_error += 1,
            }
        }
        let why = reasons([
            (
                no_view,
                "with no view that can be compared with calibrated views",
            ),
            (
                standard_error,
                "whose record's standard error is not below the held-out leftover",
            ),
        ]);
        parts.push(format!(
            "{} left not calibrated ({why})",
            counted(left, "image", "images")
        ));
    }
    if already > 0 {
        parts.push(format!(
            "{} calibrated already",
            counted(already, "image", "images")
        ));
    }
    parts.join(", ")
}
