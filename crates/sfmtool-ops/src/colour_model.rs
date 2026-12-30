// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Drop Colour Model as an op: a reconstruction's colour model reset to the
//! identity model.

use sfmtool_core::EditedReconstruction;
use sfmtool_params::{Params, Values};
use sfmtool_progress::Progress;

use crate::context::OpContext;
use crate::error::OpError;
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::reconstruction::ReconstructionInput;
use crate::text::{counted, OpText, VersionLabel};

/// The params of Drop Colour Model, which has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Params)]
pub struct DropColourModelOptions {}

/// What the colour model that Drop Colour Model dropped held.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Values)]
pub struct DropColourModelReport {
    /// The images of the reconstruction.
    pub images: usize,
    /// The images that were calibrated.
    pub calibrated_images: usize,
    /// The cameras of the reconstruction.
    pub cameras: usize,
    /// The cameras that had a vignetting curve.
    pub cameras_with_vignetting: usize,
    /// The cameras whose response was calibrated.
    pub cameras_with_response: usize,
}

/// Drop Colour Model:
/// [`SfmrReconstruction::drop_colour_model`](sfmtool_core::SfmrReconstruction::drop_colour_model)
/// on a reconstruction. It reads no photograph, and refuses a reconstruction
/// that holds the identity model, so a run always gives a next version.
#[derive(Debug, Clone, Copy, Default)]
pub struct DropColourModel;

impl Op for DropColourModel {
    const ID: &'static str = "drop_colour_model";
    type Params = DropColourModelOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = DropColourModelReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Drop Colour Model",
            task_name: "Drop colour model",
            doc: "Reset the colour model to the identity model: every image not calibrated, \
                  every camera without a vignetting curve and with the identity response, and no \
                  calibration record. The points' view-direction terms, which were fitted with \
                  the model, are dropped with it. It reads no photograph, and refuses a \
                  reconstruction that holds the identity model.",
            good_for: "",
            // The run reads the flag before and after the pending point edits
            // are merged; the drop after that is one copy with no poll in it.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(_params: &DropColourModelOptions) -> Result<(), OpError> {
        Ok(())
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        _params: &DropColourModelOptions,
    ) -> Result<(), OpError> {
        let images = &inputs.reconstruction.base.image_set;
        if images.colour_model_in_step().is_identity() {
            Err(OpError::IdentityColourModel)
        } else {
            Ok(())
        }
    }

    fn run(
        inputs: ReconstructionInput,
        params: &DropColourModelOptions,
        _ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, DropColourModelReport), OpError> {
        <Self as Op>::check(&inputs, params)?;
        progress.check_cancel()?;
        let (recon, map) = inputs.merged(progress);
        progress.check_cancel()?;
        let (next, dropped) = recon.drop_colour_model();
        let report = DropColourModelReport {
            images: next.image_count(),
            calibrated_images: dropped.calibrated_images,
            cameras: next.camera_count(),
            cameras_with_vignetting: dropped.cameras_with_vignetting,
            cameras_with_response: dropped.cameras_with_response,
        };
        Ok((Replaced::next(next, map), report))
    }

    fn text(_params: &DropColourModelOptions, report: &DropColourModelReport) -> OpText {
        let were = if report.calibrated_images == 1 {
            "was"
        } else {
            "were"
        };
        OpText {
            label: VersionLabel::around("Dropped the colour model of", ""),
            outcome: format!(
                "{} of {} {were} calibrated, {} of {} had a vignetting curve and {} had a \
                 calibrated response",
                report.calibrated_images,
                counted(report.images, "image", "images"),
                report.cameras_with_vignetting,
                counted(report.cameras, "camera", "cameras"),
                report.cameras_with_response,
            ),
            sentence: None,
        }
    }
}
