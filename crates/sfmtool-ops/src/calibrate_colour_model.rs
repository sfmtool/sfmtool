// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Calibrate Colour Model as an op: a reconstruction's colour model fitted from
//! its own tracks and photographs.

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::reconstruction::colour_model::{
    calibrate_colour_model_preconditions, ColourCalibration, ColourCalibrationError,
    ColourCalibrationOptions, UncalibratedResponseReason, VignettingNotKeptReason,
};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_progress::Progress;

use crate::context::{OpContext, PhotographScope};
use crate::error::OpError;
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::photographs::{note_region_reads, read_views};
use crate::reconstruction::ReconstructionInput;
use crate::text::{counted, OpText, VersionLabel};

/// Calibrate Colour Model: [`SfmrReconstruction::calibrate_colour_model`] on a
/// reconstruction, with no view left out.
///
/// A reconstruction with point edits not yet merged is materialised first, and
/// the output is a reconstruction with none, every point at its index in that
/// value. Its images, cameras and points are the input's, so every index in the
/// report names one of them. A run whose model and view-direction terms are those
/// that the input holds, as a file stores them
/// ([`SfmrReconstruction::stores_same_colour_model`]), gives the input with its
/// pending edits merged, or leaves it unchanged ([`Replaced::Unchanged`]) where it
/// has none.
///
/// The run loads the photographs of the images that some live point observes from
/// the cache of its context as it starts. An image that no point observes has no
/// view to calibrate it by, so it is left not calibrated without its photograph.
///
/// [`SfmrReconstruction::calibrate_colour_model`]: sfmtool_core::SfmrReconstruction::calibrate_colour_model
/// [`SfmrReconstruction::stores_same_colour_model`]: sfmtool_core::SfmrReconstruction::stores_same_colour_model
#[derive(Debug, Clone, Copy, Default)]
pub struct CalibrateColourModel;

impl Op for CalibrateColourModel {
    const ID: &'static str = "calibrate_colour_model";
    type Params = ColourCalibrationOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = ColourCalibration;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Calibrate Colour Model",
            task_name: "Calibrate colour model",
            doc: "Fit every image's exposure and colour balance and every camera's vignetting \
                  and response from the colours that the points' patches have in each photograph, \
                  and replace the colour model with the result. An image that the data do not \
                  determine is left not calibrated, and where that is every image the model is \
                  the identity model. Points at infinity take part. No point is moved or \
                  removed.",
            good_for: "",
            // The read of the photographs polls the flag between them, and
            // the calibration through the render of the tiles and between its
            // fits.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(params: &ColourCalibrationOptions) -> Result<(), OpError> {
        Ok(params.validate()?)
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        _params: &ColourCalibrationOptions,
    ) -> Result<(), OpError> {
        Ok(calibrate_colour_model_preconditions(
            &inputs.reconstruction,
        )?)
    }

    fn run(
        inputs: ReconstructionInput,
        params: &ColourCalibrationOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, ColourCalibration), OpError> {
        <Self as Op>::check(&inputs, params)?;
        run_calibration(inputs, ctx, progress, |recon, views, pool, progress| {
            recon.calibrate_colour_model(views, None, pool, params, progress)
        })
    }

    fn text(_params: &ColourCalibrationOptions, calibration: &ColourCalibration) -> OpText {
        let headline = headline(calibration);
        let outcome = format!("{headline}{}", details(calibration));
        let of = "Calibrated the colour model of ";
        OpText {
            label: VersionLabel::exactly(of, format!(": {headline}")),
            sentence: Some(VersionLabel::exactly(of, format!(": {outcome}"))),
            outcome,
        }
    }

    /// The text of the calibration, and that the model is as it was, which the
    /// calibration's figures do not say. The label stays the short one, since the
    /// sentence is hundreds of characters long.
    fn unchanged_text(
        params: &ColourCalibrationOptions,
        calibration: &ColourCalibration,
    ) -> OpText {
        Self::text(params, calibration).and_then("the colour model is unchanged")
    }
}

/// Run `calibrate` on the reconstruction of `inputs`, with its pending edits
/// merged, and the photographs of the images some live point observes: what
/// [`CalibrateColourModel`] and
/// [`CalibrateUncalibratedImages`](crate::CalibrateUncalibratedImages) both do
/// once their checks have passed.
///
/// The output is unchanged where the calibration's reconstruction stores the
/// colour model and the view-direction terms that the input stores.
pub(crate) fn run_calibration<R>(
    inputs: ReconstructionInput,
    ctx: &OpContext<'_>,
    progress: &Progress<'_>,
    calibrate: impl FnOnce(
        &SfmrReconstruction,
        &[Option<ProjectedImage<'_>>],
        &RegionPool,
        &Progress<'_>,
    ) -> Result<(SfmrReconstruction, R), ColourCalibrationError>,
) -> Result<(Replaced<EditedReconstruction>, R), OpError> {
    progress.check_cancel()?;
    let [p_read, p_calibrate] = progress.split(READ_AND_CALIBRATE);
    let edited = &inputs.reconstruction;
    let images = PhotographScope::Observed.images(edited);
    let read = read_views(ctx, &edited.base, &images, &p_read)?;
    progress.check_cancel()?;
    let (recon, map) = inputs.merged(&p_calibrate);
    let pool = RegionPool::for_kernel_call();
    let calibrated = calibrate(&recon, &read.available_views(), &pool, &p_calibrate);
    note_region_reads(&pool, &p_calibrate);
    let (next, report) = calibrated?;
    let output = if next.stores_same_colour_model(&recon) {
        inputs.nothing_changed(recon, map)
    } else {
        Replaced::next(next, map)
    };
    Ok((output, report))
}

/// How a run's progress is divided between reading the photographs and the
/// calibration, as weights for [`Progress::split`].
const READ_AND_CALIBRATE: [f32; 2] = [1.0, 9.0];

/// What the version's label says of a calibration after the reconstruction's name:
/// how many of its images are calibrated, with the held-out leftover where any is.
fn headline(calibration: &ColourCalibration) -> String {
    let images = calibration.model.images().len();
    let calibrated = calibrated_count(calibration);
    if calibrated == 0 {
        return "no image calibrated".to_string();
    }
    format!(
        "{calibrated} of {}, held-out leftover {}",
        counted(images, "image", "images"),
        stops(calibration.held_out_leftover_stops_rgb)
    )
}

/// What the sentence says after the [`headline`]: the held-out leftover in stored
/// levels, the points, observations and rounds the model was fitted from, whether
/// the fit ended on the most rounds allowed, the points with a view-direction term,
/// each camera's vignetting and response, and the images left not calibrated. Where
/// no image is calibrated it says that the model is the identity model, with no
/// leftover and no response.
fn details(calibration: &ColourCalibration) -> String {
    let left = calibration.model.images().len() - calibrated_count(calibration);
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
    if calibrated_count(calibration) == 0 {
        return format!(", {fitted_from}; the colour model is the identity model");
    }
    let mut text = format!(
        " and {}, {fitted_from}; view-direction terms: {}; vignetting kept: {}",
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

/// Three per-channel figures in stops, as `R 0.086, G 0.075, B 0.113 stops`,
/// the form `sfm xform --calibrate-colour-model` prints them in.
fn stops(values: [f32; 3]) -> String {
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

/// How many images a joint calibration calibrated.
fn calibrated_count(calibration: &ColourCalibration) -> usize {
    (calibration.model.images().iter())
        .filter(|record| record.calibrated)
        .count()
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
    // compile until the sentence has words for it.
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
    // compile until the sentence has words for it.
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
