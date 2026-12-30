// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Calibrating a reconstruction's colour model from its own tracks: the
//! tiles of every usable point are rendered, each view's gain against the
//! point's other views is measured on the view's own texels, and the model
//! is fitted to those gains in rounds. A held-out half of the points
//! proposes each camera's response, decides which images are calibrated and
//! measures what the model leaves, and fits that each leave out a group of
//! photographs decide which cameras keep their vignetting and their
//! response.

use std::cmp::Ordering::{self, Less};
use std::sync::atomic::AtomicUsize;

use nalgebra::Vector3;
use rayon::prelude::*;
use sfmtool_params::{Params, PerCamera, PerImage, Values};
use sfmtool_sfmr_format::ViewDirectionTermFigures;

use crate::camera::sampler::{RegionPool, SamplerChoice, ViewRegions};
use crate::camera::{PhotographCache, PhotographReadError};
use crate::numeric::{
    median_in_place, median_variance, quantile_in_place, quantile_of_counts, splitmix64,
};
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::reference_view::{source_clipped_samples, view_tile_sample_positions};
use crate::patch::stored_bitmap::{render_observation_tile, BitmapSurface};
use crate::patch::{PatchCloud, PatchCounter};
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::inconsistent_colour::direction_term::{
    direction_to_camera, in_patch_frame,
};
use crate::reconstruction::inconsistent_colour::tile_gain::{tile_half, GainReading};
use crate::workspace::cache::{read_available, ReadViews};
use crate::{progress_note, SfmrReconstruction};

use super::direction_prior::{points_with_term, DirectionPrior, HeldOutViews, TermFigures};
use super::fit::{fit_increment, robust_sd, FitRow, FitTerms, TermRows};
use super::gains::{
    own_texels, read_point, GainScratch, GainTexels, PointDirections, PointReading, PointReads,
    PointTiles, ResponseTables, TileView,
};
use super::significance::curve_significance;
use super::{
    CameraResponse, CameraVignetting, ColourModel, ImageColourRecord, ImageRecordPart,
    ImageRecordStandardErrors, RESPONSE_START_LEVEL,
};

/// The fits a calibration runs, at most: the two folds with every camera's
/// vignetting, the two that add the responses, then twice (the two passes of
/// the keep rule) the fit of the candidate terms on every point and the
/// [`JACKKNIFE_GROUPS`] refits that each leave out a group of photographs,
/// then the two folds with the terms kept and every observed image fitted,
/// the two with the images kept, and the fit on every point, and those five
/// again with no response where that fit holds a response and does not
/// converge. The fits whose result is already known, that have nothing to
/// fit, or that are not reached (the pair with the responses, where no
/// camera has data for one; the second pass, where the first dropped no term
/// or kept none; a pair of folds or a fit on every point already run with
/// the same terms; and the last five, where the fit on every point converged
/// or holds no response), are counted without being run. The fits that settle
/// the shrinkage of the view-direction terms (`Fitter::held_out_settled`)
/// count as part of the pair they settle.
const FIT_COUNT: u64 = 14 + 2 * (1 + JACKKNIFE_GROUPS as u64);

/// The rounds of a fit in which each view's gain is trimmed afresh. The
/// read of the last of them records which texels each trimmed gain was
/// fitted on, and every later round of the fit reads each gain as the one
/// least-squares gain over those texels, so that from then on the rounds
/// iterate over a fixed set of texels: a trimmed set chosen afresh each
/// round can flip between two sets, and the fit then changes some value by
/// about the tolerance in every round and never stops.
///
/// Six, because every fit without a response on the four checked-in
/// ground truths ends within six rounds, so the hold changes no such fit.
const TRIM_FREE_ROUNDS: usize = 6;

/// The groups of photographs the standard errors of a camera's vignetting
/// and response are read over: each group's photographs are left out of one
/// refit in turn ([`jackknife_groups`]).
const JACKKNIFE_GROUPS: usize = 8;

/// The relative change of the shrinkage a pair of half fits is fitted under
/// that is not worth another fit of the pair.
const SHRINKAGE_TOLERANCE: f64 = 0.02;

/// The most times a pair of half fits is fitted again under the shrinkage
/// its held-out gains give.
const SHRINKAGE_ROUNDS: usize = 8;

/// The passes of the keep rule, at most: the terms that pass the first are
/// judged once more where the first dropped a term, and not a third time.
const KEEP_PASSES: usize = 2;

/// The fewest groups of photographs holding a camera's views that a
/// standard error of its response's coefficient is read from. With fewer,
/// the standard error is infinite, `z` is `0` and the response is
/// [`UncalibratedResponseReason::NotDetermined`].
const RESPONSE_JACKKNIFE_MIN_GROUPS: usize = 3;

/// The fewest groups of photographs holding a camera's views that the
/// significance of its vignetting is read from: one more than the three
/// channel values the test takes together, the fewest whose refits give a
/// covariance of rank three and leave the `F` distribution a degree of
/// freedom. With fewer, the standard errors are infinite, `F` is `0`, `p` is
/// `1` and the vignetting is [`VignettingNotKeptReason::NotDetermined`].
const VIGNETTING_JACKKNIFE_MIN_GROUPS: usize = 4;

/// The `p` under which a calibration keeps a camera's vignetting: `p` is the
/// probability, under no vignetting, of an `F` at least as large as the one
/// read for the three channel values of the camera's curve at its covered
/// radius against their jackknife covariance
/// ([`camera_vignetting_p_values`](ColourCalibration::camera_vignetting_p_values)).
///
/// 0.05 is a chosen value, the conventional level of a test, and not one
/// read from data: the checked-in reconstructions show no gap to put a bar
/// in. The demo scene, whose photographs have no vignetting, reads a `p` of
/// 0.078. Of the eleven cameras of the nine checked-in reconstructions,
/// four read from 0.026 to 0.039, within a factor of two of the bar
/// (`seoul_bull_sculpture`'s first ground truth, `dino_dog_toy`'s ground
/// truth and camera 1 of each of `kerry_park`'s ground truths), and the
/// other seven from 0.016 down to under 0.0001
/// (`specs/core/reconstruction/colour-model.md` § "What is kept").
pub const VIGNETTING_MAX_P: f32 = 0.05;

/// The least `z` at which a calibration keeps a camera's response: `z` is
/// the coefficient of the fit of the candidate terms on every point, in
/// absolute value, over its standard error from the jackknife over groups of
/// photographs
/// ([`camera_response_coefficient_standard_errors`](ColourCalibration::camera_response_coefficient_standard_errors)),
/// so a response is kept where its coefficient is at least three standard
/// errors from zero, the coefficient of the sRGB curve.
///
/// Three, a significance level and not a value tuned to a dataset. Under the
/// delete-one-photograph jackknife, a refit per photograph, every camera of
/// the eight checked-in reconstructions is at or below 1.81 or at or above
/// 5.48, so no camera's verdict there turns on the value between those two
/// (`specs/core/reconstruction/colour-model.md` § "What is kept").
pub const RESPONSE_MIN_Z: f32 = 3.0;

/// The quantile of the radii of a camera's used views that a calibration
/// takes as the camera's covered radius
/// ([`CameraVignetting::covered_radius`]), a view's radius being the root
/// mean square of its used texels' normalised radii.
///
/// A quantile and not the largest radius, so that a stray view at a corner
/// does not extend the curve to the corner: three coefficients per channel
/// are not fixed by the outermost hundredth of a camera's views, which the
/// fit reads with the curve held at this radius. On `seoul_bull_sculpture`
/// it gives 0.83, the radius past which a dozen of 1,235 views lie.
pub const COVERED_RADIUS_QUANTILE: f64 = 0.99;

/// The quantile of the brightest stored values of a camera's used texels
/// that a calibration takes as the camera's covered level
/// ([`CameraResponse::covered_level`]), a texel's brightest value being the
/// largest of its three stored channels.
///
/// A quantile and not the largest value, for the reason the covered radius
/// is one: the brightest hundredth of a camera's texels does not fix the
/// steepest part of its curve, and the fit reads them with the curve held
/// at this level.
pub const COVERED_LEVEL_QUANTILE: f64 = 0.99;

/// Why a calibration left a camera's response not calibrated
/// ([`ColourCalibration::camera_response_reasons`]).
#[derive(Debug, Clone, Copy, PartialEq, Values)]
pub enum UncalibratedResponseReason {
    /// The camera has no used view, its covered level is not above
    /// [`RESPONSE_START_LEVEL`], or one half of the points holds no texel of
    /// it above that level, so there was nothing to fit a curve to or to
    /// check one against. Also every camera of a calibration that
    /// calibrated no image.
    NoData,
    /// A fit that decides the camera's response did not meet
    /// [`tolerance_stops`](ColourCalibrationOptions::tolerance_stops) in
    /// [`max_rounds`](ColourCalibrationOptions::max_rounds): one of the two
    /// half fits with the responses, or, for a camera that reached the test
    /// of `z`, the fit of the candidate terms on every point or one of the
    /// refits that leave out a group of photographs holding a view of the
    /// camera.
    /// Also every camera whose response the keep rule kept where the fit on
    /// every point with the terms kept, run after those fits, holds a
    /// response and did not meet the tolerance: the calibration then keeps
    /// no response.
    NotConverged,
    /// The curve of at least one fit that decides the camera's response is
    /// not strictly increasing ([`CameraResponse::is_increasing`]): the last
    /// round of the fit reached a coefficient past the last one that is,
    /// and ended on that one. The fits are those
    /// [`Self::NotConverged`] names.
    NotIncreasing,
    /// The camera's held-out leftover in stored levels, pooled over its
    /// three channels, is not lower with the responses: `levels_with` with
    /// them is equal to `levels_without` without them, or higher, or either
    /// is `NaN`. Each figure is the robust standard deviation of the
    /// residuals in stored levels of the camera's held-out views, the three
    /// channels' residuals taken together as one population.
    NotBetter {
        levels_without: f32,
        levels_with: f32,
    },
    /// The coefficient is under `min_z` ([`RESPONSE_MIN_Z`]) standard errors
    /// from zero: `z`
    /// ([`ColourCalibration::camera_response_z_values`]) is the
    /// coefficient of the fit on every point, in absolute value, over
    /// `coefficient_standard_error`
    /// ([`ColourCalibration::camera_response_coefficient_standard_errors`]),
    /// which is infinite, and `z` then `0`, for a camera whose views are in
    /// fewer than three groups of photographs.
    NotDetermined {
        z: f32,
        min_z: f32,
        coefficient_standard_error: f32,
    },
}

impl UncalibratedResponseReason {
    /// The reason's name: `no_data`, `not_converged`, `not_increasing`,
    /// `not_better` or `not_determined`.
    pub fn name(self) -> &'static str {
        match self {
            Self::NoData => "no_data",
            Self::NotConverged => "not_converged",
            Self::NotIncreasing => "not_increasing",
            Self::NotBetter { .. } => "not_better",
            Self::NotDetermined { .. } => "not_determined",
        }
    }
}

/// Why a calibration did not keep a camera's vignetting
/// ([`ColourCalibration::camera_vignetting_reasons`]).
#[derive(Debug, Clone, Copy, PartialEq, Values)]
pub enum VignettingNotKeptReason {
    /// The camera has no used view, so there was nothing to fit a curve to.
    /// Also every camera of a calibration that calibrated no image.
    NoData,
    /// A fit that decides the camera's vignetting did not meet
    /// [`tolerance_stops`](ColourCalibrationOptions::tolerance_stops) in
    /// [`max_rounds`](ColourCalibrationOptions::max_rounds): the fit of the
    /// candidate terms on every point, or one of the refits that leave out a
    /// group of photographs holding a view of the camera.
    NotConverged,
    /// The curve is not told from no vignetting: `p`
    /// ([`ColourCalibration::camera_vignetting_p_values`]) is not under
    /// `max_p` ([`VIGNETTING_MAX_P`]). `f` is the statistic `p` is read
    /// from ([`ColourCalibration::camera_vignetting_f_values`]) and
    /// `standard_errors_stops_rgb` the standard error of the curve's value
    /// at the covered radius per channel, which is infinite, with `f` then
    /// `0` and `p` `1`, for a camera whose views are in fewer than four
    /// groups of photographs.
    NotDetermined {
        f: f32,
        p: f32,
        max_p: f32,
        standard_errors_stops_rgb: [f32; 3],
    },
}

impl VignettingNotKeptReason {
    /// The reason's name: `no_data`, `not_converged` or `not_determined`.
    pub fn name(self) -> &'static str {
        match self {
            Self::NoData => "no_data",
            Self::NotConverged => "not_converged",
            Self::NotDetermined { .. } => "not_determined",
        }
    }
}

/// The settings of [`calibrate_colour_model`].
#[derive(Debug, Clone, Copy, PartialEq, Params)]
pub struct ColourCalibrationOptions {
    /// The fewest views a point needs, among those whose photographs were
    /// read, to be used. A view is compared with the point's other views, so
    /// it is at least 2. It is also the fewest of a point's views that
    /// must see a texel for the texel to be read in any of them.
    #[param(range = 2..)]
    pub min_observations: usize,
    /// The fewest texels of its own a view needs at a point, those it sees
    /// that enough of the point's views see and none of them clips. A
    /// view with fewer is not used at that point.
    #[param(range = 1..)]
    pub min_texels: usize,
    /// The share of a tile's texels, those with the smallest residuals, that
    /// a view's gain is fitted on. It has to be above 0.
    #[param(range = 0.0..=1.0)]
    pub trim_share: f32,
    /// The most rounds a fit runs.
    // The slowest fit on the eight checked-in reconstructions, a half fit of
    // `seattle_backyard`'s ground truth with a response, ends on its tolerance
    // in 13.
    #[param(range = 1..)]
    pub max_rounds: usize,
    /// A fit stops after the round that changes no exposure offset, channel
    /// offset, vignetting value (at the corner and at half the corner
    /// radius) or response value (at the covered level) by this many stops
    /// or more.
    #[param(label = "Tolerance", range = 0.0.., unit = "stops")]
    pub tolerance_stops: f32,
    /// The sampler each view's tile is rendered with.
    pub sampler: SamplerChoice,
}

impl Default for ColourCalibrationOptions {
    fn default() -> Self {
        Self {
            min_observations: 3,
            min_texels: 20,
            trim_share: 0.8,
            max_rounds: 20,
            tolerance_stops: 0.003,
            sampler: SamplerChoice::per_view(),
        }
    }
}

impl ColourCalibrationOptions {
    /// `Ok` when every option is in its range, and otherwise
    /// [`ColourCalibrationError::Options`] for the first one that is not,
    /// named with its range. Every calibration checks its options this way
    /// before it reads anything; a caller that decodes photographs for one
    /// can check them before the decode.
    pub fn validate(&self) -> Result<(), ColourCalibrationError> {
        let refuse = |name, why| Err(ColourCalibrationError::Options { name, why });
        if self.min_observations < 2 {
            return refuse(
                "min_observations",
                format!(
                    "min_observations is {}; it must be at least 2",
                    self.min_observations
                ),
            );
        }
        if self.min_texels < 1 {
            return refuse(
                "min_texels",
                "min_texels is 0; it must be at least 1".to_owned(),
            );
        }
        if !(self.trim_share > 0.0 && self.trim_share <= 1.0) {
            return refuse(
                "trim_share",
                format!(
                    "trim_share is {}; it must be greater than 0 and at most 1",
                    self.trim_share
                ),
            );
        }
        if self.max_rounds < 1 {
            return refuse(
                "max_rounds",
                "max_rounds is 0; it must be at least 1".to_owned(),
            );
        }
        if !(self.tolerance_stops.is_finite() && self.tolerance_stops >= 0.0) {
            return refuse(
                "tolerance_stops",
                format!(
                    "tolerance_stops is {}; it must be a finite number, 0 or more",
                    self.tolerance_stops
                ),
            );
        }
        Ok(())
    }
}

/// Whether a calibration fitted anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Values)]
pub enum ColourCalibrationState {
    /// The data constrained no image's record: the model is the identity.
    NotCalibrated,
    /// At least one image's record was fitted.
    Calibrated,
}

impl ColourCalibrationState {
    /// The state's name as a file's metadata spells it: `not_calibrated` or
    /// `calibrated`.
    pub fn name(self) -> &'static str {
        match self {
            Self::NotCalibrated => "not_calibrated",
            Self::Calibrated => "calibrated",
        }
    }
}

/// A fitted colour model with what the fit measured.
///
/// Its [`Values`] are what the calibration measured. The model and the points'
/// view-direction terms are not among them, since the reconstruction that the
/// calibration returns holds both. A figure that is `NaN` here because nothing was
/// there to measure is `null` among the values.
#[derive(Debug, Clone, PartialEq, Values)]
pub struct ColourCalibration {
    /// The model, recentred over each connected set. An image the
    /// calibration did not keep holds the identity record with
    /// [`ImageColourRecord::calibrated`] `false`, a camera whose
    /// vignetting it did not keep holds zero coefficients, and a camera
    /// whose response it did not keep holds a zero coefficient with
    /// [`CameraResponse::calibrated`] `false`.
    #[value(skip)]
    pub model: ColourModel,
    /// Whether any image was calibrated.
    pub state: ColourCalibrationState,
    /// Per image, its connected set: images joined, directly or through
    /// other images, by points used in the fit share a number, and an image
    /// no used point observes has a set of its own. The sets are numbered
    /// from 0 in the order of their first image. The exposure of one set
    /// relative to another is unknown.
    #[value(with = per_image)]
    pub image_connected_sets: Vec<u32>,
    /// Per image, how many of its observations were used.
    #[value(with = per_image)]
    pub image_observation_counts: Vec<u32>,
    /// The points used: those with a patch and enough views that have
    /// enough texels of their own.
    pub point_count: usize,
    /// The observations of those points that were used: the views with
    /// enough texels of their own.
    pub observation_count: usize,
    /// Over the points with enough views, the texels that at least
    /// [`min_observations`](ColourCalibrationOptions::min_observations) of
    /// the point's views see, each counted once whatever the number of
    /// views that see it.
    pub common_texel_count: u64,
    /// Of those, the texels left out of the fit because the photograph is
    /// clipped under the sample in at least one view that sees it.
    pub clipped_texel_count: u64,
    /// The held-out leftover per channel, in stops: the robust standard
    /// deviation of the gains of held-out points about their per-point
    /// median, read through a model fitted on the other half of the points.
    /// `NaN` when not calibrated. Only the model is divided out: the
    /// residual of a view of a point with a view-direction term holds what
    /// the term says of it. The stops are those of the model's own
    /// decode: where a camera's response is calibrated a stored level in
    /// the highlights is more stops than under the sRGB decode, so this
    /// figure does not compare a model with a response against one without;
    /// [`Self::held_out_leftover_levels_rgb`] does.
    #[value(with = measured_rgb, unit = "stops")]
    pub held_out_leftover_stops_rgb: [f32; 3],
    /// The part of the held-out leftover common to the three channels: the
    /// same statistic of each view's mean over the channels.
    #[value(with = measured, unit = "stops")]
    pub held_out_leftover_common_stops: f32,
    /// The chromatic part: the same statistic of each channel's difference
    /// from that mean.
    #[value(with = measured, unit = "stops")]
    pub held_out_leftover_chromatic_stops: f32,
    /// The held-out leftover per channel in stored levels, steps of the
    /// stored 8-bit value. For a held-out view and channel, the mean over
    /// the view's own texels of the view's stored value less what its
    /// photograph stores for the per-texel median of the point's other
    /// views that have the texel, read through a model fitted on the other
    /// half of the points;
    /// the view's residual is that mean less its median over the point's
    /// views; and the figure is the robust standard deviation of the
    /// residuals, over the same views and half fits as
    /// [`Self::held_out_leftover_stops_rgb`]. `NaN` when not calibrated.
    #[value(with = measured_rgb, unit = "levels")]
    pub held_out_leftover_levels_rgb: [f32; 3],
    /// The spread of one view's own error common to the three channels, in
    /// stops: the robust standard deviation over the same views and half
    /// fits as [`Self::held_out_leftover_common_stops`], without the noise
    /// of the point's other views. Each view's gain is read against the
    /// median of the others, so for each channel the point's own term is
    /// taken off it (`own_errors`), and what is left is divided by the square
    /// root of the variance of a view less a median of that many others over
    /// the variance of one view. It holds the errors of the half fits' image
    /// records, as the leftover does. `NaN` when not calibrated.
    #[value(with = measured, unit = "stops")]
    pub held_out_view_spread_common_stops: f32,
    /// The chromatic part of the same spread: that of each channel's
    /// difference from the mean of the three.
    #[value(with = measured, unit = "stops")]
    pub held_out_view_spread_chromatic_stops: f32,
    /// The variance the errors of the half fits' image records add to the
    /// part of a held-out residual common to the three channels, over that
    /// part's variance without them, meaned over the held-out views of
    /// calibrated images. The residual holds what the point's view-direction
    /// term says of the view, and so does its variance here. The held-out
    /// leftover common to the channels, or
    /// the held-out view spread, over the square root of one plus this is
    /// the same without those errors. `NaN` when not calibrated.
    ///
    /// Where no point has a view-direction term the variance of a record's
    /// error over that of one view is one over the weight of the views it was
    /// fitted to, a view of a point of `n` views counting `1 - 1/n`, and this
    /// is [`Self::held_out_record_variance_ratio_chromatic`]. A view of a
    /// point with a term counts less, since the point's term takes part of
    /// it, and errs by less, about the term.
    #[value(with = measured)]
    pub held_out_record_variance_ratio_common: f32,
    /// The same of the chromatic part, each channel's difference from the
    /// mean of the three, which the view-direction terms do not change.
    #[value(with = measured)]
    pub held_out_record_variance_ratio_chromatic: f32,
    /// The figures the view-direction terms were fitted under, `None` where
    /// no point has one: fewer than twenty points that could have one have
    /// six used views of calibrated images or more, the coefficients spread
    /// no more than their errors, a term predicts a held-out view no better
    /// than the level alone, or no image is calibrated. They are read from
    /// held-out gains, a point's views through the half fit that did not see
    /// the point.
    #[value(with = view_direction_term_values)]
    pub view_direction_term: Option<ViewDirectionTermFigures>,
    /// Per point of the reconstruction, up to the last one with a used view,
    /// its view-direction coefficients in stops along its patch frame's unit
    /// `u`, unit `v` and outward normal, and `None` for a point with no term:
    /// one with fewer than four used views of calibrated images, or whose
    /// views are all from one direction, at infinity, without a patch normal,
    /// or held or ranged by a constraint. Empty where
    /// [`Self::view_direction_term`] is `None`. A point past the end has no
    /// term.
    #[value(skip)]
    pub point_view_direction_terms: Vec<Option<[f32; 3]>>,
    /// The same statistic per channel with no model applied: what the
    /// held-out leftover is compared with. `NaN` with fewer than two
    /// usable points.
    #[value(with = measured_rgb, unit = "stops")]
    pub uncorrected_spread_stops_rgb: [f32; 3],
    /// Per image, the standard errors of the image's record, in stops
    /// (`record_standard_errors`): of its exposure offset, `s_t / sqrt(w)`,
    /// and of each of its channel offsets, `s_c / sqrt(w)`. `w` is the
    /// weight of the image's used views that have a gain in every channel, a
    /// view of a point of `n` such views counting `1 - 1/n`: a view says
    /// how the image differs from the point's other views, which have errors
    /// too. `s_t` and `s_c` are the spreads of one view's own error, common
    /// to the channels and chromatic, each the larger of the image's own and
    /// the pooled one, read from the views' held-out errors
    /// (`own_errors`) without the part the errors of the half fits' records
    /// add. `INFINITY` for an image with no view of positive weight, and for
    /// every image where fewer than two points are usable.
    ///
    /// Where points have view-direction terms, the exposure offset's figure
    /// is that of a fit with them: `sqrt(Σ a T) / Σ a` over the same views,
    /// with `a` the `1 - 1/n` less the view's leverage on its point's
    /// coefficients and `T` the variance of its gain about its point's level
    /// and term, times the robust standard deviation of its views' errors
    /// over what is expected of them where that is above one. The channel
    /// offsets' figure is the same with and without terms.
    ///
    /// An image is calibrated where its views determine its record, which is
    /// judged on the held-out leftover and not on these figures: where the
    /// larger of the leftover of the image's own views and the pooled one,
    /// over the square root of their number, is below the pooled one, for
    /// the part common to the channels and for the chromatic part. A view of
    /// weight zero, the only one of its point with a gain in every channel,
    /// determines nothing and is not counted.
    ///
    /// The figures are optimistic: they take an image's views as
    /// independent, and nearby patches of one photograph share part of the
    /// leftover, so `n` views hold fewer than `n` independent measurements.
    /// The residuals are those of the half fits the decision is taken on,
    /// which hold the vignetting and the responses kept and fit every
    /// observed image; they are the half fits of
    /// [`Self::held_out_leftover_stops_rgb`] unless an image is not
    /// calibrated.
    #[value(with = per_image_errors)]
    pub image_record_standard_errors: Vec<ImageRecordStandardErrors>,
    /// Per camera, the value of its vignetting curve at its covered radius
    /// per channel, in stops, in the fit the keep rule judged it in: the fit
    /// of the candidate terms on every point, of the last pass that held the
    /// camera's vignetting. For a camera that keeps its vignetting it is the
    /// value of the model returned where
    /// [`Self::judged_fit_returned`] is `true`. `NaN` for a camera with
    /// [`VignettingNotKeptReason::NoData`].
    #[value(with = per_camera_measured_rgb, unit = "stops")]
    pub camera_vignetting_log2_gains_at_covered_radii_rgb: Vec<[f32; 3]>,
    /// Per camera and channel, the standard error of that value, by the
    /// delete-a-group jackknife over groups of photographs that
    /// [`Self::camera_response_coefficient_standard_errors`] describes, read
    /// from the same refits: `sqrt((G − 1) / G · Σ (v_g − v̄)²)` over the `G`
    /// groups that hold a view of the camera. `INFINITY` for a camera whose
    /// views are in fewer than four groups, and `NaN` for a camera with
    /// [`VignettingNotKeptReason::NoData`].
    #[value(with = per_camera_measured_rgb, unit = "stops")]
    pub camera_vignetting_standard_errors_stops_rgb: Vec<[f32; 3]>,
    /// Per camera, `F` of its vignetting: with `v` the three channel values
    /// above and `S` their jackknife covariance over the same `G` refits,
    /// `(G − 3) / (3 (G − 1)) · vᵀ S⁻¹ v`, Hotelling's statistic scaled to
    /// the `F` distribution with 3 and `G − 3` degrees of freedom. `0` for a
    /// camera in fewer than four groups, and `NaN` where the standard errors
    /// are.
    #[value(with = per_camera_measured)]
    pub camera_vignetting_f_values: Vec<f32>,
    /// Per camera, `p` of its vignetting: the probability that a variable
    /// with that `F` distribution is at least
    /// [`Self::camera_vignetting_f_values`]. A camera keeps its vignetting
    /// only where it is under [`VIGNETTING_MAX_P`]. `1` for a camera in
    /// fewer than four groups, and `NaN` where the standard errors are.
    #[value(with = per_camera_measured)]
    pub camera_vignetting_p_values: Vec<f32>,
    /// Per camera, why its vignetting is not kept, and `None` for a camera
    /// that keeps it.
    #[value(with = per_camera)]
    pub camera_vignetting_reasons: Vec<Option<VignettingNotKeptReason>>,
    /// Per camera, the standard error of its response's coefficient, by a
    /// delete-a-group jackknife over groups of photographs. The images are
    /// put in eight groups: a camera with eight photographs (images with a
    /// used view) or fewer has each of them in a group of its own, and a
    /// photograph of a camera with more is in the group its index hashes to.
    /// For each group a refit leaves out every view of the group's images,
    /// with the candidate terms (the vignetting of every camera still a
    /// candidate, and the response of every camera that passed the keep
    /// rule's first conditions), started from the fit of those terms on
    /// every point. With `b_g` the camera's coefficient in refit `g`, over
    /// the `G` groups that hold a view of the camera, it is
    /// `sqrt((G − 1) / G · Σ (b_g − b̄)²)`, in the coefficient's unit, stops at
    /// stored value 255. Whole photographs are left out, not points, because
    /// the views of one photograph share their errors (its own exposure error,
    /// glare, focus), and leaving the photograph out lets that show in the
    /// spread.
    ///
    /// Read only for a camera that passed the keep rule's first conditions
    /// (converged and increasing half fits, and a pooled leftover in stored
    /// levels lower with the response), and `NaN` for every other camera, whose
    /// response was in no such fit: a camera with
    /// [`UncalibratedResponseReason::NoData`], one refused by those
    /// conditions, and every camera of a calibration that calibrated no
    /// image. `INFINITY` for a camera whose views are in fewer than three
    /// groups.
    #[value(with = per_camera_measured, unit = "stops")]
    pub camera_response_coefficient_standard_errors: Vec<f32>,
    /// Per camera, `z`: the coefficient of the fit of the candidate terms on
    /// every point, in absolute value, over its standard error
    /// ([`Self::camera_response_coefficient_standard_errors`]), and `0`
    /// where that coefficient is `0`. A camera's response is calibrated only
    /// where it is at least [`RESPONSE_MIN_Z`]. `NaN` where the standard
    /// error is, and `0` where it is infinite.
    #[value(with = per_camera_measured)]
    pub camera_response_z_values: Vec<f32>,
    /// Per camera, why its response is not calibrated, and `None` for a
    /// camera whose response is.
    #[value(with = per_camera)]
    pub camera_response_reasons: Vec<Option<UncalibratedResponseReason>>,
    /// The passes of the keep rule that ran, each a fit of the candidate
    /// terms on every point with its refits: `1` where the first pass kept
    /// every candidate term or kept none, `2` where it dropped a term and
    /// kept another, so that the terms kept were judged again without the
    /// term dropped, and `0` for a calibration that fitted nothing.
    pub keep_passes: usize,
    /// Whether the vignetting and the responses kept were judged in the fit
    /// that gave the model: `true` where the model returned is the fit on
    /// every point of the last pass, or holds no vignetting and no response.
    /// `false` where the model was fitted after the last pass with other
    /// terms: the second pass dropped a term, an image is not calibrated, or
    /// the fit with the responses kept did not converge and was replaced by
    /// the fit with none.
    pub judged_fit_returned: bool,
    /// The rounds the fit on every point that gave the model ran.
    pub rounds: usize,
    /// Whether the fit on every point that gave the model met
    /// [`tolerance_stops`](ColourCalibrationOptions::tolerance_stops) in
    /// its last round, and did not end on
    /// [`max_rounds`](ColourCalibrationOptions::max_rounds) short of it.
    /// That fit holds no response where it is `false`: a fit with a
    /// response that does not converge is replaced by the fit with none.
    /// `true` for a calibration that calibrated no image, whose model no fit
    /// made and whose `rounds` is `0`.
    pub converged: bool,
    /// The options the calibration ran with.
    pub options: ColourCalibrationOptions,
}

/// `entries`, one per image, as the value per image it is.
#[expect(
    clippy::ptr_arg,
    reason = "`with` calls it with a reference to the field"
)]
pub(super) fn per_image<T: Clone>(entries: &Vec<T>) -> PerImage<T> {
    PerImage::of_every_element(entries.clone())
}

/// `entries`, one per camera, as the value per camera it is.
#[expect(
    clippy::ptr_arg,
    reason = "`with` calls it with a reference to the field"
)]
fn per_camera<T: Clone>(entries: &Vec<T>) -> PerCamera<T> {
    PerCamera::of_every_element(entries.clone())
}

/// `figure`, or `None` for the `NaN` of one that was not measured.
fn measured(figure: &f32) -> Option<f32> {
    (!figure.is_nan()).then_some(*figure)
}

/// [`measured`] of the three channels, which are measured together.
fn measured_rgb(figures: &[f32; 3]) -> Option<[f32; 3]> {
    (!figures.iter().any(|figure| figure.is_nan())).then_some(*figures)
}

/// [`measured`] of each image's standard errors, which are `NaN` for an image whose
/// record the calibration did not measure.
#[expect(
    clippy::ptr_arg,
    reason = "`with` calls it with a reference to the field"
)]
pub(super) fn per_image_errors(
    entries: &Vec<ImageRecordStandardErrors>,
) -> PerImage<Option<ImageRecordStandardErrors>> {
    let measured = |errors: &ImageRecordStandardErrors| {
        let stops = [errors.exposure_offset_stops, errors.channel_offset_stops];
        (!stops.iter().any(|figure| figure.is_nan())).then_some(*errors)
    };
    PerImage::of_every_element(entries.iter().map(measured).collect())
}

/// [`measured`] of each camera's figure.
#[expect(
    clippy::ptr_arg,
    reason = "`with` calls it with a reference to the field"
)]
fn per_camera_measured(entries: &Vec<f32>) -> PerCamera<Option<f32>> {
    PerCamera::of_every_element(entries.iter().map(measured).collect())
}

/// [`measured_rgb`] of each camera's figures.
#[expect(
    clippy::ptr_arg,
    reason = "`with` calls it with a reference to the field"
)]
fn per_camera_measured_rgb(entries: &Vec<[f32; 3]>) -> PerCamera<Option<[f32; 3]>> {
    PerCamera::of_every_element(entries.iter().map(measured_rgb).collect())
}

/// [`ViewDirectionTermFigures`] as a value: that type is of the crate of the
/// file format, which knows no [`Values`].
#[derive(Debug, Clone, Copy, PartialEq, Values)]
struct ViewDirectionTermValues {
    /// The standard deviation of a view's brightness about its point's level
    /// and term, beyond the noise of its reading.
    #[value(unit = "stops")]
    leftover_stops: f32,
    /// The same with no term.
    #[value(unit = "stops")]
    leftover_without_term_stops: f32,
    /// The standard deviation of a coefficient between points, about zero.
    #[value(unit = "stops")]
    coefficient_spread_stops: f32,
    /// The variance of a view's gain from its texels' noise, over their
    /// squared spread divided by their count.
    gain_noise_factor: f32,
    /// The fewest views a point needed for its term to be fitted.
    min_views: u32,
    /// The points that have a term.
    point_count: u64,
}

fn view_direction_term_values(
    figures: &Option<ViewDirectionTermFigures>,
) -> Option<ViewDirectionTermValues> {
    let figures = figures.as_ref()?;
    Some(ViewDirectionTermValues {
        leftover_stops: figures.leftover_stops,
        leftover_without_term_stops: figures.leftover_without_term_stops,
        coefficient_spread_stops: figures.coefficient_spread_stops,
        gain_noise_factor: figures.gain_noise_factor,
        min_views: figures.min_views,
        point_count: figures.point_count,
    })
}

/// Why [`calibrate_colour_model`] or
/// [`calibrate_uncalibrated_images`](super::calibrate_uncalibrated_images)
/// fitted nothing. Too little data is not an error: the first gives a
/// [`ColourCalibration`] whose state is
/// [`ColourCalibrationState::NotCalibrated`], and the second leaves the
/// images it cannot fit not calibrated.
#[derive(Debug, Clone, PartialEq)]
pub enum ColourCalibrationError {
    /// The caller asked the calibration to stop, and it did.
    Cancelled,
    /// A read of a photograph failed.
    Photograph(PhotographReadError),
    /// The option `name` is out of its range; `why` names it with its value
    /// and its range.
    Options {
        /// The option's name, that of its field in
        /// [`ColourCalibrationOptions`].
        name: &'static str,
        /// What is wrong with it.
        why: String,
    },
    /// The reconstruction's observations are `.sift` feature indexes, so
    /// there is no stored keypoint to render a view at.
    NoInlineKeypoints,
    /// The reconstruction's patch frame columns do not agree with its
    /// points; the message says how.
    PatchFrames(String),
    /// The reconstruction's points carry no patch frame, so there is no patch
    /// to render. Only the preconditions refuse this,
    /// [`calibrate_colour_model_preconditions`](super::calibrate_colour_model_preconditions)
    /// and
    /// [`calibrate_uncalibrated_images_preconditions`](super::calibrate_uncalibrated_images_preconditions):
    /// a calibration finds no usable point and calibrates no image.
    NoPatchFrames,
    /// No image of the reconstruction carries a pose. Only the preconditions
    /// refuse this, as [`Self::NoPatchFrames`].
    NoPosedImage,
    /// A track names an image that the reconstruction does not have. Only the
    /// preconditions refuse this, as [`Self::NoPatchFrames`].
    ImageOutOfRange {
        /// The point whose track it is, by its index in the value asked about.
        point: u32,
        /// The image named.
        image: u32,
        /// How many images there are.
        image_count: usize,
    },
    /// `views` has `views` entries where the reconstruction has `images`
    /// images.
    ViewCount { views: usize, images: usize },
    /// The left-out views were given as `flags` flags where the
    /// reconstruction has `observations` observations.
    LeftOutViewCount { flags: usize, observations: usize },
    /// The settled model holds `model_images` records and `model_cameras`
    /// cameras where the reconstruction has `images` images and `cameras`
    /// cameras.
    ModelSize {
        model_images: usize,
        model_cameras: usize,
        images: usize,
        cameras: usize,
    },
    /// The settled calibration's connected sets have `sets` entries where
    /// its model has `images` images.
    ConnectedSetCount { sets: usize, images: usize },
    /// The part of the settled calibration's held-out leftover that the
    /// standard error of the record's part `part` is judged against, the
    /// common part for the exposure offset and the chromatic part for the
    /// channel offsets, is `value`, which is not finite or is negative, so
    /// no standard error can be judged against it.
    HeldOutLeftover { part: ImageRecordPart, value: f32 },
    /// The record variance ratio of a settled calibration, which is taken
    /// out of its held-out leftover, is `value`, which is not finite or is
    /// negative.
    HeldOutRecordVarianceRatio { value: f32 },
    /// A view-direction term of a settled calibration has a coefficient that
    /// is not finite, or the share of the leftover the terms leave is not a
    /// number from 0 to 1.
    ViewDirectionTerms,
    /// [`SfmrReconstruction::calibrate_uncalibrated_images`] was called on a
    /// reconstruction whose colour model has no calibrated image, so there is
    /// no joint calibration to settle new records against: no settled record
    /// to compare with and no held-out leftover to judge them by.
    NoSettledCalibration,
    /// Every image of the reconstruction is calibrated, so there is none left to
    /// calibrate. Only
    /// [`calibrate_uncalibrated_images_preconditions`](super::calibrate_uncalibrated_images_preconditions)
    /// refuses this: a calibration of the images that are not calibrated gives
    /// the model it was given.
    EveryImageCalibrated {
        /// How many images there are, at least one.
        image_count: usize,
    },
    /// The calibration's result could not be stored in the reconstruction;
    /// the error says which rule of the stored colour model it broke.
    Model(super::ColourModelError),
}

impl std::fmt::Display for ColourCalibrationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("the colour calibration was asked to stop"),
            Self::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            Self::Options { why, .. } => write!(f, "invalid colour calibration options: {why}"),
            Self::NoInlineKeypoints => f.write_str(
                "the reconstruction's observations are .sift feature indexes with no inline \
                 keypoints to render at, so convert it to embedded patches first",
            ),
            Self::NoPatchFrames => f.write_str(
                "the points carry no patch frame, so there is no patch to compare in the \
                 images that see it",
            ),
            Self::NoPosedImage => f.write_str("no image of this reconstruction carries a pose"),
            Self::ImageOutOfRange {
                point,
                image,
                image_count,
            } => write!(
                f,
                "point {point}'s track names image {image}, and the reconstruction has \
                 {image_count} images"
            ),
            Self::PatchFrames(why) => {
                write!(f, "the reconstruction's patch frames cannot be read: {why}")
            }
            Self::ViewCount { views, images } => write!(
                f,
                "{views} views were given for a reconstruction of {images} images"
            ),
            Self::LeftOutViewCount {
                flags,
                observations,
            } => write!(
                f,
                "the left-out views have {flags} flags but the reconstruction has \
                 {observations} observations; there is one flag per observation"
            ),
            Self::ModelSize {
                model_images,
                model_cameras,
                images,
                cameras,
            } => write!(
                f,
                "the colour model holds {model_images} images and {model_cameras} cameras \
                 but the reconstruction has {images} images and {cameras} cameras"
            ),
            Self::ConnectedSetCount { sets, images } => write!(
                f,
                "{sets} connected sets were given for a colour model of {images} images"
            ),
            Self::HeldOutLeftover { part, value } => write!(
                f,
                "the {} held-out leftover is {value}; it must be a finite number of stops, \
                 0 or more, as a calibration that calibrated an image reports (calibrate the \
                 colour model jointly to get one)",
                match part {
                    ImageRecordPart::ExposureOffset => "common",
                    ImageRecordPart::ChannelOffsets => "chromatic",
                }
            ),
            Self::HeldOutRecordVarianceRatio { value } => write!(
                f,
                "the held-out record variance ratio is {value}; it must be a finite number, 0 \
                 or more, 0 where the calibration did not measure it"
            ),
            Self::ViewDirectionTerms => f.write_str(
                "a view-direction term has a coefficient that is not finite, or the share of \
                 the leftover the terms leave is not a number from 0 to 1",
            ),
            Self::NoSettledCalibration => f.write_str(
                "the colour model has no calibrated image, so there is no joint calibration \
                 to calibrate the other images against; calibrate the colour model jointly \
                 first",
            ),
            Self::EveryImageCalibrated { image_count: 1 } => {
                f.write_str("the reconstruction's one image is calibrated already")
            }
            Self::EveryImageCalibrated { image_count } => write!(
                f,
                "every one of the reconstruction's {image_count} images is calibrated already"
            ),
            Self::Model(e) => write!(f, "the colour model cannot be stored: {e}"),
        }
    }
}

impl std::error::Error for ColourCalibrationError {}

impl From<Cancelled> for ColourCalibrationError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<PhotographReadError> for ColourCalibrationError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => Self::Cancelled,
            e => Self::Photograph(e),
        }
    }
}

/// Calibrate `recon`'s colour model from its own tracks, reading its
/// photographs through `photographs`.
///
/// Each image's photograph is `recon`'s workspace directory joined with the
/// image's name, read in a phase `decode photographs`
/// ([`PhotographCache::get_many`]). A photograph that cannot be read, or is
/// not the size its camera says, is left out: its image's observations are
/// not used and its image is not calibrated. The rest is
/// [`calibrate_colour_model_at_views`], which this calls with the views it
/// read and `left_out_views`; see there for what is fitted and reported.
/// `pool` is the region pool the caller made for this call.
///
/// ```no_run
/// use sfmtool_core::camera::sampler::RegionPool;
/// use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::reconstruction::colour_model::{
///     calibrate_colour_model, ColourCalibrationOptions,
/// };
/// use sfmtool_core::SfmrReconstruction;
///
/// # fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let recon = SfmrReconstruction::load("scene.sfmr".as_ref(), &Progress::none())?;
/// let photographs = PhotographCache::new(PhotographCacheOptions::default());
/// let calibration = calibrate_colour_model(
///     &recon,
///     &photographs,
///     None,
///     &RegionPool::for_kernel_call(),
///     &ColourCalibrationOptions::default(),
///     &Progress::none(),
/// )?;
/// println!(
///     "{}: leftover {:?} stops",
///     calibration.state.name(),
///     calibration.held_out_leftover_stops_rgb
/// );
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// As [`calibrate_colour_model_at_views`].
pub fn calibrate_colour_model(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    left_out_views: Option<&[bool]>,
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError> {
    options.validate()?;
    check_left_out_views(recon, left_out_views)?;
    let [decode, rest] = progress.split([1.0, 5.0]);
    let read = read_photographs(recon, photographs, None, &decode)?;
    let views = read.available_views();
    calibrate_colour_model_at_views(recon, &views, left_out_views, pool, options, &rest)
}

/// Check that `left_out_views`, where given, holds one flag per observation
/// of `recon`.
fn check_left_out_views(
    recon: &SfmrReconstruction,
    left_out_views: Option<&[bool]>,
) -> Result<(), ColourCalibrationError> {
    let observations = recon.point_set.tracks.len();
    match left_out_views {
        Some(flags) if flags.len() != observations => {
            Err(ColourCalibrationError::LeftOutViewCount {
                flags: flags.len(),
                observations,
            })
        }
        _ => Ok(()),
    }
}

/// Read the photographs of `recon`'s images through `photographs`, in a phase
/// `decode photographs` of `progress`: every image's, or with `wanted` only
/// those it marks. An image whose photograph cannot be read, or is not the
/// size its camera says, has no view, as an image not wanted has none.
pub(in crate::reconstruction) fn read_photographs(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    wanted: Option<&[bool]>,
    progress: &Progress<'_>,
) -> Result<ReadViews, Cancelled> {
    let mut phase = progress.phase("decode photographs");
    let images: Vec<usize> = (0..recon.image_set.images.len())
        .filter(|&image| wanted.is_none_or(|wanted| wanted[image]))
        .collect();
    let read = read_available(recon, photographs, &images, &phase)?;
    let found = read.photographs().iter().flatten().count();
    progress_note!(phase, "{found} of {} read", images.len());
    Ok(read)
}

/// Calibrate `recon`'s colour model from its own tracks, given each image's
/// view: its intrinsics, its pose and its photograph, or `None` for an image
/// whose photograph is not to hand.
///
/// **What is used.** Every point of `recon` that has a patch frame and at
/// least [`min_observations`](ColourCalibrationOptions::min_observations)
/// observations in images with a view. Each such observation is rendered at
/// its stored keypoint, at the patch resolution, through the point's measured
/// surface with its stored visibility bits where it has one and on the flat
/// square otherwise ([`render_observation_tile`]). Each view is read on its
/// own texels: those it sees that at least
/// [`min_observations`](ColourCalibrationOptions::min_observations) of the
/// point's views see, less those where the photograph is clipped under the
/// sample in any view that sees it ([`source_clipped_samples`]). A texel one
/// view does not see stays in the views that see it. A view left with fewer
/// than [`min_texels`](ColourCalibrationOptions::min_texels) is not used at
/// the point, the texels are counted again without it, and a point left
/// with fewer than `min_observations` views is not used.
///
/// **What is left out.** `left_out_views`, where given, holds one flag per
/// observation of `recon`, in the order of its tracks, and an observation it
/// marks is a left-out view: it is not rendered and takes no part in
/// anything here. The result is the one a reconstruction without that
/// observation gives: the view counts in no minimum number of views, is not
/// among the views the gains are read against, and is in no count reported.
/// `None` and no flag set leave nothing out.
///
/// **What is fitted.** Per view and channel, the gain that maps the view's
/// linear tile, over its own texels, onto the per-texel median of the
/// point's other views that have the texel; then
/// the model, to `−log2` of those gains with one term per point and channel,
/// by iteratively reweighted least squares with a Huber loss; repeated in
/// rounds, each reading the gains again through the model so far, until a
/// round changes nothing by
/// [`tolerance_stops`](ColourCalibrationOptions::tolerance_stops) or
/// [`max_rounds`](ColourCalibrationOptions::max_rounds) have run. The model
/// is recentred over each connected set of images after every round.
///
/// **What is kept.** The used points are split in two halves, and a model
/// fitted on each half is read on the other. A camera's vignetting is kept
/// where its curve is told from no vignetting: where the three channel
/// values of the curve at the covered radius, taken together against their
/// covariance over refits that each leave out a group of photographs, give a
/// `p` under [`VIGNETTING_MAX_P`], those fits having met the tolerance
/// ([`camera_vignetting_reasons`](ColourCalibration::camera_vignetting_reasons)
/// says which of these failed for a camera that does not keep it). An
/// image is calibrated where the data determine its record: where the
/// record's standard error
/// ([`image_record_standard_errors`](ColourCalibration::image_record_standard_errors))
/// of its exposure offset is below the held-out leftover common to the
/// channels and that of its channel offsets below the chromatic leftover,
/// whether or not the record differs from the identity. An image with too few or too scattered
/// observations for that holds the identity record and is not calibrated.
/// A camera's response is calibrated where, in this order, the two half
/// fits with the responses met the tolerance and their curves are strictly
/// increasing, the response lowers the camera's held-out leftover in stored
/// levels, pooled over the three channels, and then, from the same fit on
/// every point and refits the vignetting is judged in, those
/// fits met the tolerance with curves strictly increasing and the
/// coefficient is at least [`RESPONSE_MIN_Z`] standard errors from zero
/// ([`camera_response_reasons`](ColourCalibration::camera_response_reasons)
/// says which of these failed for a camera left not calibrated). The half
/// fits hold every camera's vignetting, and the fit on every point and the
/// refits hold it with the response of every camera that passed the
/// conditions before them, so each term is judged with the other in the
/// model. Where that judgement drops a term and keeps another, the terms
/// kept are judged once more in a fit and refits without the term dropped
/// ([`keep_passes`](ColourCalibration::keep_passes)); a term that fails
/// then is dropped too, and nothing is judged a third time. The
/// model returned is fitted on every used point with the terms kept, and
/// the held-out leftover reported is that of the two half fits with the
/// same terms. Where that fit holds a response and does not meet the
/// tolerance, every response kept is refused as not converged and the
/// images, the leftover and the model are settled again with no response.
/// A calibration that keeps no camera's response returns the
/// model and the figures in stops that a calibration with no response term
/// returns, to the bit.
///
/// **Too little data** is not an error. With fewer than two images or fewer
/// than two usable points the result is the identity model, not calibrated.
///
/// `progress` receives a phase `render tiles` that counts the points
/// rendered and a phase `fit colour model` that counts the fits finished, of
/// thirty-two, each count never decreasing. Where points have view-direction
/// terms, a phase `settle direction terms` inside it counts the repeats of a
/// pair of half fits that settle their shrinkage. The photographs are read
/// through `pool`, the region pool the caller made for this call.
///
/// # Errors
///
/// [`ColourCalibrationError::Options`] for an option out of its range;
/// [`ColourCalibrationError::NoInlineKeypoints`],
/// [`ColourCalibrationError::PatchFrames`],
/// [`ColourCalibrationError::ViewCount`] and
/// [`ColourCalibrationError::LeftOutViewCount`] for a reconstruction, views
/// or left-out views the calibration cannot read;
/// [`ColourCalibrationError::Cancelled`] when
/// `progress` was cancelled; and [`ColourCalibrationError::Photograph`] when
/// a read of a photograph failed.
pub fn calibrate_colour_model_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    left_out_views: Option<&[bool]>,
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError> {
    calibrate_at_views(
        recon,
        views,
        left_out_views,
        pool,
        options,
        ResponseTerm::Fitted,
        progress,
    )
}

/// [`calibrate_colour_model_at_views`], with or without the response term.
pub(super) fn calibrate_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    left_out_views: Option<&[bool]>,
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    response_term: ResponseTerm,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError> {
    options.validate()?;
    let image_count = recon.image_count();
    if views.len() != image_count {
        return Err(ColourCalibrationError::ViewCount {
            views: views.len(),
            images: image_count,
        });
    }
    check_left_out_views(recon, left_out_views)?;
    let image_cameras: Vec<u32> = recon
        .image_set
        .images
        .iter()
        .map(|image| image.camera_index)
        .collect();
    let camera_count = recon.camera_count();
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .map_err(|e| ColourCalibrationError::PatchFrames(e.to_string()))?;
    let [render, fit] = progress.split([3.0, 2.0]);
    let rendered = match &cloud {
        Some(cloud) if !cloud.patches.is_empty() => {
            if recon.keypoints_xy().is_none() {
                return Err(ColourCalibrationError::NoInlineKeypoints);
            }
            let mut phase = render.phase("render tiles");
            let rendered =
                render_points(cloud, recon, views, left_out_views, pool, options, &phase)?;
            progress_note!(
                phase,
                "{} of {} points used",
                rendered.points.len(),
                cloud.patches.len()
            );
            rendered
        }
        _ => Rendered::default(),
    };
    let mut phase = fit.phase("fit colour model");
    let calibration = calibrate_from_tiles(
        &rendered,
        &image_cameras,
        camera_count,
        options,
        response_term,
        &phase,
    )?;
    progress_note!(
        phase,
        "{}, {} of {} images",
        calibration.state.name(),
        calibration
            .model
            .images()
            .iter()
            .filter(|r| r.calibrated)
            .count(),
        image_count
    );
    Ok(calibration)
}

/// The tiles a calibration reads, with the counts taken while rendering.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Rendered {
    /// The usable points, in point order.
    pub points: Vec<PointTiles>,
    pub common_texel_count: u64,
    pub clipped_texel_count: u64,
}

/// One point's render: its tiles where it is usable, and its texel counts
/// where it has enough views.
struct RenderedPoint {
    tiles: Option<PointTiles>,
    common: u64,
    clipped: u64,
}

/// Render every point of `cloud` with enough views, in parallel across
/// points. An observation `left_out_views` marks is not one of its views.
pub(super) fn render_points(
    cloud: &PatchCloud,
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    left_out_views: Option<&[bool]>,
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<Rendered, ColourCalibrationError> {
    let counter = PatchCounter::new(cloud.patches.len(), "points", progress);
    let points = recon.point_count();
    let rendered: Vec<Result<RenderedPoint, PhotographReadError>> = cloud
        .patches
        .par_iter()
        .zip(cloud.point_indexes.par_iter())
        .filter_map(|(patch, &point)| {
            if progress.is_cancelled() {
                return None;
            }
            let rendered = if (point as usize) < points {
                render_point(
                    patch,
                    point,
                    recon,
                    views,
                    left_out_views,
                    pool,
                    options,
                    progress,
                )
            } else {
                Ok(RenderedPoint {
                    tiles: None,
                    common: 0,
                    clipped: 0,
                })
            };
            counter.finished();
            Some(rendered)
        })
        .collect();
    progress.check_cancel()?;
    let mut out = Rendered::default();
    for point in rendered {
        let point = point?;
        out.common_texel_count += point.common;
        out.clipped_texel_count += point.clipped;
        out.points.extend(point.tiles);
    }
    Ok(out)
}

/// Render the views of point `point` that `left_out_views` does not mark and
/// keep, for each, its own texels ([`own_texels`]).
#[allow(clippy::too_many_arguments)]
fn render_point(
    patch: &crate::patch::cloud::OrientedPatch,
    point: u32,
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    left_out_views: Option<&[bool]>,
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<RenderedPoint, PhotographReadError> {
    let unused = RenderedPoint {
        tiles: None,
        common: 0,
        clipped: 0,
    };
    let set = &recon.point_set;
    let Some(keypoints) = recon.keypoints_xy() else {
        return Ok(unused);
    };
    let p = point as usize;
    let observations = set.observation_offsets[p]..set.observation_offsets[p + 1];
    let left_out = |j: usize| left_out_views.is_some_and(|flags| flags[j]);
    let with_view =
        |j: usize| (views[set.tracks[j].image_index as usize].as_ref()).filter(|_| !left_out(j));
    if observations
        .clone()
        .filter(|&j| with_view(j).is_some())
        .count()
        < options.min_observations
    {
        return Ok(unused);
    }
    let mut rendered: Vec<RenderedView> = Vec::new();
    for j in observations {
        let Some(view) = with_view(j) else {
            continue;
        };
        rendered.push(render_view(
            patch,
            p,
            j,
            view,
            recon,
            keypoints,
            pool,
            options.sampler,
            progress,
        )?);
    }
    let (having, clipped) = seen_and_clipped(&rendered);
    let min_views = options.min_observations;
    let enough = |k: &usize| having[*k] >= min_views;
    let counts = RenderedPoint {
        tiles: None,
        common: (0..having.len()).filter(enough).count() as u64,
        clipped: (0..having.len())
            .filter(enough)
            .filter(|&k| clipped[k])
            .count() as u64,
    };
    let mut own: Vec<Vec<bool>> = (rendered.iter())
        .map(|view| view.unclipped(&clipped))
        .collect();
    let texels = own_texels(&mut own, min_views, options.min_texels);
    // A view left with no texel of its own is not used.
    let kept: Vec<usize> = (0..rendered.len())
        .filter(|&v| own[v].iter().any(|&own| own))
        .collect();
    if kept.len() < options.min_observations {
        return Ok(counts);
    }
    let mut tiles = point_tiles(point, &rendered, &own, &kept, &texels, recon);
    let resolution = set.default_bitmap_resolution() as usize;
    tiles.directions = Some(PointDirections {
        of_views: (kept.iter())
            .filter_map(|&v| {
                let view = views[rendered[v].image as usize].as_ref()?;
                Some(rendered[v].direction_in_patch(patch, view))
            })
            .collect(),
        second_half: (texels.iter())
            .map(|&t| tile_half(t, resolution) == 1)
            .collect(),
        can_have_term: set.can_have_view_direction_term(p),
    });
    Ok(RenderedPoint {
        tiles: Some(tiles),
        ..counts
    })
}

/// Per sample of the tiles of `views`: how many of the views see it, and
/// whether the photograph is clipped under it in a view that sees it.
pub(super) fn seen_and_clipped(views: &[RenderedView]) -> (Vec<usize>, Vec<bool>) {
    let samples = views.first().map_or(0, |view| view.seen.len());
    let (mut having, mut clipped) = (vec![0_usize; samples], vec![false; samples]);
    for view in views {
        for k in (0..samples).filter(|&k| view.seen[k]) {
            having[k] += 1;
            clipped[k] |= view.clipped[k];
        }
    }
    (having, clipped)
}

/// The views `kept` of `rendered` as one point's tiles on the samples
/// `texels`, each with the texels `own` gives it.
pub(super) fn point_tiles(
    point: u32,
    rendered: &[RenderedView],
    own: &[Vec<bool>],
    kept: &[usize],
    texels: &[usize],
    recon: &SfmrReconstruction,
) -> PointTiles {
    let mut flags = Vec::with_capacity(kept.len() * texels.len());
    let mut views = Vec::with_capacity(kept.len());
    for &v in kept {
        let its: Vec<usize> = texels.iter().copied().filter(|&k| own[v][k]).collect();
        flags.extend(texels.iter().map(|&k| own[v][k]));
        views.push(rendered[v].on_texels(texels, &its, recon));
    }
    // Every texel being every view's own is said by no flags at all.
    if flags.iter().all(|&own| own) {
        flags.clear();
    }
    PointTiles {
        point,
        texels: texels.len(),
        views,
        own: flags,
        directions: None,
    }
}

/// One observation's tile as the calibration reads it.
pub(super) struct RenderedView {
    pub(super) image: u32,
    tile: crate::patch::reference_view::ViewTile,
    positions: Vec<Option<[f32; 2]>>,
    size: [u32; 2],
    /// Per sample, row-major: whether the view sees it, which is that its
    /// tile carries data there and it has a position on the photograph.
    pub seen: Vec<bool>,
    /// Per sample: whether the photograph is clipped under it.
    pub clipped: Vec<bool>,
}

/// Render observation `j` of point `p` in `view` at its stored keypoint, at
/// the patch resolution, through the point's measured surface with the
/// observation's visibility bits where it has one and on the flat square
/// otherwise, and read where the photograph is clipped under its samples.
#[allow(clippy::too_many_arguments)]
pub(super) fn render_view(
    patch: &crate::patch::cloud::OrientedPatch,
    p: usize,
    j: usize,
    view: &ProjectedImage<'_>,
    recon: &SfmrReconstruction,
    keypoints: &ndarray::Array2<f32>,
    pool: &RegionPool,
    sampler: SamplerChoice,
    progress: &Progress<'_>,
) -> Result<RenderedView, PhotographReadError> {
    let set = &recon.point_set;
    let resolution = set.default_bitmap_resolution() as usize;
    let keypoint = Some([f64::from(keypoints[[j, 0]]), f64::from(keypoints[[j, 1]])]);
    let surface = BitmapSurface::of_observation(set, p, j);
    let tile = render_observation_tile(
        patch,
        surface.as_ref(),
        view,
        &mut ViewRegions::new(view.source, pool),
        keypoint,
        resolution,
        sampler,
        progress,
    )?;
    let positions = view_tile_sample_positions(
        patch,
        surface.as_ref().map(|surface| &surface.heights),
        view.camera,
        view.cam_from_world,
        keypoint,
        resolution,
    );
    let clipped = source_clipped_samples(view.source, &positions, tile.jacobian, progress)?;
    let seen = (tile.valid.iter().zip(&positions))
        .map(|(&valid, position)| valid && position.is_some())
        .collect();
    Ok(RenderedView {
        image: set.tracks[j].image_index,
        tile,
        positions,
        size: [view.camera.width, view.camera.height],
        seen,
        clipped,
    })
}

impl RenderedView {
    /// The unit direction from the patch centre to the camera of `view`, the
    /// view this is a render of, in the frame of `patch`.
    pub(super) fn direction_in_patch(
        &self,
        patch: &crate::patch::cloud::OrientedPatch,
        view: &ProjectedImage<'_>,
    ) -> Vector3<f64> {
        let centre = self.tile.patch_frame.center.coords;
        Vector3::from(in_patch_frame(
            patch,
            &direction_to_camera(patch, centre, view.cam_from_world),
        ))
    }

    /// Per sample, whether the view sees it and `clipped` does not mark
    /// it: the samples that can be the view's own texels.
    pub(super) fn unclipped(&self, clipped: &[bool]) -> Vec<bool> {
        (self.seen.iter().zip(clipped))
            .map(|(&seen, &clipped)| seen && !clipped)
            .collect()
    }

    /// The view on the samples `texels` of its tile, with its mean radius
    /// powers taken over the samples `own`, each of which the view sees.
    pub(super) fn on_texels(
        &self,
        texels: &[usize],
        own: &[usize],
        recon: &SfmrReconstruction,
    ) -> TileView {
        let resolution = self.tile.resolution();
        let colour = self.tile.channels() >= 3;
        let mut rgb = Vec::with_capacity(texels.len() * 3);
        for &k in texels {
            let (row, col) = (k / resolution, k % resolution);
            for c in 0..3 {
                rgb.push(self.tile.samples[[row, col, if colour { c } else { 0 }]]);
            }
        }
        let centre = [0.5 * self.size[0] as f32, 0.5 * self.size[1] as f32];
        let inverse_corner = 1.0 / centre[0].hypot(centre[1]);
        // Sums of one value in `[0, 1]` per texel: `f32` rounds the sum
        // of a 24 × 24 tile's 576 by at most `3.5e-5` of itself.
        let mut powers = [0.0_f32; 3];
        for &k in own {
            let [x, y] = self.positions[k].expect("a sample the view sees has a position");
            let r = (x - centre[0]).hypot(y - centre[1]) * inverse_corner;
            let r2 = r * r;
            powers[0] += r2;
            powers[1] += r2 * r2;
            powers[2] += r2 * r2 * r2;
        }
        TileView {
            image: self.image,
            camera: recon.image_set.images[self.image as usize].camera_index,
            radius_powers: powers.map(|p| p / own.len().max(1) as f32),
            rgb,
        }
    }
}

/// The held-out residuals of every view of every usable point: `y` read
/// through a model fitted without the point, less its per-point, per-channel
/// median. `NaN` where a view has no gain.
type Residuals = Vec<Vec<[f32; 3]>>;

/// Whether a calibration fits the cameras' responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResponseTerm {
    /// The calibration as it is run: a response is fitted for every camera
    /// with data and kept where the rule keeps it.
    Fitted,
    /// No response is fitted or considered: the calibration of the model
    /// without the term, which a test compares a calibration that keeps no
    /// response against.
    #[cfg_attr(not(test), allow(dead_code))]
    Left,
}

/// Whether a fit holds each gain's trimmed texels after
/// [`TRIM_FREE_ROUNDS`] rounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum TrimHold {
    /// The calibration as it is run: rounds after [`TRIM_FREE_ROUNDS`] read
    /// every gain over the texels the last of those rounds trimmed it to.
    #[default]
    AfterFreeRounds,
    /// Every round trims every gain afresh: what a test compares the hold
    /// against.
    #[cfg_attr(not(test), allow(dead_code))]
    Never,
}

/// What the keep rule's first two conditions read of one camera's
/// response: the two half fits with the responses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct HalfFitEvidence {
    /// Whether both half fits met the tolerance.
    pub converged: bool,
    /// Whether both half fits ended on a curve their own last increment
    /// reached, rather than on the last strictly increasing one short of a
    /// curve that is not.
    pub increasing: bool,
    /// The camera's held-out leftover in stored levels without the
    /// responses, pooled over the three channels.
    pub levels_without: f32,
    /// The same with the responses.
    pub levels_with: f32,
}

/// What the keep rule's last condition reads of one camera's response: the
/// fit of the response terms on every point and the refits that each leave
/// out a group of photographs holding a view of the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct JackknifeEvidence {
    /// Whether every one of those fits met the tolerance.
    pub converged: bool,
    /// Whether every one of them ended on a curve its own last increment
    /// reached.
    pub increasing: bool,
    /// The coefficient's standard error from the refits.
    pub coefficient_standard_error: f32,
    /// [`response_z`] of the fit on every point's coefficient and that
    /// standard error.
    pub z: f32,
}

/// Why the keep rule's first two conditions leave a camera's response not
/// calibrated, or `None` where the camera goes on to the last: the first of
/// not converged, not increasing (each of the two half fits with the
/// responses) and not better that holds. The response is better where the
/// camera's held-out leftover in stored levels, pooled over the three
/// channels, is lower with it; two equal figures, or either `NaN`, are not
/// lower.
pub(super) fn response_reason_on_half_fits(
    e: &HalfFitEvidence,
) -> Option<UncalibratedResponseReason> {
    if !e.converged {
        Some(UncalibratedResponseReason::NotConverged)
    } else if !e.increasing {
        Some(UncalibratedResponseReason::NotIncreasing)
    } else if e.levels_with.partial_cmp(&e.levels_without) != Some(Less) {
        Some(UncalibratedResponseReason::NotBetter {
            levels_without: e.levels_without,
            levels_with: e.levels_with,
        })
    } else {
        None
    }
}

/// Why the keep rule's last condition leaves a camera's response not
/// calibrated, or `None` where it keeps it: the first of not converged, not
/// increasing (the fit on every point and the camera's refits) and not
/// determined (`z` under [`RESPONSE_MIN_Z`]) that holds. A `z` that is
/// `NaN` is not at least the threshold.
pub(super) fn response_reason_on_jackknife(
    e: &JackknifeEvidence,
) -> Option<UncalibratedResponseReason> {
    if !e.converged {
        Some(UncalibratedResponseReason::NotConverged)
    } else if !e.increasing {
        Some(UncalibratedResponseReason::NotIncreasing)
    } else if e.z.partial_cmp(&RESPONSE_MIN_Z).is_none_or(Ordering::is_lt) {
        Some(UncalibratedResponseReason::NotDetermined {
            z: e.z,
            min_z: RESPONSE_MIN_Z,
            coefficient_standard_error: e.coefficient_standard_error,
        })
    } else {
        None
    }
}

/// `z` of a coefficient with a standard error: how many standard errors the
/// coefficient is from zero, `|coefficient| / standard_error`, and `0` for a
/// coefficient of `0`, whatever its standard error, so that a coefficient
/// and standard error that are both zero are not `NaN`. Infinite for a
/// coefficient other than zero with a standard error of zero, and `0` with
/// an infinite one. `NaN`, which passes no bar, for a coefficient that is
/// not finite or a standard error that is `NaN`.
pub(super) fn response_z(coefficient: f32, standard_error: f32) -> f32 {
    if !coefficient.is_finite() || standard_error.is_nan() {
        f32::NAN
    } else if coefficient == 0.0 {
        0.0
    } else {
        coefficient.abs() / standard_error
    }
}

/// What the keep rule reads of one camera's vignetting: the fit of the
/// candidate terms on every point and the refits that each leave out a
/// group of photographs holding a view of the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct VignettingEvidence {
    /// Whether every one of those fits met the tolerance.
    pub converged: bool,
    /// `F` of the curve's three channel values at the covered radius.
    pub f: f32,
    /// `p` of that `F`.
    pub p: f32,
    /// The values' standard errors from the refits.
    pub standard_errors_stops_rgb: [f32; 3],
}

/// Why the keep rule does not keep a camera's vignetting, or `None` where it
/// keeps it: the first of not converged (the fit on every point and the
/// camera's refits) and not determined (`p` not under
/// [`VIGNETTING_MAX_P`]) that holds. A `p` that is `NaN` is not under the
/// bar.
pub(super) fn vignetting_reason(e: &VignettingEvidence) -> Option<VignettingNotKeptReason> {
    if !e.converged {
        Some(VignettingNotKeptReason::NotConverged)
    } else if e.p.partial_cmp(&VIGNETTING_MAX_P) != Some(Less) {
        Some(VignettingNotKeptReason::NotDetermined {
            f: e.f,
            p: e.p,
            max_p: VIGNETTING_MAX_P,
            standard_errors_stops_rgb: e.standard_errors_stops_rgb,
        })
    } else {
        None
    }
}

/// Per image, the group of photographs it is in, of [`JACKKNIFE_GROUPS`],
/// from each image's camera and its count of used views. A camera's
/// photographs are its images with a used view.
///
/// A camera with [`JACKKNIFE_GROUPS`] photographs or fewer has each of them
/// in a group of its own, so its standard errors are those of a
/// delete-one-photograph jackknife. Those cameras' photographs, camera by
/// camera and each camera's in the order of the images, take the groups in
/// turn, going on from one camera to the next, so that a refit leaves out as
/// few photographs of those cameras as it can.
///
/// A photograph of a camera with more is in the group its index hashes to
/// ([`hashed_group`]). So is an image with no used view, whose group nothing
/// reads.
pub(super) fn jackknife_groups(
    image_cameras: &[u32],
    image_observation_counts: &[u32],
    camera_count: usize,
) -> Vec<usize> {
    let mut photographs: Vec<Vec<usize>> = vec![Vec::new(); camera_count];
    for (image, (&camera, &count)) in image_cameras
        .iter()
        .zip(image_observation_counts)
        .enumerate()
    {
        if count > 0 {
            photographs[camera as usize].push(image);
        }
    }
    let mut groups: Vec<usize> = (0..image_cameras.len()).map(hashed_group).collect();
    let few = (photographs.iter()).filter(|images| images.len() <= JACKKNIFE_GROUPS);
    for (turn, &image) in few.flatten().enumerate() {
        groups[image] = turn % JACKKNIFE_GROUPS;
    }
    groups
}

/// The group the image `image` hashes to, `splitmix64` of its index modulo
/// [`JACKKNIFE_GROUPS`]: the same on every run, and following no pattern in
/// the order of the images.
pub(super) fn hashed_group(image: usize) -> usize {
    let mut state = image as u64;
    (splitmix64(&mut state) % JACKKNIFE_GROUPS as u64) as usize
}

/// The points `points` with every view of an image in group `group` of
/// `groups`, the images' groups, left out, less those left with fewer than
/// two views. A view left keeps its own texels, and is read on those another
/// view left has.
fn without_group(points: &[PointTiles], groups: &[usize], group: usize) -> Vec<PointTiles> {
    points
        .iter()
        .filter_map(|point| {
            let left = point.with_views(|view| groups[view.image as usize] != group);
            (left.views.len() >= 2).then_some(left)
        })
        .collect()
}

/// What a test sets of a calibration beyond its
/// [`ColourCalibrationOptions`]: the calibration as it is run takes the
/// default, and only tests set anything else.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct CalibrationTestOptions {
    /// Whether the fits hold each gain's trimmed texels.
    pub hold: TrimHold,
    /// The most rounds of the fit of the candidate terms on every point and
    /// of the refits that each leave out a group of photographs, in place of
    /// [`max_rounds`](ColourCalibrationOptions::max_rounds).
    pub jackknife_max_rounds: Option<usize>,
    /// The most rounds of the fit on every point with the terms kept, where
    /// it is run after the deciding fits, in place of `max_rounds`. The fit
    /// with no response that replaces it where it does not converge runs
    /// with `max_rounds`.
    pub final_max_rounds: Option<usize>,
}

/// The calibration from rendered tiles on: the folds, what is kept, the fit
/// on every point and the report.
pub(super) fn calibrate_from_tiles(
    rendered: &Rendered,
    image_cameras: &[u32],
    camera_count: usize,
    options: &ColourCalibrationOptions,
    response_term: ResponseTerm,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError> {
    calibrate_from_tiles_with(
        rendered,
        image_cameras,
        camera_count,
        options,
        response_term,
        CalibrationTestOptions::default(),
        &AtomicUsize::new(0),
        progress,
    )
}

/// [`calibrate_from_tiles`] with the test options `test`, adding to
/// `fits_run` one for each fit it runs: what a test reads to tell a fit run
/// from one only counted for progress.
#[allow(clippy::too_many_arguments)]
pub(super) fn calibrate_from_tiles_with(
    rendered: &Rendered,
    image_cameras: &[u32],
    camera_count: usize,
    options: &ColourCalibrationOptions,
    response_term: ResponseTerm,
    test: CalibrationTestOptions,
    fits_run: &AtomicUsize,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError> {
    let points = &rendered.points;
    let image_count = image_cameras.len();
    let image_connected_sets = connected_sets(points, image_count);
    let mut image_observation_counts = vec![0_u32; image_count];
    for view in points.iter().flat_map(|p| &p.views) {
        image_observation_counts[view.image as usize] += 1;
    }
    let mut calibration = ColourCalibration {
        model: ColourModel::identity(image_count, camera_count),
        state: ColourCalibrationState::NotCalibrated,
        image_connected_sets,
        image_observation_counts,
        point_count: points.len(),
        observation_count: points.iter().map(|p| p.views.len()).sum(),
        common_texel_count: rendered.common_texel_count,
        clipped_texel_count: rendered.clipped_texel_count,
        held_out_leftover_stops_rgb: [f32::NAN; 3],
        held_out_leftover_common_stops: f32::NAN,
        held_out_leftover_chromatic_stops: f32::NAN,
        held_out_leftover_levels_rgb: [f32::NAN; 3],
        held_out_view_spread_common_stops: f32::NAN,
        held_out_view_spread_chromatic_stops: f32::NAN,
        held_out_record_variance_ratio_common: f32::NAN,
        held_out_record_variance_ratio_chromatic: f32::NAN,
        view_direction_term: None,
        point_view_direction_terms: Vec::new(),
        uncorrected_spread_stops_rgb: [f32::NAN; 3],
        image_record_standard_errors: vec![ImageRecordStandardErrors::INFINITY; image_count],
        camera_vignetting_log2_gains_at_covered_radii_rgb: vec![[f32::NAN; 3]; camera_count],
        camera_vignetting_standard_errors_stops_rgb: vec![[f32::NAN; 3]; camera_count],
        camera_vignetting_f_values: vec![f32::NAN; camera_count],
        camera_vignetting_p_values: vec![f32::NAN; camera_count],
        camera_vignetting_reasons: vec![Some(VignettingNotKeptReason::NoData); camera_count],
        camera_response_coefficient_standard_errors: vec![f32::NAN; camera_count],
        camera_response_z_values: vec![f32::NAN; camera_count],
        camera_response_reasons: vec![Some(UncalibratedResponseReason::NoData); camera_count],
        keep_passes: 0,
        judged_fit_returned: true,
        rounds: 0,
        converged: true,
        options: *options,
    };
    // The fits finished so far, counted whether run or not. A count is
    // reported once: the last fit of a pass and the pass's end are one
    // number.
    let reported = std::cell::Cell::new(0);
    let finished = |fits: u64| {
        if fits > reported.replace(fits.max(reported.get())) {
            progress.count(fits, Some(FIT_COUNT), "fits");
        }
    };
    if image_count < 2 || points.len() < 2 {
        finished(FIT_COUNT);
        return Ok(calibration);
    }
    // Each camera's covered radius, from the radii of its used views. It
    // depends on the views alone, so every fit, the half fits included,
    // holds the curve at the same radius.
    let mut radii: Vec<Vec<f32>> = vec![Vec::new(); camera_count];
    for view in points.iter().flat_map(|p| &p.views) {
        radii[view.camera as usize].push(view.radius());
    }
    let covered_radii: Vec<f32> = radii
        .iter_mut()
        .map(|radii| {
            if radii.is_empty() {
                0.0
            } else {
                quantile_in_place(radii, COVERED_RADIUS_QUANTILE)
            }
        })
        .collect();
    // Each camera's covered level, from the brightest stored values of its
    // used texels, and which half of the points holds a texel of it above
    // the level its response starts at. Like the covered radius it is read
    // before any fit.
    let mut brightest = vec![[0_u64; 256]; camera_count];
    let mut bright_in_half = vec![[false; 2]; camera_count];
    for point in points {
        let half = usize::from(!in_first_half(point.point));
        for (v, view) in point.views.iter().enumerate() {
            let counts = &mut brightest[view.camera as usize];
            let texels = view.rgb.as_chunks::<3>().0.iter().enumerate();
            for (_, texel) in texels.filter(|&(t, _)| point.is_own(v, t)) {
                let value = texel[0].max(texel[1]).max(texel[2]);
                counts[usize::from(value)] += 1;
                if f32::from(value) > RESPONSE_START_LEVEL {
                    bright_in_half[view.camera as usize][half] = true;
                }
            }
        }
    }
    let covered_levels: Vec<f32> = brightest
        .iter()
        .map(|counts| {
            let level = quantile_of_counts(counts, COVERED_LEVEL_QUANTILE);
            if level.is_finite() {
                level as f32
            } else {
                0.0
            }
        })
        .collect();
    let fitter = Fitter {
        points,
        sets: &calibration.image_connected_sets,
        image_count,
        covered_radii: &covered_radii,
        covered_levels: &covered_levels,
        options,
        progress,
        hold: test.hold,
        fits_run,
    };
    let with_data: Vec<bool> = calibration
        .image_observation_counts
        .iter()
        .map(|&n| n > 0)
        .collect();
    // Every camera with a used view is a candidate for vignetting.
    let mut camera_with_data = vec![false; camera_count];
    for view in points.iter().flat_map(|p| &p.views) {
        camera_with_data[view.camera as usize] = true;
    }
    let no_response = vec![false; camera_count];

    // With no model: what the gains spread by before anything is fitted.
    let all: Vec<usize> = (0..points.len()).collect();
    let identity = ColourModel::identity(image_count, camera_count);
    let mut uncorrected = HeldOut::new(points.len());
    fitter.residuals_through(&identity, &all, false, &mut uncorrected)?;
    calibration.uncorrected_spread_stops_rgb = leftover(&uncorrected.stops).per_channel;

    // The two folds with every camera's vignetting and no response, then
    // the same with a response fitted for every camera that has data for
    // one: the vignetting is in the model the responses are proposed in.
    // The view-direction terms are settled on that first pair: whether any
    // point has one, and how far they are drawn toward zero.
    let (vignetted_pair, direction_terms) = fitter.held_out_settled(
        FitTerms {
            images: &with_data,
            vignetting: &camera_with_data,
            response: &no_response,
        },
        None,
        None,
    )?;
    let prior = direction_terms.as_ref().map(|terms| &terms.prior);
    finished(2);
    let response_fitted: Vec<bool> = (0..camera_count)
        .map(|camera| {
            response_term == ResponseTerm::Fitted
                && covered_levels[camera] > RESPONSE_START_LEVEL
                && bright_in_half[camera] == [true; 2]
        })
        .collect();
    let response_pair = if response_fitted.iter().any(|&fitted| fitted) {
        Some(fitter.held_out(
            FitTerms {
                images: &with_data,
                vignetting: &camera_with_data,
                response: &response_fitted,
            },
            prior,
            None,
        )?)
    } else {
        None
    };
    finished(4);
    // The response's first conditions, on the pair with the responses: both
    // half fits converged and increasing, and the camera's held-out
    // leftover in stored levels, pooled over the channels, lower with the
    // responses. A camera that passes them is a candidate for a response.
    let mut keep_response = vec![false; camera_count];
    if let Some(with) = &response_pair {
        // The robust standard deviation of the camera's residuals in stored
        // levels, the three channels' taken together as one population, over
        // its views whose residual is finite in every channel in stored
        // levels and in stops.
        let camera_levels = |pair: &HeldOut, camera: usize| {
            let mut values: Vec<f64> = (points.iter().zip(&pair.levels).zip(&pair.stops))
                .flat_map(|((point, levels), stops)| {
                    point.views.iter().zip(levels.iter().zip(stops))
                })
                .filter(|(view, (levels, stops))| {
                    view.camera as usize == camera && usable_levels(levels, stops)
                })
                .flat_map(|(_, (levels, _))| levels.iter().map(|&v| f64::from(v)))
                .collect();
            robust_sd(&mut values) as f32
        };
        for camera in 0..camera_count {
            if !response_fitted[camera] {
                continue;
            }
            let reason = response_reason_on_half_fits(&HalfFitEvidence {
                converged: with.fits.iter().flatten().all(|fit| fit.converged),
                increasing: !(with.fits.iter().flatten()).any(|fit| fit.not_increasing[camera]),
                levels_without: camera_levels(&vignetted_pair, camera),
                levels_with: camera_levels(with, camera),
            });
            calibration.camera_response_reasons[camera] = reason;
            keep_response[camera] = reason.is_none();
        }
    }
    // The keep rule's passes. Each fits the candidate terms on every point,
    // and again with the views of each group of photographs left out, from
    // which it reads the significance of each candidate vignetting and each
    // candidate response in that one model. A term that fails is dropped.
    // Where a pass drops a term and keeps another, the terms kept are
    // judged once more without it, so that what is kept was judged in the
    // model that holds it; the second pass's drops are final and nothing is
    // judged a third time.
    let jackknife_options = ColourCalibrationOptions {
        max_rounds: test.jackknife_max_rounds.unwrap_or(options.max_rounds),
        ..*options
    };
    let jackknife_fitter = Fitter {
        options: &jackknife_options,
        ..fitter
    };
    let image_groups = jackknife_groups(
        image_cameras,
        &calibration.image_observation_counts,
        camera_count,
    );
    // Per camera, which groups hold a used view of it.
    let mut camera_groups = vec![[false; JACKKNIFE_GROUPS]; camera_count];
    for view in points.iter().flat_map(|p| &p.views) {
        camera_groups[view.camera as usize][image_groups[view.image as usize]] = true;
    }
    let mut keep_vignetting = camera_with_data.clone();
    // The fit on every point of the last pass, where its terms are the
    // terms kept.
    let mut judged_fit = None;
    for pass in 0..KEEP_PASSES {
        if !keep_vignetting.iter().chain(&keep_response).any(|&c| c) {
            break;
        }
        calibration.keep_passes = pass + 1;
        let counted = 4 + (pass * (1 + JACKKNIFE_GROUPS)) as u64;
        let terms = FitTerms {
            images: &with_data,
            vignetting: &keep_vignetting,
            response: &keep_response,
        };
        let base = jackknife_fitter.fit(terms, prior, &all, None)?;
        finished(counted + 1);
        let mut refits: Vec<Option<Fitted>> = Vec::new();
        for group in 0..JACKKNIFE_GROUPS {
            let kept = without_group(points, &image_groups, group);
            let left_out =
                kept.iter().map(|p| p.views.len()).sum::<usize>() < calibration.observation_count;
            // A group that holds no used view leaves the fit as it is.
            refits.push(if left_out {
                let refitter = Fitter {
                    points: &kept,
                    ..jackknife_fitter
                };
                let on: Vec<usize> = (0..kept.len()).collect();
                Some(refitter.fit(terms, prior, &on, Some(&base))?)
            } else {
                None
            });
            finished(counted + 2 + group as u64);
        }
        // Each camera's refits: those that leave out a group holding a view
        // of it.
        let refits_of = |camera: usize| -> Vec<&Fitted> {
            (refits.iter().zip(camera_groups[camera]))
                .filter(|(_, holds)| *holds)
                .filter_map(|(refit, _)| refit.as_ref())
                .collect()
        };
        let mut response_reasons = vec![None; camera_count];
        for camera in 0..camera_count {
            if !keep_response[camera] {
                continue;
            }
            let its_refits = refits_of(camera);
            let standard_error = if its_refits.len() < RESPONSE_JACKKNIFE_MIN_GROUPS {
                f32::INFINITY
            } else {
                let coefficients: Vec<f64> = (its_refits.iter())
                    .map(|refit| f64::from(refit.model.response[camera].coefficient))
                    .collect();
                let g = coefficients.len() as f64;
                let mean = coefficients.iter().sum::<f64>() / g;
                let squares: f64 = coefficients.iter().map(|b| (b - mean).powi(2)).sum();
                ((g - 1.0) / g * squares).sqrt() as f32
            };
            let z = response_z(base.model.response[camera].coefficient, standard_error);
            calibration.camera_response_coefficient_standard_errors[camera] = standard_error;
            calibration.camera_response_z_values[camera] = z;
            response_reasons[camera] = response_reason_on_jackknife(&JackknifeEvidence {
                converged: base.converged && its_refits.iter().all(|refit| refit.converged),
                increasing: !(base.not_increasing[camera]
                    || its_refits.iter().any(|refit| refit.not_increasing[camera])),
                coefficient_standard_error: standard_error,
                z,
            });
        }
        let response_dropped = response_reasons.iter().any(|reason| reason.is_some());
        let mut dropped = response_dropped;
        for (camera, keep) in keep_vignetting.iter_mut().enumerate() {
            if !*keep {
                continue;
            }
            let its_refits = refits_of(camera);
            let at_cover = |fitted: &Fitted| {
                let curve = &fitted.model.vignetting[camera];
                curve.log2_gains(curve.covered_radius)
            };
            let values = at_cover(&base);
            let evidence = if its_refits.len() < VIGNETTING_JACKKNIFE_MIN_GROUPS {
                VignettingEvidence {
                    converged: base.converged && its_refits.iter().all(|refit| refit.converged),
                    f: 0.0,
                    p: 1.0,
                    standard_errors_stops_rgb: [f32::INFINITY; 3],
                }
            } else {
                let of_refits: Vec<[f64; 3]> = (its_refits.iter())
                    .map(|refit| at_cover(refit).map(f64::from))
                    .collect();
                let significance = curve_significance(values.map(f64::from), &of_refits);
                VignettingEvidence {
                    converged: base.converged && its_refits.iter().all(|refit| refit.converged),
                    f: significance.f as f32,
                    p: significance.p as f32,
                    standard_errors_stops_rgb: significance.standard_errors.map(|e| e as f32),
                }
            };
            calibration.camera_vignetting_log2_gains_at_covered_radii_rgb[camera] = values;
            calibration.camera_vignetting_standard_errors_stops_rgb[camera] =
                evidence.standard_errors_stops_rgb;
            calibration.camera_vignetting_f_values[camera] = evidence.f;
            calibration.camera_vignetting_p_values[camera] = evidence.p;
            let reason = vignetting_reason(&evidence);
            // A fit that held a response and did not converge says nothing
            // of the vignetting without that response. Where the first pass
            // drops a response, a vignetting whose fits did not converge
            // stays a candidate, and the second pass judges it.
            let deferred = pass + 1 < KEEP_PASSES
                && response_dropped
                && reason == Some(VignettingNotKeptReason::NotConverged);
            calibration.camera_vignetting_reasons[camera] = reason;
            if reason.is_some() && !deferred {
                *keep = false;
                dropped = true;
            }
        }
        for camera in 0..camera_count {
            if keep_response[camera] {
                calibration.camera_response_reasons[camera] = response_reasons[camera];
                keep_response[camera] = response_reasons[camera].is_none();
            }
        }
        if !dropped {
            judged_fit = Some(base);
            break;
        }
    }
    let counted = 4 + (KEEP_PASSES * (1 + JACKKNIFE_GROUPS)) as u64;
    finished(counted);
    // The images, the held-out leftover and the model returned, for the
    // vignetting and the responses kept. Where the model's fit holds a
    // response and did not meet its tolerance, every response kept is
    // refused and they are settled again with none.
    let final_options = ColourCalibrationOptions {
        max_rounds: test.final_max_rounds.unwrap_or(options.max_rounds),
        ..*options
    };
    let final_fitter = Fitter {
        options: &final_options,
        ..fitter
    };
    let settle = |keep_response: &[bool],
                  final_fitter: &Fitter<'_, '_>,
                  judged_fit: Option<Fitted>,
                  counted: u64|
     -> Result<Settled, Cancelled> {
        let any_kept_response = keep_response.iter().any(|&kept| kept);
        // The pair of half fits that holds the vignetting and the responses
        // kept and fits every observed image: one already run where it
        // holds those terms. The images are decided on its residuals.
        // With view-direction terms their figures are read from it, and it
        // is fitted again where those no longer agree with the shrinkage it
        // was fitted under.
        let known_pair = match &response_pair {
            _ if !any_kept_response && keep_vignetting == camera_with_data => Some(&vignetted_pair),
            Some(pair)
                if keep_response == response_fitted && keep_vignetting == camera_with_data =>
            {
                Some(pair)
            }
            _ => None,
        };
        let observed_terms = FitTerms {
            images: &with_data,
            vignetting: &keep_vignetting,
            response: keep_response,
        };
        let run_observed;
        let (observed, observed_direction): (&HeldOut, Option<DirectionTerms>) =
            match (known_pair, &direction_terms) {
                (Some(pair), None) => (pair, None),
                _ => {
                    run_observed = fitter.held_out_settled(
                        observed_terms,
                        direction_terms.as_ref(),
                        known_pair,
                    )?;
                    (&run_observed.0, run_observed.1.clone())
                }
            };
        finished(counted + 2);
        let chosen = &observed.stops;
        let pooled = leftover(chosen);
        let floors = [pooled.common, pooled.chromatic];
        // The error of each view alone, without its half fit's record's.
        let ratios = record_variance_ratios(points, chosen, &with_data);
        let mut own = observed.own_errors.clone();
        for (row, ratio) in own.iter_mut().flatten().zip(ratios.iter().flatten()) {
            let scale = (1.0 + ratio.unwrap_or(0.0)).sqrt() as f32;
            *row = row.map(|e| e / scale);
        }
        let pooled_own = leftover(&own);
        let mut of_image = vec![ImageViews::default(); image_count];
        for ((point, residuals), own) in points.iter().zip(chosen).zip(&own) {
            // The only view of a point with a gain in every channel says
            // nothing of its image's record: the point's own term takes all
            // of it in the fit. So it neither counts for the image nor tells
            // of its spread, and each view that does weighs a half or more.
            let weight = view_weight(residuals);
            if weight == 0.0 {
                continue;
            }
            for ((view, residual), own) in point.views.iter().zip(residuals).zip(own) {
                if residual.iter().all(|r| r.is_finite()) {
                    let of_image = &mut of_image[view.image as usize];
                    of_image.residuals.push(residual.map(f64::from));
                    of_image.own_errors.push(own.map(f64::from));
                    of_image.weight += weight;
                }
            }
        }
        let mut image_errors = vec![ImageRecordStandardErrors::INFINITY; image_count];
        let mut keep_image = vec![false; image_count];
        for (image, views) in of_image.iter().enumerate() {
            let n = views.residuals.len();
            if n == 0 {
                continue;
            }
            image_errors[image] = record_standard_errors(
                &views.own_errors,
                [pooled_own.common, pooled_own.chromatic],
                views.weight,
            );
            let judged = record_standard_errors(&views.residuals, floors, n as f64);
            keep_image[image] = record_refusal(judged, floors, n).is_none();
        }
        // The terms change what is known of an exposure offset: a view of a
        // point with one errs by less, and says less of its image's record.
        // The channel offsets are fitted as without them, since a term is
        // the same in the three channels.
        if let Some(direction) = &observed_direction {
            let errors = observed
                .views(points, &with_data, &direction.prior.has_term)
                .record_errors(&direction.figures, leftover(&observed.own_errors).common);
            for (image, error) in image_errors.iter_mut().zip(errors.exposure_offset_stops) {
                if let (Some(error), true) = (error, image.exposure_offset_stops.is_finite()) {
                    image.exposure_offset_stops = error;
                }
            }
        }

        // A calibration that calibrates no image returns the identity model,
        // so it keeps no response either.
        let keep_response: Vec<bool> = if keep_image.iter().any(|&kept| kept) {
            keep_response.to_vec()
        } else {
            vec![false; camera_count]
        };

        // The held-out leftover is that of the terms kept: the pair above
        // where every observed image is calibrated.
        let terms = FitTerms {
            images: &keep_image,
            vignetting: &keep_vignetting,
            response: &keep_response,
        };
        let run_kept;
        let (held_out, direction): (&HeldOut, Option<DirectionTerms>) = if keep_image == with_data {
            (observed, observed_direction)
        } else {
            run_kept = fitter.held_out_settled(terms, observed_direction.as_ref(), None)?;
            (&run_kept.0, run_kept.1.clone())
        };
        finished(counted + 4);
        // The fit on every point; where its terms are those of the fit the
        // last pass judged them in, it is that fit.
        let kept_prior = direction.as_ref().map(|direction| &direction.prior);
        let (fitted, judged_fit_returned) = match judged_fit {
            Some(judged) if keep_image == with_data && kept_prior == prior => (judged, true),
            _ => (
                final_fitter.fit(terms, kept_prior, &all, None)?,
                !keep_vignetting.iter().chain(&keep_response).any(|&c| c),
            ),
        };
        finished(counted + 5);
        let chromatic_ratio = mean_ratio(&record_variance_ratios(
            points,
            &held_out.stops,
            &keep_image,
        ));
        let held_out_view_spread = leftover(&held_out.own_errors);
        let common_ratio = match &direction {
            None => chromatic_ratio,
            Some(direction) => {
                held_out
                    .views(points, &keep_image, &direction.prior.has_term)
                    .record_errors(&direction.figures, held_out_view_spread.common)
                    .held_out_variance_ratio
            }
        };
        Ok(Settled {
            keep_response,
            keep_image,
            image_errors,
            held_out_stops: leftover(&held_out.stops),
            held_out_levels: leftover_levels(held_out),
            held_out_view_spread,
            held_out_record_variance_ratios: [common_ratio, chromatic_ratio],
            direction,
            fitted,
            judged_fit_returned,
        })
    };
    let mut settled = settle(&keep_response, &final_fitter, judged_fit, counted)?;
    if settled.keep_response.iter().any(|&kept| kept) && !settled.fitted.converged {
        for (reason, &kept) in
            (calibration.camera_response_reasons.iter_mut()).zip(&settled.keep_response)
        {
            if kept {
                *reason = Some(UncalibratedResponseReason::NotConverged);
            }
        }
        // The vignetting kept was judged with those responses in the model
        // and is not judged again without them.
        settled = settle(&no_response, &fitter, None, counted + 5)?;
    }
    finished(FIT_COUNT);

    calibration.image_record_standard_errors = settled.image_errors;
    if settled.keep_image.iter().any(|&kept| kept) {
        calibration.model = settled.fitted.model;
        calibration.state = ColourCalibrationState::Calibrated;
        calibration.held_out_leftover_stops_rgb = settled.held_out_stops.per_channel;
        calibration.held_out_leftover_common_stops = settled.held_out_stops.common;
        calibration.held_out_leftover_chromatic_stops = settled.held_out_stops.chromatic;
        calibration.held_out_leftover_levels_rgb = settled.held_out_levels;
        calibration.held_out_view_spread_common_stops = settled.held_out_view_spread.common;
        calibration.held_out_view_spread_chromatic_stops = settled.held_out_view_spread.chromatic;
        let [common, chromatic] = settled.held_out_record_variance_ratios;
        calibration.held_out_record_variance_ratio_common = common;
        calibration.held_out_record_variance_ratio_chromatic = chromatic;
        if let Some(direction) = &settled.direction {
            let coefficients = &settled.fitted.coefficients;
            calibration.point_view_direction_terms = (direction.prior.has_term.iter())
                .zip(coefficients)
                .map(|(has_term, b)| has_term.then(|| [b.x as f32, b.y as f32, b.z as f32]))
                .collect();
            let fitted = direction.prior.has_term.iter().filter(|&&has| has).count();
            calibration.view_direction_term = Some(direction.figures.stored(fitted));
        }
        calibration.judged_fit_returned = settled.judged_fit_returned;
        calibration.rounds = settled.fitted.rounds;
        calibration.converged = settled.fitted.converged;
    } else {
        // A calibration that calibrates no image returns the identity
        // model, so it keeps no vignetting and no response either.
        (calibration.camera_vignetting_reasons).fill(Some(VignettingNotKeptReason::NoData));
        (calibration.camera_vignetting_log2_gains_at_covered_radii_rgb).fill([f32::NAN; 3]);
        (calibration.camera_vignetting_standard_errors_stops_rgb).fill([f32::NAN; 3]);
        (calibration.camera_vignetting_f_values).fill(f32::NAN);
        (calibration.camera_vignetting_p_values).fill(f32::NAN);
        (calibration.camera_response_reasons).fill(Some(UncalibratedResponseReason::NoData));
        (calibration.camera_response_coefficient_standard_errors).fill(f32::NAN);
        (calibration.camera_response_z_values).fill(f32::NAN);
    }
    Ok(calibration)
}

/// What a calibration settles once the vignetting and the responses are
/// decided: the responses and images kept, each image's standard error, the
/// held-out leftover of the pair of half fits with the terms kept, the spread
/// of one view's own error in the same residuals, the share of both the
/// errors of their image records are, the fit on every point with them, and
/// whether that fit is the one the terms were judged in or holds no
/// vignetting and no response.
struct Settled {
    keep_response: Vec<bool>,
    keep_image: Vec<bool>,
    image_errors: Vec<ImageRecordStandardErrors>,
    held_out_stops: Leftover,
    held_out_levels: [f32; 3],
    held_out_view_spread: Leftover,
    /// The common part's, then the chromatic part's.
    held_out_record_variance_ratios: [f32; 2],
    /// `None` where no point has a view-direction term.
    direction: Option<DirectionTerms>,
    fitted: Fitted,
    judged_fit_returned: bool,
}

/// Whether a view's residual in stored levels counts in a leftover: it has
/// one in every channel, and so has its residual in stops, so that the two
/// leftovers are read on the same views.
fn usable_levels(levels: &[f32; 3], stops: &[f32; 3]) -> bool {
    levels.iter().chain(stops).all(|r| r.is_finite())
}

/// The held-out leftover in stored levels per channel: the robust standard
/// deviation of the level residuals of the views [`usable_levels`] counts.
fn leftover_levels(held_out: &HeldOut) -> [f32; 3] {
    [0, 1, 2].map(|c| {
        let mut values: Vec<f64> = (held_out.levels.iter().flatten())
            .zip(held_out.stops.iter().flatten())
            .filter(|(levels, stops)| usable_levels(levels, stops))
            .map(|(levels, _)| f64::from(levels[c]))
            .collect();
        robust_sd(&mut values) as f32
    })
}

/// What the views of one image say of its record in a pair of half fits:
/// one row of three channels per view with a gain in every channel, of a
/// point another view of which has one too.
#[derive(Clone, Default)]
struct ImageViews {
    /// The held-out residuals, as the leftover reads them.
    residuals: Vec<[f64; 3]>,
    /// The error of each view alone, without its half fit's record's.
    own_errors: Vec<[f64; 3]>,
    /// The sum of the views' [`view_weight`].
    weight: f64,
}

/// What one view of a point counts for in the record of its image, from the
/// residuals of the point's views: `1 - 1/n`, with `n` the views that have a
/// residual in every channel.
///
/// The fit reads a view as its difference from the point's own term, which is
/// as unknown as the records and is read from the same `n` views. With errors
/// of variance `T`, the difference of a view from the mean of `n` has the
/// variance `(1 - 1/n) T`, and moves with the view's record by `1 - 1/n` of
/// it, so the record is known from its views with the variance
/// `T / Σ (1 - 1/n)`.
fn view_weight(residuals: &[[f32; 3]]) -> f64 {
    let n = (residuals.iter())
        .filter(|row| row.iter().all(|r| r.is_finite()))
        .count();
    1.0 - 1.0 / n.max(1) as f64
}

/// Per point and view, the variance the error of its half fit's record of
/// its image adds to its held-out residual, over the residual's variance
/// without it, from the held-out residuals `stops` of `points`, read through
/// half fits that fit the images `fitted` marks. `None` for a view with no
/// residual and for one of an image the other half gives no record: it is
/// read through the identity, which has no error of a fit.
///
/// The error of a half fit's record has the variance of one view's over the
/// weight `w` of the image's views in that half ([`view_weight`]). A residual
/// of the image read through it holds that error beside the view's own, and
/// its variance is `1 + 1/w` times one without it.
fn record_variance_ratios(
    points: &[PointTiles],
    stops: &Residuals,
    fitted: &[bool],
) -> Vec<Vec<Option<f64>>> {
    let counts =
        |image: u32, row: &[f32; 3]| fitted[image as usize] && row.iter().all(|r| r.is_finite());
    let mut weights = vec![[0.0_f64; 2]; fitted.len()];
    for (point, rows) in points.iter().zip(stops) {
        let half = usize::from(in_first_half(point.point));
        let weight = view_weight(rows);
        for (view, row) in point.views.iter().zip(rows) {
            if counts(view.image, row) {
                weights[view.image as usize][half] += weight;
            }
        }
    }
    (points.iter().zip(stops))
        .map(|(point, rows)| {
            let half = usize::from(in_first_half(point.point));
            (point.views.iter().zip(rows))
                .map(|(view, row)| {
                    let trained_on = weights[view.image as usize][1 - half];
                    (counts(view.image, row) && trained_on > 0.0).then(|| 1.0 / trained_on)
                })
                .collect()
        })
        .collect()
}

/// The mean of the ratios of [`record_variance_ratios`], `0` where there is
/// none. The square of a robust standard deviation of residuals whose
/// variances differ by those ratios is, to first order in them, that of
/// residuals with the mean of their variances.
fn mean_ratio(ratios: &[Vec<Option<f64>>]) -> f32 {
    let (mut sum, mut counted) = (0.0_f64, 0_usize);
    for ratio in ratios.iter().flatten().flatten() {
        sum += ratio;
        counted += 1;
    }
    (sum / counted.max(1) as f64) as f32
}

/// The held-out read of one pair of half fits.
#[derive(Clone)]
struct HeldOut {
    /// Per point and view, the residual in stops.
    stops: Residuals,
    /// Per point and view, the residual in stored levels: the view's mean
    /// difference from what the point's other views predict it stores, less
    /// its per-point, per-channel median.
    levels: Residuals,
    /// Per point and view, the error of the view alone in stops
    /// ([`own_errors`]).
    own_errors: Residuals,
    /// Per point and view, the gain the figures of the view-direction terms
    /// are read from ([`PointTiles::light_gains`]).
    light_gains: Vec<Vec<Option<GainReading>>>,
    /// The two fits, the first half's then the second's; `None` for a read
    /// through no fit.
    fits: [Option<Fitted>; 2],
}

/// The view-direction terms of a pair of half fits: what they were fitted
/// under, and the figures read from the pair, whose shrinkage agrees with it.
#[derive(Debug, Clone)]
struct DirectionTerms {
    prior: DirectionPrior,
    figures: TermFigures,
}

impl HeldOut {
    /// This read as the figures of the view-direction terms and the errors of
    /// the records are read from it.
    fn views<'a>(
        &'a self,
        points: &'a [PointTiles],
        fitted: &'a [bool],
        has_term: &'a [bool],
    ) -> HeldOutViews<'a> {
        HeldOutViews {
            points,
            own_errors: &self.own_errors,
            light_gains: &self.light_gains,
            fitted,
            has_term,
        }
    }

    /// A read with no residual of `points` points yet.
    fn new(points: usize) -> Self {
        Self {
            stops: vec![Vec::new(); points],
            levels: vec![Vec::new(); points],
            own_errors: vec![Vec::new(); points],
            light_gains: vec![Vec::new(); points],
            fits: [None, None],
        }
    }
}

/// One fit: the recentred model, the view-direction terms, the rounds it ran, whether its last round
/// met the tolerance and, per camera, whether its last round reached a
/// response that is not strictly increasing.
#[derive(Clone)]
struct Fitted {
    model: ColourModel,
    /// Per point of the reconstruction, its view-direction coefficients,
    /// zero for a point with no term; empty for a fit that holds none.
    coefficients: Vec<Vector3<f64>>,
    rounds: usize,
    converged: bool,
    not_increasing: Vec<bool>,
}

/// The connected set of each image: images that one usable point observes
/// together are joined, and the sets are numbered from 0 in the order of
/// their first image.
fn connected_sets(points: &[PointTiles], image_count: usize) -> Vec<u32> {
    let mut parent: Vec<u32> = (0..image_count as u32).collect();
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    for point in points {
        let Some(first) = point.views.first() else {
            continue;
        };
        for view in &point.views[1..] {
            let a = root(&mut parent, first.image);
            let b = root(&mut parent, view.image);
            // The smaller root stays the root, so a set's root is its first
            // image.
            parent[a.max(b) as usize] = a.min(b);
        }
    }
    let mut numbers = vec![u32::MAX; image_count];
    let mut next = 0;
    (0..image_count as u32)
        .map(|image| {
            let r = root(&mut parent, image) as usize;
            if numbers[r] == u32::MAX {
                numbers[r] = next;
                next += 1;
            }
            numbers[r]
        })
        .collect()
}

/// The standard errors of one image's record from `rows`, the errors of its
/// views, one row of three channels per view: the robust standard deviation
/// of each row's mean over the channels, for the exposure offset, and of each
/// channel's difference from that mean, for the channel offsets, each never
/// less than its pooled spread in `floors` (the common part, then the
/// chromatic), over the square root of `weight`, how many views' errors the
/// record's error is the mean of. [`ImageRecordStandardErrors::INFINITY`] for
/// no row.
///
/// The record of each channel, `Δt + c_ch`, is fitted as the location of
/// what its views measure in that channel, so its error is close to the
/// mean of their errors, and the covariance of the three channels' errors
/// is that of one view's over `weight`. The exposure offset is the mean of
/// the three and the channel offsets each one's difference from it, so their
/// errors are those of the rows' means and of the rows' differences from
/// them, as the leftover is split into its common and chromatic parts
/// ([`leftover`]). The image's own spread is never taken below the pooled
/// one: a few views that happen to agree do not show that the image's views
/// scatter less than everyone's.
///
/// A joint calibration gives the errors of the views alone and their
/// [`view_weight`]s for the errors it reports. An image is judged
/// ([`record_refusal`]) on the same figure of the held-out residuals, whose
/// pooled spread is the leftover, and their number.
pub(super) fn record_standard_errors(
    rows: &[[f64; 3]],
    floors: [f32; 2],
    weight: f64,
) -> ImageRecordStandardErrors {
    if rows.is_empty() {
        return ImageRecordStandardErrors::INFINITY;
    }
    let mean = |row: &[f64; 3]| (row[0] + row[1] + row[2]) / 3.0;
    let mut common: Vec<f64> = rows.iter().map(mean).collect();
    let mut chromatic: Vec<f64> = rows
        .iter()
        .flat_map(|row| row.map(|r| r - mean(row)))
        .collect();
    let root = (weight as f32).sqrt();
    ImageRecordStandardErrors {
        exposure_offset_stops: (robust_sd(&mut common) as f32).max(floors[0]) / root,
        channel_offset_stops: (robust_sd(&mut chromatic) as f32).max(floors[1]) / root,
    }
}

/// The part of a record of `n` views whose standard error in `errors` is
/// not below its pooled leftover in `floors` (the common part for the
/// exposure offset, the chromatic part for the channel offsets), the one
/// furthest above it as the ratio of the two, a leftover of 0 counting as
/// furthest and the exposure offset first of two as far; `None` where both
/// are below, and the record is determined. With a leftover of exactly zero
/// nothing is below it; two views that agree exactly then determine that
/// part.
pub(super) fn record_refusal(
    errors: ImageRecordStandardErrors,
    floors: [f32; 2],
    n: usize,
) -> Option<ImageRecordPart> {
    let errors = errors.to_array();
    let kept = |k: usize| errors[k] < floors[k] || (n >= 2 && errors[k] == 0.0 && floors[k] == 0.0);
    let above = |k: usize| {
        if floors[k] > 0.0 {
            errors[k] / floors[k]
        } else {
            f32::INFINITY
        }
    };
    let part = |k: usize| {
        [
            ImageRecordPart::ExposureOffset,
            ImageRecordPart::ChannelOffsets,
        ][k]
    };
    match (kept(0), kept(1)) {
        (true, true) => None,
        (false, true) => Some(part(0)),
        (true, false) => Some(part(1)),
        (false, false) => Some(part(usize::from(above(1) > above(0)))),
    }
}

/// Per view of one point, its own error in each channel, in stops, from the
/// views' `gains` against the median of the point's other views: values whose
/// variance is that of one view's error whatever the number of views. `NaN`
/// where the view has no gain, or no other view has one.
///
/// With `e_j` the views' errors and `b` the point's own term, common to its
/// `n` views, a gain is `y_j = e_j − median of the other e_k + b`. `b` is the
/// mean of the middle values of the `y_j`, two for an even `n` and three for
/// an odd one: with `L ≤ M ≤ U` the three middle errors of an odd count, the
/// middle gains are `L − (M + U)/2`, `M − (L + U)/2` and `U − (L + M)/2` plus
/// `b`, and with `L ≤ U` the two of an even count they are `L − U` and
/// `U − L` plus `b`. Less `b`, each gain is a view's error less a median of
/// `n − 1` independent ones, whose variance is `1 + v(n − 1)` times one
/// view's ([`median_variance`]), so each is divided by the root of that. The
/// median of the gains instead is `b` for an even `n` alone; for an odd one
/// it is the gain of the middle view, whose residual is then zero.
pub(super) fn own_errors(gains: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let mut errors = vec![[f32::NAN; 3]; gains.len()];
    let mut sorted = Vec::with_capacity(gains.len());
    for c in 0..3 {
        sorted.clear();
        sorted.extend(gains.iter().map(|y| y[c]).filter(|y| y.is_finite()));
        let n = sorted.len();
        if n < 2 {
            continue;
        }
        sorted.sort_by(f32::total_cmp);
        let half = n / 2;
        let middle = &sorted[half - 1..=half + n % 2];
        let term = middle.iter().sum::<f32>() / middle.len() as f32;
        let scale = (1.0 + median_variance(n - 1)).sqrt();
        for (error, y) in errors.iter_mut().zip(gains) {
            if y[c].is_finite() {
                error[c] = (y[c] - term) / scale;
            }
        }
    }
    errors
}

/// The held-out leftover's three statistics.
struct Leftover {
    per_channel: [f32; 3],
    common: f32,
    chromatic: f32,
}

/// The robust standard deviation of `residuals` per channel, of each view's
/// mean over the channels, and of each channel's difference from that mean,
/// over the views with a gain in every channel.
fn leftover(residuals: &Residuals) -> Leftover {
    let rows = || {
        residuals
            .iter()
            .flatten()
            .filter(|row| row.iter().all(|r| r.is_finite()))
            .map(|row| row.map(f64::from))
    };
    let sd = |mut values: Vec<f64>| robust_sd(&mut values) as f32;
    let mean = |row: [f64; 3]| (row[0] + row[1] + row[2]) / 3.0;
    Leftover {
        per_channel: [0, 1, 2].map(|c| sd(rows().map(|row| row[c]).collect())),
        common: sd(rows().map(mean).collect()),
        chromatic: sd(rows().flat_map(|row| row.map(|r| r - mean(row))).collect()),
    }
}

/// What every fit of one calibration shares.
#[derive(Clone, Copy)]
struct Fitter<'a, 'p> {
    points: &'a [PointTiles],
    sets: &'a [u32],
    image_count: usize,
    /// Per camera, its covered radius.
    covered_radii: &'a [f32],
    /// Per camera, its covered level.
    covered_levels: &'a [f32],
    options: &'a ColourCalibrationOptions,
    progress: &'a Progress<'p>,
    hold: TrimHold,
    /// One more for each fit run.
    fits_run: &'a AtomicUsize,
}

impl Fitter<'_, '_> {
    /// `y` of every view of the points `of`, read through `model` and,
    /// where `coefficients` is not empty, the view-direction coefficients it
    /// holds for the point of the reconstruction, with what
    /// `reads` asks for beside it, in parallel across points. Each gain is
    /// trimmed afresh, or, with `held`, fitted on the texels `held` holds for
    /// its point, one entry per entry of `of`. The result is in the order of
    /// `of`.
    fn read(
        &self,
        model: &ColourModel,
        coefficients: &[Vector3<f64>],
        of: &[usize],
        reads: PointReads,
        held: Option<&[Vec<bool>]>,
    ) -> Result<Vec<PointReading>, Cancelled> {
        let tables = ResponseTables::of(model);
        let readings: Vec<PointReading> = of
            .par_iter()
            .enumerate()
            .map_init(GainScratch::default, |scratch, (i, &p)| {
                if self.progress.is_cancelled() {
                    return PointReading::default();
                }
                let texels = match held {
                    Some(held) => GainTexels::Held(&held[i]),
                    None => GainTexels::Trimmed(self.options.trim_share),
                };
                let point = &self.points[p];
                let stops = point.direction_stops(coefficients.get(point.point as usize));
                let stops = stops.as_deref();
                read_point(point, model, &tables, stops, texels, reads, scratch)
            })
            .collect();
        self.progress.check_cancel()?;
        Ok(readings)
    }

    /// Fit a model with `terms` on the points `on`, in rounds. Returns the
    /// recentred model and the rounds run. An image none of the points `on`
    /// observes is not fitted, whatever `terms` says: it keeps the identity
    /// record and counts in no recentring mean, so a half fit gives an image
    /// its half does not see exactly the identity, not the identity moved
    /// by the recentring of the others.
    ///
    /// A camera whose response `terms` fits starts at a coefficient of `0`
    /// and takes an increment a round, like every other term. A round whose
    /// increment would leave the curve not strictly increasing ends on the
    /// largest coefficient toward it that keeps it increasing, so every
    /// model a fit reads through, and the one it returns, has an inverse.
    ///
    /// With `prior`, three view-direction coefficients per point are fitted
    /// in the same system, drawn toward zero by its shrinkage. Only the
    /// points it says have a term keep them: their gains are read with the
    /// term divided out, and the others' are not. The coefficients of the
    /// others say how their views' errors go together: a patch seen from
    /// two or three sides looks as different from each as one seen from
    /// twenty, and rows weighed as if only the reading's error were in them
    /// would move the records by it. A view by an image the fit does not fit
    /// has no row in such a fit: it is read through the identity record, and
    /// what its brightness is off by is its photograph's and not the point's.
    ///
    /// With `start`, a fit with the same terms, the fit starts from its
    /// model instead of the identity: each fitted image's record, each
    /// fitted camera's vignetting and response coefficient, recentred over
    /// the images the fit fits, and its points' view-direction coefficients.
    ///
    /// Under [`TrimHold::AfterFreeRounds`], the rounds after
    /// [`TRIM_FREE_ROUNDS`] read each gain over the texels the last of those
    /// rounds trimmed it to. The fit ends on the first round that changes
    /// nothing by the tolerance, and is then converged, or after
    /// `max_rounds`. A fit that holds a response and starts from the
    /// identity does not end on its first round: through the identity model
    /// every view of a point by one camera has the same response regressor,
    /// so that round cannot move the camera's coefficient, and a first round
    /// that changes nothing by the tolerance says nothing of the response.
    fn fit(
        &self,
        terms: FitTerms<'_>,
        prior: Option<&DirectionPrior>,
        on: &[usize],
        start: Option<&Fitted>,
    ) -> Result<Fitted, Cancelled> {
        self.fits_run
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut observed = vec![false; self.image_count];
        for view in on.iter().flat_map(|&p| &self.points[p].views) {
            observed[view.image as usize] = true;
        }
        for (observed, &fitted) in observed.iter_mut().zip(terms.images) {
            *observed &= fitted;
        }
        let terms = FitTerms {
            images: &observed,
            vignetting: terms.vignetting,
            response: terms.response,
        };
        let fits_response = terms.response.iter().any(|&fitted| fitted);
        let mut images = vec![ImageColourRecord::IDENTITY; self.image_count];
        for (record, &fitted) in images.iter_mut().zip(terms.images) {
            record.calibrated = fitted;
        }
        let mut model = ColourModel {
            images,
            vignetting: (self.covered_radii.iter())
                .map(|&covered_radius| CameraVignetting {
                    coefficients_rgb: [[0.0; 3]; 3],
                    covered_radius,
                })
                .collect(),
            response: (self.covered_levels.iter().zip(terms.response))
                .map(|(&covered_level, &calibrated)| CameraResponse {
                    coefficient: 0.0,
                    covered_level,
                    calibrated,
                })
                .collect(),
        };
        let mut coefficients = match (prior, start) {
            (Some(prior), Some(start)) if !start.coefficients.is_empty() => {
                debug_assert_eq!(start.coefficients.len(), prior.has_term.len());
                start.coefficients.clone()
            }
            (Some(prior), _) => vec![Vector3::zeros(); prior.has_term.len()],
            (None, _) => Vec::new(),
        };
        if let Some(Fitted { model: start, .. }) = start {
            for ((record, from), &fitted) in (model.images.iter_mut())
                .zip(&start.images)
                .zip(terms.images)
            {
                if fitted {
                    *record = ImageColourRecord {
                        calibrated: true,
                        ..*from
                    };
                }
            }
            for ((vignetting, from), &fitted) in (model.vignetting.iter_mut())
                .zip(&start.vignetting)
                .zip(terms.vignetting)
            {
                if fitted {
                    vignetting.coefficients_rgb = from.coefficients_rgb;
                }
            }
            for ((response, from), &fitted) in (model.response.iter_mut())
                .zip(&start.response)
                .zip(terms.response)
            {
                if fitted {
                    response.coefficient = from.coefficient;
                }
            }
            model
                .recentre(self.sets)
                .expect("the sets hold one entry per image");
        }
        let mut not_increasing = vec![false; model.response.len()];
        let mut rounds = 0;
        let mut converged = false;
        // Per point of `on`, the texels each gain is held to, once recorded.
        let mut held: Option<Vec<Vec<bool>>> = None;
        while rounds < self.options.max_rounds {
            rounds += 1;
            let record = self.hold == TrimHold::AfterFreeRounds && rounds == TRIM_FREE_ROUNDS;
            let reads = PointReads {
                regressors: fits_response,
                levels: false,
                kept: record,
            };
            let mut readings = self.read(&model, &coefficients, on, reads, held.as_deref())?;
            if record {
                held = Some(
                    (readings.iter_mut())
                        .map(|reading| std::mem::take(&mut reading.kept))
                        .collect(),
                );
            }
            let mut rows = Vec::new();
            let mut groups = Vec::with_capacity(on.len());
            // Per row, the direction of its view.
            let mut directions = Vec::new();
            for (&p, reading) in on.iter().zip(&readings) {
                let gains = &reading.gains;
                let start = rows.len();
                let usable = |y: &[f32; 3]| y.iter().all(|y| y.is_finite());
                // A view's `y` is read against the others, not against the
                // surface, so it overstates the view's own offset: against
                // the mean of `n - 1` others by `n / (n - 1)`. Scaled back,
                // one fit removes an offset where the unscaled `y` would
                // leave `-1 / (n - 1)` of it for the next round. Where the
                // point's views have different texels the same factor takes
                // an offset in full on average over the views
                // (`specs/core/reconstruction/colour-model.md` § "The fit").
                let n = gains.iter().filter(|y| usable(y)).count() as f64;
                let scale = if n > 1.0 { (n - 1.0) / n } else { 1.0 };
                let point = &self.points[p];
                let term = prior
                    .filter(|prior| prior.has_term[point.point as usize])
                    .map(|_| coefficients[point.point as usize]);
                for (v, (view, y)) in point.views.iter().zip(gains).enumerate() {
                    if prior.is_some() && !terms.images[view.image as usize] {
                        continue;
                    }
                    if usable(y) {
                        // The fit gives the whole term, so what the term so
                        // far says of the view is part of its `y`.
                        let direction =
                            (point.directions.as_ref()).map_or(Vector3::zeros(), |d| d.of_views[v]);
                        let said = term.map_or(0.0, |b| b.dot(&direction));
                        directions.push(direction);
                        rows.push(FitRow {
                            image: view.image,
                            camera: view.camera,
                            radius_powers: view
                                .held_radius_powers(&model.vignetting[view.camera as usize])
                                .map(f64::from),
                            response: reading
                                .regressors
                                .get(v)
                                .map_or([0.0; 3], |regressor| regressor.map(f64::from)),
                            y: y.map(|y| scale * f64::from(y) + said),
                        });
                    }
                }
                groups.push(start..rows.len());
            }
            let term_rows = prior.map(|prior| TermRows {
                directions: &directions,
                shrinkage: prior.shrinkage,
            });
            let increment = fit_increment(&rows, &groups, terms, term_rows, self.progress)?;
            let before = model.clone();
            for (record, u) in model.images.iter_mut().zip(&increment.image_log2_gains) {
                let mean = (u[0] + u[1] + u[2]) / 3.0;
                record.exposure_offset += mean as f32;
                for (c, u) in record.channel_offsets.iter_mut().zip(u) {
                    *c += (u - mean) as f32;
                }
            }
            for (camera, added) in model.vignetting.iter_mut().zip(&increment.vignetting) {
                for (channel, added) in camera.coefficients_rgb.iter_mut().zip(added) {
                    for (a, added) in channel.iter_mut().zip(added) {
                        *a += *added as f32;
                    }
                }
            }
            for (camera, response) in model.response.iter_mut().enumerate() {
                not_increasing[camera] = false;
                if !terms.response[camera] {
                    continue;
                }
                let from = response.coefficient;
                response.coefficient = (f64::from(from) + increment.response[camera]) as f32;
                if !response.is_increasing() {
                    not_increasing[camera] = true;
                    response.coefficient = last_increasing(*response, from);
                }
            }
            model
                .recentre(self.sets)
                .expect("the sets hold one entry per image");
            // The largest change of what a term says of a view against the
            // point's other views: a change of its mean over them is one of
            // the point's level.
            let mut term_change = 0.0_f32;
            for (&p, now) in on.iter().zip(&increment.coefficients) {
                let point = &self.points[p];
                if !prior.is_some_and(|prior| prior.has_term[point.point as usize]) {
                    continue;
                }
                let held = &mut coefficients[point.point as usize];
                let change = now - *held;
                *held = *now;
                if let Some(directions) = &point.directions {
                    let said: Vec<f64> = (directions.of_views.iter())
                        .map(|d| change.dot(d))
                        .collect();
                    let mean = said.iter().sum::<f64>() / said.len().max(1) as f64;
                    let largest = said.iter().fold(0.0_f64, |m, s| m.max((s - mean).abs()));
                    term_change = term_change.max(largest as f32);
                }
            }
            let response_unread = fits_response && start.is_none() && rounds == 1;
            let change = largest_change(&before, &model).max(term_change);
            if change < self.options.tolerance_stops && !response_unread {
                converged = true;
                break;
            }
        }
        Ok(Fitted {
            model,
            coefficients,
            rounds,
            converged,
            not_increasing,
        })
    }

    /// The residuals of the points `of` read through `model`, in stops and,
    /// with `levels`, in stored levels, written into their places of
    /// `into`, which holds one entry per point.
    fn residuals_through(
        &self,
        model: &ColourModel,
        of: &[usize],
        levels: bool,
        into: &mut HeldOut,
    ) -> Result<(), Cancelled> {
        let reads = PointReads {
            regressors: false,
            levels,
            kept: false,
        };
        let readings = self.read(model, &[], of, reads, None)?;
        // What the figures of the view-direction terms are read from.
        let tables = ResponseTables::of(model);
        let light: Vec<Vec<Option<GainReading>>> = (of.par_iter())
            .map(|&p| match self.progress.is_cancelled() || !levels {
                true => Vec::new(),
                false => self.points[p].light_gains(model, &tables),
            })
            .collect();
        self.progress.check_cancel()?;
        for (&p, light) in of.iter().zip(light) {
            into.light_gains[p] = light;
        }
        let mut column = Vec::new();
        // Each view's value less the median of the point's views, per
        // channel, over the views that have a value there.
        let mut centre = |rows: &mut Vec<[f32; 3]>| {
            for c in 0..3 {
                column.clear();
                column.extend(rows.iter().map(|row| row[c]).filter(|y| y.is_finite()));
                let centre = median_in_place(&mut column);
                for row in rows.iter_mut() {
                    row[c] -= centre;
                }
            }
        };
        for (&p, mut reading) in of.iter().zip(readings) {
            into.own_errors[p] = own_errors(&reading.gains);
            centre(&mut reading.gains);
            centre(&mut reading.levels);
            into.stops[p] = reading.gains;
            into.levels[p] = reading.levels;
        }
        Ok(())
    }

    /// The held-out residuals of every point under `terms`: the points are
    /// split in two halves ([`in_first_half`]), a model is fitted on each
    /// half and the other half is read through it.
    ///
    /// Each half fit holds the view-direction terms of its own points, under
    /// `prior`. The other half is read through its model alone, with no term
    /// divided out: a half fit says nothing of the terms of points it did
    /// not see. With `start`, a pair with the same model terms, each half fit
    /// starts from the pair's.
    fn held_out(
        &self,
        terms: FitTerms<'_>,
        prior: Option<&DirectionPrior>,
        start: Option<&HeldOut>,
    ) -> Result<HeldOut, Cancelled> {
        let half = |first: bool| -> Vec<usize> {
            (0..self.points.len())
                .filter(|&p| in_first_half(self.points[p].point) == first)
                .collect()
        };
        let (one, other) = (half(true), half(false));
        let mut held_out = HeldOut::new(self.points.len());
        for (at, (train, test)) in [(&one, &other), (&other, &one)].into_iter().enumerate() {
            let from = start.and_then(|start| start.fits[at].as_ref());
            let fitted = self.fit(terms, prior, train, from)?;
            self.residuals_through(&fitted.model, test, true, &mut held_out)?;
            held_out.fits[at] = Some(fitted);
        }
        Ok(held_out)
    }
}

impl Fitter<'_, '_> {
    /// [`Self::held_out`] under `terms` with the view-direction terms
    /// settled: the figures read from the pair of half fits agree with what
    /// the pair was fitted under. `None` beside a pair without terms, where
    /// its figures give no point one.
    ///
    /// It starts from the shrinkage of `from`, or with no terms, and from
    /// `pair`, a pair already fitted under `terms` and that shrinkage. The
    /// figures are read from the pair, and the pair is fitted again under
    /// their shrinkage until that would change the shrinkage by no more than
    /// [`SHRINKAGE_TOLERANCE`], at most [`SHRINKAGE_ROUNDS`] times. Each time
    /// a step goes back on the one before, the steps from then on are half as
    /// long in the logarithm: the figures are medians, which can jump between
    /// two values where the shrinkage passes one, and the steps then close in
    /// on that one.
    fn held_out_settled(
        &self,
        terms: FitTerms<'_>,
        from: Option<&DirectionTerms>,
        pair: Option<&HeldOut>,
    ) -> Result<(HeldOut, Option<DirectionTerms>), Cancelled> {
        let has_term = points_with_term(self.points, terms.images);
        let mut prior = from.map(|from| DirectionPrior {
            has_term: has_term.clone(),
            shrinkage: from.prior.shrinkage,
        });
        let mut figures = from.map(|from| from.figures);
        let mut pair = match pair {
            Some(pair) => pair.clone(),
            None => self.held_out(terms, prior.as_ref(), None)?,
        };
        let (mut step, mut length) = (0.0_f64, 1.0_f64);
        let mut phase = None;
        for round in 0.. {
            let read = TermFigures::read(
                &pair.views(self.points, terms.images, &has_term),
                figures.as_ref(),
                self.progress,
            )?;
            let Some(read) = read else {
                let pair = match prior {
                    None => pair,
                    Some(_) => self.held_out(terms, None, None)?,
                };
                return Ok((pair, None));
            };
            let shrinkage = match prior {
                None => read.shrinkage(),
                Some(held) => {
                    let wanted = (read.shrinkage() / held.shrinkage).ln();
                    if wanted * step < 0.0 {
                        length *= 0.5;
                    }
                    step = wanted;
                    let change = (length * wanted).exp();
                    if (change - 1.0).abs() <= SHRINKAGE_TOLERANCE || round >= SHRINKAGE_ROUNDS {
                        let direction = DirectionTerms {
                            prior: held,
                            figures: read,
                        };
                        return Ok((pair, Some(direction)));
                    }
                    held.shrinkage * change
                }
            };
            let next = DirectionPrior {
                has_term: has_term.clone(),
                shrinkage,
            };
            let phase = phase.get_or_insert_with(|| self.progress.phase("settle direction terms"));
            pair = self.held_out(terms, Some(&next), Some(&pair))?;
            phase.count(round as u64 + 1, None, "repeats");
            prior = Some(next);
            figures = Some(read);
        }
        unreachable!("the rounds end")
    }
}

/// The coefficient nearest `response`'s, between it and `from`, whose curve
/// is strictly increasing, given that `from`'s is and `response`'s is not:
/// found by halving the interval, to a 65,536th of it.
fn last_increasing(response: CameraResponse, from: f32) -> f32 {
    let (mut inside, mut outside) = (from, response.coefficient);
    for _ in 0..16 {
        let middle = 0.5 * (inside + outside);
        let increasing = CameraResponse {
            coefficient: middle,
            ..response
        }
        .is_increasing();
        if increasing {
            inside = middle;
        } else {
            outside = middle;
        }
    }
    inside
}

/// Which half of the held-out split point `point` is in: one bit of a hash
/// of its index ([`splitmix64`]), so the split is the same on every run and
/// follows no pattern in the order of the points, as a split by the parity
/// of the index would where neighbouring indexes alternate between two
/// parts of a scene.
pub(super) fn in_first_half(point: u32) -> bool {
    let mut state = u64::from(point);
    splitmix64(&mut state) & 1 == 0
}

/// The largest absolute difference between two models of one size, in
/// stops: over the images' exposure and channel offsets, over the cameras'
/// vignetting values at half the corner radius and at the corner, and over
/// the cameras' response values at their covered levels.
fn largest_change(a: &ColourModel, b: &ColourModel) -> f32 {
    let images = a.images.iter().zip(&b.images).flat_map(|(a, b)| {
        std::iter::once(a.exposure_offset - b.exposure_offset).chain(
            a.channel_offsets
                .iter()
                .zip(b.channel_offsets)
                .map(|(a, b)| a - b),
        )
    });
    let cameras = a.vignetting.iter().zip(&b.vignetting).flat_map(|(a, b)| {
        [0.5_f32, 1.0].into_iter().flat_map(move |radius| {
            let (a, b) = (a.log2_gains(radius), b.log2_gains(radius));
            [0, 1, 2].map(|c| a[c] - b[c])
        })
    });
    let responses = a
        .response
        .iter()
        .zip(&b.response)
        .map(|(a, b)| a.log2_gain(a.covered_level) - b.log2_gain(b.covered_level));
    images
        .chain(cameras)
        .chain(responses)
        .fold(0.0, |m, d| m.max(d.abs()))
}
