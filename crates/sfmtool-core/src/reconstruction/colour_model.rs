// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour model of a reconstruction: per image an exposure offset and
//! three channel offsets, per camera a radial vignetting curve per channel
//! and a response, which says how the camera's tone curve differs from the
//! sRGB curve, all in stops, and the calibration that fits them from the
//! reconstruction's own tracks.
//!
//! Applying the model maps a photograph's stored 8-bit values into one colour
//! space common to the reconstruction's photographs, in linear light:
//!
//! ```text
//! L        = decode(S / 255)                      the sRGB decode
//! m        = max(S_R, S_G, S_B)                   the pixel's brightest stored value
//! log2 g   = Δt_i + c_i,ch + log2 v_k,ch(r(x)) + log2 w_k(m)
//! L_common = L / g
//! ```
//!
//! [`ColourModel`] holds the parameters, [`PhotographColourRecord`] applies
//! them to the samples of one image, [`tile_in_common_colour`] to a rendered
//! tile, [`calibrate_colour_model`] fits them, and
//! [`calibrate_uncalibrated_images`] fits the records of the images a model
//! holds as not calibrated against its other records, which it leaves as
//! they are. [`StoredColourModel`] is what a reconstruction holds and a
//! `.sfmr` file stores: the model, the standard error of each record and
//! what the last joint calibration measured.
//! [`SfmrReconstruction::calibrate_colour_model`](crate::SfmrReconstruction::calibrate_colour_model),
//! [`SfmrReconstruction::calibrate_uncalibrated_images`](crate::SfmrReconstruction::calibrate_uncalibrated_images)
//! and
//! [`SfmrReconstruction::drop_colour_model`](crate::SfmrReconstruction::drop_colour_model)
//! are the operations that change what a reconstruction holds. No reading uses the model:
//! every score and mask in the crate is computed on the tiles as rendered.
//! `specs/core/reconstruction/colour-model.md` specifies all of it.
//!
//! ## Precision
//!
//! The parameters are `f32`, in stops. The calibration's held-out leftover,
//! what the values are judged against, is 0.06 stops or more in every
//! channel of the four checked-in datasets, and 0.04 stops or more in each
//! of its common and chromatic parts, which the images are
//! judged against, and an `f32` near 1 resolves `1.2e-7`. Applying the
//! model is `f32` arithmetic too: its input is an 8-bit sample, and the
//! decode, one power of two and one multiplication each round by about
//! `6e-8` of the value, under 1/60,000 of a grey level after re-encoding.
//! [`srgb_encode`] of [`srgb_decode`] gives each of the 256 stored values
//! back to within 0.01, so it rounds to the value it started from, which a
//! test checks.

use std::cmp::Ordering::Greater;
use std::sync::LazyLock;

use ndarray::Array3;

use crate::patch::reference_view::ViewTile;

mod calibrate;
mod calibrate_images;
mod direction_prior;
mod fit;
mod gains;
mod operations;
mod significance;
mod stored;
#[cfg(test)]
mod tests;

pub(in crate::reconstruction) use calibrate::read_photographs;
pub use calibrate::{
    calibrate_colour_model, calibrate_colour_model_at_views, ColourCalibration,
    ColourCalibrationError, ColourCalibrationOptions, ColourCalibrationState,
    UncalibratedResponseReason, VignettingNotKeptReason, COVERED_LEVEL_QUANTILE,
    COVERED_RADIUS_QUANTILE, RESPONSE_MIN_Z, VIGNETTING_MAX_P,
};
pub use calibrate_images::{
    calibrate_uncalibrated_images, calibrate_uncalibrated_images_at_views, ImageCalibrationOutcome,
    SettledColourCalibration, SettledViewDirectionTerms, UncalibratedImageCalibration,
    UncalibratedImageCalibrationOptions, UncalibratedImageReason,
};

pub use operations::{
    calibrate_colour_model_preconditions, calibrate_uncalibrated_images_preconditions,
    DroppedColourModel,
};
/// What the last joint calibration of a stored colour model measured, and
/// the settings it ran with, as a `.sfmr` file records them.
pub use sfmtool_sfmr_format::{
    ColourCalibrationRecord, ColourTestNullSource, ReadingSampler, StoredColourCalibrationOptions,
    StoredColourTest, StoredColourTestOptions, ViewDirectionTermFigures,
};
pub(crate) use stored::reading_sampler;
pub use stored::StoredColourModel;
#[cfg(test)]
pub(crate) use stored::{assert_colour_model_carried, with_test_colour_model};

/// How far the three channel offsets of one image may sum from zero, in
/// stops, before [`ColourModel::new`] refuses them: `f32` rounding of three
/// offsets of a few stops is under `1e-6`, so a sum past this is a caller's
/// offsets that were never centred. It is the tolerance the `.sfmr` format
/// checks a stored model against.
pub const CHANNEL_OFFSET_SUM_TOLERANCE: f32 =
    sfmtool_sfmr_format::COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE;

/// One image's part of the colour model: how much brighter the photograph is
/// than the common colour space, in stops (base-2 logarithms of a gain).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ImageColourRecord {
    /// `Δt`: the photograph's overall brightness, in stops.
    pub exposure_offset: f32,
    /// `c_R`, `c_G`, `c_B`: the photograph's colour balance as a gain per
    /// channel, in stops, summing to zero so they hold no exposure.
    pub channel_offsets: [f32; 3],
    /// Whether a calibration fitted this record. An image that is not
    /// calibrated holds the identity record: [`ColourModel::new`] refuses
    /// any other record on one.
    pub calibrated: bool,
}

impl ImageColourRecord {
    /// The record that changes nothing, not calibrated.
    pub const IDENTITY: Self = Self {
        exposure_offset: 0.0,
        channel_offsets: [0.0; 3],
        calibrated: false,
    };

    /// `Δt + c_ch` for each channel: the base-2 logarithm of the image's
    /// gain, before its camera's vignetting.
    pub fn log2_gains(&self) -> [f32; 3] {
        self.channel_offsets.map(|c| self.exposure_offset + c)
    }
}

/// One of the two parts of an image's colour record a standard error is
/// read for ([`ImageRecordStandardErrors`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, sfmtool_params::Values)]
pub enum ImageRecordPart {
    /// The exposure offset `Δt`, judged against the held-out leftover
    /// common to the channels.
    ExposureOffset,
    /// The channel offsets `c_ch`, judged against the chromatic held-out
    /// leftover.
    ChannelOffsets,
}

impl ImageRecordPart {
    /// The part's name in a report: `exposure_offset` or `channel_offsets`.
    pub fn name(self) -> &'static str {
        match self {
            Self::ExposureOffset => "exposure_offset",
            Self::ChannelOffsets => "channel_offsets",
        }
    }
}

/// The standard error of one image's colour record, in stops, in the two
/// parts the record holds: its exposure offset `Δt`, which moves the three
/// channels together, and its channel offsets `c_ch`, which sum to zero.
///
/// The error of the record's log gain `Δt + c_ch` in the three channels then
/// has the covariance `σ_t² 11ᵀ + (3/2) σ_c² P`, with `P = I − 11ᵀ/3`: each
/// channel's variance is `σ_t² + σ_c²`, and the error of the channel offsets
/// is independent of that of the exposure offset. A quantity that moves by
/// `Σ_ch v_ch e_ch` for an error `e_ch` in each channel's log gain moves with
/// the variance `σ_t² (Σ v)² + (3/2) σ_c² (Σ v² − (Σ v)²/3)`.
#[derive(Debug, Clone, Copy, PartialEq, sfmtool_params::Values)]
pub struct ImageRecordStandardErrors {
    /// `σ_t`: the standard error of the exposure offset.
    #[value(unit = "stops")]
    pub exposure_offset_stops: f32,
    /// `σ_c`: the standard error of each channel offset, the same for the
    /// three.
    #[value(unit = "stops")]
    pub channel_offset_stops: f32,
}

impl ImageRecordStandardErrors {
    /// The standard errors of a record that is not known.
    pub const NAN: Self = Self {
        exposure_offset_stops: f32::NAN,
        channel_offset_stops: f32::NAN,
    };

    /// The standard errors of a record no view determines.
    pub const INFINITY: Self = Self {
        exposure_offset_stops: f32::INFINITY,
        channel_offset_stops: f32::INFINITY,
    };

    /// The two standard errors, the exposure offset's first.
    pub fn to_array(self) -> [f32; 2] {
        [self.exposure_offset_stops, self.channel_offset_stops]
    }
}

/// One camera's vignetting: per channel, the coefficients `α_1`, `α_2`,
/// `α_3` of `log2 v(r) = α_1 ρ² + α_2 ρ⁴ + α_3 ρ⁶` with
/// `ρ = min(r, covered_radius)`, where `r` is the distance from the image
/// centre divided by the centre-to-corner distance. `v(0)` is `1` by the
/// curve's form, so the curve holds no exposure.
///
/// Past the covered radius the curve is held at its value there: a
/// polynomial fitted to observations says nothing beyond them, and left to
/// run on it can reach stops of gain at a corner no observation is near.
/// The default has zero coefficients and a covered radius of `0`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CameraVignetting {
    /// `[channel][power]`: for each of R, G and B, `α_1`, `α_2`, `α_3`.
    pub coefficients_rgb: [[f32; 3]; 3],
    /// The largest normalised radius the curve was fitted on data for; at
    /// every larger radius the curve keeps its value at this one. `0` for a
    /// camera with no data, which holds the curve at its centre value, `1`,
    /// so such a camera has no vignetting whatever its coefficients. A
    /// calibration sets it to the [`COVERED_RADIUS_QUANTILE`] quantile of
    /// the radii of the camera's used views. Finite and not negative; a
    /// corner is at `1`.
    pub covered_radius: f32,
}

impl CameraVignetting {
    /// `log2 v(r)` for each channel at normalised radius `radius`, held at
    /// its value at [`Self::covered_radius`] for every radius past it.
    pub fn log2_gains(&self, radius: f32) -> [f32; 3] {
        let held = radius.min(self.covered_radius);
        let r2 = held * held;
        self.coefficients_rgb
            .map(|[a1, a2, a3]| r2 * (a1 + r2 * (a2 + r2 * a3)))
    }

    /// Whether the curve is `1` at every radius, so the camera has no
    /// vignetting: every coefficient is zero, or the covered radius is `0`.
    pub fn is_zero(&self) -> bool {
        self.covered_radius == 0.0 || self.coefficients_rgb.iter().flatten().all(|&a| a == 0.0)
    }
}

/// The stored value at and below which every camera's response is the sRGB
/// decode: [`CameraResponse::log2_gain`] is `0` for a pixel whose brightest
/// stored value is at most this. A constant of the model, the same for every
/// camera, and the `.sfmr` format's.
pub const RESPONSE_START_LEVEL: f32 = sfmtool_sfmr_format::COLOUR_RESPONSE_START_LEVEL;

/// One camera's response: how its tone curve differs from the sRGB curve the
/// decode assumes, as a gain on the decoded light that depends on the
/// pixel's brightest stored value `m` and is the same for the pixel's three
/// channels:
///
/// ```text
/// q           = max(min(m, covered_level) − 128, 0) / 127
/// log2 w(m)   = coefficient · q²
/// ```
///
/// `log2 w(m)` is how many stops brighter the sRGB decode of the pixel is
/// than the light the camera recorded, so a camera that compresses its
/// highlights has a negative coefficient. The curve is the sRGB decode at
/// and below [`RESPONSE_START_LEVEL`], and above the covered level it keeps
/// its value there, as a vignetting curve does past its covered radius. The
/// default is the identity: a coefficient of `0`, a covered level of `0`,
/// not calibrated.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CameraResponse {
    /// `β`: `log2 w` at stored value 255, were the curve to run that far, in
    /// stops. Finite, and such that the curve is strictly increasing
    /// ([`Self::is_increasing`]).
    pub coefficient: f32,
    /// The largest brightest-channel value the curve was fitted on data
    /// for, on the stored scale: finite and in `0 ..= 255`. A calibration
    /// sets it to the [`COVERED_LEVEL_QUANTILE`] quantile of the brightest
    /// stored values of the camera's used texels, whether or not it keeps
    /// the response. `0` for a camera with no data.
    pub covered_level: f32,
    /// Whether a calibration fitted the coefficient. A response that is not
    /// calibrated has a coefficient of `0`: [`ColourModel::new`] refuses any
    /// other on one.
    pub calibrated: bool,
}

impl CameraResponse {
    /// `log2 w(m)` for a pixel whose brightest stored value is `brightest`,
    /// in stops, held at its value at [`Self::covered_level`] for every
    /// value past it.
    pub fn log2_gain(&self, brightest: f32) -> f32 {
        sfmtool_sfmr_format::colour_response_log2_gain(
            self.coefficient,
            self.covered_level,
            brightest,
        )
    }

    /// Whether the curve is the sRGB decode at every stored value: the
    /// coefficient is zero, or the covered level is at or below
    /// [`RESPONSE_START_LEVEL`].
    pub fn is_zero(&self) -> bool {
        self.coefficient == 0.0 || self.covered_level <= RESPONSE_START_LEVEL
    }

    /// Whether the light the camera stores as `m` in a pixel's brightest
    /// channel, `decode(m / 255) / w(m)`, is finite and strictly increasing
    /// over the stored scale `0 ..= 255`, between whole values as well as at
    /// them, so that the curve can be inverted ([`ResponseCurve::encode`]).
    /// It is for any coefficient of `0` or below that keeps the light
    /// finite, and for a positive one under the bound where the curve's
    /// slope at the covered level is zero, about `0.82` at a covered level
    /// of `255`. The `.sfmr` format's rule
    /// ([`sfmtool_sfmr_format::colour_response_is_increasing`]).
    pub fn is_increasing(&self) -> bool {
        sfmtool_sfmr_format::colour_response_is_increasing(self.coefficient, self.covered_level)
    }

    /// The light the camera recorded for a stored colour, per channel:
    /// `decode(S / 255) / w(m)` with `m` the largest of the three values.
    /// The curve alone, with no image's record.
    pub fn decode(&self, stored_rgb: [u8; 3]) -> [f32; 3] {
        if self.is_zero() {
            return stored_rgb.map(srgb_decode);
        }
        let brightest = stored_rgb[0].max(stored_rgb[1]).max(stored_rgb[2]);
        let factor = (-self.log2_gain(f32::from(brightest))).exp2();
        stored_rgb.map(|s| srgb_decode(s) * factor)
    }

    /// What the camera stores for a recorded light, the inverse of
    /// [`Self::decode`], on the stored scale as real numbers and not
    /// clamped: [`ResponseCurve::encode`] of [`Self::curve`]. It builds the
    /// curve's table on every call, so a caller with many colours makes the
    /// curve once.
    pub fn encode(&self, light_rgb: [f32; 3]) -> [f32; 3] {
        self.curve().encode(light_rgb)
    }

    /// The response with the table its inverse is read from, ready to apply
    /// to many colours.
    pub fn curve(&self) -> ResponseCurve {
        ResponseCurve::new(*self)
    }
}

/// A camera's response with the light it stores as each stored value, which
/// its inverse is read from. Made by [`CameraResponse::curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResponseCurve {
    response: CameraResponse,
    /// `Λ(m) = decode(m / 255) / w(m)` for `m` in `0 ..= 255`.
    light: [f32; 256],
    /// The covered level, no lower than [`RESPONSE_START_LEVEL`]: where the
    /// curve's own part ends.
    held_level: f32,
    /// `Λ` at [`Self::held_level`].
    held_light: f32,
    /// `w` at [`Self::held_level`], the gain of every brighter value.
    held_gain: f32,
}

impl ResponseCurve {
    fn new(response: CameraResponse) -> Self {
        let light = std::array::from_fn(|m| {
            sfmtool_sfmr_format::colour_response_light(
                response.coefficient,
                response.covered_level,
                m as f32,
            )
        });
        let held_level = response.covered_level.clamp(RESPONSE_START_LEVEL, 255.0);
        Self {
            response,
            light,
            held_level,
            held_light: sfmtool_sfmr_format::colour_response_light(
                response.coefficient,
                response.covered_level,
                held_level,
            ),
            held_gain: response.log2_gain(held_level).exp2(),
        }
    }

    /// The response the curve is of.
    pub fn response(&self) -> &CameraResponse {
        &self.response
    }

    /// The stored value at which the camera's brightest channel holds the
    /// light `light`, as a real number: the `m` with `Λ(m) = light`. It is
    /// the sRGB encode up to [`RESPONSE_START_LEVEL`], and above the covered
    /// level the sRGB encode of the light times the held gain, which runs on
    /// past `255` and is not clamped. Between the two it is read from the
    /// light of the whole stored values by linear interpolation. That is
    /// exact at a whole stored value, and between two it is off the curve by
    /// an amount that grows with the size of the coefficient: under a
    /// hundredth of a level for a coefficient down to about `-6`, and three
    /// hundredths at `-20`.
    pub fn brightest_stored(&self, light: f32) -> f32 {
        let start = RESPONSE_START_LEVEL as usize;
        if self.response.is_zero() || light.partial_cmp(&self.light[start]) != Some(Greater) {
            return srgb_encode(light);
        }
        if light >= self.held_light {
            return srgb_encode(light * self.held_gain);
        }
        self.level_between(light)
    }

    /// [`Self::brightest_stored`] held to the range the curve's own part
    /// covers, from [`RESPONSE_START_LEVEL`] to the covered level: the value
    /// [`CameraResponse::log2_gain`] depends on. It takes no power, which
    /// the calibration's inner loop needs. A response with a coefficient of
    /// `0` still covers its range: the calibration starts every fit there
    /// and needs the level its regressor is taken at.
    pub(crate) fn held_brightest_stored(&self, light: f32) -> f32 {
        let start = RESPONSE_START_LEVEL as usize;
        if light.partial_cmp(&self.light[start]) != Some(Greater) {
            RESPONSE_START_LEVEL
        } else if light >= self.held_light {
            self.held_level
        } else {
            self.level_between(light)
        }
    }

    /// The level for a light above that of [`RESPONSE_START_LEVEL`] and
    /// below that of the covered level.
    fn level_between(&self, light: f32) -> f32 {
        let start = RESPONSE_START_LEVEL as usize;
        // The whole stored values of the curve's own part, and the last of
        // them at or below `light`.
        let last = self.held_level.floor() as usize;
        let knots = &self.light[start..=last];
        let below = start + knots.partition_point(|&at| at <= light).max(1) - 1;
        let (level, at) = (below as f32, self.light[below]);
        let (next_level, next) = if below < last {
            (level + 1.0, self.light[below + 1])
        } else {
            (self.held_level, self.held_light)
        };
        if next > at {
            level + (next_level - level) * (light - at) / (next - at)
        } else {
            level
        }
    }

    /// What the camera stores for a recorded light, per channel, on the
    /// stored scale as real numbers: with `m` the stored value of the
    /// brightest channel ([`Self::brightest_stored`]),
    /// `255 · encode(light · w(m))`. It is the inverse of
    /// [`CameraResponse::decode`]: a stored colour decoded and encoded comes
    /// back within `0.01` of each value. A light brighter than the camera
    /// stores as `255` follows the held curve past `255` and is not
    /// clamped, as [`srgb_encode`] is not. An identity response gives
    /// [`srgb_encode`] of each channel exactly.
    pub fn encode(&self, light_rgb: [f32; 3]) -> [f32; 3] {
        if self.response.is_zero() {
            return light_rgb.map(srgb_encode);
        }
        let brightest = light_rgb[0].max(light_rgb[1]).max(light_rgb[2]);
        let gain = self
            .response
            .log2_gain(self.brightest_stored(brightest))
            .exp2();
        light_rgb.map(|light| srgb_encode(light * gain))
    }
}

/// Why a [`ColourModel`] was refused or could not be applied.
#[derive(Debug, Clone, PartialEq)]
pub enum ColourModelError {
    /// A parameter is not finite: `what` names it.
    NonFinite { what: String },
    /// Image `image`'s channel offsets sum to `sum` stops, further from zero
    /// than [`CHANNEL_OFFSET_SUM_TOLERANCE`].
    ChannelOffsetSum { image: usize, sum: f32 },
    /// Image `image` is not calibrated and its record is not the identity.
    /// An image has two states: not calibrated, with the identity record,
    /// or calibrated.
    UncalibratedRecord { image: usize },
    /// A model of `model_images` images and `model_cameras` cameras was
    /// given for a reconstruction of `images` images and `cameras` cameras.
    Counts {
        model_images: usize,
        model_cameras: usize,
        images: usize,
        cameras: usize,
    },
    /// The standard errors or the calibration record given with a model
    /// break a rule of the stored colour model; `why` says which.
    Stored { why: String },
    /// `image_connected_sets` has `sets` entries where the model has `images`
    /// images.
    ConnectedSets { sets: usize, images: usize },
    /// `counted` has `flags` entries where the model has `images` images.
    CountedImages { flags: usize, images: usize },
    /// [`ColourModel::rearranged`] was asked to put image `image` of the
    /// model at two places.
    ImageRepeated { image: usize },
    /// Image `image` is past the model's `images` images.
    ImageOutOfRange { image: usize, images: usize },
    /// Camera `camera` is past the model's `cameras` cameras.
    CameraOutOfRange { camera: usize, cameras: usize },
    /// Camera `camera`'s covered radius is `radius`, which is negative.
    CoveredRadius { camera: usize, radius: f32 },
    /// `responses` responses were given for `cameras` vignetting curves; a
    /// model holds one of each per camera.
    ResponseCount { responses: usize, cameras: usize },
    /// Camera `camera`'s covered level is `level`, which is not in
    /// `0 ..= 255`.
    CoveredLevel { camera: usize, level: f32 },
    /// Camera `camera`'s response is not calibrated and its coefficient is
    /// not zero. A response has two states: not calibrated, with a
    /// coefficient of `0`, or calibrated.
    UncalibratedResponse { camera: usize },
    /// Camera `camera`'s response is not strictly increasing: two stored
    /// values would stand for one light, so it has no inverse
    /// ([`CameraResponse::is_increasing`]).
    ResponseNotIncreasing { camera: usize },
    /// A photograph of `width` by `height` pixels has no centre-to-corner
    /// distance to measure a radius in.
    ImageSize { width: u32, height: u32 },
    /// `positions` sample positions were given for a tile of `samples`
    /// samples.
    SamplePositions { positions: usize, samples: usize },
    /// A tile's samples have the shape `shape`, which is not `(R, R, C)`
    /// with `C` at least 1, or its `valid` holds `valid` flags where the
    /// tile has `R × R` samples.
    TileShape { shape: [usize; 3], valid: usize },
    /// A tile in the common colour space has samples of the shape `shape`,
    /// whose third axis does not hold the three channels R, G and B.
    CommonTileShape { shape: [usize; 3] },
}

impl std::fmt::Display for ColourModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinite { what } => write!(f, "{what} is not a finite number"),
            Self::ChannelOffsetSum { image, sum } => write!(
                f,
                "the channel offsets of image {image} sum to {sum} stops; they must sum to 0 \
                 (within {CHANNEL_OFFSET_SUM_TOLERANCE})"
            ),
            Self::UncalibratedRecord { image } => write!(
                f,
                "image {image} is not calibrated and its record is not the identity; an image \
                 that is not calibrated has an exposure offset and channel offsets of 0"
            ),
            Self::Counts {
                model_images,
                model_cameras,
                images,
                cameras,
            } => write!(
                f,
                "the colour model holds {model_images} images and {model_cameras} cameras but \
                 the reconstruction has {images} images and {cameras} cameras"
            ),
            Self::Stored { why } => write!(f, "{why}"),
            Self::ConnectedSets { sets, images } => write!(
                f,
                "image_connected_sets has {sets} entries but the colour model has {images} images"
            ),
            Self::CountedImages { flags, images } => write!(
                f,
                "counted has {flags} entries but the colour model has {images} images"
            ),
            Self::ImageRepeated { image } => write!(
                f,
                "image {image} of the colour model was named for two places; \
                 one image has one record"
            ),
            Self::ImageOutOfRange { image, images } => write!(
                f,
                "image {image} is out of range for a colour model of {images} images"
            ),
            Self::CameraOutOfRange { camera, cameras } => write!(
                f,
                "camera {camera} is out of range for a colour model of {cameras} cameras"
            ),
            Self::CoveredRadius { camera, radius } => write!(
                f,
                "the covered radius of camera {camera} is {radius}; it must be 0 or more"
            ),
            Self::ResponseCount { responses, cameras } => write!(
                f,
                "{responses} responses were given for {cameras} cameras; a colour model holds \
                 one response per camera"
            ),
            Self::CoveredLevel { camera, level } => write!(
                f,
                "the covered level of camera {camera} is {level}; it must be from 0 to 255"
            ),
            Self::UncalibratedResponse { camera } => write!(
                f,
                "the response of camera {camera} is not calibrated and its coefficient is not \
                 0; a response that is not calibrated has a coefficient of 0"
            ),
            Self::ResponseNotIncreasing { camera } => write!(
                f,
                "the response of camera {camera} is not strictly increasing: two stored values \
                 would stand for one light"
            ),
            Self::ImageSize { width, height } => write!(
                f,
                "a photograph of {width} x {height} pixels has no radius to measure vignetting in"
            ),
            Self::SamplePositions { positions, samples } => write!(
                f,
                "{positions} sample positions were given for a tile of {samples} samples"
            ),
            Self::TileShape { shape, valid } => write!(
                f,
                "the tile's samples have the shape {shape:?} and it has {valid} valid flags; \
                 a tile is (R, R, C) samples with C at least 1 and R x R flags"
            ),
            Self::CommonTileShape { shape } => write!(
                f,
                "the tile in the common colour space has samples of the shape {shape:?}; \
                 its third axis must hold the three channels R, G and B"
            ),
        }
    }
}

impl std::error::Error for ColourModelError {}

/// The colour model of a reconstruction: one [`ImageColourRecord`] per image,
/// and one [`CameraVignetting`] and one [`CameraResponse`] per camera.
///
/// The fields are private so that every value holds finite parameters,
/// channel offsets that sum to zero, the identity record on every image
/// that is not calibrated, and on every camera a response that is strictly
/// increasing and has a zero coefficient where it is not calibrated:
/// [`Self::new`] checks a caller's, and [`Self::identity`] and the
/// calibration make their own.
#[derive(Debug, Clone, PartialEq)]
pub struct ColourModel {
    images: Vec<ImageColourRecord>,
    vignetting: Vec<CameraVignetting>,
    response: Vec<CameraResponse>,
}

impl ColourModel {
    /// The model that changes nothing: every image at
    /// [`ImageColourRecord::IDENTITY`] and every camera without vignetting
    /// and with the identity response ([`CameraResponse::default`]).
    pub fn identity(image_count: usize, camera_count: usize) -> Self {
        Self {
            images: vec![ImageColourRecord::IDENTITY; image_count],
            vignetting: vec![CameraVignetting::default(); camera_count],
            response: vec![CameraResponse::default(); camera_count],
        }
    }

    /// A model of a caller's parameters: `images` in image order, and
    /// `vignetting` and `response` in camera order, one of each per camera.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::NonFinite`] for a parameter that is not finite,
    /// [`ColourModelError::ChannelOffsetSum`] for an image whose channel
    /// offsets do not sum to zero,
    /// [`ColourModelError::UncalibratedRecord`] for an image that is not
    /// calibrated and holds a record other than the identity,
    /// [`ColourModelError::CoveredRadius`] for a negative covered radius,
    /// [`ColourModelError::ResponseCount`] where `response` does not hold
    /// one entry per entry of `vignetting`,
    /// [`ColourModelError::CoveredLevel`] for a covered level outside
    /// `0 ..= 255`, [`ColourModelError::UncalibratedResponse`] for a
    /// response that is not calibrated and has a coefficient other than
    /// zero, and [`ColourModelError::ResponseNotIncreasing`] for a response
    /// whose curve is not strictly increasing.
    pub fn new(
        images: Vec<ImageColourRecord>,
        vignetting: Vec<CameraVignetting>,
        response: Vec<CameraResponse>,
    ) -> Result<Self, ColourModelError> {
        for (image, record) in images.iter().enumerate() {
            if !record.exposure_offset.is_finite() {
                return Err(ColourModelError::NonFinite {
                    what: format!("the exposure offset of image {image}"),
                });
            }
            if record.channel_offsets.iter().any(|c| !c.is_finite()) {
                return Err(ColourModelError::NonFinite {
                    what: format!("a channel offset of image {image}"),
                });
            }
            let sum: f32 = record.channel_offsets.iter().sum();
            if sum.abs() > CHANNEL_OFFSET_SUM_TOLERANCE {
                return Err(ColourModelError::ChannelOffsetSum { image, sum });
            }
            if !record.calibrated
                && (record.exposure_offset != 0.0 || record.channel_offsets != [0.0; 3])
            {
                return Err(ColourModelError::UncalibratedRecord { image });
            }
        }
        for (camera, v) in vignetting.iter().enumerate() {
            if v.coefficients_rgb.iter().flatten().any(|a| !a.is_finite()) {
                return Err(ColourModelError::NonFinite {
                    what: format!("a vignetting coefficient of camera {camera}"),
                });
            }
            if !v.covered_radius.is_finite() {
                return Err(ColourModelError::NonFinite {
                    what: format!("the covered radius of camera {camera}"),
                });
            }
            if v.covered_radius < 0.0 {
                return Err(ColourModelError::CoveredRadius {
                    camera,
                    radius: v.covered_radius,
                });
            }
        }
        if response.len() != vignetting.len() {
            return Err(ColourModelError::ResponseCount {
                responses: response.len(),
                cameras: vignetting.len(),
            });
        }
        for (camera, r) in response.iter().enumerate() {
            if !r.coefficient.is_finite() {
                return Err(ColourModelError::NonFinite {
                    what: format!("the response coefficient of camera {camera}"),
                });
            }
            if !r.covered_level.is_finite() {
                return Err(ColourModelError::NonFinite {
                    what: format!("the covered level of camera {camera}"),
                });
            }
            if !(0.0..=255.0).contains(&r.covered_level) {
                return Err(ColourModelError::CoveredLevel {
                    camera,
                    level: r.covered_level,
                });
            }
            if !r.calibrated && r.coefficient != 0.0 {
                return Err(ColourModelError::UncalibratedResponse { camera });
            }
            if !r.is_increasing() {
                return Err(ColourModelError::ResponseNotIncreasing { camera });
            }
        }
        Ok(Self {
            images,
            vignetting,
            response,
        })
    }

    /// The per-image records, in image order.
    pub fn images(&self) -> &[ImageColourRecord] {
        &self.images
    }

    /// The per-camera vignetting, in camera order.
    pub fn vignetting(&self) -> &[CameraVignetting] {
        &self.vignetting
    }

    /// The per-camera responses, in camera order.
    pub fn response(&self) -> &[CameraResponse] {
        &self.response
    }

    /// Whether applying the model changes no value: every exposure offset
    /// and channel offset is zero, no camera has vignetting
    /// ([`CameraVignetting::is_zero`]) and every camera's response is the
    /// sRGB decode ([`CameraResponse::is_zero`]).
    pub fn is_identity(&self) -> bool {
        self.images
            .iter()
            .all(|r| r.exposure_offset == 0.0 && r.channel_offsets == [0.0; 3])
            && self.vignetting.iter().all(CameraVignetting::is_zero)
            && self.response.iter().all(CameraResponse::is_zero)
    }

    /// Fix the model's gauge by recentring: over the calibrated images of
    /// each connected set, make the mean exposure offset zero and the mean
    /// channel offset zero in each channel, after moving the mean of each
    /// image's three channel offsets into its exposure offset so that they
    /// sum to zero.
    ///
    /// `image_connected_sets[i]` names the connected set of image `i`; any
    /// numbering does. Adding one constant to the exposure offsets of a set,
    /// or to one channel's offsets, changes no comparison between its
    /// photographs, so the recentred model corrects every pair of
    /// photographs of a set exactly as the model before it did. An image that
    /// is not calibrated is left as it is and counts in no mean.
    ///
    /// Recentring moves every calibrated record, so everything computed
    /// through the records before it is computed through other records
    /// after it. A joint calibration recentres its own result;
    /// [`calibrate_uncalibrated_images`] does not recentre, so that the
    /// records it was given stay as they are.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::ConnectedSets`] where `image_connected_sets` does
    /// not hold one entry per image.
    pub fn recentre(&mut self, image_connected_sets: &[u32]) -> Result<(), ColourModelError> {
        let means = self.set_means(image_connected_sets, |_| true)?;
        for (record, set) in self.images.iter_mut().zip(image_connected_sets) {
            if !record.calibrated {
                continue;
            }
            // The means were taken with each image's own channel mean moved
            // into its exposure, so move it here too.
            let own = (record
                .channel_offsets
                .iter()
                .map(|&c| f64::from(c))
                .sum::<f64>()
                / 3.0) as f32;
            let [exposure, channels @ ..] = means[set];
            record.exposure_offset += own - exposure as f32;
            for (c, mean) in record.channel_offsets.iter_mut().zip(channels) {
                *c -= own + mean as f32;
            }
        }
        Ok(())
    }

    /// How far the model is from recentred: the largest absolute value, over
    /// the connected sets, of the mean exposure offset and the mean channel
    /// offset of each channel of its calibrated images, and over the
    /// calibrated images of the sum of each one's channel offsets, in stops.
    /// `0` for a model with no calibrated image.
    ///
    /// Every calibrated image counts in the means. That is the constraint a
    /// joint calibration leaves, and this is zero, to rounding, straight
    /// after one. It is not the constraint of a model in which
    /// [`calibrate_uncalibrated_images`] has calibrated images since: those
    /// images' records are in the frame of the records they were fitted
    /// against and were not counted in any mean, so the means over every
    /// calibrated image are as far from zero as those records happen to
    /// put them. [`Self::recentring_residual_among`] reads such a model.
    ///
    /// # Errors
    ///
    /// As [`Self::recentre`].
    pub fn recentring_residual(
        &self,
        image_connected_sets: &[u32],
    ) -> Result<f32, ColourModelError> {
        self.residual(image_connected_sets, |_| true)
    }

    /// [`Self::recentring_residual`] with only the calibrated images that
    /// `counted` marks counted in the means of the sets: how far the model
    /// is from recentred over those images. With `counted` the images the
    /// last joint calibration calibrated, it is zero, to rounding, however
    /// many images [`calibrate_uncalibrated_images`] has calibrated since.
    /// The sum of each calibrated image's channel offsets is read for every
    /// calibrated image, counted or not: that constraint holds for all.
    ///
    /// The model does not record which images a joint calibration
    /// calibrated: an image is calibrated or not, however its record was
    /// obtained. The caller holds that, from
    /// [`UncalibratedImageCalibration::image_outcomes`].
    ///
    /// # Errors
    ///
    /// As [`Self::recentre`], and [`ColourModelError::CountedImages`] where
    /// `counted` does not hold one entry per image.
    pub fn recentring_residual_among(
        &self,
        image_connected_sets: &[u32],
        counted: &[bool],
    ) -> Result<f32, ColourModelError> {
        if counted.len() != self.images.len() {
            return Err(ColourModelError::CountedImages {
                flags: counted.len(),
                images: self.images.len(),
            });
        }
        self.residual(image_connected_sets, |image| counted[image])
    }

    /// The recentring residual with the calibrated images `counted` accepts
    /// counted in the sets' means.
    fn residual(
        &self,
        image_connected_sets: &[u32],
        counted: impl Fn(usize) -> bool,
    ) -> Result<f32, ColourModelError> {
        let means = self.set_means(image_connected_sets, counted)?;
        let sets = means
            .values()
            .flat_map(|m| m.iter().map(|v| v.abs() as f32))
            .fold(0.0_f32, f32::max);
        let sums = self
            .images
            .iter()
            .filter(|r| r.calibrated)
            .map(|r| r.channel_offsets.iter().sum::<f32>().abs())
            .fold(0.0_f32, f32::max);
        Ok(sets.max(sums))
    }

    /// Per connected set, the mean over its calibrated images that `counted`
    /// accepts of the exposure offset and of the three channel offsets, each
    /// taken with the image's own channel mean moved into its exposure.
    /// `f64` sums, since a set can hold many thousands of images.
    fn set_means(
        &self,
        image_connected_sets: &[u32],
        counted: impl Fn(usize) -> bool,
    ) -> Result<std::collections::BTreeMap<u32, [f64; 4]>, ColourModelError> {
        if image_connected_sets.len() != self.images.len() {
            return Err(ColourModelError::ConnectedSets {
                sets: image_connected_sets.len(),
                images: self.images.len(),
            });
        }
        let mut sums: std::collections::BTreeMap<u32, ([f64; 4], usize)> = Default::default();
        for (image, (record, &set)) in self.images.iter().zip(image_connected_sets).enumerate() {
            let (sum, count) = sums.entry(set).or_insert(([0.0; 4], 0));
            if !record.calibrated || !counted(image) {
                continue;
            }
            let channels = record.channel_offsets.map(f64::from);
            let own = channels.iter().sum::<f64>() / 3.0;
            sum[0] += f64::from(record.exposure_offset) + own;
            for (s, c) in sum[1..].iter_mut().zip(channels) {
                *s += c - own;
            }
            *count += 1;
        }
        Ok(sums
            .into_iter()
            .map(|(set, (sum, count))| (set, sum.map(|s| s / count.max(1) as f64)))
            .collect())
    }

    /// The model of a reconstruction whose images and cameras were added,
    /// removed or reordered: image `j` of the result is image `images[j]`
    /// of this model, with its record and whether it is calibrated, or an
    /// image this model does not hold where `images[j]` is `None`, at
    /// [`ImageColourRecord::IDENTITY`] and not calibrated. Camera `k` of the
    /// result is camera `cameras[k]` of this model, with its vignetting and
    /// its response, or a camera with no curve ([`CameraVignetting::default`])
    /// and the identity response ([`CameraResponse::default`]) where
    /// `cameras[k]` is `None`. An image or camera that neither list names is
    /// dropped.
    ///
    /// The records carried over are not changed, so no recentring is done:
    /// after an image is dropped the means over a connected set's remaining
    /// images are no longer zero, and everything computed through the
    /// remaining records stays valid. One camera of this model may be named
    /// for several cameras of the result, each of which then holds its
    /// curve and its response: a camera described twice is one lens.
    ///
    /// ```
    /// use sfmtool_core::reconstruction::colour_model::ColourModel;
    ///
    /// // Two images and one camera; the reconstruction gains a third image
    /// // that sorts between them, taken with a second camera.
    /// let model = ColourModel::identity(2, 1);
    /// let grown = model.rearranged(&[Some(0), None, Some(1)], &[Some(0), None])?;
    /// assert_eq!((grown.images().len(), grown.vignetting().len()), (3, 2));
    /// assert!(!grown.images()[1].calibrated);
    /// # Ok::<(), sfmtool_core::reconstruction::colour_model::ColourModelError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`ColourModelError::ImageOutOfRange`] and
    /// [`ColourModelError::CameraOutOfRange`] for an index past this model,
    /// and [`ColourModelError::ImageRepeated`] where two places name one
    /// image.
    pub fn rearranged(
        &self,
        images: &[Option<usize>],
        cameras: &[Option<usize>],
    ) -> Result<Self, ColourModelError> {
        let mut taken = vec![false; self.images.len()];
        let mut new_images = Vec::with_capacity(images.len());
        for &source in images {
            let Some(image) = source else {
                new_images.push(ImageColourRecord::IDENTITY);
                continue;
            };
            let record = *self
                .images
                .get(image)
                .ok_or(ColourModelError::ImageOutOfRange {
                    image,
                    images: self.images.len(),
                })?;
            if std::mem::replace(&mut taken[image], true) {
                return Err(ColourModelError::ImageRepeated { image });
            }
            new_images.push(record);
        }
        let mut new_cameras = Vec::with_capacity(cameras.len());
        let mut new_response = Vec::with_capacity(cameras.len());
        for &source in cameras {
            let Some(camera) = source else {
                new_cameras.push(CameraVignetting::default());
                new_response.push(CameraResponse::default());
                continue;
            };
            let (Some(vignetting), Some(response)) =
                (self.vignetting.get(camera), self.response.get(camera))
            else {
                return Err(ColourModelError::CameraOutOfRange {
                    camera,
                    cameras: self.vignetting.len(),
                });
            };
            new_cameras.push(*vignetting);
            new_response.push(*response);
        }
        Ok(Self {
            images: new_images,
            vignetting: new_cameras,
            response: new_response,
        })
    }

    /// The colour record of one photograph: image `image`'s record with the
    /// vignetting and the response of its camera `camera`, for a photograph
    /// of `width` by `height` pixels, ready to apply to samples of that
    /// photograph.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::ImageOutOfRange`] and
    /// [`ColourModelError::CameraOutOfRange`] for an index past the model,
    /// and [`ColourModelError::ImageSize`] for a photograph with no pixels.
    pub fn photograph_record(
        &self,
        image: usize,
        camera: usize,
        width: u32,
        height: u32,
    ) -> Result<PhotographColourRecord, ColourModelError> {
        let record = *self
            .images
            .get(image)
            .ok_or(ColourModelError::ImageOutOfRange {
                image,
                images: self.images.len(),
            })?;
        let (Some(&vignetting), Some(response)) =
            (self.vignetting.get(camera), self.response.get(camera))
        else {
            return Err(ColourModelError::CameraOutOfRange {
                camera,
                cameras: self.vignetting.len(),
            });
        };
        if width == 0 || height == 0 {
            return Err(ColourModelError::ImageSize { width, height });
        }
        Ok(PhotographColourRecord::new(
            record,
            vignetting,
            response.curve(),
            width,
            height,
        ))
    }
}

/// The colour record of one photograph: its image's record and its camera's
/// vignetting and response, with the photograph's size, so it gives the
/// correction for a sample at any position of the photograph. Made by
/// [`ColourModel::photograph_record`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotographColourRecord {
    log2_gains: [f32; 3],
    vignetting: CameraVignetting,
    response: ResponseCurve,
    centre: [f32; 2],
    /// One over the centre-to-corner distance, in pixels.
    inverse_corner_distance: f32,
}

impl PhotographColourRecord {
    fn new(
        record: ImageColourRecord,
        vignetting: CameraVignetting,
        response: ResponseCurve,
        width: u32,
        height: u32,
    ) -> Self {
        let centre = [0.5 * width as f32, 0.5 * height as f32];
        Self {
            log2_gains: record.log2_gains(),
            vignetting,
            response,
            centre,
            inverse_corner_distance: 1.0 / centre[0].hypot(centre[1]),
        }
    }

    /// The radius the vignetting curve is evaluated at for photograph
    /// position `position`, `[x, y]` in pixels with a pixel's centre at its
    /// index plus `0.5`: the distance from the image centre divided by the
    /// centre-to-corner distance, so `0` at the centre and `1` at a corner.
    pub fn normalised_radius(&self, position: [f32; 2]) -> f32 {
        (position[0] - self.centre[0]).hypot(position[1] - self.centre[1])
            * self.inverse_corner_distance
    }

    /// The response of the photograph's camera.
    pub fn response(&self) -> &CameraResponse {
        self.response.response()
    }

    /// `Δt + c_ch + log2 v_ch(r)` for each channel at `position`: the part
    /// of `log2 g` that does not depend on the pixel's values, which is by
    /// how many stops the light the camera recorded there is brighter than
    /// the common colour space.
    pub fn recorded_log2_gains(&self, position: [f32; 2]) -> [f32; 3] {
        let v = self.vignetting.log2_gains(self.normalised_radius(position));
        [0, 1, 2].map(|c| self.log2_gains[c] + v[c])
    }

    /// `log2 g` for each channel, for a pixel at `position` whose brightest
    /// stored value is `brightest`: by how many stops the decoded photograph
    /// is brighter there than the common colour space,
    /// `Δt + c_ch + log2 v_ch(r) + log2 w(m)`.
    pub fn log2_gains(&self, position: [f32; 2], brightest: f32) -> [f32; 3] {
        let gains = self.recorded_log2_gains(position);
        let response = self.response.response();
        if response.is_zero() {
            return gains;
        }
        let w = response.log2_gain(brightest);
        gains.map(|g| g + w)
    }

    /// The correction factor for a sample at `position` whose brightest
    /// stored value is `brightest`, per channel: what a decoded value of the
    /// photograph is multiplied by to give its value in the common colour
    /// space, `1 / g = 2^(−log2 g)`.
    pub fn correction_factors(&self, position: [f32; 2], brightest: f32) -> [f32; 3] {
        self.log2_gains(position, brightest).map(|g| (-g).exp2())
    }

    /// A stored 8-bit colour of the photograph at `position`, in the common
    /// colour space, in linear light: `decode(S / 255) / g` per channel,
    /// with `g` taken at the largest of the three stored values.
    pub fn to_common_linear(&self, stored_rgb: [u8; 3], position: [f32; 2]) -> [f32; 3] {
        let brightest = stored_rgb[0].max(stored_rgb[1]).max(stored_rgb[2]);
        let factors = self.correction_factors(position, f32::from(brightest));
        [0, 1, 2].map(|c| srgb_decode(stored_rgb[c]) * factors[c])
    }

    /// What the photograph stores at `position` for a colour of the common
    /// colour space in linear light: the inverse of
    /// [`Self::to_common_linear`], on the stored scale as real numbers and
    /// not clamped. Each channel is multiplied by its gain there
    /// ([`Self::recorded_log2_gains`]), which gives the light the camera
    /// recorded, and that light is encoded through the camera's response
    /// ([`ResponseCurve::encode`]). A colour brighter than the photograph
    /// stores as `255` comes back past `255`; a caller that stores bytes
    /// rounds and clamps.
    pub fn from_common_linear(&self, common_rgb: [f32; 3], position: [f32; 2]) -> [f32; 3] {
        let gains = self.recorded_log2_gains(position);
        self.response
            .encode([0, 1, 2].map(|c| common_rgb[c] * gains[c].exp2()))
    }
}

/// The sRGB decode of IEC 61966-2-1 of a stored 8-bit value `S`, to linear
/// light in `0 ..= 1`: `v / 12.92` where `v = S / 255` is at most `0.04045`,
/// and `((v + 0.055) / 1.055)^2.4` above. Read from a table of the 256
/// values.
pub fn srgb_decode(stored: u8) -> f32 {
    static TABLE: LazyLock<[f32; 256]> = LazyLock::new(|| {
        std::array::from_fn(|s| sfmtool_sfmr_format::colour_srgb_decode(s as f32))
    });
    TABLE[usize::from(stored)]
}

/// The sRGB encode of a linear-light value, on the stored scale `0 ..= 255`
/// as a real number: the inverse of [`srgb_decode`]. A value at or below `0`
/// encodes to `0`. A value above `1`, which a corrected sample of a
/// photograph darker than the common space can be, follows the same curve
/// past `255` and is not clamped, so a difference of two encoded values
/// keeps its size there; a caller that stores bytes rounds and clamps.
pub fn srgb_encode(linear: f32) -> f32 {
    let v = if linear <= 0.0 {
        0.0
    } else if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    255.0 * v
}

/// A rendered tile in the common colour space, made by
/// [`tile_in_common_colour`].
#[derive(Debug, Clone, PartialEq)]
pub struct CommonColourTile {
    /// The `(R, R, 3)` samples in linear light, R, G and B, each the tile's
    /// stored value decoded and divided by its photograph's gain at the
    /// sample's position and for the sample's brightest value. `0` where the
    /// sample carries no data.
    pub linear_rgb: Array3<f32>,
    /// Per sample, row-major: whether it carries data: the tile's
    /// [`ViewTile::valid`], and `false` for a sample given no position.
    pub valid: Vec<bool>,
}

impl CommonColourTile {
    /// The samples encoded as a camera with the response `response` stores
    /// that light ([`ResponseCurve::encode`]), on the scale `0 ..= 255` as
    /// real numbers and not clamped. With the response of the camera whose
    /// tile this is, a tile of a photograph whose record is the identity
    /// comes back as its stored values, to within `0.01`. With an identity
    /// response it is [`srgb_encode`] of each sample.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::CommonTileShape`] for a tile a caller built whose
    /// samples do not hold three channels.
    pub fn encoded_rgb(&self, response: &CameraResponse) -> Result<Array3<f32>, ColourModelError> {
        let shape = self.linear_rgb.shape();
        if shape[2] != 3 {
            return Err(ColourModelError::CommonTileShape {
                shape: [shape[0], shape[1], shape[2]],
            });
        }
        let curve = response.curve();
        let mut encoded = self.linear_rgb.clone();
        for mut sample in encoded.lanes_mut(ndarray::Axis(2)) {
            let stored = curve.encode([sample[0], sample[1], sample[2]]);
            for c in 0..3 {
                sample[c] = stored[c];
            }
        }
        Ok(encoded)
    }
}

/// A rendered tile mapped into the common colour space: each sample that
/// carries data, decoded to linear light and divided by `record`'s gain at
/// the photograph position the sample was read at.
///
/// `positions` are the tile's sample positions on its photograph, row-major
/// ([`view_tile_sample_positions`](crate::patch::reference_view::view_tile_sample_positions)
/// for the same patch, surface, keypoint and resolution), and `record` the
/// colour record of that photograph. A tile of one or two channels is grey,
/// and its one colour channel is read for R, G and B, as a stored bitmap
/// reads it. The tile itself is not changed: every reading of it is taken as
/// before.
///
/// # Errors
///
/// [`ColourModelError::SamplePositions`] where `positions` does not hold one
/// entry per sample of the tile, and [`ColourModelError::TileShape`] for a
/// tile a caller built whose samples are not square with a channel, or
/// whose `valid` does not hold one flag per sample.
pub fn tile_in_common_colour(
    tile: &ViewTile,
    positions: &[Option<[f32; 2]>],
    record: &PhotographColourRecord,
) -> Result<CommonColourTile, ColourModelError> {
    let r = tile.resolution();
    let shape = tile.samples.shape();
    if shape[1] != r || shape[2] == 0 || tile.valid.len() != r * r {
        return Err(ColourModelError::TileShape {
            shape: [shape[0], shape[1], shape[2]],
            valid: tile.valid.len(),
        });
    }
    if positions.len() != r * r {
        return Err(ColourModelError::SamplePositions {
            positions: positions.len(),
            samples: r * r,
        });
    }
    let colour = tile.channels() >= 3;
    let mut linear_rgb = Array3::<f32>::zeros((r, r, 3));
    let mut valid = tile.valid.clone();
    for k in 0..r * r {
        let (row, col) = (k / r, k % r);
        let Some(position) = positions[k].filter(|_| valid[k]) else {
            valid[k] = false;
            continue;
        };
        let stored = [0, 1, 2].map(|c| tile.samples[[row, col, if colour { c } else { 0 }]]);
        let common = record.to_common_linear(stored, position);
        for c in 0..3 {
            linear_rgb[[row, col, c]] = common[c];
        }
    }
    Ok(CommonColourTile { linear_rgb, valid })
}
