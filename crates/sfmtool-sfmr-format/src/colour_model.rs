// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour model stored in the `colour_model/` section of a `.sfmr` file:
//! per image an exposure offset, three channel offsets, a status and the
//! standard error of the record, per camera a vignetting curve per channel
//! with its covered radius and a response with its covered level and status,
//! and a metadata object that states the model, the calibration that fitted
//! it and how the file's other contents treat it.
//!
//! The section is in every file from [`crate::COLOUR_MODEL_FORMAT_VERSION`]
//! on, and holds the response entries from
//! [`crate::COLOUR_RESPONSE_FORMAT_VERSION`] on. A file with no fitted model
//! holds the identity model, every image not calibrated, which is also what
//! a file older than the section reads as; a file older than the response
//! entries reads with the identity response on every camera. See
//! `specs/formats/sfmr-file-format.md` § "11. Colour model (version 19+)".

use ndarray::{Array1, Array2, Array3};
use serde_json::{json, Map, Value};

use crate::observation_readings::ReadingSampler;

/// How far the three channel offsets of one image may sum from zero, in
/// stops: `float32` rounding of three offsets of a few stops is under
/// `1e-6`, so a sum past this is a set of offsets that was never centred.
pub const COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE: f32 = 1e-4;

/// The one `NaN` a file stores, bits `0x7FC00000`: a quiet `NaN` with a
/// positive sign and no payload. Written as its bits, since the language
/// fixes neither the sign nor the payload of [`f32::NAN`].
pub const COLOUR_MODEL_NAN: f32 = f32::from_bits(0x7FC0_0000);

/// `colour_model/metadata.json`'s `model.decode`: how a stored value becomes
/// linear light.
pub const COLOUR_MODEL_DECODE: &str =
    "L = v / 12.92 where v <= 0.04045, else ((v + 0.055) / 1.055)^2.4, with v = S / 255 and S \
     the stored 8-bit value, per channel";
/// `colour_model/metadata.json`'s `model.apply`: how a linear value is mapped
/// into the common colour space.
pub const COLOUR_MODEL_APPLY: &str =
    "L_common = L / 2^(exposure_offset + channel_offset + log2_vignetting + log2_response), per \
     channel, with the exposure_offset and channel_offset of the pixel's image, the \
     log2_vignetting of that image's camera at the pixel and the log2_response of that camera \
     at the pixel's three stored values";
/// `model.apply` as a file of version 19 states it, before the response
/// term: what a reader checks such a file's text against.
pub(crate) const COLOUR_MODEL_APPLY_V19: &str =
    "L_common = L / 2^(exposure_offset + channel_offset + log2_vignetting), per channel, with \
     the exposure_offset and channel_offset of the pixel's image and the log2_vignetting of \
     that image's camera at the pixel";
/// `colour_model/metadata.json`'s `model.stages[0].definition`.
pub const COLOUR_MODEL_EXPOSURE: &str =
    "exposure_offset: stops by which the image is brighter than the common colour space";
/// `colour_model/metadata.json`'s `model.stages[1].definition`.
pub const COLOUR_MODEL_CHANNEL_OFFSETS: &str =
    "channel_offset per R, G, B, in stops, summing to 0 over the three channels";
/// `colour_model/metadata.json`'s `model.stages[2].definition`.
pub const COLOUR_MODEL_VIGNETTING: &str =
    "log2_vignetting = a1*p^2 + a2*p^4 + a3*p^6 per channel, p = min(r, covered_radius), r the \
     distance of the pixel position from the image centre (width / 2, height / 2) divided by \
     the centre-to-corner distance, the centre of the pixel at column x and row y at \
     (x + 0.5, y + 0.5), covered_radius per camera";
/// `colour_model/metadata.json`'s `model.stages[3].definition`, in a file of
/// [`crate::COLOUR_RESPONSE_FORMAT_VERSION`] or later.
pub const COLOUR_MODEL_RESPONSE: &str =
    "log2_response = b*q^2, the same for R, G and B, q = max(min(m, covered_level) - 128, 0) / \
     127, m the largest of the pixel's three stored 8-bit values, covered_level per camera";
/// `colour_model/metadata.json`'s `model.recentring`.
pub const COLOUR_MODEL_RECENTRING: &str =
    "a joint calibration leaves the mean exposure_offset 0 and the mean channel_offset 0 per \
     channel over the calibrated images of each connected set; a later change that calibrates, \
     adds or removes images changes no other record, so the means over the calibrated images \
     of a file need not be 0";
/// `colour_model/metadata.json`'s `model.clipped`.
pub const COLOUR_MODEL_CLIPPED: &str =
    "a calibration leaves out of its fit every sample with a photograph pixel of 255 in any \
     channel under the sample's footprint";

/// The four kinds of content `colour_model/metadata.json`'s `applied_to`
/// names, in the order a writer states them. Each is `false` in a file of
/// [`crate::COLOUR_MODEL_FORMAT_VERSION`]: nothing in the file is computed
/// through the colour model.
pub const COLOUR_MODEL_APPLIED_TO_NAMES: [&str; 4] = [
    "patch_bitmaps",
    "observation_readings",
    "visibility_bits",
    "keypoints",
];

/// Whether an image's record was fitted: the meaning behind a
/// `colour_model/image_status` code.
///
/// The stored column is numeric and a file reads its codes through the
/// `image_status_names` legend of `colour_model/metadata.json`: a stored code
/// is an index into that list. A reader resolves every code through it and
/// hands back the canonical numbering this enum defines, and a writer states
/// the canonical legend ([`Self::NAMES`]), so in memory there is one
/// numbering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ColourImageStatus {
    /// The image has no fitted record: its exposure offset and channel
    /// offsets are `0` and its standard errors `NaN`.
    NotCalibrated = 0,
    /// The image's record was fitted.
    Calibrated = 1,
}

impl ColourImageStatus {
    /// Every status this format defines, in canonical order: a status's
    /// position here is its [`Self::code`].
    pub const ALL: [ColourImageStatus; 2] = [Self::NotCalibrated, Self::Calibrated];

    /// The canonical legend, one name per entry of [`Self::ALL`].
    pub const NAMES: [&'static str; 2] = ["not_calibrated", "calibrated"];

    /// The canonical code: `0` for [`Self::NotCalibrated`], `1` for
    /// [`Self::Calibrated`].
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The legend name for this status.
    pub const fn name(self) -> &'static str {
        Self::NAMES[self.code() as usize]
    }

    /// The status a legend name denotes, or `None` for a name this format
    /// does not define.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// The status a canonical code stands for, or `None` for a code the
    /// format does not define.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::NotCalibrated),
            1 => Some(Self::Calibrated),
            _ => None,
        }
    }
}

/// Whether a camera's response was fitted: the meaning behind a
/// `colour_model/camera_response_status` code.
///
/// The stored column is numeric and a file reads its codes through the
/// `camera_response_status_names` legend of `colour_model/metadata.json`, as
/// `image_status` is read through its legend ([`ColourImageStatus`]). A
/// reader hands back the canonical numbering this enum defines, and a writer
/// states the canonical legend ([`Self::NAMES`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ColourResponseStatus {
    /// The camera has no fitted response: its coefficient is `0`, so its
    /// curve is the sRGB decode.
    NotCalibrated = 0,
    /// The camera's response coefficient was fitted, whether or not it
    /// differs from `0`.
    Calibrated = 1,
}

impl ColourResponseStatus {
    /// Every status this format defines, in canonical order: a status's
    /// position here is its [`Self::code`].
    pub const ALL: [ColourResponseStatus; 2] = [Self::NotCalibrated, Self::Calibrated];

    /// The canonical legend, one name per entry of [`Self::ALL`].
    pub const NAMES: [&'static str; 2] = ["not_calibrated", "calibrated"];

    /// The canonical code: `0` for [`Self::NotCalibrated`], `1` for
    /// [`Self::Calibrated`].
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The legend name for this status.
    pub const fn name(self) -> &'static str {
        Self::NAMES[self.code() as usize]
    }

    /// The status a legend name denotes, or `None` for a name this format
    /// does not define.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// The status a canonical code stands for, or `None` for a code the
    /// format does not define.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::NotCalibrated),
            1 => Some(Self::Calibrated),
            _ => None,
        }
    }
}

/// The stored value at and below which a camera's response is the sRGB
/// decode: `log2_response` is `0` for a pixel whose brightest stored value
/// is at most this, and grows as the square of the distance above it.
pub const COLOUR_RESPONSE_START_LEVEL: f32 = 128.0;

/// The sRGB decode of IEC 61966-2-1 of a value `level` on the stored scale
/// `0 ..= 255`, to linear light: `v / 12.92` where `v = level / 255` is at
/// most `0.04045`, and `((v + 0.055) / 1.055)^2.4` above. It is the
/// `model.decode` a file states, for a stored value and for a real number
/// between two.
pub fn colour_srgb_decode(level: f32) -> f32 {
    let v = level / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// `log2_response` of a camera with the response coefficient `coefficient`
/// and the covered level `covered_level`, for a pixel whose brightest stored
/// value is `brightest`: `coefficient · q²` with
/// `q = max(min(brightest, covered_level) − 128, 0) / 127`, in stops. Above
/// the covered level it keeps its value there.
pub fn colour_response_log2_gain(coefficient: f32, covered_level: f32, brightest: f32) -> f32 {
    let q = (brightest.min(covered_level) - COLOUR_RESPONSE_START_LEVEL).max(0.0)
        / (255.0 - COLOUR_RESPONSE_START_LEVEL);
    coefficient * q * q
}

/// The light a camera with this response stores as `level` in a pixel's
/// brightest channel: `decode(level / 255) / 2^log2_response(level)`.
pub fn colour_response_light(coefficient: f32, covered_level: f32, level: f32) -> f32 {
    colour_srgb_decode(level)
        * (-colour_response_log2_gain(coefficient, covered_level, level)).exp2()
}

/// Whether a response's curve can be inverted: whether the light
/// [`colour_response_light`] is finite and strictly increasing over the
/// stored scale `0 ..= 255`, as a function of a real stored value, and the
/// `f32` light of the whole stored values and of the covered level, the
/// table an inverse is read from, rises from each of them to the next.
/// Otherwise two stored values would stand for one light.
///
/// The light is the sRGB decode up to [`COLOUR_RESPONSE_START_LEVEL`] and
/// past the covered level `M` the decode times a constant, both increasing.
/// On `[128, M]` its slope in stops is
/// `d/dm log2 decode(m) − 2 b (m − 128) / 127²`, `b` the coefficient. For
/// `b <= 0` that is positive. For `b > 0` the decode's slope in stops falls
/// as `m` rises (`128 / 255` is past its linear part) and the subtracted
/// term rises, so the slope is least at `m = M`, and the curve is strictly
/// increasing exactly when the slope there is positive:
/// `b < 127² · decode'(M) / (2 (M − 128) · decode(M) · ln 2)`, with
/// `decode'(M) / decode(M) = 2.4 / (M + 0.055 · 255)`. That bound is about
/// `0.82` at a covered level of `255` and grows without limit as the
/// covered level falls toward `128`. A coefficient of `0` or below passes
/// at any size that keeps the light at 255 finite. Below the bound the
/// `f32` table rises too wherever the covered level is whole or at least
/// half a level above the whole value under it, as a calibration's covered
/// levels are; the table is checked all the same, so that no rounding
/// passes one that does not rise.
pub fn colour_response_is_increasing(coefficient: f32, covered_level: f32) -> bool {
    if !(coefficient.is_finite() && covered_level.is_finite()) {
        return false;
    }
    let held = covered_level.min(255.0);
    if coefficient > 0.0 && held > COLOUR_RESPONSE_START_LEVEL {
        let held = f64::from(held);
        let start = f64::from(COLOUR_RESPONSE_START_LEVEL);
        let span = 255.0 - start;
        let decode_slope = 2.4 / (held + 0.055 * 255.0);
        let bound = span * span * decode_slope / (2.0 * (held - start) * std::f64::consts::LN_2);
        if f64::from(coefficient) >= bound {
            return false;
        }
    }
    // The table: the light of each whole stored value, and of the covered
    // level where it lies between two, finite and rising.
    let light = |level: f32| colour_response_light(coefficient, covered_level, level);
    let mut before = light(0.0);
    if !before.is_finite() {
        return false;
    }
    for level in 1..=255u16 {
        let level = f32::from(level);
        if covered_level > level - 1.0 && covered_level < level {
            let at = light(covered_level);
            if !(at.is_finite() && at > before) {
                return false;
            }
            before = at;
        }
        let at = light(level);
        if !(at.is_finite() && at > before) {
            return false;
        }
        before = at;
    }
    true
}

/// The settings of the joint calibration a file's colour model records, the
/// `calibration.options` object of `colour_model/metadata.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoredColourCalibrationOptions {
    /// The fewest views a point needed to be used. At least 2.
    pub min_observations: u32,
    /// The fewest texels the fit read of a point in a view. At least 1.
    pub min_texels: u32,
    /// The share of a tile's texels a view's gain was fitted on, in
    /// `(0, 1]`.
    pub trim_share: f32,
    /// The most rounds a fit ran. At least 1.
    pub max_rounds: u32,
    /// The change in stops under which a fit stopped. Finite and not
    /// negative.
    pub tolerance_stops: f32,
    /// The sampler the tiles were rendered with.
    pub sampler: ReadingSampler,
    /// The sampler rule's threshold; `Some` exactly for
    /// [`ReadingSampler::PerView`], and then finite.
    pub anisotropic_threshold: Option<f64>,
}

/// What the last joint calibration of a file's colour model measured: the
/// `calibration` object of `colour_model/metadata.json` in the state
/// `calibrated`.
///
/// The counts, the held-out leftover and the options are those of that
/// calibration as it ran. They are not updated when images are added,
/// removed or calibrated on their own afterwards, so the counts can exceed
/// what the file holds.
#[derive(Debug, Clone, PartialEq)]
pub struct ColourCalibrationRecord {
    /// Per image, its connected set: two images with the same number have
    /// records in one common colour space, and the exposure of an image of
    /// one set relative to an image of another is unknown. Any numbering
    /// does. The entry of an image that is not calibrated says nothing about
    /// its record, since it has none.
    pub image_connected_sets: Vec<u32>,
    /// The points the calibration used.
    pub point_count: u64,
    /// The observations of those points it used.
    pub observation_count: u64,
    /// The held-out leftover per channel, in stops of the file's own
    /// decode, its cameras' responses included. Finite and not negative.
    pub held_out_leftover_stops_rgb: [f32; 3],
    /// The held-out leftover per channel in stored levels, steps of the
    /// stored 8-bit value: each finite and not negative. `None` where the
    /// calibration that fitted the records did not measure it, which is what
    /// a file older than [`crate::COLOUR_RESPONSE_FORMAT_VERSION`] reads as.
    pub held_out_leftover_levels_rgb: Option<[f32; 3]>,
    /// The part of the held-out leftover common to the three channels.
    pub held_out_leftover_common_stops: f32,
    /// The chromatic part of the held-out leftover.
    pub held_out_leftover_chromatic_stops: f32,
    /// The spread of one view's own error common to the three channels, in
    /// stops: the leftover's common part without the noise of the views each
    /// view was read against. Finite and not negative. `None` where the
    /// calibration did not measure it, which is what a file older than
    /// [`crate::COLOUR_TEST_FORMAT_VERSION`] reads as.
    pub held_out_view_spread_common_stops: Option<f32>,
    /// The chromatic part of that spread, as
    /// [`Self::held_out_view_spread_common_stops`].
    pub held_out_view_spread_chromatic_stops: Option<f32>,
    /// The variance the errors of the half fits' image records add to the
    /// part of a held-out residual common to the three channels, over that
    /// part's variance without them. The common part of the leftover, or of
    /// the view spread, over the square root of one plus this is the same with
    /// that part taken out. Finite and not negative. `None` where the
    /// calibration did not measure it, which is what a file older than
    /// [`crate::COLOUR_TEST_FORMAT_VERSION`] reads as.
    pub held_out_record_variance_ratio_common: Option<f32>,
    /// The same of the chromatic part, as
    /// [`Self::held_out_record_variance_ratio_common`].
    pub held_out_record_variance_ratio_chromatic: Option<f32>,
    /// The settings the calibration ran with.
    pub options: StoredColourCalibrationOptions,
    /// The colour test the calibration read from the reconstruction through
    /// the model it fitted. `None` where none was read: the calibration could
    /// not read every calibrated image's photograph, or the file is older
    /// than [`crate::COLOUR_TEST_FORMAT_VERSION`].
    pub colour_test: Option<StoredColourTest>,
    /// The figures the points' view-direction terms were fitted under
    /// ([`crate::ViewDirectionTermColumns`]): `Some` exactly when some point
    /// has a term, which [`crate::validate_view_direction_terms`] checks. A
    /// file older than [`crate::VIEW_DIRECTION_TERM_FORMAT_VERSION`] reads
    /// as `None`.
    pub view_direction_term: Option<ViewDirectionTermFigures>,
}

/// The figures the view-direction terms of a file's points were fitted
/// under: the `view_direction_term` object of the calibration in
/// `colour_model/metadata.json`. They are read from the whole reconstruction
/// at once and are the same for every point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewDirectionTermFigures {
    /// The standard deviation of a view's brightness about its point's level
    /// and term, beyond the noise of its reading, in stops. Finite, not
    /// negative and at most [`Self::leftover_without_term_stops`].
    pub leftover_stops: f32,
    /// The same with no term. Finite and greater than `0`, so that the share
    /// of the variance the terms leave, the square of the first over this
    /// one, is a number.
    pub leftover_without_term_stops: f32,
    /// The standard deviation of a coefficient between points, about zero,
    /// in stops. Finite and not negative.
    pub coefficient_spread_stops: f32,
    /// The variance of a view's gain from its texels' noise, over their
    /// squared spread divided by their count. Finite and not negative.
    pub gain_noise_factor: f32,
    /// The fewest views a point needed for its term to be fitted. At least
    /// `1`.
    pub min_views: u32,
    /// The points that had a term when the figures were read. At least `1`,
    /// and not updated when points are added or removed afterwards.
    pub point_count: u64,
}

/// What the null of a [`StoredColourTest`] was read from. Stored by its
/// name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColourTestNullSource {
    /// The near-identical view pairs of the reconstruction's points.
    NearIdenticalPairs,
    /// Every view against the median of its point's other views, because
    /// the near-identical pairs gave fewer null views than
    /// [`StoredColourTestOptions::min_null_pairs`].
    AllViews,
}

impl ColourTestNullSource {
    /// The names a file stores, in the order of the variants.
    pub const NAMES: [&'static str; 2] = ["near_identical_pairs", "all_views"];

    /// The source's name in a file.
    pub const fn name(self) -> &'static str {
        match self {
            Self::NearIdenticalPairs => Self::NAMES[0],
            Self::AllViews => Self::NAMES[1],
        }
    }

    /// The source named `name`, if the format defines it.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "near_identical_pairs" => Some(Self::NearIdenticalPairs),
            "all_views" => Some(Self::AllViews),
            _ => None,
        }
    }
}

/// The settings a [`StoredColourTest`] was read with, the `options` object of
/// the calibration's `colour_test`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoredColourTestOptions {
    /// The quantile of `q` over the null views' read texels the bar is. In
    /// `(0, 1)`.
    pub texel_quantile: f64,
    /// The quantile, over the null views, of the largest region over the bar
    /// that the minimum region is one texel more than. In `(0, 1)`.
    pub view_quantile: f64,
    /// The fewest null views from near-identical pairs the bar was read from;
    /// with fewer it was read from every view.
    pub min_null_pairs: u64,
    /// The widest angle, in degrees, between the viewing directions of a
    /// near-identical pair. In `(0, 180]`.
    pub pair_max_angle_deg: f64,
    /// The largest ratio of the scales of a near-identical pair. Finite and
    /// at least `1`.
    pub pair_max_scale_ratio: f64,
    /// The sampler the views were rendered with.
    pub sampler: ReadingSampler,
    /// The sampler rule's threshold; `Some` exactly for
    /// [`ReadingSampler::PerView`], and then finite.
    pub anisotropic_threshold: Option<f64>,
    /// Whether the views were compared through their points' view-direction
    /// terms ([`crate::ViewDirectionTermColumns`]).
    pub view_direction_term: bool,
}

/// The colour test a calibration read from a reconstruction: what a view of
/// a point is judged against when it is compared, through the colour model,
/// with the point's other views. The `colour_test` object of the
/// calibration in `colour_model/metadata.json`, from
/// [`crate::COLOUR_TEST_FORMAT_VERSION`] on.
///
/// Per texel of a view, `q` is the sum over three planes (level and two
/// chroma planes of the colour, in stored levels) of the squared part of the
/// view's value outside the range the median of the point's other views
/// takes within one texel, over the variance expected of it. A texel is over
/// the bar where `q` is greater than [`Self::bar`], and a view's flagged
/// texels are those over the bar in 4-connected regions of at least
/// [`Self::min_region_texels`]. See `specs/formats/sfmr-file-format.md` §
/// "The colour test".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoredColourTest {
    /// Texels a side of the tiles the test was read on: the reconstruction's
    /// patch resolution when it was read. At least `2`.
    pub resolution: u32,
    /// Per plane (level, then the two chroma planes), the two noise floors of
    /// the expected error as variances in squared stored levels: one that
    /// does not depend on a view's scale, and one that falls as the sampler
    /// averages photograph pixels. Finite and not negative.
    pub noise_floor_variances_levels2: [[f32; 2]; 3],
    /// Whether the floors were fitted to the reconstruction's own
    /// differences. Where they were not, each plane's floors are `1` and `0`.
    pub noise_floors_fitted: bool,
    /// The bar on `q`: finite and not negative, or `None` where the null
    /// views held no read texel, so that no texel is over it.
    pub bar: Option<f32>,
    /// The fewest texels a flagged region holds, from `1` to `resolution² +
    /// 1`; `resolution² + 1` where [`Self::bar`] is `None`.
    pub min_region_texels: u32,
    /// What the null was read from.
    pub null_source: ColourTestNullSource,
    /// The near-identical pairs the reconstruction's judged views formed.
    pub null_pair_count: u64,
    /// The null views the bar and the minimum region were read from. With
    /// [`ColourTestNullSource::NearIdenticalPairs`], at least
    /// [`StoredColourTestOptions::min_null_pairs`].
    pub null_view_count: u64,
    /// The settings the test was read with.
    pub options: StoredColourTestOptions,
}

/// The colour model of a `.sfmr` file: the ten per-image and per-camera
/// columns of its `colour_model/` section and the calibration its metadata
/// records.
///
/// `N` is the image count and `C` the camera count. Equality compares the
/// standard errors with two `NaN`s equal, since both say the same thing is
/// not known.
#[derive(Debug, Clone)]
pub struct ColourModelColumns {
    /// `(N,)` exposure offset per image, in stops. Finite; `0` for an image
    /// that is not calibrated.
    ///
    /// On disk `colour_model/image_exposure_offsets.{N}.float32.zst`.
    pub image_exposure_offsets: Array1<f32>,
    /// `(N, 3)` channel offsets per image for R, G and B, in stops. Finite,
    /// each row summing to `0` within
    /// [`COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE`]; `0` for an image that is not
    /// calibrated.
    ///
    /// On disk `colour_model/image_channel_offsets_rgb.{N}.3.float32.zst`.
    pub image_channel_offsets_rgb: Array2<f32>,
    /// `(N,)` status per image in the canonical numbering of
    /// [`ColourImageStatus`].
    ///
    /// On disk `colour_model/image_status.{N}.uint8.zst`, indexing the
    /// `image_status_names` legend of `colour_model/metadata.json`.
    pub image_status: Array1<u8>,
    /// `(N,)` standard error of each image's exposure offset, in stops. With
    /// [`Self::image_channel_offset_standard_errors`] it is an image's pair
    /// of standard errors: both finite and not negative, or both `NaN`
    /// where they are not known. Both are `NaN` for an image that is not
    /// calibrated.
    ///
    /// On disk
    /// `colour_model/image_exposure_offset_standard_errors.{N}.float32.zst`.
    pub image_exposure_offset_standard_errors: Array1<f32>,
    /// `(N,)` standard error of each of an image's three channel offsets,
    /// the same for the three, in stops. The channel offsets sum to zero, so
    /// their errors do too: their covariance is `(3/2) s² (I − 11ᵀ/3)` for
    /// the standard error `s`, independent of the exposure offset's error.
    ///
    /// On disk
    /// `colour_model/image_channel_offset_standard_errors.{N}.float32.zst`.
    pub image_channel_offset_standard_errors: Array1<f32>,
    /// `(C, 3, 3)` vignetting coefficients per camera: `[c, ch, k]` is
    /// coefficient `a_(k+1)` of channel `ch` (R, G, B) of camera `c`. Finite.
    ///
    /// On disk `colour_model/camera_vignetting_rgb_r2_r4_r6.{C}.3.3.float32.zst`.
    pub camera_vignetting_rgb_r2_r4_r6: Array3<f32>,
    /// `(C,)` covered radius per camera, in units of the centre-to-corner
    /// distance. Finite and not negative; `0` for a camera with no curve.
    ///
    /// On disk `colour_model/camera_vignetting_covered_radii.{C}.float32.zst`.
    pub camera_vignetting_covered_radii: Array1<f32>,
    /// `(C,)` response coefficient per camera, in stops: `b` of
    /// `log2_response = b·q²` ([`colour_response_log2_gain`]). Finite; `0`
    /// for a camera whose response is not calibrated.
    ///
    /// On disk `colour_model/camera_response_q2.{C}.float32.zst`.
    pub camera_response_q2: Array1<f32>,
    /// `(C,)` covered level per camera, on the stored scale: finite and in
    /// `0 ..= 255`; `0` for a camera with no data.
    ///
    /// On disk
    /// `colour_model/camera_response_covered_levels.{C}.float32.zst`.
    pub camera_response_covered_levels: Array1<f32>,
    /// `(C,)` response status per camera in the canonical numbering of
    /// [`ColourResponseStatus`].
    ///
    /// On disk `colour_model/camera_response_status.{C}.uint8.zst`, indexing
    /// the `camera_response_status_names` legend of
    /// `colour_model/metadata.json`.
    pub camera_response_status: Array1<u8>,
    /// What the last joint calibration measured: `Some` exactly when at
    /// least one image is calibrated, which is the metadata's calibration
    /// state `calibrated`.
    pub calibration: Option<ColourCalibrationRecord>,
}

impl PartialEq for ColourModelColumns {
    fn eq(&self, other: &Self) -> bool {
        let errors = |c: &Self| -> Vec<u32> {
            (c.image_exposure_offset_standard_errors.iter())
                .chain(&c.image_channel_offset_standard_errors)
                .map(|e| if e.is_nan() { u32::MAX } else { e.to_bits() })
                .collect()
        };
        self.image_exposure_offsets == other.image_exposure_offsets
            && self.image_channel_offsets_rgb == other.image_channel_offsets_rgb
            && self.image_status == other.image_status
            && self.image_exposure_offset_standard_errors.len()
                == other.image_exposure_offset_standard_errors.len()
            && self.image_channel_offset_standard_errors.len()
                == other.image_channel_offset_standard_errors.len()
            && errors(self) == errors(other)
            && self.camera_vignetting_rgb_r2_r4_r6 == other.camera_vignetting_rgb_r2_r4_r6
            && self.camera_vignetting_covered_radii == other.camera_vignetting_covered_radii
            && self.camera_response_q2 == other.camera_response_q2
            && self.camera_response_covered_levels == other.camera_response_covered_levels
            && self.camera_response_status == other.camera_response_status
            && self.calibration == other.calibration
    }
}

impl ColourModelColumns {
    /// The identity model of `image_count` images and `camera_count`
    /// cameras: every image not calibrated, no camera with a curve or a
    /// response, and no calibration. It is what a file with no fitted model
    /// holds.
    pub fn identity(image_count: usize, camera_count: usize) -> Self {
        Self {
            image_exposure_offsets: Array1::zeros(image_count),
            image_channel_offsets_rgb: Array2::zeros((image_count, 3)),
            image_status: Array1::from_elem(image_count, ColourImageStatus::NotCalibrated.code()),
            image_exposure_offset_standard_errors: Array1::from_elem(image_count, f32::NAN),
            image_channel_offset_standard_errors: Array1::from_elem(image_count, f32::NAN),
            camera_vignetting_rgb_r2_r4_r6: Array3::zeros((camera_count, 3, 3)),
            camera_vignetting_covered_radii: Array1::zeros(camera_count),
            camera_response_q2: Array1::zeros(camera_count),
            camera_response_covered_levels: Array1::zeros(camera_count),
            camera_response_status: Array1::from_elem(
                camera_count,
                ColourResponseStatus::NotCalibrated.code(),
            ),
            calibration: None,
        }
    }

    /// Give every camera the identity response: a coefficient of `0`, a
    /// covered level of `0` and the status `not_calibrated`, one row per row
    /// of [`Self::camera_vignetting_covered_radii`]. It is what the columns
    /// of a file older than [`crate::COLOUR_RESPONSE_FORMAT_VERSION`] read
    /// as.
    pub fn with_identity_response(mut self) -> Self {
        let cameras = self.camera_vignetting_covered_radii.len();
        self.camera_response_q2 = Array1::zeros(cameras);
        self.camera_response_covered_levels = Array1::zeros(cameras);
        self.camera_response_status =
            Array1::from_elem(cameras, ColourResponseStatus::NotCalibrated.code());
        self
    }

    /// Bring every value to the one spelling a file stores
    /// ([`validate_colour_model`] refuses any other): each `-0` becomes `+0`
    /// and each `NaN` the one bit pattern [`COLOUR_MODEL_NAN`], `0x7FC00000`.
    /// The values are the same numbers after it; only their bits change, so
    /// that two models that say the same thing are written as the same
    /// bytes and hash the same. The writer calls it on the value it is
    /// handed.
    pub fn canonicalize(&mut self) {
        // `-0 + 0` is `+0`, and every other number is itself.
        let number = |v: &mut f32| *v += 0.0;
        self.image_exposure_offsets.iter_mut().for_each(number);
        self.image_channel_offsets_rgb.iter_mut().for_each(number);
        self.camera_vignetting_rgb_r2_r4_r6
            .iter_mut()
            .for_each(number);
        self.camera_vignetting_covered_radii
            .iter_mut()
            .for_each(number);
        self.camera_response_q2.iter_mut().for_each(number);
        self.camera_response_covered_levels
            .iter_mut()
            .for_each(number);
        for error in (self.image_exposure_offset_standard_errors.iter_mut())
            .chain(self.image_channel_offset_standard_errors.iter_mut())
        {
            *error = if error.is_nan() {
                COLOUR_MODEL_NAN
            } else {
                *error + 0.0
            };
        }
        if let Some(record) = &mut self.calibration {
            record
                .held_out_leftover_stops_rgb
                .iter_mut()
                .for_each(number);
            number(&mut record.held_out_leftover_common_stops);
            number(&mut record.held_out_leftover_chromatic_stops);
            if let Some(levels) = &mut record.held_out_leftover_levels_rgb {
                levels.iter_mut().for_each(number);
            }
            for measured in [
                &mut record.held_out_view_spread_common_stops,
                &mut record.held_out_view_spread_chromatic_stops,
                &mut record.held_out_record_variance_ratio_common,
                &mut record.held_out_record_variance_ratio_chromatic,
            ]
            .into_iter()
            .flatten()
            {
                number(measured);
            }
            number(&mut record.options.tolerance_stops);
            if let Some(threshold) = &mut record.options.anisotropic_threshold {
                *threshold += 0.0;
            }
            if let Some(test) = &mut record.colour_test {
                test.noise_floor_variances_levels2
                    .iter_mut()
                    .flatten()
                    .for_each(number);
                if let Some(bar) = &mut test.bar {
                    number(bar);
                }
                if let Some(threshold) = &mut test.options.anisotropic_threshold {
                    *threshold += 0.0;
                }
            }
            if let Some(figures) = &mut record.view_direction_term {
                for value in [
                    &mut figures.leftover_stops,
                    &mut figures.leftover_without_term_stops,
                    &mut figures.coefficient_spread_stops,
                    &mut figures.gain_noise_factor,
                ] {
                    number(value);
                }
            }
        }
    }

    /// Whether these columns hold an identity model of some image count and
    /// some camera count: each column of its shape for those counts, no
    /// image calibrated and no camera's response calibrated, every exposure
    /// offset, channel offset, coefficient, covered radius and covered level
    /// `0`, every standard error `NaN` and no calibration. Identity models of different image and camera counts
    /// say the same thing, that nothing was fitted.
    pub fn is_identity(&self) -> bool {
        let n = self.image_exposure_offsets.len();
        let c = self.camera_vignetting_covered_radii.len();
        self.image_channel_offsets_rgb.shape() == [n, 3]
            && self.image_status.len() == n
            && self.image_exposure_offset_standard_errors.len() == n
            && self.image_channel_offset_standard_errors.len() == n
            && self.camera_vignetting_rgb_r2_r4_r6.shape() == [c, 3, 3]
            && self.camera_response_q2.len() == c
            && self.camera_response_covered_levels.len() == c
            && self.camera_response_status.len() == c
            && self.calibration.is_none()
            && self
                .camera_response_status
                .iter()
                .all(|&status| status == ColourResponseStatus::NotCalibrated.code())
            && self.camera_response_q2.iter().all(|&v| v == 0.0)
            && self
                .camera_response_covered_levels
                .iter()
                .all(|&v| v == 0.0)
            && self
                .image_status
                .iter()
                .all(|&status| status == ColourImageStatus::NotCalibrated.code())
            && self.image_exposure_offsets.iter().all(|&v| v == 0.0)
            && self.image_channel_offsets_rgb.iter().all(|&v| v == 0.0)
            && (self.image_exposure_offset_standard_errors.iter())
                .chain(&self.image_channel_offset_standard_errors)
                .all(|e| e.is_nan())
            && self
                .camera_vignetting_rgb_r2_r4_r6
                .iter()
                .all(|&v| v == 0.0)
            && self
                .camera_vignetting_covered_radii
                .iter()
                .all(|&v| v == 0.0)
    }

    /// The `colour_model/metadata.json` object of these columns, for a file
    /// of `image_count` images and `camera_count` cameras.
    pub(crate) fn metadata_json(&self, image_count: usize, camera_count: usize) -> Value {
        let calibration = match &self.calibration {
            None => json!({ "state": ColourImageStatus::NotCalibrated.name() }),
            Some(record) => json!({
                "state": ColourImageStatus::Calibrated.name(),
                "point_count": record.point_count,
                "observation_count": record.observation_count,
                "image_connected_sets": record.image_connected_sets,
                "held_out_leftover_stops_rgb": record.held_out_leftover_stops_rgb,
                "held_out_leftover_common_stops": record.held_out_leftover_common_stops,
                "held_out_leftover_chromatic_stops": record.held_out_leftover_chromatic_stops,
                "held_out_leftover_levels_rgb": record.held_out_leftover_levels_rgb,
                "held_out_view_spread_common_stops": record.held_out_view_spread_common_stops,
                "held_out_view_spread_chromatic_stops":
                    record.held_out_view_spread_chromatic_stops,
                "held_out_record_variance_ratio_common":
                    record.held_out_record_variance_ratio_common,
                "held_out_record_variance_ratio_chromatic":
                    record.held_out_record_variance_ratio_chromatic,
                "options": {
                    "min_observations": record.options.min_observations,
                    "min_texels": record.options.min_texels,
                    "trim_share": record.options.trim_share,
                    "max_rounds": record.options.max_rounds,
                    "tolerance_stops": record.options.tolerance_stops,
                    "sampler": record.options.sampler,
                    "anisotropic_threshold": record.options.anisotropic_threshold,
                },
                "colour_test": record.colour_test.as_ref().map(colour_test_json),
                "view_direction_term": record.view_direction_term.map(|figures| json!({
                    "leftover_stops": figures.leftover_stops,
                    "leftover_without_term_stops": figures.leftover_without_term_stops,
                    "coefficient_spread_stops": figures.coefficient_spread_stops,
                    "gain_noise_factor": figures.gain_noise_factor,
                    "min_views": figures.min_views,
                    "point_count": figures.point_count,
                })),
            }),
        };
        json!({
            "image_count": image_count,
            "camera_count": camera_count,
            "model": colour_model_definition(crate::SFMR_FORMAT_VERSION),
            "image_status_names": ColourImageStatus::NAMES,
            "camera_response_status_names": ColourResponseStatus::NAMES,
            "point_view_direction_status_names": crate::ViewDirectionStatus::NAMES,
            "calibration": calibration,
            "applied_to": applied_to(),
        })
    }
}

/// The `colour_test` object of the calibration in
/// `colour_model/metadata.json`: `null` for the bar where it is `None`.
pub(crate) fn colour_test_json(test: &StoredColourTest) -> Value {
    json!({
        "resolution": test.resolution,
        "noise_floor_variances_levels2": test.noise_floor_variances_levels2,
        "noise_floors_fitted": test.noise_floors_fitted,
        "bar": test.bar,
        "min_region_texels": test.min_region_texels,
        "null_source": test.null_source.name(),
        "null_pair_count": test.null_pair_count,
        "null_view_count": test.null_view_count,
        "options": {
            "texel_quantile": test.options.texel_quantile,
            "view_quantile": test.options.view_quantile,
            "min_null_pairs": test.options.min_null_pairs,
            "pair_max_angle_deg": test.options.pair_max_angle_deg,
            "pair_max_scale_ratio": test.options.pair_max_scale_ratio,
            "sampler": test.options.sampler,
            "anisotropic_threshold": test.options.anisotropic_threshold,
            "view_direction_term": test.options.view_direction_term,
        },
    })
}

/// The `model` object `colour_model/metadata.json` holds in a file of
/// format version `version`, exactly: the definition of the model, so that a
/// reader with the file alone can apply it. It is checked documentation, not
/// a parameter. From [`crate::COLOUR_RESPONSE_FORMAT_VERSION`] on it states
/// the response in `apply` and as a fourth stage.
pub(crate) fn colour_model_definition(version: u32) -> Value {
    let with_response = version >= crate::COLOUR_RESPONSE_FORMAT_VERSION;
    let mut stages = vec![
        json!({ "name": "exposure", "scope": "image", "definition": COLOUR_MODEL_EXPOSURE }),
        json!({
            "name": "channel_offsets",
            "scope": "image",
            "definition": COLOUR_MODEL_CHANNEL_OFFSETS,
        }),
        json!({ "name": "vignetting", "scope": "camera", "definition": COLOUR_MODEL_VIGNETTING }),
    ];
    if with_response {
        stages.push(
            json!({ "name": "response", "scope": "camera", "definition": COLOUR_MODEL_RESPONSE }),
        );
    }
    json!({
        "decode": COLOUR_MODEL_DECODE,
        "apply": if with_response { COLOUR_MODEL_APPLY } else { COLOUR_MODEL_APPLY_V19 },
        "stages": stages,
        "recentring": COLOUR_MODEL_RECENTRING,
        "clipped": COLOUR_MODEL_CLIPPED,
    })
}

/// The `applied_to` object `colour_model/metadata.json` holds, exactly: every
/// flag `false`.
pub(crate) fn applied_to() -> Value {
    Value::Object(
        COLOUR_MODEL_APPLIED_TO_NAMES
            .iter()
            .map(|name| (name.to_string(), Value::Bool(false)))
            .collect(),
    )
}

const SECTION: &str = "colour_model/metadata.json";

/// `value` as an object with exactly the keys `keys`, or why it is not one.
fn exact_object<'a>(
    what: &str,
    value: &'a Value,
    keys: &[&str],
) -> Result<&'a Map<String, Value>, String> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("{what} is {value}, not an object"))?;
    if let Some(extra) = object.keys().find(|k| !keys.contains(&k.as_str())) {
        return Err(format!(
            "{what} has the key {extra}, which the format does not define"
        ));
    }
    if let Some(missing) = keys.iter().find(|k| !object.contains_key(**k)) {
        return Err(format!("{what} has no {missing}"));
    }
    Ok(object)
}

/// `object[key]` as a `u64` no larger than `max`.
fn count(what: &str, object: &Map<String, Value>, key: &str, max: u64) -> Result<u64, String> {
    object[key].as_u64().filter(|&v| v <= max).ok_or_else(|| {
        format!(
            "{what}'s {key} is {}, not a whole number from 0 to {max}",
            object[key]
        )
    })
}

/// `value` as a `float32`: a JSON number, read as the nearest `float32`.
fn float(what: &str, value: &Value) -> Result<f32, String> {
    value
        .as_f64()
        .map(|v| v as f32)
        .ok_or_else(|| format!("{what} is {value}, not a number"))
}

/// The canonical code each legend name denotes, in the order given: the
/// legend a stored status code indexes, for the legend under `key` whose
/// canonical names are `defined`, each at its canonical code. A legend names
/// at least one status, only statuses this format defines, and each of them
/// once.
fn parse_status_names(key: &str, value: &Value, defined: &[&str]) -> Result<Vec<u8>, String> {
    let names: Vec<&str> = value
        .as_array()
        .and_then(|items| items.iter().map(Value::as_str).collect())
        .ok_or_else(|| format!("{SECTION}'s {key} is {value}, not a list of names"))?;
    if names.is_empty() {
        return Err(format!(
            "{SECTION}'s {key} is empty, so it names no status at all"
        ));
    }
    let mut legend = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let code = defined
            .iter()
            .position(|known| known == name)
            .ok_or_else(|| format!("{SECTION}'s {key}[{i}] is {name:?}, not one of {defined:?}"))?
            as u8;
        if legend.contains(&code) {
            return Err(format!(
                "{SECTION}'s {key}[{i}] repeats {name:?}, which already has a code"
            ));
        }
        legend.push(code);
    }
    Ok(legend)
}

/// Three numbers of the list `value`, named `what` in a refusal.
fn three_floats(what: &str, value: &Value) -> Result<[f32; 3], String> {
    let rgb: Vec<f32> = value
        .as_array()
        .filter(|items| items.len() == 3)
        .map(|items| {
            items
                .iter()
                .map(|v| float(what, v))
                .collect::<Result<_, _>>()
        })
        .ok_or_else(|| format!("{what} is {value}, not three numbers"))??;
    Ok([rgb[0], rgb[1], rgb[2]])
}

/// The keys of a `calibration` object that hold a number the calibration may
/// not have measured, or `null`, since [`crate::COLOUR_TEST_FORMAT_VERSION`].
const MEASURED_KEYS: [&str; 4] = [
    "held_out_view_spread_common_stops",
    "held_out_view_spread_chromatic_stops",
    "held_out_record_variance_ratio_common",
    "held_out_record_variance_ratio_chromatic",
];

/// The `calibration` object of a file of format version `version` as a
/// record, `None` for the state `not_calibrated`. A file older than
/// [`crate::COLOUR_RESPONSE_FORMAT_VERSION`] has no
/// `held_out_leftover_levels_rgb` key and reads with that leftover not
/// measured, and a file older than [`crate::COLOUR_TEST_FORMAT_VERSION`] has
/// neither a `colour_test` key nor those of [`MEASURED_KEYS`] and reads with
/// no colour test stored and their figures not measured. A file older than
/// [`crate::VIEW_DIRECTION_TERM_FORMAT_VERSION`] has no `view_direction_term`
/// key and reads with no figures. The values are checked by
/// [`validate_colour_model`].
fn parse_calibration(
    value: &Value,
    version: u32,
) -> Result<Option<ColourCalibrationRecord>, String> {
    let with_levels = version >= crate::COLOUR_RESPONSE_FORMAT_VERSION;
    let with_test = version >= crate::COLOUR_TEST_FORMAT_VERSION;
    let what = format!("{SECTION}'s calibration");
    let state = value
        .get("state")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{what} has no state that is a name"))?;
    match ColourImageStatus::from_name(state) {
        None => Err(format!(
            "{what}.state is {state:?}, not one of {:?}",
            ColourImageStatus::NAMES
        )),
        Some(ColourImageStatus::NotCalibrated) => {
            exact_object(&what, value, &["state"])?;
            Ok(None)
        }
        Some(ColourImageStatus::Calibrated) => {
            let mut keys = vec![
                "state",
                "point_count",
                "observation_count",
                "image_connected_sets",
                "held_out_leftover_stops_rgb",
                "held_out_leftover_common_stops",
                "held_out_leftover_chromatic_stops",
                "options",
            ];
            if with_levels {
                keys.push("held_out_leftover_levels_rgb");
            }
            if with_test {
                keys.push("colour_test");
                keys.extend(MEASURED_KEYS);
            }
            if version >= crate::VIEW_DIRECTION_TERM_FORMAT_VERSION {
                keys.push("view_direction_term");
            }
            // A file of this version that a development build wrote before one
            // of these keys was added has a colour test, so its refusal says
            // what to do about it.
            if with_test && value.get("colour_test").is_some() {
                if let Some(key) = MEASURED_KEYS.iter().find(|key| value.get(key).is_none()) {
                    return Err(format!(
                        "{what} has no {key}; calibrate the reconstruction again from a copy \
                         without the colour model"
                    ));
                }
            }
            let object = exact_object(&what, value, &keys)?;
            let colour_test = match object.get("colour_test") {
                None | Some(Value::Null) => None,
                Some(test) => Some(parse_colour_test(&format!("{what}.colour_test"), test)?),
            };
            let view_direction_term = match object.get("view_direction_term") {
                None | Some(Value::Null) => None,
                Some(figures) => Some(parse_view_direction_figures(
                    &format!("{what}.view_direction_term"),
                    figures,
                )?),
            };
            let sets = &object["image_connected_sets"];
            let image_connected_sets: Vec<u32> = sets
                .as_array()
                .and_then(|items| {
                    items
                        .iter()
                        .map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()))
                        .collect()
                })
                .ok_or_else(|| {
                    format!(
                        "{what}.image_connected_sets is not a list of whole numbers that fit \
                         32 bits"
                    )
                })?;
            let rgb = three_floats(
                &format!("{what}.held_out_leftover_stops_rgb"),
                &object["held_out_leftover_stops_rgb"],
            )?;
            let levels = match object.get("held_out_leftover_levels_rgb") {
                None | Some(Value::Null) => None,
                Some(levels) => Some(
                    three_floats(&format!("{what}.held_out_leftover_levels_rgb"), levels).map_err(
                        |why| format!("{why}, or null where the leftover was not measured"),
                    )?,
                ),
            };
            let measured = |key: &str| match object.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(number) => float(&format!("{what}.{key}"), number)
                    .map(Some)
                    .map_err(|why| format!("{why}, or null where it was not measured")),
            };
            let [view_common, view_chromatic, ratio_common, ratio_chromatic] =
                MEASURED_KEYS.map(measured);
            let options_what = format!("{what}.options");
            let options = exact_object(
                &options_what,
                &object["options"],
                &[
                    "min_observations",
                    "min_texels",
                    "trim_share",
                    "max_rounds",
                    "tolerance_stops",
                    "sampler",
                    "anisotropic_threshold",
                ],
            )?;
            let small = |key: &str| {
                count(&options_what, options, key, u64::from(u32::MAX)).map(|v| v as u32)
            };
            let (sampler, anisotropic_threshold) = parse_sampler(&options_what, options)?;
            Ok(Some(ColourCalibrationRecord {
                image_connected_sets,
                point_count: count(&what, object, "point_count", u64::MAX)?,
                observation_count: count(&what, object, "observation_count", u64::MAX)?,
                held_out_leftover_stops_rgb: rgb,
                held_out_leftover_levels_rgb: levels,
                held_out_leftover_common_stops: float(
                    &format!("{what}.held_out_leftover_common_stops"),
                    &object["held_out_leftover_common_stops"],
                )?,
                held_out_leftover_chromatic_stops: float(
                    &format!("{what}.held_out_leftover_chromatic_stops"),
                    &object["held_out_leftover_chromatic_stops"],
                )?,
                held_out_view_spread_common_stops: view_common?,
                held_out_view_spread_chromatic_stops: view_chromatic?,
                held_out_record_variance_ratio_common: ratio_common?,
                held_out_record_variance_ratio_chromatic: ratio_chromatic?,
                options: StoredColourCalibrationOptions {
                    min_observations: small("min_observations")?,
                    min_texels: small("min_texels")?,
                    trim_share: float(
                        &format!("{options_what}.trim_share"),
                        &options["trim_share"],
                    )?,
                    max_rounds: small("max_rounds")?,
                    tolerance_stops: float(
                        &format!("{options_what}.tolerance_stops"),
                        &options["tolerance_stops"],
                    )?,
                    sampler,
                    anisotropic_threshold,
                },
                colour_test,
                view_direction_term,
            }))
        }
    }
}

/// The `view_direction_term` object of a calibration, named `what` in a
/// refusal. The values are checked by [`validate_colour_model`].
fn parse_view_direction_figures(
    what: &str,
    value: &Value,
) -> Result<ViewDirectionTermFigures, String> {
    let object = exact_object(
        what,
        value,
        &[
            "leftover_stops",
            "leftover_without_term_stops",
            "coefficient_spread_stops",
            "gain_noise_factor",
            "min_views",
            "point_count",
        ],
    )?;
    let number = |key: &str| float(&format!("{what}.{key}"), &object[key]);
    Ok(ViewDirectionTermFigures {
        leftover_stops: number("leftover_stops")?,
        leftover_without_term_stops: number("leftover_without_term_stops")?,
        coefficient_spread_stops: number("coefficient_spread_stops")?,
        gain_noise_factor: number("gain_noise_factor")?,
        min_views: count(what, object, "min_views", u64::from(u32::MAX))? as u32,
        point_count: count(what, object, "point_count", u64::MAX)?,
    })
}

/// The sampler and its threshold under `object`'s keys `sampler` and
/// `anisotropic_threshold`, `what` naming the object in a refusal.
fn parse_sampler(
    what: &str,
    object: &Map<String, Value>,
) -> Result<(ReadingSampler, Option<f64>), String> {
    let sampler: ReadingSampler =
        serde_json::from_value(object["sampler"].clone()).map_err(|_| {
            format!(
                "{what}.sampler is {}, not one of \"per_view\", \"bilinear\", \"bilinear_mip\" \
                 and \"anisotropic\"",
                object["sampler"]
            )
        })?;
    let threshold = match &object["anisotropic_threshold"] {
        Value::Null => None,
        other => Some(other.as_f64().ok_or_else(|| {
            format!("{what}.anisotropic_threshold is {other}, not a number or null")
        })?),
    };
    Ok((sampler, threshold))
}

/// The `colour_test` object of a calibration, named `what` in a refusal. The
/// values are checked by [`validate_colour_model`].
fn parse_colour_test(what: &str, value: &Value) -> Result<StoredColourTest, String> {
    let object = exact_object(
        what,
        value,
        &[
            "resolution",
            "noise_floor_variances_levels2",
            "noise_floors_fitted",
            "bar",
            "min_region_texels",
            "null_source",
            "null_pair_count",
            "null_view_count",
            "options",
        ],
    )?;
    let small = |key: &str| count(what, object, key, u64::from(u32::MAX)).map(|v| v as u32);
    let floors_what = format!("{what}.noise_floor_variances_levels2");
    let planes: Vec<[f32; 2]> = object["noise_floor_variances_levels2"]
        .as_array()
        .filter(|planes| planes.len() == 3)
        .and_then(|planes| {
            planes
                .iter()
                .map(|plane| {
                    let pair = plane.as_array().filter(|pair| pair.len() == 2)?;
                    Some([pair[0].as_f64()? as f32, pair[1].as_f64()? as f32])
                })
                .collect()
        })
        .ok_or_else(|| {
            format!(
                "{floors_what} is {}, not three lists of two numbers",
                object["noise_floor_variances_levels2"]
            )
        })?;
    let fitted = object["noise_floors_fitted"].as_bool().ok_or_else(|| {
        format!(
            "{what}.noise_floors_fitted is {}, not true or false",
            object["noise_floors_fitted"]
        )
    })?;
    let bar = match &object["bar"] {
        Value::Null => None,
        other => {
            Some(float(&format!("{what}.bar"), other).map_err(|why| format!("{why} or null"))?)
        }
    };
    let source = object["null_source"]
        .as_str()
        .and_then(ColourTestNullSource::from_name)
        .ok_or_else(|| {
            format!(
                "{what}.null_source is {}, not one of {:?}",
                object["null_source"],
                ColourTestNullSource::NAMES
            )
        })?;
    let options_what = format!("{what}.options");
    let options = exact_object(
        &options_what,
        &object["options"],
        &[
            "texel_quantile",
            "view_quantile",
            "min_null_pairs",
            "pair_max_angle_deg",
            "pair_max_scale_ratio",
            "sampler",
            "anisotropic_threshold",
            "view_direction_term",
        ],
    )?;
    let number = |key: &str| {
        options[key]
            .as_f64()
            .ok_or_else(|| format!("{options_what}.{key} is {}, not a number", options[key]))
    };
    let view_direction_term = options["view_direction_term"].as_bool().ok_or_else(|| {
        format!(
            "{options_what}.view_direction_term is {}, not true or false",
            options["view_direction_term"]
        )
    })?;
    let (sampler, anisotropic_threshold) = parse_sampler(&options_what, options)?;
    Ok(StoredColourTest {
        resolution: small("resolution")?,
        noise_floor_variances_levels2: [planes[0], planes[1], planes[2]],
        noise_floors_fitted: fitted,
        bar,
        min_region_texels: small("min_region_texels")?,
        null_source: source,
        null_pair_count: count(what, object, "null_pair_count", u64::MAX)?,
        null_view_count: count(what, object, "null_view_count", u64::MAX)?,
        options: StoredColourTestOptions {
            texel_quantile: number("texel_quantile")?,
            view_quantile: number("view_quantile")?,
            min_null_pairs: count(&options_what, options, "min_null_pairs", u64::MAX)?,
            pair_max_angle_deg: number("pair_max_angle_deg")?,
            pair_max_scale_ratio: number("pair_max_scale_ratio")?,
            sampler,
            anisotropic_threshold,
            view_direction_term,
        },
    })
}

/// What `colour_model/metadata.json` says beyond the columns: the legends
/// the stored status codes are read through, each the canonical code of
/// every stored code, and the calibration record.
pub(crate) struct ColourModelMetadata {
    /// The canonical [`ColourImageStatus`] code of each stored
    /// `image_status` code.
    pub(crate) legend: Vec<u8>,
    /// The canonical [`ColourResponseStatus`] code of each stored
    /// `camera_response_status` code; empty for a file older than
    /// [`crate::COLOUR_RESPONSE_FORMAT_VERSION`], which holds no such
    /// column.
    pub(crate) response_legend: Vec<u8>,
    /// The canonical [`crate::ViewDirectionStatus`] code of each stored
    /// `point_view_direction_status` code; empty for a file older than
    /// [`crate::VIEW_DIRECTION_TERM_FORMAT_VERSION`], which holds no such
    /// column.
    pub(crate) view_direction_legend: Vec<u8>,
    pub(crate) calibration: Option<ColourCalibrationRecord>,
}

/// Parse and check `colour_model/metadata.json` of a file of format version
/// `version`, `image_count` images and `camera_count` cameras: exactly the
/// keys that version defines (eight from
/// [`crate::VIEW_DIRECTION_TERM_FORMAT_VERSION`] on; without
/// `point_view_direction_status_names` before it, and without
/// `camera_response_status_names` before
/// [`crate::COLOUR_RESPONSE_FORMAT_VERSION`]), the counts those of the file, `model`
/// exactly what that version states and `applied_to` exactly what the format
/// states, legends of defined names and a calibration object of its state's
/// keys.
pub(crate) fn parse_colour_model_metadata(
    value: &Value,
    image_count: usize,
    camera_count: usize,
    version: u32,
) -> Result<ColourModelMetadata, String> {
    let with_response = version >= crate::COLOUR_RESPONSE_FORMAT_VERSION;
    let mut keys = vec![
        "image_count",
        "camera_count",
        "model",
        "image_status_names",
        "calibration",
        "applied_to",
    ];
    if with_response {
        keys.push("camera_response_status_names");
    }
    let with_terms = version >= crate::VIEW_DIRECTION_TERM_FORMAT_VERSION;
    if with_terms {
        keys.push("point_view_direction_status_names");
    }
    let object = exact_object(SECTION, value, &keys)?;
    for (key, expected) in [("image_count", image_count), ("camera_count", camera_count)] {
        if object[key].as_u64() != Some(expected as u64) {
            return Err(format!(
                "{SECTION}'s {key} is {}, and the file's top-level metadata gives {expected}",
                object[key]
            ));
        }
    }
    let definition = colour_model_definition(version);
    if object["model"] != definition {
        return Err(format!(
            "{SECTION}'s model is not the model format version {version} defines: {}",
            first_difference("model", &object["model"], &definition)
        ));
    }
    if object["applied_to"] != applied_to() {
        return Err(format!(
            "{SECTION}'s applied_to is {}, and in this format version it holds exactly the \
             flags {COLOUR_MODEL_APPLIED_TO_NAMES:?}, each false",
            object["applied_to"]
        ));
    }
    Ok(ColourModelMetadata {
        legend: parse_status_names(
            "image_status_names",
            &object["image_status_names"],
            &ColourImageStatus::NAMES,
        )?,
        response_legend: if with_response {
            parse_status_names(
                "camera_response_status_names",
                &object["camera_response_status_names"],
                &ColourResponseStatus::NAMES,
            )?
        } else {
            Vec::new()
        },
        view_direction_legend: if with_terms {
            parse_status_names(
                "point_view_direction_status_names",
                &object["point_view_direction_status_names"],
                &crate::ViewDirectionStatus::NAMES,
            )?
        } else {
            Vec::new()
        },
        calibration: parse_calibration(&object["calibration"], version)?,
    })
}

/// Where `given` first differs from `expected`, as a sentence naming the
/// path: a key that is extra or missing, or a value that differs.
fn first_difference(path: &str, given: &Value, expected: &Value) -> String {
    match (given, expected) {
        (Value::Object(g), Value::Object(e)) => {
            if let Some(extra) = g.keys().find(|k| !e.contains_key(*k)) {
                return format!("{path} has the key {extra}, which the format does not define");
            }
            for (key, want) in e {
                match g.get(key) {
                    None => return format!("{path} has no {key}"),
                    Some(got) if got != want => {
                        return first_difference(&format!("{path}.{key}"), got, want)
                    }
                    Some(_) => {}
                }
            }
            format!("{path} differs")
        }
        (Value::Array(g), Value::Array(e)) if g.len() == e.len() => g
            .iter()
            .zip(e)
            .enumerate()
            .find(|(_, (got, want))| got != want)
            .map(|(i, (got, want))| first_difference(&format!("{path}[{i}]"), got, want))
            .unwrap_or_else(|| format!("{path} differs")),
        _ => format!("{path} is {given}, and the format states {expected}"),
    }
}

/// The canonical code of each stored status code of the column `column`
/// (`image_status`, `camera_response_status` or
/// `point_view_direction_status`), resolved through `legend`;
/// a code past the legend's end is refused.
pub(crate) fn resolve_status(column: &str, codes: &[u8], legend: &[u8]) -> Result<Vec<u8>, String> {
    codes
        .iter()
        .enumerate()
        .map(|(i, &code)| {
            legend.get(code as usize).copied().ok_or_else(|| {
                format!(
                    "colour_model/{column} row {i} is {code}, past the {} names its legend gives",
                    legend.len()
                )
            })
        })
        .collect()
}

/// Whether `value` has the one spelling a file stores: not `-0`, and where it
/// is `NaN`, the bit pattern [`COLOUR_MODEL_NAN`].
fn has_canonical_bits(value: f32) -> bool {
    if value.is_nan() {
        value.to_bits() == COLOUR_MODEL_NAN.to_bits()
    } else {
        !(value == 0.0 && value.is_sign_negative())
    }
}

/// Refuse the column `name` where one of its `values` is not in the one
/// spelling a file stores ([`has_canonical_bits`]).
fn canonical_column(name: &str, mut values: impl Iterator<Item = f32>) -> Result<(), String> {
    match values.position(|v| !has_canonical_bits(v)) {
        Some(at) => Err(format!(
            "colour_model/{name} holds -0 or a NaN of another bit pattern than 0x7FC00000 at \
             value {at}; a file stores +0 and that one NaN"
        )),
        None => Ok(()),
    }
}

/// Validate a colour model against the image and camera counts of the
/// reconstruction it belongs to.
///
/// Checks that each column has its shape for `image_count` images and
/// `camera_count` cameras; that every exposure offset, channel offset,
/// vignetting coefficient, covered radius, response coefficient and covered
/// level is finite; that each image's channel offsets sum to zero within
/// [`COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE`]; that no covered radius is
/// negative; that every covered level is in `0 ..= 255`; that every
/// camera's response is strictly increasing
/// ([`colour_response_is_increasing`]); that a camera whose response is not
/// calibrated has a coefficient of `0`; that every status is a canonical
/// [`ColourImageStatus`] or [`ColourResponseStatus`] code;
/// that an image that is not calibrated holds the identity record, exposure
/// and channel offsets `0` and standard errors `NaN`; that a calibrated
/// image's two standard errors, of its exposure offset and of its channel
/// offsets, are both finite and not negative or both `NaN`; that no value is `-0` and every `NaN` has the bit pattern
/// `0x7FC00000` ([`ColourModelColumns::canonicalize`] makes them so); and
/// that the calibration record is present exactly when some
/// image is calibrated, with one connected set per image, a held-out
/// leftover that is finite and not negative, in stops and, where it is
/// stated, in stored levels, options in their ranges, a colour test,
/// where it holds one, whose values keep the rules of [`StoredColourTest`],
/// and view-direction figures, where it holds them, in the ranges
/// [`ViewDirectionTermFigures`] gives.
///
/// Read, write and verify all route through this, so the three enforce the
/// same rules.
pub fn validate_colour_model(
    columns: &ColourModelColumns,
    image_count: usize,
    camera_count: usize,
) -> Result<(), String> {
    let (n, c) = (image_count, camera_count);
    let shapes: [(&str, &[usize], Vec<usize>); 10] = [
        (
            "image_exposure_offsets",
            columns.image_exposure_offsets.shape(),
            vec![n],
        ),
        (
            "image_channel_offsets_rgb",
            columns.image_channel_offsets_rgb.shape(),
            vec![n, 3],
        ),
        ("image_status", columns.image_status.shape(), vec![n]),
        (
            "image_exposure_offset_standard_errors",
            columns.image_exposure_offset_standard_errors.shape(),
            vec![n],
        ),
        (
            "image_channel_offset_standard_errors",
            columns.image_channel_offset_standard_errors.shape(),
            vec![n],
        ),
        (
            "camera_vignetting_rgb_r2_r4_r6",
            columns.camera_vignetting_rgb_r2_r4_r6.shape(),
            vec![c, 3, 3],
        ),
        (
            "camera_vignetting_covered_radii",
            columns.camera_vignetting_covered_radii.shape(),
            vec![c],
        ),
        (
            "camera_response_q2",
            columns.camera_response_q2.shape(),
            vec![c],
        ),
        (
            "camera_response_covered_levels",
            columns.camera_response_covered_levels.shape(),
            vec![c],
        ),
        (
            "camera_response_status",
            columns.camera_response_status.shape(),
            vec![c],
        ),
    ];
    for (name, shape, expected) in shapes {
        if shape != expected.as_slice() {
            return Err(format!(
                "colour_model/{name} has shape {shape:?}, not {expected:?} for {n} images and \
                 {c} cameras"
            ));
        }
    }

    // One spelling per value: no `-0`, and one bit pattern for `NaN`.
    canonical_column(
        "image_exposure_offsets",
        columns.image_exposure_offsets.iter().copied(),
    )?;
    canonical_column(
        "image_channel_offsets_rgb",
        columns.image_channel_offsets_rgb.iter().copied(),
    )?;
    canonical_column(
        "image_exposure_offset_standard_errors",
        columns
            .image_exposure_offset_standard_errors
            .iter()
            .copied(),
    )?;
    canonical_column(
        "image_channel_offset_standard_errors",
        columns.image_channel_offset_standard_errors.iter().copied(),
    )?;
    canonical_column(
        "camera_vignetting_rgb_r2_r4_r6",
        columns.camera_vignetting_rgb_r2_r4_r6.iter().copied(),
    )?;
    canonical_column(
        "camera_vignetting_covered_radii",
        columns.camera_vignetting_covered_radii.iter().copied(),
    )?;
    canonical_column(
        "camera_response_q2",
        columns.camera_response_q2.iter().copied(),
    )?;
    canonical_column(
        "camera_response_covered_levels",
        columns.camera_response_covered_levels.iter().copied(),
    )?;

    let mut calibrated_images = 0usize;
    for i in 0..n {
        let exposure = columns.image_exposure_offsets[i];
        let channels = [0, 1, 2].map(|k| columns.image_channel_offsets_rgb[[i, k]]);
        let errors = [
            columns.image_exposure_offset_standard_errors[i],
            columns.image_channel_offset_standard_errors[i],
        ];
        if !exposure.is_finite() {
            return Err(format!(
                "colour_model/image_exposure_offsets row {i} is not finite: {exposure}"
            ));
        }
        if channels.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "colour_model/image_channel_offsets_rgb row {i} is not finite: {channels:?}"
            ));
        }
        let sum: f32 = channels.iter().sum();
        if sum.abs() > COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE {
            return Err(format!(
                "colour_model/image_channel_offsets_rgb row {i} sums to {sum} stops, and the \
                 three channel offsets of an image sum to 0 (within \
                 {COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE})"
            ));
        }
        let code = columns.image_status[i];
        let Some(status) = ColourImageStatus::from_code(code) else {
            return Err(format!(
                "colour_model/image_status row {i} is {code}, past the {} names its legend gives",
                ColourImageStatus::ALL.len()
            ));
        };
        match status {
            ColourImageStatus::NotCalibrated => {
                if exposure != 0.0 || channels.iter().any(|&v| v != 0.0) {
                    return Err(format!(
                        "image {i} is not calibrated and its record is exposure offset \
                         {exposure}, channel offsets {channels:?}; an image that is not \
                         calibrated holds the identity record, all 0"
                    ));
                }
                if errors.iter().any(|e| !e.is_nan()) {
                    return Err(format!(
                        "image {i} is not calibrated and its standard errors are {errors:?} \
                         (exposure offset, channel offsets); an image that is not \
                         calibrated has no fitted record (expected NaN)"
                    ));
                }
            }
            ColourImageStatus::Calibrated => {
                calibrated_images += 1;
                let all_nan = errors.iter().all(|e| e.is_nan());
                let all_known = errors.iter().all(|e| e.is_finite() && *e >= 0.0);
                if !all_nan && !all_known {
                    return Err(format!(
                        "image {i}'s standard errors are {errors:?} (exposure offset, channel \
                         offsets); they are two finite values that are not negative, or two \
                         NaN where they are not known"
                    ));
                }
            }
        }
    }
    for k in 0..c {
        if columns
            .camera_vignetting_rgb_r2_r4_r6
            .index_axis(ndarray::Axis(0), k)
            .iter()
            .any(|a| !a.is_finite())
        {
            return Err(format!(
                "colour_model/camera_vignetting_rgb_r2_r4_r6 camera {k} is not finite"
            ));
        }
        let radius = columns.camera_vignetting_covered_radii[k];
        if !(radius.is_finite() && radius >= 0.0) {
            return Err(format!(
                "colour_model/camera_vignetting_covered_radii row {k} is {radius}; a covered \
                 radius is finite and not negative"
            ));
        }
        let coefficient = columns.camera_response_q2[k];
        if !coefficient.is_finite() {
            return Err(format!(
                "colour_model/camera_response_q2 row {k} is not finite: {coefficient}"
            ));
        }
        let level = columns.camera_response_covered_levels[k];
        if !(level.is_finite() && (0.0..=255.0).contains(&level)) {
            return Err(format!(
                "colour_model/camera_response_covered_levels row {k} is {level}; a covered \
                 level is finite and from 0 to 255"
            ));
        }
        let code = columns.camera_response_status[k];
        let Some(status) = ColourResponseStatus::from_code(code) else {
            return Err(format!(
                "colour_model/camera_response_status row {k} is {code}, past the {} names its \
                 legend gives",
                ColourResponseStatus::ALL.len()
            ));
        };
        if status == ColourResponseStatus::NotCalibrated && coefficient != 0.0 {
            return Err(format!(
                "camera {k}'s response is not calibrated and its coefficient is {coefficient}; \
                 a response that is not calibrated has a coefficient of 0"
            ));
        }
        if !colour_response_is_increasing(coefficient, level) {
            return Err(format!(
                "camera {k}'s response, coefficient {coefficient} to the covered level {level}, \
                 is not strictly increasing: two stored values would stand for one light"
            ));
        }
    }

    let what = format!("{SECTION}'s calibration");
    let Some(record) = &columns.calibration else {
        if calibrated_images > 0 {
            return Err(format!(
                "{what}.state is \"not_calibrated\", but {calibrated_images} images are \
                 calibrated; the state is \"calibrated\" exactly when some image is"
            ));
        }
        return Ok(());
    };
    if calibrated_images == 0 {
        return Err(format!(
            "{what}.state is \"calibrated\", but no image is calibrated; the state is \
             \"calibrated\" exactly when some image is"
        ));
    }
    if record.image_connected_sets.len() != n {
        return Err(format!(
            "{what}.image_connected_sets has {} entries, not one for each of the {n} images",
            record.image_connected_sets.len()
        ));
    }
    let leftovers = record.held_out_leftover_stops_rgb.into_iter().chain([
        record.held_out_leftover_common_stops,
        record.held_out_leftover_chromatic_stops,
    ]);
    for (name, value) in [
        "held_out_leftover_stops_rgb[0]",
        "held_out_leftover_stops_rgb[1]",
        "held_out_leftover_stops_rgb[2]",
        "held_out_leftover_common_stops",
        "held_out_leftover_chromatic_stops",
    ]
    .into_iter()
    .zip(leftovers)
    {
        if !(value.is_finite() && value >= 0.0 && has_canonical_bits(value)) {
            return Err(format!(
                "{what}.{name} is {value}; a held-out leftover is a finite number of stops, 0 \
                 or more, with 0 stored as +0"
            ));
        }
    }
    if let Some(levels) = record.held_out_leftover_levels_rgb {
        for (channel, value) in levels.into_iter().enumerate() {
            if !(value.is_finite() && value >= 0.0 && has_canonical_bits(value)) {
                return Err(format!(
                    "{what}.held_out_leftover_levels_rgb[{channel}] is {value}; a held-out \
                     leftover is a finite number of stored levels, 0 or more, with 0 stored as +0"
                ));
            }
        }
    }
    let measured = [
        record.held_out_view_spread_common_stops,
        record.held_out_view_spread_chromatic_stops,
        record.held_out_record_variance_ratio_common,
        record.held_out_record_variance_ratio_chromatic,
    ];
    for (key, value) in MEASURED_KEYS.into_iter().zip(measured) {
        let Some(value) = value else { continue };
        if !(value.is_finite() && value >= 0.0 && has_canonical_bits(value)) {
            return Err(format!(
                "{what}.{key} is {value}; it is a finite number, 0 or more, with 0 stored as +0"
            ));
        }
    }
    let options = &record.options;
    let refuse = |why: String| Err(format!("{what}.options.{why}"));
    if options.min_observations < 2 {
        return refuse(format!(
            "min_observations is {}; it is at least 2",
            options.min_observations
        ));
    }
    if options.min_texels < 1 {
        return refuse("min_texels is 0; it is at least 1".to_string());
    }
    if !(options.trim_share > 0.0 && options.trim_share <= 1.0) {
        return refuse(format!(
            "trim_share is {}; it is greater than 0 and at most 1",
            options.trim_share
        ));
    }
    if options.max_rounds < 1 {
        return refuse("max_rounds is 0; it is at least 1".to_string());
    }
    if !(options.tolerance_stops.is_finite()
        && options.tolerance_stops >= 0.0
        && has_canonical_bits(options.tolerance_stops))
    {
        return refuse(format!(
            "tolerance_stops is {}; it is a finite number, 0 or more",
            options.tolerance_stops
        ));
    }
    validate_sampler(
        &format!("{what}.options"),
        options.sampler,
        options.anisotropic_threshold,
    )?;
    match &record.colour_test {
        None => {}
        Some(test) => validate_colour_test(&format!("{what}.colour_test"), test)?,
    }
    match &record.view_direction_term {
        None => Ok(()),
        Some(figures) => {
            validate_view_direction_figures(&format!("{what}.view_direction_term"), figures)
        }
    }
}

/// Refuse the figures the view-direction terms were fitted under, the
/// calibration's `view_direction_term` named `what`, where one is out of the
/// range [`ViewDirectionTermFigures`] gives it.
fn validate_view_direction_figures(
    what: &str,
    figures: &ViewDirectionTermFigures,
) -> Result<(), String> {
    for (key, value) in [
        ("leftover_stops", figures.leftover_stops),
        (
            "leftover_without_term_stops",
            figures.leftover_without_term_stops,
        ),
        ("coefficient_spread_stops", figures.coefficient_spread_stops),
        ("gain_noise_factor", figures.gain_noise_factor),
    ] {
        if !(value.is_finite() && value >= 0.0 && has_canonical_bits(value)) {
            return Err(format!(
                "{what}.{key} is {value}; it is a finite number, 0 or more, with 0 stored as +0"
            ));
        }
    }
    let (with, without) = (figures.leftover_stops, figures.leftover_without_term_stops);
    if without == 0.0 {
        return Err(format!(
            "{what}.leftover_without_term_stops is 0; it is greater than 0"
        ));
    }
    if with > without {
        return Err(format!(
            "{what}.leftover_stops is {with}, more than the {without} of \
             leftover_without_term_stops; the terms leave no more than there is without them"
        ));
    }
    for (key, value) in [
        ("min_views", u64::from(figures.min_views)),
        ("point_count", figures.point_count),
    ] {
        if value < 1 {
            return Err(format!("{what}.{key} is 0; it is at least 1"));
        }
    }
    Ok(())
}

/// Refuse a sampler and threshold, of the options object `what`, that do not
/// go together: `per_view` with a finite threshold, every other sampler with
/// none.
fn validate_sampler(
    what: &str,
    sampler: ReadingSampler,
    threshold: Option<f64>,
) -> Result<(), String> {
    match (sampler, threshold) {
        (ReadingSampler::PerView, Some(a))
            if a.is_finite() && !(a == 0.0 && a.is_sign_negative()) =>
        {
            Ok(())
        }
        (ReadingSampler::PerView, other) => Err(format!(
            "{what}.anisotropic_threshold is {other:?}; with the sampler \"per_view\" it is a \
             finite number"
        )),
        (_, None) => Ok(()),
        (sampler, Some(a)) => Err(format!(
            "{what}.anisotropic_threshold is {a} with the sampler {sampler:?}; it is null for \
             every sampler but \"per_view\""
        )),
    }
}

/// Refuse a stored colour test, the calibration's `colour_test` named `what`,
/// whose values break a rule of the format: a resolution of at least 2,
/// noise floors finite and not negative, `1` and `0` per plane where they
/// were not fitted, a bar finite and not negative or none, a minimum region
/// from 1 to one texel more than a tile holds and exactly that where there
/// is no bar, at least `min_null_pairs` null views where they came from
/// near-identical pairs, and options in their ranges, with every value in
/// its one spelling.
fn validate_colour_test(what: &str, test: &StoredColourTest) -> Result<(), String> {
    let r = u64::from(test.resolution);
    if r < 2 {
        return Err(format!(
            "{what}.resolution is {r}; a tile is at least 2 texels a side"
        ));
    }
    for (p, plane) in test.noise_floor_variances_levels2.iter().enumerate() {
        for (k, &floor) in plane.iter().enumerate() {
            if !(floor.is_finite() && floor >= 0.0 && has_canonical_bits(floor)) {
                return Err(format!(
                    "{what}.noise_floor_variances_levels2[{p}][{k}] is {floor}; a noise floor \
                     is a finite variance, 0 or more, with 0 stored as +0"
                ));
            }
        }
    }
    if !test.noise_floors_fitted && test.noise_floor_variances_levels2 != [[1.0, 0.0]; 3] {
        return Err(format!(
            "{what}.noise_floor_variances_levels2 is {:?} with noise_floors_fitted false; \
             floors that were not fitted are 1 and 0 in each plane",
            test.noise_floor_variances_levels2
        ));
    }
    let past_a_tile = r * r + 1;
    let min_region = u64::from(test.min_region_texels);
    match test.bar {
        Some(bar) if !(bar.is_finite() && bar >= 0.0 && has_canonical_bits(bar)) => {
            return Err(format!(
                "{what}.bar is {bar}; the bar is a finite number, 0 or more, with 0 stored as \
                 +0, or null"
            ));
        }
        None if min_region != past_a_tile => {
            return Err(format!(
                "{what}.min_region_texels is {min_region} with no bar; with no bar it is \
                 {past_a_tile}, one texel more than a tile of {r} by {r} holds"
            ));
        }
        _ => {}
    }
    if !(1..=past_a_tile).contains(&min_region) {
        return Err(format!(
            "{what}.min_region_texels is {min_region}; it is from 1 to {past_a_tile}, one \
             texel more than a tile of {r} by {r} holds"
        ));
    }
    let options = &test.options;
    if test.null_source == ColourTestNullSource::NearIdenticalPairs
        && test.null_view_count < options.min_null_pairs
    {
        return Err(format!(
            "{what}.null_view_count is {} from near-identical pairs, fewer than its \
             options.min_null_pairs, {}; with fewer the null is read from every view",
            test.null_view_count, options.min_null_pairs
        ));
    }
    let options_what = format!("{what}.options");
    for (name, q) in [
        ("texel_quantile", options.texel_quantile),
        ("view_quantile", options.view_quantile),
    ] {
        if !(q > 0.0 && q < 1.0) {
            return Err(format!(
                "{options_what}.{name} is {q}; it is greater than 0 and less than 1"
            ));
        }
    }
    if !(options.pair_max_angle_deg > 0.0 && options.pair_max_angle_deg <= 180.0) {
        return Err(format!(
            "{options_what}.pair_max_angle_deg is {}; it is greater than 0 and at most 180",
            options.pair_max_angle_deg
        ));
    }
    if !(options.pair_max_scale_ratio.is_finite() && options.pair_max_scale_ratio >= 1.0) {
        return Err(format!(
            "{options_what}.pair_max_scale_ratio is {}; it is finite and at least 1",
            options.pair_max_scale_ratio
        ));
    }
    validate_sampler(
        &options_what,
        options.sampler,
        options.anisotropic_threshold,
    )
}
