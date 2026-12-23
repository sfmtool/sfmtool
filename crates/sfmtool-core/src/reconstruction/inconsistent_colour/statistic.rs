// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The per-texel statistic of clearing inconsistent colour: how far one
//! view's colour at a texel lies from what the point's other views agree on,
//! over the error expected of that difference.
//!
//! `specs/core/reconstruction/clear-inconsistent-colour.md` § "The
//! statistic" is the design. [`compare`] reads `q` for the views of one
//! point, [`fit_rows`] and [`fit_noise_floors`] fit the two noise floors of
//! the expected error to the reconstruction's own differences, with each
//! view's tile gain (`tile_gain`) divided out first.

use std::borrow::Cow;

use super::direction_term::DirectionTerm;
use super::POSITION_TOLERANCE_TEXELS;
use crate::numeric::{leave_one_out_medians, median, median_in_place, splitmix64};
use crate::reconstruction::colour_model::{
    srgb_encode, ColourCalibrationRecord, ImageRecordStandardErrors,
};

/// The level-and-chroma basis differences are taken in: `Y = (R+G+B)/√3`,
/// `C1 = (R−B)/√2`, `C2 = (R−2G+B)/√6`, as rows over R, G and B.
pub(super) const BASIS: [[f32; 3]; 3] = [
    [0.577_350_26, 0.577_350_26, 0.577_350_26],
    [0.707_106_77, 0.0, -0.707_106_77],
    [0.408_248_3, -0.816_496_6, 0.408_248_3],
];

/// The blurs, as Gaussian standard deviations in texels, a view's blur is
/// rounded to, so that the views of a point are compared at few distinct
/// blurs.
const BLUR_LEVELS: [f32; 8] = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The fewest texel rows the noise floors are fitted to. With fewer the
/// floors are [`FALLBACK_NOISE_FLOOR_LEVELS`].
pub(super) const MIN_FIT_ROWS: usize = 200;

/// The noise floor, in stored levels, of a reconstruction with too few texel
/// rows to fit one: one step of the stored 8-bit value.
pub(super) const FALLBACK_NOISE_FLOOR_LEVELS: f32 = 1.0;

/// The most texel rows the noise floors are fitted to, sampled evenly over
/// the reconstruction's views.
pub(super) const MAX_FIT_ROWS: usize = 500_000;

/// A row is left out of a round of the noise-floor fit where its squared
/// difference is over this many times the round's prediction: the 0.99
/// quantile of a χ² of one degree of freedom.
const FIT_TRIM: f64 = 6.635;

/// The mean of the squared values a unit normal takes under [`FIT_TRIM`],
/// by which a trimmed mean square is brought back to the variance.
const FIT_TRIM_FACTOR: f64 = 0.9247;

/// The rounds of the noise-floor fit.
const FIT_ROUNDS: usize = 8;

/// One view of a point as the statistic reads it.
#[derive(Debug, Clone)]
pub(super) struct View {
    /// The observation's row of the reconstruction's tracks.
    pub row: usize,
    /// Per texel, row-major: whether the view is read there: its tile
    /// carries data, the photograph is not clipped under it, and for a
    /// measured point the surface's geometry lets the camera see it.
    pub read: Vec<bool>,
    /// Whether the view is of a point with a measured patch surface, read
    /// through that surface.
    pub measured: bool,
    /// Per texel, the colour in the common colour space, sRGB encoded to
    /// stored levels and not clamped. Meaningful where `read`.
    pub encoded: Vec<[f32; 3]>,
    /// Per texel, the squared slope of the encoded common colour against
    /// the stored value, the mean of the three channels.
    pub slope2: Vec<f32>,
    /// Photograph pixels per grid pixel at the tile's centre.
    pub scale: f32,
    /// The unit direction from the patch to the camera.
    pub direction: [f64; 3],
    /// The same direction in the patch's frame: along its `u` axis, its `v`
    /// axis and its normal.
    pub direction_in_patch: [f32; 3],
    /// The view-direction term the view is compared through, fitted to its
    /// point's other views; `None` where the view is compared with none.
    pub direction_term: Option<DirectionTerm>,
    /// The squared standard errors of the image's colour record.
    pub record_variance: RecordVariance,
}

/// The squared standard errors of an image's colour record, in stops²: of
/// its exposure offset, which moves the three channels' log gains together,
/// and of each of its channel offsets, which sum to zero
/// ([`ImageRecordStandardErrors`]). Their errors are independent, so the
/// covariance of the record's error in the three channels is
/// `exposure 11ᵀ + (3/2) channel P`, with `P = I − 11ᵀ/3`, and it is linear
/// in the two: a mean of records' covariances is the covariance of the mean
/// of their variances.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct RecordVariance {
    /// The exposure offset's squared standard error.
    pub exposure: f32,
    /// Each channel offset's squared standard error.
    pub channel: f32,
}

impl RecordVariance {
    /// The squared standard errors of `errors`, `0` where one is not known.
    pub(super) fn of(errors: ImageRecordStandardErrors) -> Self {
        let square = |e: f32| if e.is_finite() { e * e } else { 0.0 };
        Self {
            exposure: square(errors.exposure_offset_stops),
            channel: square(errors.channel_offset_stops),
        }
    }

    /// `self + factor · other`, part by part.
    fn plus(self, factor: f32, other: Self) -> Self {
        Self {
            exposure: self.exposure + factor * other.exposure,
            channel: self.channel + factor * other.channel,
        }
    }

    /// The variance of `Σ_c v_c e_c`, `e_c` the record's error in the log
    /// gain of channel `c`, in stops: `vᵀ (exposure 11ᵀ + (3/2) channel P) v`,
    /// which is `exposure (Σ v)² + (3/2) channel (Σ v² − (Σ v)²/3)`.
    fn along(self, v: [f32; 3]) -> f32 {
        let sum = v[0] + v[1] + v[2];
        let squares = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        self.exposure * sum * sum + 1.5 * self.channel * (squares - sum * sum / 3.0)
    }
}

/// What [`compare`] reads of one view.
#[derive(Debug, Clone, Default)]
pub(super) struct Compared {
    /// Per texel, `q`: the sum over the three planes of the squared
    /// position-tolerant difference over its expected error. `0` where not
    /// `ok`.
    pub q: Vec<f32>,
    /// Per texel, the level plane's signed difference over its expected
    /// error.
    pub level: Vec<f32>,
    /// Per texel, whether the view was compared there: it is read there and
    /// another view gives a consensus.
    pub ok: Vec<bool>,
}

/// The terms of the expected error that hold for a whole reconstruction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ErrorModel {
    /// Per plane, the two noise floors as variances in stored levels²: one
    /// that does not depend on the view's scale, and one that falls as the
    /// sampler averages photograph pixels.
    pub floors: [[f32; 2]; 3],
    /// The calibration's held-out leftover common to the channels, stops,
    /// without the errors of the half fits' image records
    /// ([`Self::with_floors`]).
    pub common_stops: f32,
    /// The calibration's held-out leftover per channel less the mean of
    /// the three, stops, without the same errors.
    pub chromatic_stops: f32,
}

impl ErrorModel {
    /// The model with the noise floors `floors` and the leftover of
    /// `calibration`, zero where there is none.
    ///
    /// The held-out residuals the leftover is the spread of are read through
    /// half fits, so they hold the errors of those fits' image records,
    /// whose share the calibration gives
    /// (`ColourCalibrationRecord::held_out_record_variance_ratio`). The
    /// records' error in a difference is a term of its own of the expected
    /// variance ([`RecordVariance`]), at the size each image's own record
    /// has, so that part is taken out of the leftover here. A calibration
    /// that did not measure it has the leftover taken whole.
    pub(super) fn with_floors(
        floors: [[f32; 2]; 3],
        calibration: Option<&ColourCalibrationRecord>,
    ) -> Self {
        let without_records = |stops: fn(&ColourCalibrationRecord) -> f32| {
            calibration.map_or(0.0, |c| {
                stops(c) / (1.0 + c.held_out_record_variance_ratio.unwrap_or(0.0)).sqrt()
            })
        };
        Self {
            floors,
            common_stops: without_records(|c| c.held_out_leftover_common_stops),
            chromatic_stops: without_records(|c| c.held_out_leftover_chromatic_stops),
        }
    }
}

/// A view's blur in texels from its photograph pixels per grid pixel: half a
/// texel where the photograph has at least one pixel per texel, half a
/// photograph pixel where it has fewer, rounded to a blur level.
pub(super) fn view_blur(scale: f32) -> f32 {
    let scale = if scale.is_finite() { scale } else { 1.0 };
    let blur = 0.5 * (1.0 / scale.max(1e-3)).max(1.0);
    nearest_level(|level| (level / blur).ln().abs())
}

/// The blur level `distance` is smallest at.
pub(super) fn nearest_level(distance: impl Fn(f32) -> f32) -> f32 {
    let mut best = BLUR_LEVELS[0];
    for level in BLUR_LEVELS {
        if distance(level) < distance(best) {
            best = level;
        }
    }
    best
}

/// `values` blurred from the blur `from` to the blur `to`, in texels, over
/// the texels `weights` marks, each output the weighted mean of its
/// neighbourhood; `values` as they are where `to` is not larger. The border
/// reflects.
pub(super) fn blur_to<'a>(
    values: &'a [[f32; 3]],
    weights: &[bool],
    r: usize,
    from: f32,
    to: f32,
) -> Cow<'a, [[f32; 3]]> {
    if to <= from + 1e-6 || r == 0 {
        return Cow::Borrowed(values);
    }
    let sigma = (to * to - from * from).sqrt();
    let radius = (4.0 * sigma).ceil() as isize;
    let kernel: Vec<f32> = (-radius..=radius)
        .map(|k| (-0.5 * (k as f32 / sigma).powi(2)).exp())
        .collect();
    // The texel a reflected index lands on.
    let reflect = |i: isize| -> usize {
        let period = 2 * r as isize;
        let m = i.rem_euclid(period);
        (if m < r as isize { m } else { period - 1 - m }) as usize
    };
    // Four planes: the three weighted channels and the weight.
    let mut planes: Vec<[f32; 4]> = (0..r * r)
        .map(|k| {
            if weights[k] {
                [values[k][0], values[k][1], values[k][2], 1.0]
            } else {
                [0.0; 4]
            }
        })
        .collect();
    let mut pass = vec![[0.0_f32; 4]; r * r];
    for horizontal in [true, false] {
        for y in 0..r {
            for x in 0..r {
                let mut sum = [0.0_f32; 4];
                for (k, weight) in (-radius..=radius).zip(&kernel) {
                    let at = if horizontal {
                        y * r + reflect(x as isize + k)
                    } else {
                        reflect(y as isize + k) * r + x
                    };
                    for c in 0..4 {
                        sum[c] += weight * planes[at][c];
                    }
                }
                pass[y * r + x] = sum;
            }
        }
        std::mem::swap(&mut planes, &mut pass);
    }
    Cow::Owned(
        planes
            .iter()
            .map(|p| {
                let den = p[3].max(1e-6);
                [p[0] / den, p[1] / den, p[2] / den]
            })
            .collect(),
    )
}

/// The variance of the median of `m` independent normal values over the
/// variance of one, for `m` from 1 to 32, the median of an even count being
/// the mean of the two middle values. Each was read by numerical integration
/// over the density of the middle order statistics, the two middle ones
/// jointly for an even count. The value for three is `1 − √3/π`.
const MEDIAN_VARIANCES: [f32; 32] = [
    1.0, 0.5, 0.448_671, 0.298_200, 0.286_834, 0.214_743, 0.210_447, 0.168_182, 0.166_101,
    0.138_328, 0.137_162, 0.117_518, 0.116_799, 0.102_170, 0.101_695, 0.090_378, 0.090_047,
    0.081_032, 0.080_791, 0.073_441, 0.073_260, 0.067_152, 0.067_012, 0.061_857, 0.061_746,
    0.057_337, 0.057_247, 0.053_434, 0.053_359, 0.050_028, 0.049_966, 0.047_031,
];

/// The variance of the median of `m` independent normal values over the
/// variance of one: [`MEDIAN_VARIANCES`] up to 32, and past it
/// `(π/2 − c/m)/m`, with `c` 0.677 for an odd count and 2.12 for an even
/// one, which the integrated values from 33 to 64 fit to within 0.03% of the
/// variance. An even count's `m` times its variance is the smaller, its
/// median being the mean of two values rather than one; both tend to `π/2`.
/// `m = 0` is taken as 1.
pub(super) fn median_variance(m: usize) -> f32 {
    match m {
        0 => 1.0,
        m if m <= MEDIAN_VARIANCES.len() => MEDIAN_VARIANCES[m - 1],
        m => {
            let c = if m % 2 == 1 { 0.677 } else { 2.12 };
            let m = m as f32;
            (std::f32::consts::FRAC_PI_2 - c / m) / m
        }
    }
}

/// The variance of a view less a median of `others` other views, over the
/// variance of one view: one plus the median's ([`median_variance`]), since
/// the view is not among the values the median is taken over.
fn consensus_factor(others: usize) -> f32 {
    1.0 + median_variance(others)
}

/// Stored levels per stop of gain at the encoded level `encoded`.
pub(super) fn levels_per_stop(encoded: f32) -> f32 {
    let linear = sfmtool_sfmr_format::colour_srgb_decode(encoded.max(0.0));
    let slope = if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 / 2.4 * linear.powf(1.0 / 2.4)
    };
    std::f32::consts::LN_2 * 255.0 * slope
}

pub(super) fn to_planes(rgb: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|p| BASIS[p][0] * rgb[0] + BASIS[p][1] * rgb[1] + BASIS[p][2] * rgb[2])
}

/// Per view of `views`, the per-texel and per-channel median of the other
/// views over the texels `members` marks of each, and how many they are. A
/// view that is not a member at a texel takes the median of all that are.
/// `NaN` where no other view is a member.
fn leave_one_out_consensus(
    tiles: &[Cow<'_, [[f32; 3]]>],
    members: &[&[bool]],
    wanted: &[bool],
    texels: usize,
    consensus: &mut [Vec<[f32; 3]>],
    others: &mut [Vec<u16>],
) {
    let n = tiles.len();
    let mut owners: Vec<usize> = Vec::with_capacity(n);
    let mut values: Vec<f32> = Vec::with_capacity(n);
    let mut order: Vec<usize> = Vec::new();
    let mut out: Vec<f32> = vec![0.0; n];
    for t in 0..texels {
        owners.clear();
        owners.extend((0..n).filter(|&k| members[k][t]));
        let count = owners.len();
        let outsider = (0..n).any(|j| wanted[j] && !members[j][t]);
        for c in 0..3 {
            values.clear();
            values.extend(owners.iter().map(|&k| tiles[k][t][c]));
            leave_one_out_medians(&values, &mut order, &mut out[..count]);
            for (slot, &k) in owners.iter().enumerate() {
                if wanted[k] {
                    consensus[k][t][c] = out[slot];
                }
            }
            if outsider {
                let all = median(&values);
                for j in (0..n).filter(|&j| wanted[j] && !members[j][t]) {
                    consensus[j][t][c] = all;
                }
            }
        }
        for j in (0..n).filter(|&j| wanted[j]) {
            others[j][t] = (count - usize::from(members[j][t])).min(usize::from(u16::MAX)) as u16;
        }
    }
}

/// Per view of `views` and per texel, the mean over the other views that
/// `members` marks there of the squared standard errors of their images'
/// colour records, per channel: the record error the view's consensus
/// carries, before the median's factor. Zero where no other view is a
/// member.
///
/// The consensus is a median of values with unequal variances, whose
/// variance turns on the density of the values near their centre: for many
/// normal values of variances `σ_k²`, it is `v(m)` ([`median_variance`])
/// times `(mean_k 1/σ_k)⁻²`. With `σ_k² = N + R_k`, the noise `N`, the same
/// for each view, and each one's record variance `R_k`, that is
/// `v(m) (N + mean_k R_k)` to first order in `R_k / N`, and at most that, by
/// the inequality of the power means. So the record variances are averaged, which is exact to
/// first order where the noise is the larger part and errs wide where it is
/// not. For one or two other views, whose median is their mean, it is exact.
fn consensus_record_variances(
    views: &[&View],
    members: &[&[bool]],
    texels: usize,
) -> Vec<Vec<RecordVariance>> {
    let n = views.len();
    let parts = |v: RecordVariance| [v.exposure, v.channel].map(f64::from);
    let mut means = vec![vec![RecordVariance::default(); texels]; n];
    for t in 0..texels {
        let mut sum = [0.0_f64; 2];
        let mut count = 0_usize;
        for (view, member) in views.iter().zip(members) {
            if member[t] {
                count += 1;
                for (sum, variance) in sum.iter_mut().zip(parts(view.record_variance)) {
                    *sum += variance;
                }
            }
        }
        for j in 0..n {
            let own = members[j][t];
            let others = count - usize::from(own);
            if others == 0 {
                continue;
            }
            let own_parts = parts(views[j].record_variance);
            let [exposure, channel] = [0, 1].map(|k| {
                let rest = sum[k] - if own { own_parts[k] } else { 0.0 };
                (rest.max(0.0) / others as f64) as f32
            });
            means[j][t] = RecordVariance { exposure, channel };
        }
    }
    means
}

/// The expected variance of a view's difference from its consensus at one
/// texel, per plane, without the noise floors: the calibration's leftover
/// carried through the encoding at the consensus colour, times the
/// consensus factor, plus the record error of the view's image and that of
/// the consensus: the mean `consensus_record_variance` of the other views'
/// record variances ([`consensus_record_variances`]) times the median's
/// variance factor ([`median_variance`]). Returns it with the consensus
/// factor.
///
/// With `gain_divided`, for a view with a gain common to its channels
/// divided out of its light, the terms are those the division leaves: no
/// common leftover, and of the chromatic leftover and the record error the
/// part not common to the channels. A gain is read from the light summed
/// over the channels, so an error of `e_c` stops in channel `c` moves it by
/// `Σ_c ℓ_c e_c`, `ℓ_c` the channel's share of the linear light at the
/// consensus colour; the gain divides that out, and `e_c − Σ_d ℓ_d e_d` is
/// left in each channel. For the record error, which every view of the
/// image shares, the image's trend is what divides it out, for the view and
/// for each view of its consensus alike. An error of the exposure offset is
/// the same in each channel, so the division leaves none of it.
fn model_variance(
    consensus: [f32; 3],
    others: usize,
    record_variance: RecordVariance,
    consensus_record_variance: RecordVariance,
    model: &ErrorModel,
    gain_divided: bool,
) -> ([f32; 3], f32) {
    let a = consensus.map(levels_per_stop);
    let record = record_variance.plus(median_variance(others), consensus_record_variance);
    if !gain_divided {
        return model_variance_at(a, others, record, [0.0; 3], model);
    }
    let light = consensus.map(|e| sfmtool_sfmr_format::colour_srgb_decode(e.max(0.0)));
    let total: f32 = light.iter().sum();
    let shares = if total > 0.0 {
        light.map(|l| l / total)
    } else {
        [0.0; 3]
    };
    let divided = ErrorModel {
        common_stops: 0.0,
        ..*model
    };
    model_variance_at(a, others, record, shares, &divided)
}

/// [`model_variance`] given the stored levels per stop of gain `a` at the
/// consensus colour ([`levels_per_stop`] of each channel), the record
/// variance `record_variance` of the view's difference from its consensus,
/// the view's own and the consensus's together, and each channel's share
/// `shares` of the gain divided out of the view, all zero where none is.
/// The record error moves the plane by `Σ_c v_c e_c` too, with the
/// variance [`RecordVariance::along`]: its exposure part moves the three
/// channels together and its channel part sums to zero over them, as the
/// leftover's two parts do.
///
/// The chromatic leftover `κ_x` is the spread of each channel's error, in
/// stops, less the mean of the three ([`ErrorModel::chromatic_stops`]), so
/// the three errors sum to zero: their covariance is `(3/2) κ_x² P`, with
/// `P = I − 11ᵀ/3`, whose diagonal gives each channel the variance `κ_x²`.
/// A plane that moves by `Σ_c v_c e_c` moves with the variance
/// `(3/2) κ_x² (Σ_c v_c² − (Σ_c v_c)²/3)`, which is zero for the level plane
/// on a grey, where every `a_c` is the same.
fn model_variance_at(
    a: [f32; 3],
    others: usize,
    record_variance: RecordVariance,
    shares: [f32; 3],
    model: &ErrorModel,
) -> ([f32; 3], f32) {
    let factor = consensus_factor(others);
    let (kc2, kx2) = (
        model.common_stops * model.common_stops,
        model.chromatic_stops * model.chromatic_stops,
    );
    let variance = [0, 1, 2].map(|p| {
        let u = BASIS[p];
        let w = u[0] * a[0] + u[1] * a[1] + u[2] * a[2];
        let common = w * w;
        // An error of `e_c` stops moves the plane by
        // `Σ_c u_c a_c (e_c − Σ_d ℓ_d e_d)`, which is `Σ_c v_c e_c` with
        // `v_c = u_c a_c − ℓ_c w`.
        let v = [0, 1, 2].map(|c| u[c] * a[c] - shares[c] * w);
        let sum = v[0] + v[1] + v[2];
        let chromatic = 1.5 * (v.iter().map(|v| v * v).sum::<f32>() - sum * sum / 3.0);
        let record = record_variance.along(v);
        (kc2 * common + kx2 * chromatic) * factor + record
    });
    (variance, factor)
}

/// The expected variance of a view's difference from its consensus at one
/// texel, per plane: the two noise floors of `model` carried through the
/// squared slope `slope2` of the view's encoding, the scale-dependent one at
/// the share `keep` the view's scale leaves of it ([`averaging`]), times the
/// consensus factor of `others` other views, plus the calibration's leftover
/// at the colour `consensus`, the record error `record_variance` of the
/// view's image and that of its consensus, from the mean
/// `consensus_record_variance` of the other views' record variances
/// ([`model_variance`]).
pub(super) fn expected_variance(
    consensus: [f32; 3],
    others: usize,
    slope2: f32,
    keep: f32,
    record_variance: RecordVariance,
    consensus_record_variance: RecordVariance,
    model: &ErrorModel,
) -> [f32; 3] {
    expected_variance_at(
        consensus.map(levels_per_stop),
        others,
        slope2,
        keep,
        record_variance,
        consensus_record_variance,
        model,
    )
}

/// [`expected_variance`] given the stored levels per stop of gain `a` at
/// the consensus colour ([`levels_per_stop`] of each channel), for a caller
/// that reads one consensus colour against several views.
pub(super) fn expected_variance_at(
    a: [f32; 3],
    others: usize,
    slope2: f32,
    keep: f32,
    record_variance: RecordVariance,
    consensus_record_variance: RecordVariance,
    model: &ErrorModel,
) -> [f32; 3] {
    let record = record_variance.plus(median_variance(others), consensus_record_variance);
    let (variance, _) = model_variance_at(a, others, record, [0.0; 3], model);
    let noise = noise_variance(others, slope2, keep, model);
    [0, 1, 2].map(|p| noise[p] + variance[p])
}

/// The photographs' noise in [`expected_variance`], per plane: the part
/// that is independent from sample to sample, without the calibration's
/// leftover and the record error.
pub(super) fn noise_variance(
    others: usize,
    slope2: f32,
    keep: f32,
    model: &ErrorModel,
) -> [f32; 3] {
    let factor = consensus_factor(others);
    model
        .floors
        .map(|floors| (floors[0] + floors[1] * keep) * slope2 * factor)
}

/// The part of `value` outside the range `lo ..= hi`: zero inside it, the
/// signed distance to it outside.
pub(super) fn outside_range(value: f32, lo: f32, hi: f32) -> f32 {
    if value > hi {
        value - hi
    } else if value < lo {
        value - lo
    } else {
        0.0
    }
}

/// The share of the scale-dependent noise floor a view at `scale`
/// photograph pixels per grid pixel keeps: `min(1, 1/scale²)`.
pub(super) fn averaging(scale: f32) -> f32 {
    let scale = if scale.is_finite() { scale } else { 1.0 };
    (1.0 / scale.max(1e-3).powi(2)).min(1.0)
}

/// A change of the light of an encoded colour by a gain common to its
/// channels. Over the power segment of the encoding it is an affine map of
/// the encoded value, `(e + 0.055 · 255) g^(1/2.4) − 0.055 · 255`, so a tile
/// is scaled without a decode of each value; [`scale_light`] gives the rest.
#[derive(Debug, Clone, Copy)]
pub(super) struct LightGain {
    factor: f32,
    encoded_factor: f32,
}

impl LightGain {
    /// The change by `stops`.
    pub(super) fn of_stops(stops: f32) -> Self {
        Self {
            factor: stops.exp2(),
            encoded_factor: (stops / 2.4).exp2(),
        }
    }

    pub(super) fn apply(self, encoded: f32) -> f32 {
        const OFFSET: f32 = 0.055 * 255.0;
        const POWER_SEGMENT: f32 = 0.040_45 * 255.0;
        let scaled = (encoded + OFFSET) * self.encoded_factor - OFFSET;
        if encoded > POWER_SEGMENT && scaled > POWER_SEGMENT {
            scaled
        } else {
            scale_light(encoded, self.factor)
        }
    }
}

/// The consensus the level plane of view `j` is read against at one texel,
/// where the view has a view-direction term.
#[derive(Debug, Clone, Copy)]
struct DirectedConsensus {
    /// The per-channel median of the other views, each with its light
    /// changed by what the term says the patch differs in brightness between
    /// its direction and view `j`'s. `NaN` where no other view is a member.
    rgb: [f32; 3],
    /// The variance of the error of that change, in stops², at the mean
    /// direction of those views.
    variance: f32,
}

/// Per texel, the [`DirectedConsensus`] of view `j` through its term `term`,
/// over the texels `members` marks of the other views' tiles `tiles`.
fn directed_consensus(
    j: usize,
    term: &DirectionTerm,
    views: &[&View],
    tiles: &[Cow<'_, [[f32; 3]]>],
    members: &[&[bool]],
    texels: usize,
) -> Vec<DirectedConsensus> {
    let own = views[j].direction_in_patch;
    let gains: Vec<LightGain> = (views.iter())
        .map(|view| LightGain::of_stops(term.stops_between(view.direction_in_patch, own)))
        .collect();
    let mut values: [Vec<f32>; 3] = Default::default();
    (0..texels)
        .map(|t| {
            values.iter_mut().for_each(Vec::clear);
            let mut direction = [0.0_f32; 3];
            for k in (0..views.len()).filter(|&k| k != j && members[k][t]) {
                for c in 0..3 {
                    values[c].push(gains[k].apply(tiles[k][t][c]));
                    direction[c] += views[k].direction_in_patch[c];
                }
            }
            let count = values[0].len().max(1) as f32;
            DirectedConsensus {
                rgb: [0, 1, 2].map(|c| median_in_place(&mut values[c])),
                variance: term.variance_between(direction.map(|d| d / count), own),
            }
        })
        .collect()
}

/// `q` of each view of `views` against the leave-one-out consensus of the
/// others.
///
/// `read[j]` are the texels view `j` is compared on and `members[j]` the
/// texels it gives to the others' consensus. The view and the others are
/// compared at the larger of the view's own blur and the median blur of the
/// others, each one that is sharper blurred up to it. The difference is the
/// part of the view's value outside the range its consensus takes within
/// [`POSITION_TOLERANCE_TEXELS`] of the texel, per plane, over the expected
/// error of `model`.
///
/// The level plane of a view with a view-direction term
/// ([`View::direction_term`]) is read against the other views each brought
/// to the brightness the term predicts from the view's own direction
/// ([`directed_consensus`]). Its expected error holds the share of the common
/// leftover the term leaves, and the variance of the prediction. The chroma
/// planes are read as those of a view with no term.
pub(super) fn compare(
    views: &[&View],
    read: &[&[bool]],
    members: &[&[bool]],
    r: usize,
    model: &ErrorModel,
) -> Vec<Compared> {
    let n = views.len();
    let texels = r * r;
    let mut compared: Vec<Compared> = (0..n)
        .map(|_| Compared {
            q: vec![0.0; texels],
            level: vec![0.0; texels],
            ok: vec![false; texels],
        })
        .collect();
    if n < 2 {
        return compared;
    }
    let blur: Vec<f32> = views.iter().map(|view| view_blur(view.scale)).collect();
    let level_of: Vec<f32> = (0..n)
        .map(|j| {
            let rest: Vec<f32> = (0..n).filter(|&k| k != j).map(|k| blur[k]).collect();
            let level = blur[j].max(median(&rest));
            nearest_level(|l| (l - level).abs())
        })
        .collect();
    let mut consensus = vec![vec![[f32::NAN; 3]; texels]; n];
    let mut others = vec![vec![0_u16; texels]; n];
    let mut directed: Vec<Option<Vec<DirectedConsensus>>> = vec![None; n];
    let mut own: Vec<Cow<'_, [[f32; 3]]>> = Vec::with_capacity(n);
    let mut levels = level_of.clone();
    levels.sort_by(f32::total_cmp);
    levels.dedup();
    for &level in &levels {
        let wanted: Vec<bool> = level_of.iter().map(|&l| l == level).collect();
        let blurred: Vec<Cow<'_, [[f32; 3]]>> = (0..n)
            .map(|k| blur_to(&views[k].encoded, members[k], r, blur[k], level))
            .collect();
        leave_one_out_consensus(
            &blurred,
            members,
            &wanted,
            texels,
            &mut consensus,
            &mut others,
        );
        for j in (0..n).filter(|&j| wanted[j]) {
            directed[j] = (views[j].direction_term.as_ref())
                .map(|term| directed_consensus(j, term, views, &blurred, members, texels));
        }
    }
    for j in 0..n {
        own.push(blur_to(&views[j].encoded, read[j], r, blur[j], level_of[j]));
    }
    let consensus_records = consensus_record_variances(views, members, texels);
    for j in 0..n {
        let planes: Vec<[f32; 3]> = (0..texels)
            .map(|t| {
                if others[j][t] >= 1 {
                    let mut planes = to_planes(consensus[j][t]);
                    if let Some(directed) = &directed[j] {
                        planes[0] = to_planes(directed[t].rgb)[0];
                    }
                    planes
                } else {
                    [f32::NAN; 3]
                }
            })
            .collect();
        // The error of the level plane of a view with a term: the common
        // leftover the term leaves in place of the whole.
        let directed_model = views[j].direction_term.map(|term| ErrorModel {
            common_stops: model.common_stops * term.leftover_share.max(0.0).sqrt(),
            ..*model
        });
        let keep = averaging(views[j].scale);
        let out = &mut compared[j];
        for t in (0..texels).filter(|&t| read[j][t] && others[j][t] >= 1) {
            let (y, x) = (t / r, t % r);
            let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            let reach = POSITION_TOLERANCE_TEXELS;
            for ny in y.saturating_sub(reach)..=(y + reach).min(r - 1) {
                for nx in x.saturating_sub(reach)..=(x + reach).min(r - 1) {
                    let near = planes[ny * r + nx];
                    for p in 0..3 {
                        // A comparison with `NaN` is false, so a texel with
                        // no consensus widens nothing.
                        if near[p] < lo[p] {
                            lo[p] = near[p];
                        }
                        if near[p] > hi[p] {
                            hi[p] = near[p];
                        }
                    }
                }
            }
            let value = to_planes(own[j][t]);
            let mut expected = expected_variance(
                consensus[j][t],
                usize::from(others[j][t]),
                views[j].slope2[t],
                keep,
                views[j].record_variance,
                consensus_records[j][t],
                model,
            );
            if let (Some(directed), Some(directed_model)) = (&directed[j], &directed_model) {
                let a = directed[t].rgb.map(levels_per_stop);
                let per_stop = BASIS[0][0] * a[0] + BASIS[0][1] * a[1] + BASIS[0][2] * a[2];
                expected[0] = expected_variance_at(
                    a,
                    usize::from(others[j][t]),
                    views[j].slope2[t],
                    keep,
                    views[j].record_variance,
                    consensus_records[j][t],
                    directed_model,
                )[0] + directed[t].variance * per_stop * per_stop;
            }
            let mut q = 0.0;
            for p in 0..3 {
                let difference = outside_range(value[p], lo[p], hi[p]);
                let z = difference / expected[p].max(1e-12).sqrt();
                if p == 0 {
                    out.level[t] = z;
                }
                q += z * z;
            }
            out.q[t] = q;
            out.ok[t] = true;
        }
    }
    compared
}

/// The columns of one plane's noise-floor fit.
const FIT_COLUMNS: usize = 5;

/// Texel rows the noise floors are fitted to: per plane the squared plain
/// difference from the consensus, the five regressors of its expected
/// variance, and the part of that variance that is not fitted.
#[derive(Debug, Clone, Default)]
pub(super) struct FitRows {
    squared: Vec<[f32; 3]>,
    regressors: Vec<[[f32; FIT_COLUMNS]; 3]>,
    fixed: Vec<[f32; 3]>,
    /// Whether the row's consensus is the median of at least two other
    /// views.
    several: Vec<bool>,
}

impl FitRows {
    /// Appends one row whose consensus is a median of several views.
    #[cfg(test)]
    pub(super) fn push_for_test(
        &mut self,
        squared: [f32; 3],
        regressors: [[f32; FIT_COLUMNS]; 3],
        fixed: [f32; 3],
    ) {
        self.squared.push(squared);
        self.regressors.push(regressors);
        self.fixed.push(fixed);
        self.several.push(true);
    }

    pub(super) fn append(&mut self, mut other: Self) {
        self.squared.append(&mut other.squared);
        self.regressors.append(&mut other.regressors);
        self.fixed.append(&mut other.fixed);
        self.several.append(&mut other.several);
    }

    pub(super) fn len(&self) -> usize {
        self.squared.len()
    }
}

/// The encoded value `encoded` of a colour channel with its light times
/// `factor`. The linear segment of the encoding scales with the light, so a
/// value at or under zero is scaled as it is, unclamped.
pub(super) fn scale_light(encoded: f32, factor: f32) -> f32 {
    let linear = sfmtool_sfmr_format::colour_srgb_decode(encoded);
    if linear <= 0.0 {
        encoded * factor
    } else {
        srgb_encode(linear * factor)
    }
}

/// `view`'s encoded colours and squared slopes with the light of every
/// texel divided by `2^gain`, `gain` in stops. Each slope is carried
/// through the change of the encoded value, by a difference of half a level
/// each way.
fn with_gain_divided(view: &View, gain: f32) -> (Cow<'_, [[f32; 3]]>, Cow<'_, [f32]>) {
    if gain == 0.0 || !gain.is_finite() {
        return (
            Cow::Borrowed(view.encoded.as_slice()),
            Cow::Borrowed(view.slope2.as_slice()),
        );
    }
    let factor = (-gain).exp2();
    let encoded: Vec<[f32; 3]> = (view.encoded.iter())
        .map(|rgb| rgb.map(|e| scale_light(e, factor)))
        .collect();
    let slope2: Vec<f32> = (view.encoded.iter().zip(&view.slope2))
        .map(|(rgb, &slope2)| {
            let ratio2: f32 = (rgb.iter())
                .map(|&e| (scale_light(e + 0.5, factor) - scale_light(e - 0.5, factor)).powi(2))
                .sum::<f32>()
                / 3.0;
            slope2 * ratio2
        })
        .collect();
    (Cow::Owned(encoded), Cow::Owned(slope2))
}

/// The texel rows of one point for the noise-floor fit: each view's plain
/// difference from the leave-one-out median of the others, with no blur
/// matching and no position tolerance, at the share `share` of its compared
/// texels, chosen by a hash of the point, the view and the texel.
///
/// `gains` holds, per view, the gain in stops divided out of the view's
/// light before the differences are taken (`TileGains::shrunk`), and a view
/// past its end has none divided out: a gain every texel of a tile shares is
/// not noise from sample to sample.
///
/// The terms of `model` that are not fitted are taken off each row, but
/// for a view with a gain divided out the calibration's common leftover is
/// not among them. That leftover is the spread of a view's brightness
/// against its point's other views that the colour model does not explain,
/// the part a gain common to the channels divides out: the image's trend in
/// full, and of the tile's own deviation from it all but the share `1 − w`
/// its reading's noise holds back. What that share leaves, `(1 − w)² σ_i²`,
/// is at most a quarter of the noise of the gain's reading, `k s²/n`, itself
/// the texels' own noise over their count, so it is left to the floors. Nor
/// is the part of the chromatic leftover or of the image's record error
/// that moves the gain, which the gain and the image's trend divide out
/// ([`model_variance`]); of the chromatic leftover's part the gain leaves
/// the share `1 − w`, within the same bound.
///
/// The regressors are, each times the consensus factor: the squared slope of
/// the encoding; the same times `min(1, 1/s²)` for a view at `s` photograph
/// pixels per grid pixel; the squared gradient of the consensus; the same
/// over `s²`; and its squared Laplacian. The last three take up what
/// registration error and blur add, which the position-tolerant statistic
/// then leaves out, so that the first two are noise floors. The Laplacian
/// is read from the texel's eight neighbours, without the texel's own
/// consensus value: that value's deviation is part of the row's difference,
/// so a Laplacian that held it would grow with the difference on noise
/// alone and take up part of the noise.
pub(super) fn fit_rows(
    point: u32,
    views: &[&View],
    gains: &[f32],
    r: usize,
    model: &ErrorModel,
    share: f64,
) -> FitRows {
    let n = views.len();
    let texels = r * r;
    let mut rows = FitRows::default();
    if n < 2 {
        return rows;
    }
    let mut tiles: Vec<Cow<'_, [[f32; 3]]>> = Vec::with_capacity(n);
    let mut slopes: Vec<Cow<'_, [f32]>> = Vec::with_capacity(n);
    for (j, view) in views.iter().enumerate() {
        let (encoded, slope2) = with_gain_divided(view, gains.get(j).copied().unwrap_or(0.0));
        tiles.push(encoded);
        slopes.push(slope2);
    }
    let members: Vec<&[bool]> = views.iter().map(|view| view.read.as_slice()).collect();
    let mut consensus = vec![vec![[f32::NAN; 3]; texels]; n];
    let mut others = vec![vec![0_u16; texels]; n];
    leave_one_out_consensus(
        &tiles,
        &members,
        &vec![true; n],
        texels,
        &mut consensus,
        &mut others,
    );
    let consensus_records = consensus_record_variances(views, &members, texels);
    let threshold = (share.clamp(0.0, 1.0) * u64::MAX as f64) as u64;
    for j in 0..n {
        let planes: Vec<[f32; 3]> = (0..texels)
            .map(|t| {
                if others[j][t] >= 1 {
                    to_planes(consensus[j][t])
                } else {
                    [f32::NAN; 3]
                }
            })
            .collect();
        let at = |y: usize, x: usize| planes[y * r + x];
        let scale = if views[j].scale.is_finite() {
            views[j].scale
        } else {
            1.0
        };
        let inverse = 1.0 / scale.max(1e-3).powi(2);
        let gain_divided = j < gains.len();
        for t in (0..texels).filter(|&t| views[j].read[t] && others[j][t] >= 1) {
            let mut state = (u64::from(point) << 40) ^ ((views[j].row as u64) << 12) ^ t as u64;
            if splitmix64(&mut state) > threshold {
                continue;
            }
            let (y, x) = (t / r, t % r);
            let value = to_planes(tiles[j][t]);
            let (variance, factor) = model_variance(
                consensus[j][t],
                usize::from(others[j][t]),
                views[j].record_variance,
                consensus_records[j][t],
                model,
                gain_divided,
            );
            let slope2 = slopes[j][t];
            let mut row = ([0.0; 3], [[0.0; FIT_COLUMNS]; 3], variance);
            for p in 0..3 {
                // Central differences of the consensus, zero at the border
                // and where a neighbour has no consensus.
                let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
                let gx = if x >= 1 && x + 1 < r {
                    finite((at(y, x + 1)[p] - at(y, x - 1)[p]) / 2.0)
                } else {
                    0.0
                };
                let gy = if y >= 1 && y + 1 < r {
                    finite((at(y + 1, x)[p] - at(y - 1, x)[p]) / 2.0)
                } else {
                    0.0
                };
                // The Laplacian from the eight neighbours: the diagonal
                // sum less the side sum, which is the five-point Laplacian
                // of any quadratic, without the texel's own consensus value.
                let laplacian = if x >= 1 && x + 1 < r && y >= 1 && y + 1 < r {
                    finite(
                        at(y - 1, x - 1)[p]
                            + at(y - 1, x + 1)[p]
                            + at(y + 1, x - 1)[p]
                            + at(y + 1, x + 1)[p]
                            - at(y, x - 1)[p]
                            - at(y, x + 1)[p]
                            - at(y - 1, x)[p]
                            - at(y + 1, x)[p],
                    )
                } else {
                    0.0
                };
                let gradient2 = gx * gx + gy * gy;
                let difference = value[p] - planes[t][p];
                row.0[p] = difference * difference;
                row.1[p] = [
                    slope2 * factor,
                    inverse.min(1.0) * slope2 * factor,
                    gradient2 * factor,
                    gradient2 * inverse * factor,
                    laplacian * laplacian * factor,
                ];
            }
            rows.squared.push(row.0);
            rows.regressors.push(row.1);
            rows.fixed.push(row.2);
            rows.several.push(others[j][t] >= 2);
        }
    }
    rows
}

/// The non-negative `b` that minimises `|A b − y|²` given `AᵀA`, `Aᵀy`: the
/// best of the solutions of the normal equations over every subset of the
/// columns that is feasible.
fn non_negative_least_squares(
    ata: &[[f64; FIT_COLUMNS]; FIT_COLUMNS],
    aty: &[f64; FIT_COLUMNS],
) -> [f64; FIT_COLUMNS] {
    let mut best = ([0.0; FIT_COLUMNS], 0.0_f64);
    for subset in 1_usize..(1 << FIT_COLUMNS) {
        let columns: Vec<usize> = (0..FIT_COLUMNS).filter(|i| subset >> i & 1 == 1).collect();
        let k = columns.len();
        // Gaussian elimination with partial pivoting on the subset's normal
        // equations.
        let mut m = vec![vec![0.0_f64; k + 1]; k];
        for (a, &i) in columns.iter().enumerate() {
            for (b, &j) in columns.iter().enumerate() {
                m[a][b] = ata[i][j];
            }
            m[a][k] = aty[i];
        }
        let mut singular = false;
        for col in 0..k {
            let pivot = (col..k)
                .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
                .unwrap_or(col);
            if m[pivot][col].abs() <= 1e-12 * ata[columns[col]][columns[col]].abs().max(1e-300) {
                singular = true;
                break;
            }
            m.swap(col, pivot);
            let pivot_row = m[col].clone();
            for (row, values) in m.iter_mut().enumerate() {
                if row != col {
                    let f = values[col] / pivot_row[col];
                    for (value, pivot) in values.iter_mut().zip(&pivot_row).skip(col) {
                        *value -= f * pivot;
                    }
                }
            }
        }
        if singular {
            continue;
        }
        let solution: Vec<f64> = (0..k).map(|a| m[a][k] / m[a][a]).collect();
        if solution.iter().any(|b| !b.is_finite() || *b < 0.0) {
            continue;
        }
        // The residual less `yᵀy`, which every subset shares.
        let mut residual = 0.0;
        for (a, &i) in columns.iter().enumerate() {
            residual -= 2.0 * solution[a] * aty[i];
            for (b, &j) in columns.iter().enumerate() {
                residual += solution[a] * ata[i][j] * solution[b];
            }
        }
        if residual < best.1 {
            let mut b = [0.0; FIT_COLUMNS];
            for (a, &i) in columns.iter().enumerate() {
                b[i] = solution[a];
            }
            best = (b, residual);
        }
    }
    best.0
}

/// The two noise floors per plane, as variances in stored levels², fitted to
/// `rows`: non-negative least squares of each row's squared difference over
/// [`FIT_TRIM_FACTOR`] less its fixed variance on its regressors, each row
/// scaled by one over the predicted variance, over the rows whose squared
/// difference is under [`FIT_TRIM`] times the prediction, repeated
/// [`FIT_ROUNDS`] times. `None` with fewer than [`MIN_FIT_ROWS`] rows.
///
/// A row's target is not clipped at zero: where the fixed variance is near
/// or above the floors, a row whose noise came out low has a negative
/// target, and clipping it while keeping the high ones would fit the floors
/// high. Only the coefficients are held non-negative.
///
/// The rows whose consensus is a median of at least two other views are
/// used where there are enough of them, and every row otherwise.
pub(super) fn fit_noise_floors(rows: &FitRows) -> Option<[[f32; 2]; 3]> {
    let several = rows.several.iter().filter(|&&s| s).count();
    let all = several < MIN_FIT_ROWS;
    let used: Vec<usize> = (0..rows.len())
        .filter(|&i| all || rows.several[i])
        .collect();
    if used.len() < MIN_FIT_ROWS {
        return None;
    }
    let mut floors = [[0.0_f32; 2]; 3];
    for (p, floor) in floors.iter_mut().enumerate() {
        let squared: Vec<f32> = used.iter().map(|&i| rows.squared[i][p]).collect();
        let first: Vec<f32> = used.iter().map(|&i| rows.regressors[i][p][0]).collect();
        let mut b = [0.0_f64; FIT_COLUMNS];
        // The median of a χ² of one degree of freedom is 0.455 of its mean.
        b[0] = f64::from(median(&squared)) / 0.455 / f64::from(median(&first)).max(1e-12);
        for _ in 0..FIT_ROUNDS {
            let mut ata = [[0.0_f64; FIT_COLUMNS]; FIT_COLUMNS];
            let mut aty = [0.0_f64; FIT_COLUMNS];
            for &i in &used {
                let x = rows.regressors[i][p].map(f64::from);
                let fixed = f64::from(rows.fixed[i][p]);
                let y = f64::from(rows.squared[i][p]);
                let predicted: f64 = (0..FIT_COLUMNS).map(|c| x[c] * b[c]).sum::<f64>() + fixed;
                // A row with no finite positive prediction, or over the trim,
                // is left out.
                let within = predicted > 0.0 && y < FIT_TRIM * predicted;
                if !within {
                    continue;
                }
                let weight = 1.0 / predicted;
                let target = (y / FIT_TRIM_FACTOR - fixed) * weight;
                for c in 0..FIT_COLUMNS {
                    aty[c] += x[c] * weight * target;
                    for d in 0..FIT_COLUMNS {
                        ata[c][d] += x[c] * weight * x[d] * weight;
                    }
                }
            }
            b = non_negative_least_squares(&ata, &aty);
            if b[0] + b[1] <= 0.0 {
                b[0] = 1e-3;
            }
        }
        *floor = [b[0] as f32, b[1] as f32];
    }
    Some(floors)
}
