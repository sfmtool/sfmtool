// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The brightness gains the noise-floor fit divides out of each view before
//! it fits the floors.
//!
//! `specs/core/reconstruction/clear-inconsistent-colour.md` § "The tile
//! gains divided out before the fit" is the design. A view's tile is
//! brighter or darker as a whole than its point's other views by a gain the
//! colour model does not explain: partly its photograph's, partly the
//! tile's own. Every texel of the tile shares that gain, so it is not noise
//! from sample to sample, and the floors are fitted on the differences with
//! it divided out. [`read_gains`] reads each view's gain against the median
//! of all its point's views, [`TileGains::fit`] reads the images' trends
//! and spreads from those gains, and [`TileGains::shrunk`] gives the gain
//! divided out of one view: its image's trend plus its own deviation from
//! it, shrunk by the share of that deviation its image's spread says is the
//! tile's own.

use super::statistic::View;
use crate::numeric::{median, median_variance};

/// The side, in texels, of the square blocks the two interleaved halves of
/// a tile alternate in, as on a chessboard. Halves that alternate every few
/// texels each cover the whole tile, so the two see the same part of the
/// surface; a block of four texels is wider than the blur of a view read at
/// a photograph pixel or more per texel (half a texel), so the two halves
/// share few of the same pixels.
const HALF_BLOCK_TEXELS: usize = 4;

/// The median of a χ² of one degree of freedom, by which the median of
/// squared normal differences is brought to their mean.
pub(in crate::reconstruction) const MEDIAN_CHI2_1: f64 = 0.454_936;

/// The standard deviation of a normal over the median of its absolute
/// deviations from its median.
const MAD_TO_SD: f32 = 1.482_6;

/// `n` times the variance of the square of a standard deviation read as
/// [`MAD_TO_SD`] times the median absolute deviation of `n` normal values,
/// over the fourth power of the true one. The median absolute deviation's
/// variance is `σ² / (4 n f²)` at the half-normal density `f` at its median,
/// `0.619 σ² / n`; so the spread's is `1.360 σ² / n` and its square's
/// `4 · 1.360 σ⁴ / n`.
const MAD_SQUARED_VARIANCE: f32 = 5.44;

/// One view's gain as [`read_gains`] reads it against the per-texel median
/// of its point's views, itself among them, in stops: base-2 logarithms of
/// the ratio of the view's light, summed over the three channels, to that
/// median.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::reconstruction) struct GainReading {
    /// The median of the per-texel ratios over the view's texels.
    pub gain: f32,
    /// The robust spread of the per-texel ratios: [`MAD_TO_SD`] times their
    /// median absolute deviation from `gain`.
    pub spread: f32,
    /// The texels the ratios were read at.
    pub texels: usize,
    /// The medians of the ratios over the two interleaved halves of the
    /// tile, and how many texels each holds, where both hold one.
    pub halves: Option<([f32; 2], [usize; 2])>,
    /// The median, over the view's texels, of how many views the median
    /// there was taken over, the view among them where it is a member.
    pub views: usize,
}

impl GainReading {
    /// The variance of the gain from its texels' noise, `factor` times their
    /// squared spread over their count ([`TileGains::noise_factor`]).
    pub(in crate::reconstruction) fn noise2(&self, factor: f32) -> f32 {
        factor * self.spread * self.spread / self.texels.max(1) as f32
    }
}

/// The variance of a view's own deviation less the median of `views`
/// deviations, itself among them, over the variance of one, less one: the
/// median's variance over one's ([`median_variance`]) less twice its
/// covariance with each of the values it is the median of (`1/n` of the
/// variance, for normal values).
fn reference_factor(views: usize) -> f32 {
    median_variance(views) - 2.0 / views.max(1) as f32
}

/// The linear light of an encoded colour, summed over its channels.
fn light(encoded: [f32; 3]) -> f32 {
    encoded
        .iter()
        .map(|&e| sfmtool_sfmr_format::colour_srgb_decode(e))
        .sum()
}

/// Which of the two interleaved halves of a tile of `r` × `r` texels, 0 or
/// 1, texel `t` (row-major) is in: the tile's blocks of
/// [`HALF_BLOCK_TEXELS`] alternate between them.
pub(in crate::reconstruction) fn tile_half(t: usize, r: usize) -> usize {
    (t / r / HALF_BLOCK_TEXELS + t % r / HALF_BLOCK_TEXELS) % 2
}

/// Per view of `views`, its gain against the per-texel median of the light
/// of every view read there ([`GainReading`]).
pub(super) fn read_gains(views: &[&View], r: usize) -> Vec<Option<GainReading>> {
    read_light_gains(
        views.len(),
        r * r,
        |_| true,
        |k, t| views[k].read[t].then(|| light(views[k].encoded[t])),
        |t| tile_half(t, r),
    )
}

/// Per view of a point's `n`, its gain against the per-texel median of the
/// light of every member view read there ([`GainReading`]), read at the
/// texels at least two members read with light above zero; `None` for a view
/// with no such texel. The median is common to the point's views, so the
/// gains of two of them differ by how their light differs.
///
/// `member(k)` is whether view `k` is one the medians are taken over; a view
/// that is not is read against the members' medians and moves none of them.
/// `light(k, t)` is view `k`'s linear light at texel `t`, of one channel or
/// summed over the channels, `None` where it does not read the texel, and
/// `half(t)` which of the tile's two interleaved halves the texel is in
/// ([`tile_half`]).
pub(in crate::reconstruction) fn read_light_gains(
    n: usize,
    texels: usize,
    member: impl Fn(usize) -> bool,
    light: impl Fn(usize, usize) -> Option<f32>,
    half: impl Fn(usize) -> usize,
) -> Vec<Option<GainReading>> {
    let mut ratios: Vec<Vec<f32>> = vec![Vec::new(); n];
    let mut halves: Vec<[Vec<f32>; 2]> = vec![[Vec::new(), Vec::new()]; n];
    let mut counts: Vec<Vec<f32>> = vec![Vec::new(); n];
    let mut lights: Vec<(usize, f32)> = Vec::with_capacity(n);
    let mut values: Vec<f32> = Vec::with_capacity(n);
    for t in 0..texels {
        lights.clear();
        lights.extend(
            (0..n)
                .filter_map(|k| Some((k, light(k, t)?)))
                .filter(|&(_, l)| l > 0.0),
        );
        values.clear();
        values.extend(lights.iter().filter(|&&(k, _)| member(k)).map(|&(_, l)| l));
        if values.len() < 2 {
            continue;
        }
        let reference = median(&values);
        let half = half(t);
        for &(k, l) in &lights {
            let ratio = (l / reference).log2();
            ratios[k].push(ratio);
            halves[k][half].push(ratio);
            counts[k].push(values.len() as f32);
        }
    }
    (0..n)
        .map(|k| {
            if ratios[k].is_empty() {
                return None;
            }
            let gain = median(&ratios[k]);
            let deviations: Vec<f32> = ratios[k].iter().map(|&v| (v - gain).abs()).collect();
            let [a, b] = &halves[k];
            Some(GainReading {
                gain,
                spread: MAD_TO_SD * median(&deviations),
                texels: ratios[k].len(),
                halves: (!a.is_empty() && !b.is_empty())
                    .then(|| ([median(a), median(b)], [a.len(), b.len()])),
                views: median(&counts[k]) as usize,
            })
        })
        .collect()
}

/// The variance of a gain from its own texels' noise over its texels' squared
/// spread over their count, from how far the gains of the two halves of each
/// tile of `readings` differ. Without two halves to compare, the factor of
/// the median of independent normal values.
pub(in crate::reconstruction) fn gain_noise_factor<'a>(
    readings: impl Iterator<Item = &'a GainReading>,
) -> f32 {
    let ratios: Vec<f64> = readings
        .filter_map(|g| {
            let ([a, b], [na, nb]) = g.halves?;
            let den = f64::from(g.spread).powi(2) * (1.0 / na as f64 + 1.0 / nb as f64);
            (den > 0.0).then(|| f64::from(a - b).powi(2) / den)
        })
        .collect();
    if ratios.is_empty() {
        std::f32::consts::FRAC_PI_2
    } else {
        (median(&ratios) / MEDIAN_CHI2_1) as f32
    }
}

/// What the noise-floor fit divides out of each view: per image, the trend
/// of its views' gains and the spread of their deviations from it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct TileGains {
    /// Per image, its views' median gain, in stops: one gain per photograph.
    pub trend: Vec<f32>,
    /// Per image, the variance of its views' own deviations from its trend,
    /// in stops².
    pub spread2: Vec<f32>,
    /// The same pooled over every image.
    pub pooled2: f32,
    /// The variance of a view's gain from its own texels' noise over its
    /// texels' squared spread over their count.
    pub noise_factor: f32,
}

impl TileGains {
    /// Gains that divide nothing out, for `image_count` images.
    pub(super) fn none(image_count: usize) -> Self {
        Self {
            trend: vec![0.0; image_count],
            spread2: vec![0.0; image_count],
            pooled2: 0.0,
            noise_factor: 0.0,
        }
    }

    /// The trends and spreads of `image_count` images from `readings`, each
    /// a view's image and its [`GainReading`].
    ///
    /// The noise of one view's gain is `k s² / n` for the spread `s` of its
    /// `n` texels' ratios; `k` takes up that neighbouring texels are not
    /// independent, and is read from how far the gains of the two halves of
    /// each tile differ. An image's trend is the median of its views' gains.
    /// A view's gain less its image's trend is its own deviation, plus the
    /// noise of its gain, less the deviation of the median it was read
    /// against: its variance is `σ_i² + k s²/n + b(n) σ̄²`, `b(n)` that
    /// median's share ([`reference_factor`]) and `σ̄²` the pooled spread.
    /// Each spread is read by moments from that, with the variance taken
    /// robustly ([`MAD_TO_SD`] times the median absolute deviation) so that
    /// glare or an occluder in a few tiles does not widen it, and the median
    /// of the other two terms over the image's views taken off. An image's
    /// spread is then drawn toward the pooled one by the share of its
    /// sampling variance (that of the pooled spread over its views' count)
    /// in that plus the spread of the images' spreads beyond their sampling
    /// variance, so an image with few views takes about the pooled spread.
    pub(super) fn fit(readings: &[(u32, GainReading)], image_count: usize) -> Self {
        let mut gains = Self::none(image_count);
        if readings.is_empty() {
            return gains;
        }
        gains.noise_factor = gain_noise_factor(readings.iter().map(|(_, g)| g));
        let mut per_image: Vec<Vec<usize>> = vec![Vec::new(); image_count];
        for (k, (image, _)) in readings.iter().enumerate() {
            if let Some(views) = per_image.get_mut(*image as usize) {
                views.push(k);
            }
        }
        for (i, views) in per_image.iter().enumerate() {
            if !views.is_empty() {
                let values: Vec<f32> = views.iter().map(|&k| readings[k].1.gain).collect();
                gains.trend[i] = median(&values);
            }
        }
        let deviation: Vec<f32> = readings
            .iter()
            .map(|(image, g)| g.gain - gains.trend.get(*image as usize).copied().unwrap_or(0.0))
            .collect();
        let noise: Vec<f32> = readings
            .iter()
            .map(|(_, g)| g.noise2(gains.noise_factor))
            .collect();
        let factor: Vec<f32> = readings
            .iter()
            .map(|(_, g)| reference_factor(g.views))
            .collect();

        // The pooled spread solves `S² = σ̄² + med(noise) + med(b) σ̄²`.
        let all: Vec<f32> = deviation.iter().map(|d| d.abs()).collect();
        let total2 = (MAD_TO_SD * median(&all)).powi(2);
        let share = (1.0 + median(&factor)).max(f32::EPSILON);
        gains.pooled2 = ((total2 - median(&noise)) / share).max(0.0);

        // Each image's spread by moments, and its sampling variance.
        let mut raw: Vec<Option<(f32, f32)>> = vec![None; image_count];
        for (i, views) in per_image.iter().enumerate() {
            if views.is_empty() {
                continue;
            }
            let absolute: Vec<f32> = views.iter().map(|&k| deviation[k].abs()).collect();
            let image_total2 = (MAD_TO_SD * median(&absolute)).powi(2);
            let other: Vec<f32> = views
                .iter()
                .map(|&k| noise[k] + factor[k] * gains.pooled2)
                .collect();
            let other = median(&other);
            let spread2 = (image_total2 - other).max(0.0);
            // The sampling variance were the image's spread the pooled one:
            // the image's own figure says nothing of it with one or two
            // views.
            let pooled_total2 = (gains.pooled2 + other).max(0.0);
            let sampling =
                MAD_SQUARED_VARIANCE * pooled_total2 * pooled_total2 / views.len() as f32;
            raw[i] = Some((spread2, sampling));
        }
        // The spread of the images' spreads beyond their sampling variance.
        let estimates: Vec<f32> = raw.iter().flatten().map(|&(s, _)| s).collect();
        let samplings: Vec<f32> = raw.iter().flatten().map(|&(_, v)| v).collect();
        let centre = median(&estimates);
        let around: Vec<f32> = estimates.iter().map(|&s| (s - centre).abs()).collect();
        let between = ((MAD_TO_SD * median(&around)).powi(2) - median(&samplings)).max(0.0);
        for (i, estimate) in raw.iter().enumerate() {
            gains.spread2[i] = match *estimate {
                Some((spread2, sampling)) if between + sampling > 0.0 => {
                    let own = between / (between + sampling);
                    own * spread2 + (1.0 - own) * gains.pooled2
                }
                _ => gains.pooled2,
            };
        }
        gains
    }

    /// The gain divided out of a view of image `image` read as `reading`:
    /// the image's trend plus `w` times the view's deviation from it,
    /// `w = σ_i² / (σ_i² + k s²/n)` the share of the deviation's variance
    /// that is the tile's own rather than its reading's noise. The trend
    /// alone for a view with no reading.
    ///
    /// The median the gains are read against is common to a point's views,
    /// so its own deviation shifts every view's gain alike and leaves the
    /// differences between them, which are all the fit reads, as they are.
    pub(super) fn shrunk(&self, image: u32, reading: Option<&GainReading>) -> f32 {
        let image = image as usize;
        let trend = self.trend.get(image).copied().unwrap_or(0.0);
        let Some(reading) = reading else {
            return trend;
        };
        let own = self.spread2.get(image).copied().unwrap_or(self.pooled2);
        let total = own + reading.noise2(self.noise_factor);
        let w = if total > 0.0 { own / total } else { 0.0 };
        trend + w * (reading.gain - trend)
    }
}
