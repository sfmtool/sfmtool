// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The measurements the colour calibration takes from a point's tiles: for
//! each view and channel, the gain that maps the view onto the per-texel
//! median of the point's other views, with a colour model applied first;
//! the regressor of the view's response coefficient; and how far the view's
//! stored values are from what the other views predict it stores.
//!
//! The tile arithmetic is `f32`: the values are decoded 8-bit samples times a
//! factor, and a gain is a ratio of two sums of products of them, one per
//! texel. A sum's rounding is bounded by the term count times `6e-8` of its
//! value: `3.5e-5` for the 576 texels of a 24 × 24 tile, which is `5e-5`
//! stops, a sixtieth of the 0.003-stop tolerance the calibration stops at.
//! The medians and the trim quantile are `f32` too: a median selects its
//! values and rounds once, in the even-count mean of the two middle ones,
//! and the quantile interpolates once between two of them.

use crate::numeric::{leave_one_out_medians, median_in_place, quantile_in_place};

use super::{srgb_decode, CameraVignetting, ColourModel, ResponseCurve, RESPONSE_START_LEVEL};

/// The passes of the trimmed gain fit: a fit over every texel, then two over
/// the texels the pass before kept.
const TRIM_PASSES: usize = 3;

/// One view of a point on the texels the calibration uses of it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct TileView {
    /// The view's image.
    pub image: u32,
    /// That image's camera.
    pub camera: u32,
    /// The means over the used texels of `r²`, `r⁴` and `r⁶`, `r` each
    /// texel's normalised radius on the photograph: what the vignetting
    /// curve is linear in.
    pub radius_powers: [f32; 3],
    /// The stored R, G and B of each used texel, interleaved.
    pub rgb: Vec<u8>,
}

impl TileView {
    /// The view's radius: the root mean square of its used texels'
    /// normalised radii.
    pub(super) fn radius(&self) -> f32 {
        self.radius_powers[0].sqrt()
    }

    /// The radius powers `vignetting`'s curve is evaluated at for this
    /// view: its own means, or the powers of the covered radius where the
    /// view's radius is past it, so that the view reads the held value.
    pub(super) fn held_radius_powers(&self, vignetting: &CameraVignetting) -> [f32; 3] {
        if self.radius() > vignetting.covered_radius {
            let r2 = vignetting.covered_radius * vignetting.covered_radius;
            [r2, r2 * r2, r2 * r2 * r2]
        } else {
            self.radius_powers
        }
    }

    /// `log2 g` of this view under `model` less its camera's response, per
    /// channel: its image's offsets plus its camera's vignetting at the
    /// tile's mean radius powers, held past the camera's covered radius. It
    /// is one number per view and channel; the response differs from texel
    /// to texel and is applied where the texels are decoded
    /// ([`ResponseTables`]).
    pub(super) fn log2_gains(&self, model: &ColourModel) -> [f32; 3] {
        let record = model.images()[self.image as usize].log2_gains();
        let vignetting = &model.vignetting()[self.camera as usize];
        let powers = self.held_radius_powers(vignetting);
        [0, 1, 2].map(|c| {
            record[c]
                + vignetting.coefficients_rgb[c]
                    .iter()
                    .zip(powers)
                    .map(|(a, p)| a * p)
                    .sum::<f32>()
        })
    }
}

/// One point's views on the texels every one of them sees and none clips.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PointTiles {
    /// The point's index in the reconstruction.
    pub point: u32,
    /// The number of used texels; each view's `rgb` holds three bytes for
    /// each.
    pub texels: usize,
    pub views: Vec<TileView>,
}

/// The responses of a model's cameras as the calibration applies them to
/// stored texels: per camera its curve, and the factor `1 / w(m)` for each
/// brightest stored value `m`, or no table for a camera whose response is
/// the sRGB decode, whose texels are then decoded exactly as a model with no
/// response decodes them.
pub(super) struct ResponseTables {
    curves: Vec<ResponseCurve>,
    factors: Vec<Option<Box<[f32; 256]>>>,
}

impl ResponseTables {
    /// The tables of `model`'s cameras.
    pub(super) fn of(model: &ColourModel) -> Self {
        let curves: Vec<ResponseCurve> = model.response().iter().map(|r| r.curve()).collect();
        let factors = (model.response().iter())
            .map(|response| {
                (!response.is_zero()).then(|| {
                    Box::new(std::array::from_fn(|m| {
                        (-response.log2_gain(m as f32)).exp2()
                    }))
                })
            })
            .collect();
        Self { curves, factors }
    }

    /// One channel of `view`'s texels in the common colour space, written
    /// to `out`: each stored value decoded, times `factor`, the view's
    /// `2^(−log2 g)` for the channel, and divided by the response of the
    /// view's camera at the texel's brightest stored value.
    fn decode_channel(&self, view: &TileView, c: usize, factor: f32, out: &mut [f32]) {
        let texels = view.rgb.as_chunks::<3>().0;
        match &self.factors[view.camera as usize] {
            None => {
                for (value, texel) in out.iter_mut().zip(texels) {
                    *value = srgb_decode(texel[c]) * factor;
                }
            }
            Some(response) => {
                for (value, texel) in out.iter_mut().zip(texels) {
                    let brightest = texel[0].max(texel[1]).max(texel[2]);
                    *value = srgb_decode(texel[c]) * factor * response[usize::from(brightest)];
                }
            }
        }
    }
}

/// Which texels of a view [`read_point`] fits the view's gain on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum GainTexels<'a> {
    /// The trimmed gain: the share of the texels given, those with the
    /// smallest residuals, chosen afresh in [`TRIM_PASSES`] passes.
    Trimmed(f32),
    /// One least-squares gain over the texels a trimmed read of the same
    /// point recorded ([`PointReading::kept`]): one flag per view, channel
    /// and texel, in that order, and no trimming.
    Held(&'a [bool]),
}

/// What [`read_point`] reads of a point beside its gains.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PointReads {
    /// The response regressor of each view and channel.
    pub regressors: bool,
    /// The mean difference in stored levels of each view and channel.
    pub levels: bool,
    /// Which texels each view's gain was fitted on, per channel.
    pub kept: bool,
}

/// What [`read_point`] read of one point: one entry per view, or none where
/// the reading was not asked for.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct PointReading {
    /// `y = −log2(gain)` per view and channel ([`read_point_gains`]).
    pub gains: Vec<[f32; 3]>,
    /// The response regressor `φ` per view and channel: the mean, over the
    /// point's texels, of `q²` at the brightest stored value the view's
    /// camera stores for the consensus of all the point's views, weighted
    /// by the square of the channel's value there.
    pub regressors: Vec<[f32; 3]>,
    /// Per view and channel, the mean over the point's texels of the view's
    /// stored value less the value its photograph stores for the per-texel
    /// median of the point's other views, in stored levels.
    pub levels: Vec<[f32; 3]>,
    /// Per view, channel and texel, in that order: whether the view's gain
    /// in the channel was fitted on the texel. Empty where not asked for.
    pub kept: Vec<bool>,
}

/// Scratch buffers of [`read_point`], reused from point to point.
#[derive(Default)]
pub(super) struct GainScratch {
    /// `[view][texel]`: one channel of the views in the common space.
    values: Vec<f32>,
    /// `[view][texel]`: the median of the other views.
    targets: Vec<f32>,
    /// `[channel][view][texel]`: the medians of the other views of every
    /// channel, kept where the levels are read.
    all_targets: Vec<f32>,
    /// `[channel][texel]`: the median of all the views.
    consensus: Vec<f32>,
    column: Vec<f32>,
    medians: Vec<f32>,
    order: Vec<usize>,
    residuals: Vec<f32>,
    sorted: Vec<f32>,
}

/// For each view of `point` and each channel, `y = −log2(gain)`: how many
/// stops brighter the view is than the per-texel median of the point's other
/// views, after each view is divided by its gain under `model`.
///
/// The gain is the least-squares gain `Σ x·t / Σ x²` of the view's linear
/// values `x` onto the median `t`, refitted [`TRIM_PASSES`] times over the
/// `trim_share` of texels with the smallest residuals `|t − gain·x|`. A view
/// and channel with no positive finite gain (a tile that is black in that
/// channel) reads `NaN`.
pub(super) fn read_point_gains(
    point: &PointTiles,
    model: &ColourModel,
    tables: &ResponseTables,
    trim_share: f32,
    scratch: &mut GainScratch,
) -> Vec<[f32; 3]> {
    read_point(
        point,
        model,
        tables,
        GainTexels::Trimmed(trim_share),
        PointReads::default(),
        scratch,
    )
    .gains
}

/// The gains of [`read_point_gains`], each fitted on the texels `texels`
/// says, with what `reads` asks for beside them.
///
/// **The response regressor** of a view and channel is what the view's `y`
/// changes by, to first order, per stop added to its camera's response
/// coefficient: the mean of `q²` over the texels, weighted by the square of
/// the texel's value, since the gain is a least-squares one. It is taken
/// over every used texel and not only those the gain's trimmed passes kept:
/// which texels a pass keeps depends on the view's own noise, and a
/// regressor that follows it is correlated with what is fitted (measured on
/// `seattle_backyard`, it gives a coefficient of the wrong sign in the first
/// round that has one and rounds that do not settle). `q` is taken at
/// the brightest stored value the view's camera stores for the texel's
/// consensus, the median of all the point's views in the common colour
/// space times the view's gain, and not at the view's own stored value: a
/// view's tile deviates from the others for reasons no term holds, a
/// regressor from its own values rises with that deviation and one from the
/// other views falls with it, and one from all the views does neither
/// (`specs/core/reconstruction/colour-model.md` § "The response
/// regressor").
///
/// **The levels** of a view and channel are the mean over the texels of the
/// view's stored value less what its photograph stores for the median of the
/// point's other views: that median times the view's gain, encoded through
/// the view's camera's response.
pub(super) fn read_point(
    point: &PointTiles,
    model: &ColourModel,
    tables: &ResponseTables,
    texels: GainTexels<'_>,
    reads: PointReads,
    scratch: &mut GainScratch,
) -> PointReading {
    let (n, m) = (point.views.len(), point.texels);
    let empty = |wanted: bool| {
        if wanted {
            vec![[f32::NAN; 3]; n]
        } else {
            Vec::new()
        }
    };
    let mut reading = PointReading {
        gains: vec![[f32::NAN; 3]; n],
        regressors: empty(reads.regressors),
        levels: empty(reads.levels),
        kept: if reads.kept {
            vec![true; 3 * n * m]
        } else {
            Vec::new()
        },
    };
    if n < 2 || m == 0 {
        return reading;
    }
    let gains = &mut reading.gains;
    let factors: Vec<[f32; 3]> = point
        .views
        .iter()
        .map(|view| view.log2_gains(model).map(|g| (-g).exp2()))
        .collect();
    scratch.values.resize(n * m, 0.0);
    scratch.targets.resize(n * m, 0.0);
    scratch.column.resize(n, 0.0);
    scratch.medians.resize(n, 0.0);
    if reads.regressors {
        scratch.consensus.resize(3 * m, 0.0);
    }
    if reads.levels {
        scratch.all_targets.resize(3 * n * m, 0.0);
    }
    for c in 0..3 {
        for (v, view) in point.views.iter().enumerate() {
            tables.decode_channel(
                view,
                c,
                factors[v][c],
                &mut scratch.values[v * m..(v + 1) * m],
            );
        }
        for t in 0..m {
            for v in 0..n {
                scratch.column[v] = scratch.values[v * m + t];
            }
            leave_one_out_medians(&scratch.column, &mut scratch.order, &mut scratch.medians);
            for v in 0..n {
                scratch.targets[v * m + t] = scratch.medians[v];
            }
            if reads.regressors {
                // The median of all the views, from the order the
                // leave-one-out medians sorted them into.
                let at = |rank: usize| scratch.column[scratch.order[rank]];
                scratch.consensus[c * m + t] = 0.5 * (at((n - 1) / 2) + at(n / 2));
            }
        }
        if reads.levels {
            scratch.all_targets[c * n * m..(c + 1) * n * m].copy_from_slice(&scratch.targets);
        }
        for (v, gain) in gains.iter_mut().enumerate() {
            let (x, t) = (
                &scratch.values[v * m..(v + 1) * m],
                &scratch.targets[v * m..(v + 1) * m],
            );
            let flags = (3 * v + c) * m..(3 * v + c + 1) * m;
            let g = match texels {
                GainTexels::Trimmed(trim_share) => trimmed_gain(
                    x,
                    t,
                    trim_share,
                    reading.kept.get_mut(flags),
                    &mut scratch.residuals,
                    &mut scratch.sorted,
                ),
                GainTexels::Held(kept) => held_gain(x, t, &kept[flags]),
            };
            gain[c] = if g.is_finite() && g > 0.0 {
                -g.log2()
            } else {
                f32::NAN
            };
        }
    }
    for (v, view) in point.views.iter().enumerate() {
        let curve = &tables.curves[view.camera as usize];
        // What a value of the common colour space is multiplied by to give
        // the light the view's camera recorded.
        let recorded = factors[v].map(|factor| 1.0 / factor);
        if reads.regressors {
            let (mut weighted, mut weights) = ([0.0_f32; 3], [0.0_f32; 3]);
            for t in 0..m {
                let light = [0, 1, 2].map(|c| scratch.consensus[c * m + t] * recorded[c]);
                let brightest = light[0].max(light[1]).max(light[2]);
                let q = (curve.held_brightest_stored(brightest) - RESPONSE_START_LEVEL)
                    / (255.0 - RESPONSE_START_LEVEL);
                for c in 0..3 {
                    let weight = light[c] * light[c];
                    weighted[c] += weight * q * q;
                    weights[c] += weight;
                }
            }
            reading.regressors[v] = [0, 1, 2].map(|c| {
                if weights[c] > 0.0 && weighted[c].is_finite() {
                    weighted[c] / weights[c]
                } else {
                    0.0
                }
            });
        }
        if reads.levels {
            let mut sums = [0.0_f32; 3];
            for (t, texel) in view.rgb.as_chunks::<3>().0.iter().enumerate() {
                let light =
                    [0, 1, 2].map(|c| scratch.all_targets[(c * n + v) * m + t] * recorded[c]);
                let stored = curve.encode(light);
                for c in 0..3 {
                    sums[c] += f32::from(texel[c]) - stored[c];
                }
            }
            reading.levels[v] = sums.map(|sum| sum / m as f32);
        }
    }
    reading
}

/// The gain `g` minimising `Σ (t − g·x)²` over the texels kept, refitted
/// over the `trim_share` of texels with the smallest `|t − g·x|` of the pass
/// before. `NaN` where the kept `x` are all zero. Where `kept` is given, it
/// is set to which texels the last pass was fitted on.
fn trimmed_gain(
    x: &[f32],
    t: &[f32],
    trim_share: f32,
    kept: Option<&mut [bool]>,
    residuals: &mut Vec<f32>,
    sorted: &mut Vec<f32>,
) -> f32 {
    let mut bound = f32::INFINITY;
    let mut gain = f32::NAN;
    residuals.clear();
    residuals.resize(x.len(), 0.0);
    for pass in 0..TRIM_PASSES {
        let (mut xt, mut xx) = (0.0_f32, 0.0_f32);
        for ((&x, &t), &r) in x.iter().zip(t).zip(residuals.iter()) {
            if r <= bound {
                xt += x * t;
                xx += x * x;
            }
        }
        gain = xt / xx;
        if !gain.is_finite() || pass + 1 == TRIM_PASSES {
            break;
        }
        sorted.clear();
        for ((&x, &t), r) in x.iter().zip(t).zip(residuals.iter_mut()) {
            *r = (t - gain * x).abs();
            sorted.push(*r);
        }
        bound = quantile_in_place(sorted, f64::from(trim_share));
    }
    // The last pass, the one that ended the loop, summed the texels whose
    // residual of the pass before is within that pass's bound.
    if let Some(kept) = kept {
        for (kept, &r) in kept.iter_mut().zip(residuals.iter()) {
            *kept = r <= bound;
        }
    }
    gain
}

/// The gain `g` minimising `Σ (t − g·x)²` over the texels `kept` marks, with
/// no trimming. `NaN` where those `x` are all zero.
fn held_gain(x: &[f32], t: &[f32], kept: &[bool]) -> f32 {
    let (mut xt, mut xx) = (0.0_f32, 0.0_f32);
    for ((&x, &t), &kept) in x.iter().zip(t).zip(kept) {
        if kept {
            xt += x * t;
            xx += x * x;
        }
    }
    xt / xx
}

/// One view of a point by an image that is not calibrated, to be compared
/// with the point's calibrated views.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct UncalibratedView {
    /// The view on the texels of its point's reference, with its radius
    /// powers averaged over its own [`Self::texels`].
    pub view: TileView,
    /// The texels of the reference the view's gain is read on, as indexes
    /// into them: those the view sees and does not clip.
    pub texels: Vec<u32>,
}

/// One point's calibrated views, the reference, and its views by images
/// that are not calibrated.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ReferencedPoint {
    /// The views by calibrated images, two or more, on the texels every
    /// one of them sees and none clips.
    pub reference: PointTiles,
    /// The connected set the reference views' images are in.
    pub set: u32,
    pub views: Vec<UncalibratedView>,
}

/// For each view of `point` by an image that is not calibrated and each
/// channel, `y − s`: how many stops brighter the view is than the point's
/// calibrated views, after every view is divided by its gain under `model`.
///
/// `y` is `−log2` of the trimmed gain of [`read_point_gains`] that maps the
/// view, over its own texels, onto the per-texel median of the reference
/// views. The reference views are divided by their images' records and
/// their cameras' vignetting, so their median is the surface in the common
/// colour space; a view of an image at the identity record is divided by
/// its camera's vignetting alone.
///
/// `s` is the point's own term: the median, over the reference views, of
/// each one's `y` against the others ([`read_point_gains`] of the
/// reference). A gain read against a median of other views is not zero for
/// a view the model fits exactly: the median has less contrast than any
/// one view, and the view's own noise is in the sum the gain divides by,
/// so every `y` of a point is off by about the same amount. The calibrated
/// views' `y` measure that amount, since their records are known.
///
/// A view and channel with no positive finite gain, or of a point with
/// fewer than two reference views that have one, reads `NaN`.
pub(super) fn read_gains_against_references(
    point: &ReferencedPoint,
    model: &ColourModel,
    tables: &ResponseTables,
    trim_share: f32,
    scratch: &mut GainScratch,
) -> Vec<[f32; 3]> {
    let references = &point.reference.views;
    let (n, m) = (references.len(), point.reference.texels);
    let mut gains = vec![[f32::NAN; 3]; point.views.len()];
    if n < 2 || m == 0 {
        return gains;
    }
    let reference_gains = read_point_gains(&point.reference, model, tables, trim_share, scratch);
    let factors = |view: &TileView| view.log2_gains(model).map(|g| (-g).exp2());
    let reference_factors: Vec<[f32; 3]> = references.iter().map(factors).collect();
    scratch.targets.resize(m, 0.0);
    scratch.column.resize(n, 0.0);
    scratch.values.resize((n + 1) * m, 0.0);
    let (mut x, mut t) = (Vec::new(), Vec::new());
    for c in 0..3 {
        let mut own: Vec<f32> = (reference_gains.iter())
            .map(|y| y[c])
            .filter(|y| y.is_finite())
            .collect();
        if own.len() < 2 {
            continue;
        }
        let point_term = median_in_place(&mut own);
        for (v, view) in references.iter().enumerate() {
            tables.decode_channel(
                view,
                c,
                reference_factors[v][c],
                &mut scratch.values[v * m..(v + 1) * m],
            );
        }
        for texel in 0..m {
            for v in 0..n {
                scratch.column[v] = scratch.values[v * m + texel];
            }
            scratch.targets[texel] = median_in_place(&mut scratch.column[..n]);
        }
        for (view, gain) in point.views.iter().zip(gains.iter_mut()) {
            let factor = factors(&view.view)[c];
            // The view on the reference's texels, of which its own are read.
            let (_, own) = scratch.values.split_at_mut(n * m);
            tables.decode_channel(&view.view, c, factor, own);
            x.clear();
            t.clear();
            for &texel in &view.texels {
                let texel = texel as usize;
                x.push(own[texel]);
                t.push(scratch.targets[texel]);
            }
            let g = trimmed_gain(
                &x,
                &t,
                trim_share,
                None,
                &mut scratch.residuals,
                &mut scratch.sorted,
            );
            gain[c] = if g.is_finite() && g > 0.0 {
                -g.log2() - point_term
            } else {
                f32::NAN
            };
        }
    }
    gains
}
