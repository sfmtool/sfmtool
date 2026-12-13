// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The measurement the colour calibration takes from a point's tiles: for
//! each view and channel, the gain that maps the view onto the per-texel
//! median of the point's other views, with a colour model applied first.
//!
//! The tile arithmetic is `f32`: the values are decoded 8-bit samples times a
//! factor, and a gain is a ratio of two sums of products of them, one per
//! texel. A sum's rounding is bounded by the term count times `6e-8` of its
//! value: `3.5e-5` for the 576 texels of a 24 × 24 tile, which is `5e-5`
//! stops, a sixtieth of the 0.003-stop tolerance the calibration stops at.
//! The medians are taken in `f64` because
//! [`leave_one_out_medians`] and
//! [`quantile_in_place`] take `f64`.

use crate::numeric::{leave_one_out_medians, quantile_in_place};

use super::{srgb_decode, CameraVignetting, ColourModel};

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

    /// `log2 g` of this view under `model`, per channel: its image's
    /// offsets plus its camera's vignetting at the tile's mean radius
    /// powers, held past the camera's covered radius.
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

/// Scratch buffers of [`read_point_gains`], reused from point to point.
#[derive(Default)]
pub(super) struct GainScratch {
    /// `[view][texel]`: one channel of the views in the common space.
    values: Vec<f32>,
    /// `[view][texel]`: the median of the other views.
    targets: Vec<f32>,
    column: Vec<f64>,
    medians: Vec<f64>,
    order: Vec<usize>,
    residuals: Vec<f32>,
    sorted: Vec<f64>,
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
    trim_share: f32,
    scratch: &mut GainScratch,
) -> Vec<[f32; 3]> {
    let (n, m) = (point.views.len(), point.texels);
    let mut gains = vec![[f32::NAN; 3]; n];
    if n < 2 || m == 0 {
        return gains;
    }
    let factors: Vec<[f32; 3]> = point
        .views
        .iter()
        .map(|view| view.log2_gains(model).map(|g| (-g).exp2()))
        .collect();
    scratch.values.resize(n * m, 0.0);
    scratch.targets.resize(n * m, 0.0);
    scratch.column.resize(n, 0.0);
    scratch.medians.resize(n, 0.0);
    for c in 0..3 {
        for (v, view) in point.views.iter().enumerate() {
            let factor = factors[v][c];
            for (value, texel) in scratch.values[v * m..(v + 1) * m]
                .iter_mut()
                .zip(view.rgb.as_chunks::<3>().0)
            {
                *value = srgb_decode(texel[c]) * factor;
            }
        }
        for t in 0..m {
            for v in 0..n {
                scratch.column[v] = f64::from(scratch.values[v * m + t]);
            }
            leave_one_out_medians(&scratch.column, &mut scratch.order, &mut scratch.medians);
            for v in 0..n {
                scratch.targets[v * m + t] = scratch.medians[v] as f32;
            }
        }
        for (v, gain) in gains.iter_mut().enumerate() {
            let g = trimmed_gain(
                &scratch.values[v * m..(v + 1) * m],
                &scratch.targets[v * m..(v + 1) * m],
                trim_share,
                &mut scratch.residuals,
                &mut scratch.sorted,
            );
            gain[c] = if g.is_finite() && g > 0.0 {
                -g.log2()
            } else {
                f32::NAN
            };
        }
    }
    gains
}

/// The gain `g` minimising `Σ (t − g·x)²` over the texels kept, refitted
/// over the `trim_share` of texels with the smallest `|t − g·x|` of the pass
/// before. `NaN` where the kept `x` are all zero.
fn trimmed_gain(
    x: &[f32],
    t: &[f32],
    trim_share: f32,
    residuals: &mut Vec<f32>,
    sorted: &mut Vec<f64>,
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
            sorted.push(f64::from(*r));
        }
        bound = quantile_in_place(sorted, f64::from(trim_share)) as f32;
    }
    gain
}
