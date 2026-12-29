// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The measurements the colour calibration takes from a point's tiles: for
//! each view and channel, the gain that maps the view, over its own texels,
//! onto the per-texel median of the point's other views that have the
//! texel, with a colour model applied first; the regressor of the view's
//! response coefficient; and how far the view's stored values are from what
//! the other views predict it stores.
//!
//! The tile arithmetic is `f32`: the values are decoded 8-bit samples times a
//! factor, and a gain is a ratio of two sums of products of them, one per
//! texel. A sum's rounding is bounded by the term count times `6e-8` of its
//! value: `3.5e-5` for the 576 texels of a 24 × 24 tile, which is `5e-5`
//! stops, a sixtieth of the 0.003-stop tolerance the calibration stops at.
//! The medians and the trim quantile are `f32` too: a median selects its
//! values and rounds once, in the even-count mean of the two middle ones,
//! and the quantile interpolates once between two of them.

use nalgebra::Vector3;

use crate::numeric::{leave_one_out_medians, median_in_place, quantile_in_place};
use crate::reconstruction::inconsistent_colour::tile_gain::{read_light_gains, GainReading};

use super::{srgb_decode, CameraVignetting, ColourModel, ResponseCurve, RESPONSE_START_LEVEL};

/// The passes of the trimmed gain fit: a fit over every texel, then two over
/// the texels the pass before kept.
const TRIM_PASSES: usize = 3;

/// One view of a point on the point's texels ([`PointTiles::texels`]), of
/// which the view's own are the ones the calibration reads of it
/// ([`PointTiles::own`]).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct TileView {
    /// The view's image.
    pub image: u32,
    /// That image's camera.
    pub camera: u32,
    /// The means over the view's own texels of `r²`, `r⁴` and `r⁶`, `r` each
    /// texel's normalised radius on the photograph: what the vignetting
    /// curve is linear in.
    pub radius_powers: [f32; 3],
    /// The stored R, G and B of each of the point's texels, interleaved.
    /// The three bytes of a texel that is not the view's own are not read.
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

/// One point's views, each with its own texels: those the view sees and
/// does not clip, of the texels enough of the point's views have so
/// ([`own_texels`]).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PointTiles {
    /// The point's index in the reconstruction.
    pub point: u32,
    /// The number of the point's texels, those that are some view's own;
    /// each view's `rgb` holds three bytes for each.
    pub texels: usize,
    pub views: Vec<TileView>,
    /// Per view and texel, in that order: whether the texel is the view's
    /// own. Empty where every texel is every view's own, which is every
    /// point whose views all see the same texels and clip none of them.
    pub own: Vec<bool>,
    /// The directions the point is seen from; `None` for tiles read with no
    /// thought of a view-direction term.
    pub directions: Option<PointDirections>,
}

/// The directions a point is seen from.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PointDirections {
    /// Per view, the unit direction from the patch centre to the camera in
    /// the patch's frame: along `u`, along `v` and along the normal.
    pub of_views: Vec<Vector3<f64>>,
    /// Per texel of the point, whether it is in the second of the two
    /// interleaved halves of the tile a gain's noise is read from
    /// (`tile_half`).
    pub second_half: Vec<bool>,
    /// Whether the point has a view-direction term where it has enough
    /// views: it is not at infinity, its frame gives a normal and no
    /// constraint holds it or gives its range.
    pub can_have_term: bool,
}

impl PointTiles {
    /// Whether texel `texel` is view `view`'s own.
    pub(super) fn is_own(&self, view: usize, texel: usize) -> bool {
        self.own.is_empty() || self.own[view * self.texels + texel]
    }

    /// The point with only the views `keep` accepts, each with the texels
    /// it has here.
    pub(super) fn with_views(&self, keep: impl Fn(&TileView) -> bool) -> Self {
        let mut views = Vec::new();
        let mut own = Vec::new();
        let mut of_views = Vec::new();
        for (v, view) in self.views.iter().enumerate() {
            if keep(view) {
                views.push(view.clone());
                of_views.extend(self.directions.as_ref().map(|d| d.of_views[v]));
                if !self.own.is_empty() {
                    own.extend_from_slice(&self.own[v * self.texels..(v + 1) * self.texels]);
                }
            }
        }
        if own.iter().all(|&own| own) {
            own.clear();
        }
        Self {
            point: self.point,
            texels: self.texels,
            views,
            own,
            directions: (self.directions.as_ref()).map(|directions| PointDirections {
                of_views,
                second_half: directions.second_half.clone(),
                can_have_term: directions.can_have_term,
            }),
        }
    }

    /// Per view, how many stops brighter the view-direction coefficients
    /// `term` say the patch is from the view's direction; `None` with no
    /// term.
    pub(super) fn direction_stops(&self, term: Option<&Vector3<f64>>) -> Option<Vec<f32>> {
        let directions = self.directions.as_ref()?;
        let term = term?;
        Some(
            (directions.of_views.iter())
                .map(|d| term.dot(d) as f32)
                .collect(),
        )
    }

    /// Per view, its gain through `model` as the view-direction terms'
    /// figures are read from it ([`read_light_gains`]): the median over its
    /// texels of `log2` of its light, summed over the channels, over the
    /// per-texel median of the point's views. No view-direction term is
    /// divided out. `None` for every view of a point without directions.
    pub(super) fn light_gains(
        &self,
        model: &ColourModel,
        tables: &ResponseTables,
    ) -> Vec<Option<GainReading>> {
        let Some(directions) = &self.directions else {
            return vec![None; self.views.len()];
        };
        let m = self.texels;
        let mut lights = vec![0.0_f32; self.views.len() * m];
        let mut channel = vec![0.0_f32; m];
        for (v, view) in self.views.iter().enumerate() {
            let factors = view.log2_gains(model).map(|g| (-g).exp2());
            for (c, factor) in factors.into_iter().enumerate() {
                tables.decode_channel(view, c, factor, &mut channel);
                for (light, value) in lights[v * m..(v + 1) * m].iter_mut().zip(&channel) {
                    *light += value;
                }
            }
        }
        read_light_gains(
            self.views.len(),
            m,
            |_| true,
            |v, t| self.is_own(v, t).then(|| lights[v * m + t]),
            |t| usize::from(directions.second_half[t]),
        )
    }
}

/// Decide each view's own texels at one point. On entry `own` holds, per
/// view, the texels the view sees and does not clip. A texel stays a view's
/// own where at least `min_views` of the views have it, and a view left
/// with fewer than `min_texels` such texels has none: it is taken out, the
/// texels are counted again without it, and so on until no view is taken
/// out. Returns the texels at least `min_views` of the views left have, in
/// order, and clears every other entry of `own`, so that a view taken out
/// holds no texel.
///
/// `min_views` is at least 2: a texel only one view has is compared with
/// nothing.
pub(super) fn own_texels(own: &mut [Vec<bool>], min_views: usize, min_texels: usize) -> Vec<usize> {
    let samples = own.first().map_or(0, Vec::len);
    let mut counts = vec![0_usize; samples];
    loop {
        counts.fill(0);
        for view in own.iter() {
            for (count, &own) in counts.iter_mut().zip(view) {
                *count += usize::from(own);
            }
        }
        let mut taken_out = false;
        for view in own.iter_mut() {
            let (mut any, mut kept) = (false, 0);
            for (&own, &count) in view.iter().zip(&counts) {
                any |= own;
                kept += usize::from(own && count >= min_views);
            }
            if any && kept < min_texels {
                view.fill(false);
                taken_out = true;
            }
        }
        if !taken_out {
            break;
        }
    }
    for view in own.iter_mut() {
        for (own, &count) in view.iter_mut().zip(&counts) {
            *own &= count >= min_views;
        }
    }
    (0..samples).filter(|&k| counts[k] >= min_views).collect()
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
    /// point's texels that two views or more have, of `q²` at the brightest
    /// stored value the view's camera stores for the consensus of all the
    /// point's views that have the texel, weighted by the square of the
    /// channel's value there.
    pub regressors: Vec<[f32; 3]>,
    /// Per view and channel, the mean over the texels the view is read on
    /// of the view's stored value less the value its photograph stores for
    /// the per-texel median of the point's other views that have the texel,
    /// in stored levels.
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
    /// `[view][texel]`: whether the view is read on the texel, for a point
    /// whose views do not all have every texel.
    read: Vec<bool>,
    /// `[texel]`: whether any view is read on the texel, for such a point.
    compared: Vec<bool>,
    /// The views read on one texel.
    members: Vec<usize>,
    /// One view's values, targets and kept flags on the texels it is read
    /// on.
    own_values: Vec<f32>,
    own_targets: Vec<f32>,
    own_kept: Vec<bool>,
}

/// For each view of `point` and each channel, `y = −log2(gain)`: how many
/// stops brighter the view is than the per-texel median of the point's other
/// views, after each view is divided by its gain under `model` and, with
/// `direction_stops`, by two to the power of its entry there, what the
/// point's view-direction term says of the view's direction.
///
/// A view is read on its own texels that at least one other view has, and
/// the median at a texel is over the other views that have it. The gain is
/// the least-squares gain `Σ x·t / Σ x²` of the view's linear values `x`
/// onto the median `t`, refitted [`TRIM_PASSES`] times over the
/// `trim_share` of those texels with the smallest residuals `|t − gain·x|`.
/// A view and channel with no positive finite gain (a tile that is black in
/// that channel, or a view with no texel another view has) reads `NaN`.
pub(super) fn read_point_gains(
    point: &PointTiles,
    model: &ColourModel,
    tables: &ResponseTables,
    direction_stops: Option<&[f32]>,
    trim_share: f32,
    scratch: &mut GainScratch,
) -> Vec<[f32; 3]> {
    read_point(
        point,
        model,
        tables,
        direction_stops,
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
/// over every texel of the point that two views or more have, the view's
/// own or not, and not only those the gain's trimmed passes kept: which
/// texels a pass keeps depends on the view's own noise, and a regressor
/// that follows it is correlated with what is fitted (measured on
/// `seattle_backyard`, it gives a coefficient of the wrong sign in the first
/// round that has one and rounds that do not settle). It is taken over the
/// texels of every view and not over the view's own because a view's `y`
/// changes by its regressor less the mean regressor of the views it is
/// compared with: over one set of texels, two views of one camera with
/// equal records have equal regressors and that difference is zero, as the
/// change is, where regressors over each view's own texels differ by what
/// the texels one of them lacks hold, and the fit takes more rounds. `q` is
/// taken at the brightest stored value the view's camera stores for the
/// texel's consensus, the median of all the point's views that have the
/// texel, in the common colour space, times the view's gain, and not at the
/// view's own stored value: a
/// view's tile deviates from the others for reasons no term holds, a
/// regressor from its own values rises with that deviation and one from the
/// other views falls with it, and one from all the views does neither
/// (`specs/core/reconstruction/colour-model.md` § "The response
/// regressor").
///
/// **The levels** of a view and channel are the mean over the texels the
/// view is read on of the view's stored value less what its photograph
/// stores for the median of the point's other views that have the texel:
/// that median times the view's gain, encoded through the view's camera's
/// response.
pub(super) fn read_point(
    point: &PointTiles,
    model: &ColourModel,
    tables: &ResponseTables,
    direction_stops: Option<&[f32]>,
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
    let factors: Vec<[f32; 3]> = (point.views.iter().enumerate())
        .map(|(v, view)| {
            let gains = view.log2_gains(model);
            match direction_stops {
                Some(stops) => gains.map(|g| (-(g + stops[v])).exp2()),
                None => gains.map(|g| (-g).exp2()),
            }
        })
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
    // Where the views do not all have every texel: the texels each view is
    // read on, its own that another view has too.
    let masked = !point.own.is_empty();
    if masked {
        scratch.read.clear();
        scratch.read.resize(n * m, false);
        scratch.compared.clear();
        scratch.compared.resize(m, false);
        for t in 0..m {
            let having = (0..n).filter(|&v| point.own[v * m + t]).count();
            if having >= 2 {
                scratch.compared[t] = true;
                for v in 0..n {
                    scratch.read[v * m + t] = point.own[v * m + t];
                }
            }
        }
        reading.kept.fill(false);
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
            // The values of the views read on the texel, `k` of them: every
            // view in order, or those that have it, listed for the targets.
            let k = if masked {
                scratch.members.clear();
                for v in 0..n {
                    if scratch.read[v * m + t] {
                        scratch.column[scratch.members.len()] = scratch.values[v * m + t];
                        scratch.members.push(v);
                    }
                }
                scratch.members.len()
            } else {
                for v in 0..n {
                    scratch.column[v] = scratch.values[v * m + t];
                }
                n
            };
            if k == 0 {
                continue;
            }
            leave_one_out_medians(
                &scratch.column[..k],
                &mut scratch.order,
                &mut scratch.medians[..k],
            );
            if masked {
                for (at, &v) in scratch.members.iter().enumerate() {
                    scratch.targets[v * m + t] = scratch.medians[at];
                }
            } else {
                for v in 0..n {
                    scratch.targets[v * m + t] = scratch.medians[v];
                }
            }
            if reads.regressors {
                // The median of all those views, from the order the
                // leave-one-out medians sorted them into.
                let at = |rank: usize| scratch.column[scratch.order[rank]];
                scratch.consensus[c * m + t] = 0.5 * (at((k - 1) / 2) + at(k / 2));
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
                GainTexels::Trimmed(trim_share) if masked => {
                    // The view's values and targets on the texels it is
                    // read on, and the flags of those texels back in their
                    // places.
                    let read = &scratch.read[v * m..(v + 1) * m];
                    scratch.own_values.clear();
                    scratch.own_targets.clear();
                    for ((&x, &t), _) in x.iter().zip(t).zip(read).filter(|(_, &read)| read) {
                        scratch.own_values.push(x);
                        scratch.own_targets.push(t);
                    }
                    scratch.own_kept.clear();
                    scratch.own_kept.resize(scratch.own_values.len(), true);
                    let g = trimmed_gain(
                        &scratch.own_values,
                        &scratch.own_targets,
                        trim_share,
                        Some(&mut scratch.own_kept),
                        &mut scratch.residuals,
                        &mut scratch.sorted,
                    );
                    if let Some(kept) = reading.kept.get_mut(flags) {
                        let places = kept.iter_mut().zip(read).filter(|(_, &read)| read);
                        for ((kept, _), &own) in places.zip(&scratch.own_kept) {
                            *kept = own;
                        }
                    }
                    g
                }
                GainTexels::Trimmed(trim_share) => trimmed_gain(
                    x,
                    t,
                    trim_share,
                    reading.kept.get_mut(flags),
                    &mut scratch.residuals,
                    &mut scratch.sorted,
                ),
                // A held flag is set only on a texel the view is read on.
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
        let is_read = |t: usize| !masked || scratch.read[v * m + t];
        if reads.regressors {
            let (mut weighted, mut weights) = ([0.0_f32; 3], [0.0_f32; 3]);
            // Over every texel that has a consensus, the view's own or not.
            let has_consensus = |t: usize| !masked || scratch.compared[t];
            for t in (0..m).filter(|&t| has_consensus(t)) {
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
            let mut texels = 0_usize;
            let stored_texels = view.rgb.as_chunks::<3>().0.iter().enumerate();
            for (t, texel) in stored_texels.filter(|&(t, _)| is_read(t)) {
                let light =
                    [0, 1, 2].map(|c| scratch.all_targets[(c * n + v) * m + t] * recorded[c]);
                let stored = curve.encode(light);
                for c in 0..3 {
                    sums[c] += f32::from(texel[c]) - stored[c];
                }
                texels += 1;
            }
            reading.levels[v] = sums.map(|sum| sum / texels as f32);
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
    /// into them: those the view sees and does not clip. Enough of the
    /// reference views have each.
    pub texels: Vec<u32>,
}

/// One point's calibrated views, the reference, and its views by images
/// that are not calibrated.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ReferencedPoint {
    /// The views by calibrated images, two or more, each with its own
    /// texels among them.
    pub reference: PointTiles,
    /// What the point's view-direction term says of the direction of each
    /// view of the reference and then of each of [`Self::views`], in stops;
    /// `None` for a point with no term.
    pub direction_stops: Option<Vec<f32>>,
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
/// views that have the texel. The reference views are divided by their
/// images' records and their cameras' vignetting, so their median is the
/// surface in the common colour space; a view of an image at the identity
/// record is divided by its camera's vignetting alone. Every view of a
/// point with a view-direction term is divided by what the term says of its
/// direction too: the calibrated records were fitted beside the terms.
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
    let stops = point.direction_stops.as_deref();
    let reference_gains = read_point_gains(
        &point.reference,
        model,
        tables,
        stops.map(|stops| &stops[..n]),
        trim_share,
        scratch,
    );
    let factors = |view: &TileView, at: usize| {
        let said = stops.map_or(0.0, |stops| stops[at]);
        view.log2_gains(model).map(|g| (-(g + said)).exp2())
    };
    let reference_factors: Vec<[f32; 3]> = (references.iter().enumerate())
        .map(|(v, view)| factors(view, v))
        .collect();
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
            // The reference views that have the texel: `k` of them.
            let mut k = 0;
            for v in (0..n).filter(|&v| point.reference.is_own(v, texel)) {
                scratch.column[k] = scratch.values[v * m + texel];
                k += 1;
            }
            scratch.targets[texel] = median_in_place(&mut scratch.column[..k]);
        }
        for (at, (view, gain)) in point.views.iter().zip(gains.iter_mut()).enumerate() {
            let factor = factors(&view.view, n + at)[c];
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
