// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The statistic of clearing inconsistent colour for two views' crops on one
//! grid: what the masked-plane normal's fit compares where the colour model
//! calibrates every view it reads
//! (`specs/core/bench/masked-plane-normal.md` § "The colour reading").
//!
//! [`ColourTest::crop`] takes a view's crop into the common colour space as
//! [`read_view`](super::read_view) takes a tile, sample by sample.
//! [`ColourTest::pair`] matches two crops in blur and gives, per sample, the
//! two colours in the level-and-chroma basis and one over the expected
//! variance of their difference, by the functions [`compare`](super::statistic::compare)
//! reads a view against one other view with. The caller sums squared
//! differences times those weights over the samples it compares, at the
//! displacements it searches.

use super::colour_test::ColourTest;
use super::encoded_slope2;
use super::statistic::{
    averaging, blur_to, expected_variance_at, levels_per_stop, noise_variance, outside_range,
    to_planes, view_blur, RecordVariance,
};
use super::POSITION_TOLERANCE_TEXELS;
use crate::reconstruction::colour_model::srgb_encode;

/// One view's crop in the common colour space.
#[derive(Debug, Clone)]
pub(crate) struct ColourCrop {
    /// Samples along one side.
    side: usize,
    /// Per sample, row-major: whether it is read: it is on the photograph.
    read: Vec<bool>,
    /// Per sample, whether a photograph pixel under it is clipped. The
    /// colour test does not read such a texel; a search for a position
    /// compares it as it is.
    clipped: Vec<bool>,
    /// Per sample, the colour in the common colour space, sRGB encoded to
    /// stored levels and not clamped. Meaningful where `read`.
    encoded: Vec<[f32; 3]>,
    /// Per sample, the squared slope of the encoded common colour against
    /// the stored value; `1` in a crop not made to stand as a reference.
    slope2: Vec<f32>,
    /// Per sample and channel, the stored levels a stop of gain is at the
    /// sample's colour; empty in a crop not made to stand as a reference.
    levels_per_stop: Vec<[f32; 3]>,
    /// The share of the scale-dependent noise floor the view's scale keeps.
    keep: f32,
    /// The view's blur, in samples.
    blur: f32,
    /// The squared standard errors of the image's colour record.
    record_variance: RecordVariance,
}

/// Two crops on one grid, matched in blur, as the statistic compares them:
/// a reference, which stands where a view's consensus stands in the colour
/// test, and a view.
#[derive(Debug, Clone)]
pub(crate) struct ColourPair {
    /// Samples along one side.
    pub(crate) side: usize,
    /// Per sample, the reference's colour in the level-and-chroma basis.
    pub(crate) reference: Vec<[f32; 3]>,
    /// Per sample, the view's colour in the level-and-chroma basis.
    pub(crate) view: Vec<[f32; 3]>,
    /// Per sample of the reference and per plane, one over the expected
    /// variance of the view's difference from it there; zero where the
    /// reference is not read.
    pub(crate) weight: Vec<[f32; 3]>,
    /// Per sample of the reference and per plane, the share of that
    /// expected variance that is the photographs' noise, independent from
    /// sample to sample; the rest is the calibration's leftover and the
    /// record error, which neighbouring samples share. Zero where the
    /// reference is not read.
    pub(crate) noise_share: Vec<[f32; 3]>,
    /// Per sample, whether the reference is read there: it is on its
    /// photograph.
    pub(crate) reference_read: Vec<bool>,
    /// Per sample, whether the view is read there.
    pub(crate) view_read: Vec<bool>,
    /// Per sample, whether a pixel of the reference's photograph is clipped
    /// under it.
    pub(crate) reference_clipped: Vec<bool>,
    /// Per sample, whether a pixel of the view's photograph is clipped
    /// under it.
    pub(crate) view_clipped: Vec<bool>,
}

impl ColourTest {
    /// The bar on `q`: a texel over it is a candidate for a flag.
    pub(crate) fn bar(&self) -> f32 {
        self.bar
    }

    /// The crop of a view of image `image` in the common colour space, or
    /// `None` where the test does not judge that image.
    ///
    /// `stored` holds the crop's stored colours, `side × side` row-major,
    /// `positions` each sample's place in the photograph (`None` off it),
    /// `clipped` whether a photograph pixel under the sample is clipped
    /// (such a sample is taken into the common colour space as it is), and
    /// `scale` the photograph pixels per sample at the crop's centre.
    /// `as_reference` says whether the crop is to stand as the reference of
    /// a pair ([`Self::pair`]), which reads its encoding's slope; a crop
    /// read only as a pair's view is not given one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn crop(
        &self,
        image: u32,
        side: usize,
        stored: &[[u8; 3]],
        positions: &[Option<[f32; 2]>],
        clipped: &[bool],
        scale: f32,
        as_reference: bool,
    ) -> Option<ColourCrop> {
        let record = self.records.get(image as usize)?.as_ref()?;
        let record_variance = *self.record_variances.get(image as usize)?;
        let n = side * side;
        if stored.len() != n || positions.len() != n || clipped.len() != n {
            return None;
        }
        let mut read = vec![false; n];
        let mut encoded = vec![[0.0_f32; 3]; n];
        let mut slope2 = vec![1.0_f32; n];
        let mut per_stop = vec![[0.0_f32; 3]; if as_reference { n } else { 0 }];
        for k in 0..n {
            let Some(position) = positions[k] else {
                continue;
            };
            read[k] = true;
            encoded[k] = record
                .to_common_linear(stored[k], position)
                .map(srgb_encode);
            if as_reference {
                slope2[k] = encoded_slope2(record, stored[k], position);
                per_stop[k] = encoded[k].map(levels_per_stop);
            }
        }
        Some(ColourCrop {
            side,
            read,
            clipped: clipped.to_vec(),
            encoded,
            slope2,
            levels_per_stop: per_stop,
            keep: averaging(scale),
            blur: view_blur(scale),
            record_variance,
        })
    }

    /// `view` against `reference`, two crops of one grid: both at the larger
    /// of their blurs, the sharper blurred up to it over its read samples,
    /// with the expected variance of the view's difference from the
    /// reference at each of the reference's samples, as the test expects of
    /// a view read against one other view.
    ///
    /// The variance is taken at the reference's colour before the blur and
    /// its encoding slope, with the view's scale and the record errors of
    /// both crops' images, so it does not change with the displacement a
    /// caller compares the two at.
    /// A `reference` that [`Self::crop`] did not make to stand as one gives
    /// no weight anywhere.
    pub(crate) fn pair(&self, reference: &ColourCrop, view: &ColourCrop) -> ColourPair {
        let side = reference.side.min(view.side);
        let level = reference.blur.max(view.blur);
        let a = blur_to(
            &reference.encoded,
            &reference.read,
            reference.side,
            reference.blur,
            level,
        );
        let b = blur_to(&view.encoded, &view.read, view.side, view.blur, level);
        let n = side * side;
        let mut weight = vec![[0.0_f32; 3]; n];
        let mut noise_share = vec![[0.0_f32; 3]; n];
        let as_reference = reference.levels_per_stop.len() == reference.read.len();
        for k in (0..n).filter(|&k| as_reference && reference.read[k]) {
            let expected = expected_variance_at(
                reference.levels_per_stop[k],
                1,
                reference.slope2[k],
                view.keep,
                view.record_variance,
                reference.record_variance,
                &self.model,
            );
            let noise = noise_variance(1, reference.slope2[k], view.keep, &self.model);
            for p in 0..3 {
                weight[k][p] = 1.0 / expected[p].max(1e-12);
                noise_share[k][p] = (noise[p] * weight[k][p]).min(1.0);
            }
        }
        ColourPair {
            side,
            reference: a[..n].iter().map(|&rgb| to_planes(rgb)).collect(),
            view: b[..n].iter().map(|&rgb| to_planes(rgb)).collect(),
            weight,
            noise_share,
            reference_read: (reference.read[..n].iter())
                .map(|&read| as_reference && read)
                .collect(),
            view_read: view.read[..n].to_vec(),
            reference_clipped: reference.clipped[..n].to_vec(),
            view_clipped: view.clipped[..n].to_vec(),
        }
    }
}

impl ColourPair {
    /// `q` of the view's colour `value` against the reference at its sample
    /// `at`: the sum over the planes of the squared part of `value` outside
    /// the range the reference takes within [`POSITION_TOLERANCE_TEXELS`]
    /// samples of `at`, over its expected variance there. `None` where the
    /// reference is not read at `at` or its photograph is clipped there,
    /// where the colour test reads no texel; a neighbour that is not read or
    /// is clipped gives the range nothing.
    pub(crate) fn tolerant_q(&self, at: usize, value: [f32; 3]) -> Option<f32> {
        if !self.reference_read[at] || self.reference_clipped[at] {
            return None;
        }
        let side = self.side;
        let (y, x) = (at / side, at % side);
        let reach = POSITION_TOLERANCE_TEXELS;
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for ny in y.saturating_sub(reach)..=(y + reach).min(side - 1) {
            for nx in x.saturating_sub(reach)..=(x + reach).min(side - 1) {
                let k = ny * side + nx;
                if !self.reference_read[k] || self.reference_clipped[k] {
                    continue;
                }
                for p in 0..3 {
                    lo[p] = lo[p].min(self.reference[k][p]);
                    hi[p] = hi[p].max(self.reference[k][p]);
                }
            }
        }
        Some(
            (0..3)
                .map(|p| outside_range(value[p], lo[p], hi[p]).powi(2) * self.weight[at][p])
                .sum(),
        )
    }
}
