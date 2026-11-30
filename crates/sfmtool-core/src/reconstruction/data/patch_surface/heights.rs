// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A patch's height field as a reader evaluates it: the decoded heights of its
//! texels and the surface between their centres, by the `.sfmr` format's
//! default reading (`specs/formats/sfmr-file-format.md` § "Between texel
//! centres"). The resample that carries a moved patch and the render that
//! follows the surface both read the surface through [`PatchSurfaceHeights`],
//! so the two agree on where the surface is.

use sfmtool_sfmr_format::decode_patch_height;

/// One patch's height field decoded: the height of each texel of its `R × R`
/// grid in half-extents along the patch normal, or none at an excluded
/// texel, and the surface between the texel centres.
///
/// Built from the stored codes with [`Self::from_codes`]. A point lies on the
/// surface only where it is inside the square and its nearest texel is
/// included; its height there is the bilinear interpolation of the four
/// texel centres around it, an excluded corner's weight dropped and the rest
/// renormalised, and in the half texel between the outermost centres and the
/// square's edge the interpolation is clamped to those centres.
///
/// ```
/// use sfmtool_core::reconstruction::PatchSurfaceHeights;
///
/// // A 2 x 2 field: the left column at height 0, the right one excluded.
/// let heights = PatchSurfaceHeights::from_codes(&[0, -128, 0, -128], 2).unwrap();
/// assert_eq!(heights.texel_height(1), None);
/// // A point nearest the left column is on the surface at height 0.
/// assert_eq!(heights.height_at(-0.4, 0.2).map(|(h, _)| h), Some(0.0));
/// // One nearest the right column is not.
/// assert_eq!(heights.height_at(0.4, 0.2), None);
/// assert!(!heights.is_flat());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PatchSurfaceHeights {
    /// Per texel, row-major, its height; `NaN` at an excluded texel.
    heights: Vec<f64>,
    resolution: usize,
}

impl PatchSurfaceHeights {
    /// The field of an `r × r` row of height codes, row `y` and column `x`
    /// at `y · r + x`. `None` where `r` is `0` or `codes` is not `r²` long.
    pub fn from_codes(codes: &[i8], resolution: usize) -> Option<Self> {
        if resolution == 0 || resolution.checked_mul(resolution) != Some(codes.len()) {
            return None;
        }
        Some(Self {
            heights: codes
                .iter()
                .map(|&c| decode_patch_height(c).map_or(f64::NAN, f64::from))
                .collect(),
            resolution,
        })
    }

    /// `R`, the grid's edge in texels.
    pub fn resolution(&self) -> usize {
        self.resolution
    }

    /// Texel `i`'s height (`i = y · R + x`), or `None` where it is excluded
    /// or past the grid.
    pub fn texel_height(&self, i: usize) -> Option<f64> {
        self.heights.get(i).copied().filter(|h| !h.is_nan())
    }

    /// Whether every texel is included at height `0`: the flat square, which
    /// a render draws exactly as it draws a patch with no surface.
    pub fn is_flat(&self) -> bool {
        self.heights.iter().all(|&h| h == 0.0)
    }

    /// The lowest and highest included heights, or `None` where no texel is
    /// included.
    pub(crate) fn height_range(&self) -> Option<(f64, f64)> {
        let (low, high) = self
            .heights
            .iter()
            .filter(|h| !h.is_nan())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &x| {
                (l.min(x), h.max(x))
            });
        (low <= high).then_some((low, high))
    }

    /// The texel nearest the patch coordinates `(s, t)`, or `None` outside
    /// the square `[-1, 1]²`.
    pub fn nearest(&self, s: f64, t: f64) -> Option<usize> {
        if !(s.abs() <= 1.0 && t.abs() <= 1.0) {
            return None;
        }
        let half = self.resolution as f64 / 2.0;
        let last = self.resolution - 1;
        let x = (((s + 1.0) * half).floor() as usize).min(last);
        let y = (((1.0 - t) * half).floor() as usize).min(last);
        Some(y * self.resolution + x)
    }

    /// The surface's height at `(s, t)` in half-extents, with the texel
    /// nearest it, or `None` where the point is not on the surface: outside
    /// the square, or nearest an excluded texel.
    pub fn height_at(&self, s: f64, t: f64) -> Option<(f64, usize)> {
        let nearest = self.nearest(s, t)?;
        if self.heights[nearest].is_nan() {
            return None;
        }
        let r = self.resolution;
        if r == 1 {
            return Some((self.heights[0], 0));
        }
        let top = (r - 1) as f64;
        let fx = ((s + 1.0) * r as f64 / 2.0 - 0.5).clamp(0.0, top);
        let fy = ((1.0 - t) * r as f64 / 2.0 - 0.5).clamp(0.0, top);
        let (x0, y0) = (
            (fx.floor() as usize).min(r - 2),
            (fy.floor() as usize).min(r - 2),
        );
        let (wx, wy) = (fx - x0 as f64, fy - y0 as f64);
        let mut sum = 0.0;
        let mut weight = 0.0;
        for (dy, ky) in [(0, 1.0 - wy), (1, wy)] {
            for (dx, kx) in [(0, 1.0 - wx), (1, wx)] {
                let h = self.heights[(y0 + dy) * r + x0 + dx];
                if !h.is_nan() {
                    sum += kx * ky * h;
                    weight += kx * ky;
                }
            }
        }
        // The nearest corner is included and weighs at least 1/4.
        Some((sum / weight, nearest))
    }
}
