// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! How well a fill-in's measured surface agrees with a neighbour's where the
//! two overlap, read from the two height fields. No photograph is read here.
//!
//! `specs/core/bench/fill-surface-gaps.md` § "Agreement" is the design. The
//! geometry is in `f64`, as the site search's is and for the same reason; the
//! two numbers reported are `f32`, which holds the three significant digits a
//! parallax of hundredths of a pixel to tens of pixels is read to.

use nalgebra::Vector3;
use sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED;

use crate::numeric::median;
use crate::patch::normal_refine::ProjectedImage;
use crate::reconstruction::PatchSurfaceHeights;

use super::sites::{parallax_rate, texel_coordinates, SurfacePatch};
use super::SurfaceAgreement;

/// The fewest texels of a fill-in that must lie on a neighbour's surface for
/// an agreement to be reported: an eighth of the 64 texels of a ninth of a
/// 24-texel patch.
pub(super) const MIN_OVERLAP_TEXELS: usize = 8;

/// The standard deviation of the rounding of a height to its code, in
/// half-extents: the step from `code` to the next code away from zero,
/// `(33 + 2|code|) / 20193`, over `√12`.
fn quantization_sigma(code: i8) -> f64 {
    (33.0 + 2.0 * f64::from(code).abs()) / 20193.0 / 12f64.sqrt()
}

/// One patch's surface for the comparison: its frame and its height field.
pub(super) struct Surface<'a> {
    pub(super) patch: &'a SurfacePatch,
    pub(super) heights: &'a PatchSurfaceHeights,
}

/// The agreement of `fill_in`'s surface with `neighbour`'s over the texels of
/// the fill-in that lie on the neighbour's surface, or `None` with fewer than
/// [`MIN_OVERLAP_TEXELS`] of them or no parallax rate from `views`, the
/// images that observe both.
///
/// Each such texel's offset is its distance from the neighbour's surface
/// along the neighbour's normal, positive on the side the normal points to.
/// Times the parallax rate at the overlap it is a parallax in pixels, and
/// over the noise of the pair it is a `z`: the keypoint noise `sigma_px` of
/// each patch and the rounding of each height to its code, all independent.
pub(super) fn surface_agreement(
    fill_in: &Surface<'_>,
    neighbour: &Surface<'_>,
    images: &[ProjectedImage<'_>],
    views: &[u32],
    sigma_px: f64,
) -> Option<SurfaceAgreement> {
    let r = fill_in.heights.resolution();
    let codes = fill_in.heights.codes();
    let neighbour_codes = neighbour.heights.codes();
    // Per overlapping texel: its offset in world units, and the two heights'
    // rounding noise in world units.
    let mut texels: Vec<(f64, f64)> = Vec::new();
    let mut centroid = Vector3::<f64>::zeros();
    for y in 0..r {
        for x in 0..r {
            let i = y * r + x;
            let Some(height) = fill_in.heights.texel_height(i) else {
                continue;
            };
            let (s, t) = texel_coordinates(y, x, r);
            let position = fill_in.patch.at(s, t, height);
            let (ns, nt, offset) = neighbour.patch.coordinates_of(&position);
            let Some((neighbour_height, nearest)) = neighbour.heights.height_at(ns, nt) else {
                continue;
            };
            let code = neighbour_codes
                .get(nearest)
                .copied()
                .filter(|&c| c != PATCH_HEIGHT_EXCLUDED)
                .unwrap_or(0);
            let rounding = (quantization_sigma(codes[i]) * fill_in.patch.half_extent)
                .hypot(quantization_sigma(code) * neighbour.patch.half_extent);
            texels.push((
                offset - neighbour_height * neighbour.patch.half_extent,
                rounding,
            ));
            centroid += position;
        }
    }
    if texels.len() < MIN_OVERLAP_TEXELS {
        return None;
    }
    centroid /= texels.len() as f64;
    let rate = parallax_rate(
        images,
        views,
        &centroid,
        &neighbour.patch.normal,
        0.01 * neighbour.patch.half_extent,
    )?;
    let parallax: Vec<f64> = texels.iter().map(|(offset, _)| offset * rate).collect();
    let z: Vec<f64> = texels
        .iter()
        .map(|(offset, rounding)| {
            offset * rate / (2.0 * sigma_px * sigma_px + (rounding * rate).powi(2)).sqrt()
        })
        .collect();
    Some(SurfaceAgreement {
        parallax_px: median(&parallax) as f32,
        z: median(&z) as f32,
        texels: texels.len() as u32,
    })
}
