// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The side of the working grid the views are sampled on: the reference
//! view's footprint of the patch, and the largest side that can give, which
//! the step's memory is bounded by.

use super::super::working_memory::WorkingCause;

/// The smallest working grid: three samples a side are the fewest that cut
/// into nine cells.
pub(super) const MIN_WORKING_RESOLUTION: u32 = 3;

/// How far over a whole number of photograph pixels a footprint may read and
/// still round up to that number, in px.
///
/// An absolute tolerance, because the footprint is compared with whole
/// pixels whatever its size. The Jacobian is a central difference of the
/// projection half a grid px either side of the centre, so a footprint that
/// is a whole number of pixels reads a few ten-millionths of a pixel over it
/// (32.0000005 on the tests' scene); a thousandth of a pixel is well above
/// that and far below any footprint difference that matters to the grid.
const FOOTPRINT_TOLERANCE_PX: f64 = 1e-3;

/// The working grid's side for `None`: the patch's longer side in the
/// reference view's photograph pixels, rounded up and clamped to
/// `base ..= 2 · base`.
///
/// `jacobian` is the reference render map's Jacobian at the patch centre on a
/// grid of `base` samples a side
/// ([`patch_grid_jacobian`](crate::camera::warp_map::patch_grid_jacobian)),
/// photograph px per grid px; its two columns are the patch's `u` and `v`
/// axes as the view sees them, so the patch's side along each is `base`
/// times a column's length.
///
/// One sample per photograph pixel has no bound against the patch, which can
/// span hundreds of pixels close up, and the cost grows with the square of
/// the side, so the side is at most `2 · base`; at least `base`, it is never
/// coarser than the patch's own grid. Without a Jacobian it is `base`.
///
/// The side is rounded up after [`FOOTPRINT_TOLERANCE_PX`] is taken off, so a
/// footprint that is a whole number of pixels up to the Jacobian's own error
/// keeps that number.
pub(super) fn working_side(jacobian: Option<[[f64; 2]; 2]>, base: u32) -> u32 {
    let Some(j) = jacobian else {
        return base;
    };
    let along_u = j[0][0].hypot(j[1][0]);
    let along_v = j[0][1].hypot(j[1][1]);
    let side_px = f64::from(base) * along_u.max(along_v);
    if !side_px.is_finite() {
        return base;
    }
    let cap = base.saturating_mul(2);
    let side = (side_px - FOOTPRINT_TOLERANCE_PX).ceil();
    (side.min(f64::from(cap)) as u32).clamp(base, cap)
}

/// The largest side the working grid can take, and the setting it follows:
/// `working` where it is given, and otherwise twice the patch resolution,
/// `stored` or the fit's own `resolution` ([`working_side`]). Where that is
/// the stored one, the stored bitmaps are the cause and `working_resolution`
/// sets a side in their place.
pub(in crate::bench::normal) fn working_side_at_most(
    working: Option<u32>,
    stored: Option<u32>,
    resolution: u32,
) -> (u32, WorkingCause) {
    let (side, cause) = match (working, stored) {
        (Some(side), _) => (side, WorkingCause::setting("working_resolution")),
        (None, Some(resolution)) => (
            resolution.saturating_mul(2),
            WorkingCause::StoredBitmaps {
                resolution,
                instead: Some("working_resolution".to_owned()),
            },
        ),
        (None, None) => (
            resolution.saturating_mul(2),
            WorkingCause::setting("fit.refine.resolution"),
        ),
    };
    (side.max(2 * MIN_WORKING_RESOLUTION), cause)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_working_side_follows_the_reference_footprint_within_r_and_2r() {
        // A patch whose `u` axis spans 1.5 photograph px per grid px and whose
        // `v` axis spans less: the longer side, 24 · 1.5 = 36 px, rounded up.
        let j = [[1.5, 0.0], [0.0, 0.8]];
        assert_eq!(working_side(Some(j), 24), 36);
        // The longer side is read along either axis, at any angle in the image.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(working_side(Some([[0.3, 1.2 * s], [0.1, 1.2 * s]]), 20), 24);
        // A fraction of a pixel rounds up.
        assert_eq!(working_side(Some([[1.01, 0.0], [0.0, 1.0]]), 24), 25);
        // A whole number of pixels up to the Jacobian's error keeps that number:
        // 32.0000005 px is 32, as the tests' scene reads its 32 px patch.
        let over = 32.000_000_5 / 24.0;
        assert_eq!(working_side(Some([[over, 0.0], [0.0, over]]), 24), 32);
        // More than 2R px clamps to 2R; fewer than R clamps to R.
        assert_eq!(working_side(Some([[5.0, 0.0], [0.0, 5.0]]), 24), 48);
        assert_eq!(working_side(Some([[0.4, 0.0], [0.0, 0.6]]), 24), 24);
        // No Jacobian, or one that is not finite, is R.
        assert_eq!(working_side(None, 24), 24);
        assert_eq!(working_side(Some([[f64::NAN, 0.0], [0.0, 1.0]]), 24), 24);
    }
}
