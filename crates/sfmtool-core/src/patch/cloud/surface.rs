// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where a ray meets a patch's measured surface: the patch square displaced
//! along its normal by a height field, `C + s·u + t·v + h·e·n`
//! (`specs/core/reconstruction/patch-surface.md` § "Marching a ray through
//! the surface"). A measurement endpoint reads a pixel onto the surface with
//! [`OrientedPatch::meet_surface`], and SfM Explorer's Track View reads the
//! pixel under the pointer in a tile's hover view the same way.

use nalgebra::{Matrix3, Point3, Vector3};

use super::OrientedPatch;
use crate::camera::warp_map::surface_displacement;
use crate::reconstruction::{
    march_patch_surface, mirrored_patch_codes, ray_box_entry, PatchSurfaceHeights,
    MARCH_BOX_PADDING,
};

#[cfg(test)]
mod tests;

/// Which side of a surface a ray meets it from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceSide {
    /// From the side the patch's normal points to: the side a camera that
    /// sees the patch from the front is on, and the only side SfM Explorer's
    /// Patches point style draws.
    Above,
    /// From the side the normal points away from, the underside, as a camera
    /// behind the patch's plane sees it.
    Below,
}

/// Where a ray meets a patch's surface: what [`OrientedPatch::meet_surface`]
/// returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceMeeting {
    /// `λ` of the meeting on the ray `origin + λ · direction`, in units of the
    /// direction given; above `0`.
    pub distance: f64,
    /// `(s, t)`, each in `[-1, 1]`: the texel coordinates of the meeting.
    pub patch_coords: [f64; 2],
    /// `h`, the meeting's height above the square in half-extents along the
    /// normal, on the surface the height field reads at `(s, t)` to within
    /// the march's `f32` arithmetic.
    pub height: f64,
}

impl OrientedPatch {
    /// The place of patch coordinates `(s, t, h)` on this patch's surface,
    /// `C + s·u + t·v + h·e·n`, with `u` and `v` the half-extent vectors,
    /// `n = normalize(u × v)` and `e = sqrt(|u × v|)`, the half-extent a
    /// height is measured in. `None` for a point at infinity, whose surface
    /// has no height, and for a frame that gives no normal.
    ///
    /// ```
    /// use nalgebra::{Point3, Vector3};
    /// use sfmtool_core::patch::cloud::OrientedPatch;
    ///
    /// let patch = OrientedPatch::new(Point3::origin(), Vector3::x(), Vector3::y(), [0.5, 0.5]);
    /// // Half a half-extent above the texel at (1, 0): 0.25 along the normal z.
    /// let place = patch.surface_point(1.0, 0.0, 0.5).unwrap();
    /// assert!((place - Point3::new(0.5, 0.0, 0.25)).norm() < 1e-12);
    /// ```
    pub fn surface_point(&self, s: f64, t: f64, h: f64) -> Option<Point3<f64>> {
        let step = surface_displacement(self)?;
        Some(self.to_world(s, t) + step * h)
    }

    /// Where the ray `origin + λ · direction` first meets this patch's
    /// surface `heights` from `side`, with `λ > 0`, or `None` where it does
    /// not.
    ///
    /// The surface is the square displaced along the normal by the heights,
    /// read as [`PatchSurfaceHeights::height_at`] reads them: an excluded
    /// texel is a hole the ray passes through, and so is the half texel
    /// around it that its nearest texel is. From [`SurfaceSide::Above`] the
    /// ray passes through the surface's underside and meets only the side
    /// the normal points to; from [`SurfaceSide::Below`] the other way round.
    /// The meeting is found by [`march_patch_surface`], the march SfM
    /// Explorer's Patches point style draws the surface with and `sfm
    /// render-patches` renders it with, so all three put a pixel on the same
    /// place of the surface. The ray is taken into patch coordinates and moved
    /// to where it enters the surface's box in `f64`, and marched from there.
    ///
    /// `None` also for a point at infinity, whose surface has no height, a
    /// frame that gives no normal, a field with no included texel, and an
    /// origin or direction that is not finite.
    ///
    /// ```
    /// use nalgebra::{Point3, Vector3};
    /// use sfmtool_core::patch::cloud::{OrientedPatch, SurfaceSide};
    /// use sfmtool_core::reconstruction::PatchSurfaceHeights;
    /// use sfmtool_sfmr_format::encode_patch_height;
    ///
    /// let patch = OrientedPatch::new(Point3::origin(), Vector3::x(), Vector3::y(), [0.5, 0.5]);
    /// // A 2 × 2 field lifted by half a half-extent everywhere.
    /// let h = encode_patch_height(0.5).unwrap();
    /// let heights = PatchSurfaceHeights::from_codes(&[h; 4], 2).unwrap();
    /// // Straight down from z = 3 at x = 0.1: the surface is at z = 0.5 h,
    /// // the half-extent 0.5 times the height h the code decodes to.
    /// let h = heights.texel_height(0).unwrap();
    /// let down = Vector3::new(0.0, 0.0, -1.0);
    /// let met = patch
    ///     .meet_surface(&heights, &Point3::new(0.1, 0.0, 3.0), &down, SurfaceSide::Above)
    ///     .unwrap();
    /// assert!((met.distance - (3.0 - 0.5 * h)).abs() < 1e-5);
    /// assert!((met.height - h).abs() < 1e-5);
    /// assert!((met.patch_coords[0] - 0.2).abs() < 1e-6);
    /// // From the front, the underside is not met.
    /// let up = -down;
    /// let below = Point3::new(0.1, 0.0, -3.0);
    /// assert_eq!(patch.meet_surface(&heights, &below, &up, SurfaceSide::Above), None);
    /// assert!(patch.meet_surface(&heights, &below, &up, SurfaceSide::Below).is_some());
    /// ```
    pub fn meet_surface(
        &self,
        heights: &PatchSurfaceHeights,
        origin: &Point3<f64>,
        direction: &Vector3<f64>,
        side: SurfaceSide,
    ) -> Option<SurfaceMeeting> {
        let step = surface_displacement(self)?;
        let frame = Matrix3::from_columns(&[
            self.u_axis * self.half_extent[0],
            self.v_axis * self.half_extent[1],
            step,
        ]);
        let inverse = frame.try_inverse()?;
        let o = inverse * (origin - self.center);
        let d = inverse * direction;
        let (low, high) = heights.height_range()?;
        let range = (low - MARCH_BOX_PADDING, high + MARCH_BOX_PADDING);
        let r = heights.resolution();
        // The march runs in f32 from the box entry, found in f64; with a unit
        // direction its `σ` is a distance in half-extents from the entry.
        let length = d.norm();
        let unit = d / length;
        let (entry, before) = ray_box_entry(o, unit, range)?;
        let f32s = |v: Vector3<f64>| [v.x as f32, v.y as f32, v.z as f32];
        let sigma = match side {
            SurfaceSide::Above => march_patch_surface(
                heights.codes(),
                r,
                f32s(entry),
                f32s(unit),
                (range.0 as f32, range.1 as f32),
            )?,
            SurfaceSide::Below => {
                // The surface mirrored through h = 0, whose hits from above
                // are the surface's from below.
                let mirrored = mirrored_patch_codes(heights.codes());
                let flip = Vector3::new(1.0, 1.0, -1.0);
                march_patch_surface(
                    &mirrored,
                    r,
                    f32s(entry.component_mul(&flip)),
                    f32s(unit.component_mul(&flip)),
                    (-range.1 as f32, -range.0 as f32),
                )?
            }
        };
        let sigma = (before + f64::from(sigma)) / length;
        let at = o + d * sigma;
        (sigma > 0.0 && at.iter().all(|x| x.is_finite())).then_some(SurfaceMeeting {
            distance: sigma,
            patch_coords: [at.x.clamp(-1.0, 1.0), at.y.clamp(-1.0, 1.0)],
            height: at.z,
        })
    }
}
