// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pixel residual of one observation under a world-to-camera pose, with
//! the one rule for whether the camera sees the point.
//!
//! Growth's inlier fractions and residuals, pose refinement's trim and inlier
//! count, rotation-locked resection's trim gate, the finite path of
//! `resect_images`, its cluster self-consistency check, the rotation-only
//! fit and `reprojection_residuals` all read a residual through this module,
//! so they agree on which observations a pose can explain at all.
//!
//! **An observation the lens maps no ray to sees nothing.** Its pixel has no
//! ray, `pixel_to_ray(uv)` is `None` (past the reach of an `SFMTOOL_FISHEYE`
//! spline, more than `f·π` from the principal point of a `SIMPLE_FISHEYE`
//! camera, outside the ellipse with half-axes `fx·π` and `fy·π` around that of
//! a `FISHEYE` one, or where a spline that violates the monotonicity invariant
//! has no preimage), so no point is in front of it, on every model. A
//! projection can still land near such a pixel, from a point near the rim of
//! what the lens sees, and would otherwise be scored by its distance.
//!
//! **"In front" is otherwise model-dependent.** For the perspective family it
//! is the half-space `z < 0` of the canonical camera frame (the camera looks
//! along `−Z`), which is also exactly that family's projection domain. A
//! [`CameraModel::needs_ray_path`] camera (fisheye, equirectangular) images
//! past 90° off axis, where a real sighting has `z >= 0`, so for it "in front"
//! is positive range along the observed ray, `ray·c > 0`, where
//! `ray = pixel_to_ray(uv)` and `c` is the camera-frame point. That refuses a
//! point on the far side of the observation's own ray, which a ray-path
//! projection can otherwise score as an inlier: the equidistant family maps
//! both the axis and its antipode to the principal point. See
//! `specs/core/geometry/absolute-pose.md` § Definitions, and
//! `specs/core/geometry/rotation-locked-resection.md` § Mechanism for why the
//! resection's sign-blind rows need it.
//!
//! The functions that take an observation's ray take it as the caller holds
//! it, `pixel_to_ray(uv)` computed once per observation, so a pixel with no
//! ray is a refusal rather than a recomputation.
//!
//! [`CameraModel::needs_ray_path`]: crate::camera::CameraModel::needs_ray_path

use nalgebra::{UnitQuaternion, Vector3};

use crate::CameraIntrinsics;

/// The observation's ray, `pixel_to_ray(uv)`, or `None` where the lens maps
/// no ray to the pixel.
pub(crate) fn observed_ray(cam: &CameraIntrinsics, uv: &[f64; 2]) -> Option<Vector3<f64>> {
    cam.pixel_to_ray(uv[0], uv[1]).map(Vector3::from)
}

/// Whether the camera-frame point (or direction) `c` is in front of the
/// camera for an observation whose ray is `ray`, by the rule in the module
/// documentation. `ray` is [`observed_ray`] at any positive length: `None`,
/// a pixel with no ray, sees nothing, and a perspective camera reads no more
/// of it than that it exists.
pub(crate) fn in_front(
    cam: &CameraIntrinsics,
    ray: Option<&Vector3<f64>>,
    c: &Vector3<f64>,
) -> bool {
    let Some(ray) = ray else {
        return false;
    };
    if cam.model.needs_ray_path() {
        ray.dot(c) > 0.0
    } else {
        c.z < 0.0
    }
}

/// Pixel residual norm of the observation at `uv` of the camera-frame point
/// `c`, or `None` when `c` is not finite, is not [`in_front`] of the camera
/// (which includes a pixel with no ray), or is outside the camera model's
/// domain (`ray_to_pixel` refuses it).
///
/// `ray` is as [`in_front`] takes it.
pub(crate) fn residual_norm(
    cam: &CameraIntrinsics,
    uv: &[f64; 2],
    ray: Option<&Vector3<f64>>,
    c: &Vector3<f64>,
) -> Option<f64> {
    if !(c.x.is_finite() && c.y.is_finite() && c.z.is_finite()) || !in_front(cam, ray, c) {
        return None;
    }
    let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z])?;
    let [du, dv] = cam.pixel_offset(*uv, [u, v]);
    Some(du.hypot(dv))
}

/// [`residual_norm`] of the observation at `uv` of the world row `x` under
/// the world-to-camera pose `(r, t)`: `c = r·x + t` for a position, and
/// `c = r·x` for a direction, a point at infinity (`at_infinity`, a `w = 0`
/// row), which the translation does not move. It computes the observation's
/// ray, [`observed_ray`], itself.
pub(crate) fn pose_residual_norm(
    cam: &CameraIntrinsics,
    r: &UnitQuaternion<f64>,
    t: &Vector3<f64>,
    x: &[f64; 3],
    at_infinity: bool,
    uv: &[f64; 2],
) -> Option<f64> {
    let rotated = r * Vector3::new(x[0], x[1], x[2]);
    let c = if at_infinity { rotated } else { rotated + t };
    residual_norm(cam, uv, observed_ray(cam, uv).as_ref(), &c)
}

#[cfg(test)]
mod tests;
