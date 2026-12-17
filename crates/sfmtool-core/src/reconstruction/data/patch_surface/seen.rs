// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which texels of a patch's surface a camera sees by geometry alone: those
//! that project inside its photograph and that the surface itself does not
//! hide from it. The masked-plane normal reads its candidate and stored
//! surfaces through this, and clearing inconsistent colour reads a stored
//! surface through it again, so the two agree on a view's geometric coverage
//! (`specs/core/bench/masked-plane-normal.md` § "Visibility bits", rules 1
//! and 2).

use nalgebra::Vector3;

use super::PatchSurfaceHeights;
use crate::camera::CameraIntrinsics;
use crate::geometry::RigidTransform;
use crate::patch::cloud::OrientedPatch;

/// How far, in patch half-extents, the ray from a texel to a camera may pass
/// under the stored surface before the surface hides the texel from that
/// camera. A first choice, not tuned.
pub(crate) const HIDDEN_TOLERANCE: f64 = 0.02;

/// Each texel's place in the world at `heights` (half-extents along
/// `patch_frame`'s normal; its plane where a height is `NaN`).
pub(crate) fn texel_world(
    patch_frame: &OrientedPatch,
    r: usize,
    heights: &[f64],
) -> Vec<Vector3<f64>> {
    let c = patch_frame.center.coords;
    let (u, v, nf, e) = (
        patch_frame.u_axis,
        patch_frame.v_axis,
        patch_frame.normal(),
        patch_frame.half_extent[0],
    );
    (0..r * r)
        .map(|i| {
            let (x, y) = (i % r, i / r);
            let s = (2 * x + 1) as f64 / r as f64 - 1.0;
            let t = 1.0 - (2 * y + 1) as f64 / r as f64;
            let h = if heights[i].is_finite() {
                heights[i]
            } else {
                0.0
            };
            c + (u * s + v * t + nf * h) * e
        })
        .collect()
}

/// Where the camera `camera` at `cam_from_world` sees the stored surface
/// `heights` of the finite patch `patch_frame`: [`surface_seen_texels`] with
/// each included texel at its centre on the frame's square, raised by its
/// stored height along the frame's normal. One flag per texel, row-major.
pub(crate) fn stored_surface_seen_texels(
    patch_frame: &OrientedPatch,
    heights: &PatchSurfaceHeights,
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
) -> Vec<bool> {
    let r = heights.resolution();
    let decoded: Vec<f64> = (0..r * r)
        .map(|i| heights.texel_height(i).unwrap_or(f64::NAN))
        .collect();
    let world = texel_world(patch_frame, r, &decoded);
    surface_seen_texels(patch_frame, r, &decoded, &world, camera, cam_from_world)
}

/// Where the camera `camera` at `cam_from_world` sees a surface of heights
/// `decoded` (half-extents along `patch_frame`'s normal, `NaN` off the
/// surface) whose texels lie at `world`: at a texel on the surface that
/// projects inside the photograph and that the surface does not hide from
/// the camera (the ray to the camera, marched across the square in
/// half-texel steps, never passes more than [`HIDDEN_TOLERANCE`]
/// half-extents under it). `decoded` and `world` hold `r · r` entries,
/// row-major.
pub(crate) fn surface_seen_texels(
    patch_frame: &OrientedPatch,
    r: usize,
    decoded: &[f64],
    world: &[Vector3<f64>],
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
) -> Vec<bool> {
    let c = patch_frame.center.coords;
    let (u, v, nf, e) = (
        patch_frame.u_axis,
        patch_frame.v_axis,
        patch_frame.normal(),
        patch_frame.half_extent[0],
    );
    let centre = cam_from_world
        .rotation
        .camera_center(&cam_from_world.translation);
    let top = decoded
        .iter()
        .filter(|h| h.is_finite())
        .fold(f64::NEG_INFINITY, |m, &h| m.max(h));
    // The surface's height at frame coordinates `s`, `t`, bilinear over
    // the texel centres on it.
    let surface_at = |s: f64, t: f64| -> Option<f64> {
        let fx = ((s + 1.0) * r as f64 - 1.0) / 2.0;
        let fy = ((1.0 - t) * r as f64 - 1.0) / 2.0;
        let (x0, y0) = (fx.floor(), fy.floor());
        let (wx, wy) = (fx - x0, fy - y0);
        let (mut sum, mut weight) = (0.0, 0.0);
        for (dy, ky) in [(0.0, 1.0 - wy), (1.0, wy)] {
            for (dx, kx) in [(0.0, 1.0 - wx), (1.0, wx)] {
                let (x, y) = (x0 + dx, y0 + dy);
                if x < 0.0 || y < 0.0 || x >= r as f64 || y >= r as f64 {
                    continue;
                }
                let h = decoded[y as usize * r + x as usize];
                if h.is_finite() && kx * ky > 0.0 {
                    sum += kx * ky * h;
                    weight += kx * ky;
                }
            }
        }
        (weight > 0.0).then(|| sum / weight)
    };
    // A step moves half a texel across the square, so the ray leaves the
    // square within `4 · R` steps.
    let max_steps = 4 * r + 4;
    let hidden = |i: usize| -> bool {
        let p = world[i];
        let d = (centre - p).normalize();
        let (ds, dt, dz) = (d.dot(&u) / e, d.dot(&v) / e, d.dot(&nf) / e);
        if dz <= 0.0 {
            // A ray that leaves the surface downward, toward a camera
            // behind the frame or at its grazing edge, passes under it.
            return true;
        }
        let across = ds.hypot(dt);
        if across < 1e-12 {
            return false;
        }
        let q = p - c;
        let (s0, t0, z0) = (q.dot(&u) / e, q.dot(&v) / e, q.dot(&nf) / e);
        let step = (1.0 / r as f64) / across;
        for k in 1..=max_steps {
            let lam = step * k as f64;
            let (s, t, z) = (s0 + ds * lam, t0 + dt * lam, z0 + dz * lam);
            if s.abs() > 1.0 || t.abs() > 1.0 || z > top + HIDDEN_TOLERANCE {
                return false;
            }
            if surface_at(s, t).is_some_and(|h| z < h - HIDDEN_TOLERANCE) {
                return true;
            }
        }
        false
    };
    let inside = |i: usize| {
        camera
            .project_homogeneous(cam_from_world, world[i], 1.0)
            .is_some_and(|[px, py]| {
                px >= 0.0
                    && py >= 0.0
                    && px < f64::from(camera.width)
                    && py < f64::from(camera.height)
            })
    };
    (0..r * r)
        .map(|i| decoded[i].is_finite() && inside(i) && !hidden(i))
        .collect()
}
