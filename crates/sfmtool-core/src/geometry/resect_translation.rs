// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Rotation-locked resection: solve a camera's translation against known
//! world points when its world-to-camera rotation is already fixed.
//!
//! See `specs/core/geometry/rotation-locked-resection.md`. With the rotation fixed the
//! problem is linear in the three translation components: each observation's
//! unit ray `r_k = pixel_to_ray(uv_k)` must be parallel to `R·X_k + t`, giving
//! the cross-product rows `[r_k]ₓ · t = −[r_k]ₓ · R·X_k`. Working in ray space
//! keeps the mechanism camera-model-agnostic — fisheye and equirectangular
//! observations resect through the same equations, `pixel_to_ray` absorbing
//! the model.
//!
//! The solve is trimmed iteratively reweighted least squares: a least-squares
//! solve over the current observation set, then a re-gate keeping observations
//! in front of the camera with pixel residual (through `ray_to_pixel`) below
//! `max_error_px`, repeated for three rounds or until the kept set is stable.
//! A round that keeps fewer than two observations fails the resection, since
//! two rays are the fewest that determine a translation. When the rounds run
//! out before the set is stable, the translation is solved once more over the
//! final kept set, so the returned translation is always the least-squares fit
//! over the returned inliers. Fewer than `min_inliers` of those inliers within
//! the gate at that translation fails the resection; an earlier round that dips
//! under the floor does not, since the next solve over its survivors can
//! re-admit observations.
//!
//! **"In front" is model-dependent, because the rows are sign-blind.**
//! `[r_k]ₓ·(R·X_k + t)` vanishes for `−r_k` as well, so the equations alone
//! cannot tell a point from its reflection through the camera centre and the
//! trim gate is what carries the chirality. For the perspective family that is
//! the half-space `(R·X_k + t)_z < 0` (the canonical camera looks along `−Z`),
//! which is also exactly that family's projection domain. A `needs_ray_path`
//! camera images past 90° off axis, where the half-space would reject the whole
//! periphery — the population this module's model-agnosticism claim is about —
//! so its chirality is positive RANGE along the observed ray,
//! `r_k·(R·X_k + t) > 0`. See `residual_norm`.

use nalgebra::{Matrix3, UnitQuaternion, Vector3};

use crate::CameraIntrinsics;

/// A point behind the camera / outside the model domain reports this pixel
/// residual norm — large enough to never pass the gate, finite so the output
/// stays well-formed.
const INVALID_RESIDUAL: f64 = 1e6;

/// Trim rounds: least-squares solve + residual gate per round.
const TRIM_ROUNDS: usize = 3;

/// Fewest survivors a trim round may keep: two non-parallel rays are the
/// fewest that determine a translation, so a round keeping one leaves the next
/// solve underdetermined.
const MIN_ROUND_SURVIVORS: usize = 2;

/// Relative ridge added to the normal matrix only when the plain 3×3 solve
/// fails (exactly parallel rays): a degenerate bundle still returns the
/// least-squares translation — conditioning is the caller's concern.
const RIDGE: f64 = 1e-12;

/// Result of [`resect_translation`].
#[derive(Clone, Debug)]
pub struct TranslationResection {
    /// World-to-camera translation (canonical convention, `x_cam = R·X + t`).
    pub translation: Vector3<f64>,
    /// Per-input-observation survivor mask (in front and within the gate).
    pub inliers: Vec<bool>,
    /// Per-input-observation pixel residual norm at the final translation.
    /// Behind-camera / out-of-domain observations report `INVALID_RESIDUAL`.
    pub residual_norms: Vec<f64>,
}

/// Least-squares translation over `kept`: with unit rays the stacked
/// cross-product rows reduce to the normal equations
/// `Σ (I − r·rᵀ) · t = −Σ (I − r·rᵀ) · R·X` (each `[r]ₓᵀ[r]ₓ = I − r·rᵀ`).
fn solve_ls(
    rays: &[Vector3<f64>],
    rot_pts: &[Vector3<f64>],
    kept: &[bool],
) -> Option<Vector3<f64>> {
    let mut m = Matrix3::<f64>::zeros();
    let mut b = Vector3::<f64>::zeros();
    for i in 0..rays.len() {
        if !kept[i] {
            continue;
        }
        let proj = Matrix3::identity() - rays[i] * rays[i].transpose();
        m += proj;
        b -= proj * rot_pts[i];
    }
    if let Some(t) = m.lu().solve(&b) {
        if t.iter().all(|v| v.is_finite()) {
            return Some(t);
        }
    }
    // Rank-deficient normal matrix (exactly parallel rays): a small relative
    // ridge picks a finite least-squares solution.
    let mut ridged = m;
    let scale = m.trace().abs().max(1.0);
    for d in 0..3 {
        ridged[(d, d)] += RIDGE * scale;
    }
    let t = ridged.lu().solve(&b)?;
    t.iter().all(|v| v.is_finite()).then_some(t)
}

/// Pixel residual norm of one observation at translation `t`, or
/// [`INVALID_RESIDUAL`] when the point is not in front of the camera or
/// `ray_to_pixel` cannot project it.
///
/// "In front" is the half-space `z < 0` for the perspective family and
/// positive range along the observed ray, `ray·(R·X + t) > 0`, for
/// [`CameraModel::needs_ray_path`] models. The trim gate is where the
/// chirality comes from, because the cross-product rows are sign-blind; see
/// `specs/core/geometry/rotation-locked-resection.md` § Mechanism.
///
/// [`CameraModel::needs_ray_path`]: crate::camera::CameraModel::needs_ray_path
fn residual_norm(
    cam: &CameraIntrinsics,
    uv: &[f64; 2],
    ray: &Vector3<f64>,
    rot_pt: &Vector3<f64>,
    t: &Vector3<f64>,
) -> f64 {
    let c = rot_pt + t;
    let in_front = if cam.model.needs_ray_path() {
        ray.dot(&c) > 0.0
    } else {
        c.z < 0.0
    };
    if !in_front {
        return INVALID_RESIDUAL;
    }
    match cam.ray_to_pixel([c.x, c.y, c.z]) {
        Some((u, v)) => (u - uv[0]).hypot(v - uv[1]),
        None => INVALID_RESIDUAL,
    }
}

/// Resect a camera's translation against known world points with the
/// world-to-camera rotation locked.
///
/// - `uv`: observed pixels (full image coordinates), one per correspondence.
/// - `points`: world points (canonical frame), one per correspondence.
/// - `rotation`: the fixed world-to-camera rotation (`x_cam = R·X + t`).
/// - `max_error_px`: trim gate on the pixel residual norm.
/// - `min_inliers`: fewer than this many of the final kept set within the gate
///   at the returned translation fails.
///
/// The returned translation is the least-squares fit over the returned
/// `inliers`. Returns `None` when the observation counts disagree, when a trim
/// round keeps fewer than two observations, or when fewer than `min_inliers`
/// of the final kept set lie within the gate at the returned translation. See
/// `specs/core/geometry/rotation-locked-resection.md`.
pub fn resect_translation(
    cam: &CameraIntrinsics,
    rotation: &UnitQuaternion<f64>,
    points: &[[f64; 3]],
    uv: &[[f64; 2]],
    max_error_px: f64,
    min_inliers: usize,
) -> Option<TranslationResection> {
    let n = points.len();
    if uv.len() != n || n < min_inliers.max(1) {
        return None;
    }

    // Unit rays and rotated world points, computed once. A non-finite or
    // zero-length ray (or non-finite point) can never be an inlier and must
    // not poison the normal equations: excluded from every kept set.
    let mut rays = Vec::with_capacity(n);
    let mut rot_pts = Vec::with_capacity(n);
    let mut valid = vec![true; n];
    for i in 0..n {
        let r = cam
            .pixel_to_ray(uv[i][0], uv[i][1])
            .unwrap_or([f64::NAN; 3]);
        let mut ray = Vector3::new(r[0], r[1], r[2]);
        let norm = ray.norm();
        if !norm.is_finite() || norm < 1e-12 {
            valid[i] = false;
            ray = Vector3::zeros();
        } else {
            ray /= norm;
        }
        let x = points[i];
        let rot_pt = rotation * Vector3::new(x[0], x[1], x[2]);
        if !rot_pt.iter().all(|v| v.is_finite()) {
            valid[i] = false;
        }
        rays.push(ray);
        rot_pts.push(rot_pt);
    }

    // Trimmed IRLS: solve over the kept set, re-gate, repeat until stable.
    let mut kept = valid.clone();
    if kept.iter().filter(|&&k| k).count() < min_inliers {
        return None;
    }
    let gate = |t: &Vector3<f64>| -> Vec<bool> {
        (0..n)
            .map(|i| {
                valid[i] && residual_norm(cam, &uv[i], &rays[i], &rot_pts[i], t) < max_error_px
            })
            .collect()
    };
    let mut translation = Vector3::zeros();
    let mut stable = false;
    for _ in 0..TRIM_ROUNDS {
        translation = solve_ls(&rays, &rot_pts, &kept)?;
        let new_kept = gate(&translation);
        // An intermediate round may dip under the floor: the next solve over
        // its survivors can re-admit observations, and the floor is a verdict
        // on the set the trim ends with, not on the way there. A round keeping
        // fewer than two observations ends the trim, since the next solve would
        // be underdetermined.
        if new_kept.iter().filter(|&&k| k).count() < MIN_ROUND_SURVIVORS {
            return None;
        }
        stable = new_kept == kept;
        kept = new_kept;
        if stable {
            break;
        }
    }
    if !stable {
        // The rounds ran out with the last gate still changing the set, so
        // `translation` is the fit over the round before. Solve over the set
        // being returned, and read the floor on its members within the gate
        // at that fit.
        translation = solve_ls(&rays, &rot_pts, &kept)?;
    }
    let regated = gate(&translation);
    let within = (0..n).filter(|&i| kept[i] && regated[i]).count();
    if within < min_inliers {
        return None;
    }

    let residual_norms: Vec<f64> = (0..n)
        .map(|i| {
            if valid[i] {
                residual_norm(cam, &uv[i], &rays[i], &rot_pts[i], &translation)
            } else {
                INVALID_RESIDUAL
            }
        })
        .collect();
    Some(TranslationResection {
        translation,
        inliers: kept,
        residual_norms,
    })
}

#[cfg(test)]
mod tests;
