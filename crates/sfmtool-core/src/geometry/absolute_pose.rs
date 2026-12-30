// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Absolute pose from 2D-3D correspondences: a Lambda Twist minimal solver
//! ([`p3p_solve`]) and a deterministic RANSAC estimator
//! ([`estimate_absolute_pose`]).
//!
//! Both take correspondences between observed image **bearings** — unit ray
//! directions in the canonical camera frame, where a camera looks along `−Z` and
//! a point in front has `z < 0` — and known world points, and return
//! world-to-camera poses in the same convention, `x_cam = R·X + t`.
//!
//! Both are bit-stable across runs: [`p3p_solve`] is pure, and
//! [`estimate_absolute_pose`]'s minimal samples come from a seeded SplitMix64,
//! so the same inputs and seed give identical output. [`p3p_solve`] returns its
//! at-most-four poses in a plain `Vec` reserved once, rather than a
//! fixed-capacity vector, because the workspace carries no `arrayvec` dependency
//! and uses fixed-capacity vectors nowhere else.
//!
//! See `specs/core/geometry/absolute-pose.md` for the design.

use nalgebra::{Matrix3, Matrix6, Point3, UnitQuaternion, Vector3, Vector6};

use crate::geometry::damping::{length_floor, UNITLESS_FLOOR};
use crate::geometry::polynomial::{polish_cubic_root, solve_cubic, solve_quadratic};
use crate::numeric::splitmix64;

/// A world-to-camera pose: rotation and translation with `x_cam = R·X + t`.
type Pose = (UnitQuaternion<f64>, Vector3<f64>);

/// A depth-system direction is accepted only if the quadric it is scaled
/// against has magnitude above this (relative to the point spread), guarding
/// the `k² = a / dᵀMd` scale recovery against division by ~0.
const SCALE_DENOM_EPS: f64 = 1e-12;

/// Kabsch rejects a point triple whose cross-covariance **second** singular
/// value is below this fraction of the largest — collinear or coincident world
/// points, where the rigid alignment is not determined. Not the third: three
/// points are always coplanar, so the third vanishes for every triple and its
/// direction is fixed by the determinant correction instead.
const KABSCH_RANK_EPS: f64 = 1e-9;

/// A point whose distance from the camera centre is at or below this fraction
/// of the length of the pose's translation is taken to lie on the centre: that
/// distance is the rounding of `R·X + t`, so the point has no predicted
/// direction.
const AT_CENTRE_EPS: f64 = 1e-15;

/// [`refine_pose`] stops when its step turns the camera by less than this many
/// radians and its translation step is less than this fraction of the distance
/// to the nearest point.
const REFINE_STEP_EPS: f64 = 1e-12;

/// Up to four world-to-camera poses from three bearing/point correspondences.
///
/// `bearings[i]` is the observed unit ray of point `points[i]` in the canonical
/// camera frame. Returns every real, positive-depth solution `(R, t)` with
/// `x_cam = R·X + t`; degenerate inputs (collinear points, coincident or
/// antipodal bearings, non-finite values) return an empty vector rather than a
/// NaN pose. Pure and deterministic.
///
/// The solve does not depend on the scene's unit: it runs on the points divided
/// by a power of two of their own size (`triple_unit`), and points stated in a
/// unit that is a power of two times another give the same rotations to the bit
/// and the translations times that power.
pub fn p3p_solve(bearings: &[Vector3<f64>; 3], points: &[Point3<f64>; 3]) -> Vec<Pose> {
    let mut out: Vec<Pose> = Vec::with_capacity(4);

    // Reject non-finite input up front.
    for b in bearings {
        if !b.iter().all(|v| v.is_finite()) {
            return out;
        }
    }
    for p in points {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return out;
        }
    }

    // Normalize bearings defensively; a zero-length bearing is degenerate.
    let mut y = [Vector3::zeros(); 3];
    for i in 0..3 {
        let n = bearings[i].norm();
        if n < 1e-12 {
            return out;
        }
        y[i] = bearings[i] / n;
    }

    // State the triple in a unit of its own size, so that every constant below
    // compares a number without a length.
    let unit = triple_unit(points);
    if unit == 0.0 {
        return out; // coincident world points
    }
    let points = &points.map(|p| p / unit);
    if !points
        .iter()
        .all(|p| p.coords.iter().all(|v| v.is_finite()))
    {
        return out;
    }

    // Pairwise bearing cosines and squared world distances.
    let b12 = y[0].dot(&y[1]);
    let b13 = y[0].dot(&y[2]);
    let b23 = y[1].dot(&y[2]);
    let a12 = (points[0] - points[1]).norm_squared();
    let a13 = (points[0] - points[2]).norm_squared();
    let a23 = (points[1] - points[2]).norm_squared();

    // Coincident world points or coincident/antipodal bearings are degenerate.
    if a12 < 1e-18 || a13 < 1e-18 || a23 < 1e-18 {
        return out;
    }
    if (b12.abs() - 1.0).abs() < 1e-12
        || (b13.abs() - 1.0).abs() < 1e-12
        || (b23.abs() - 1.0).abs() < 1e-12
    {
        return out;
    }

    // Quadric matrices: Λᵀ M·Λ = a for each pair, with Λ = (λ1, λ2, λ3).
    let m12 = Matrix3::new(1.0, -b12, 0.0, -b12, 1.0, 0.0, 0.0, 0.0, 0.0);
    let m13 = Matrix3::new(1.0, 0.0, -b13, 0.0, 0.0, 0.0, -b13, 0.0, 1.0);
    let m23 = Matrix3::new(0.0, 0.0, 0.0, 0.0, 1.0, -b23, 0.0, -b23, 1.0);

    // Two homogeneous quadrics through the origin: Λᵀ D·Λ = 0.
    let d1 = a23 * m12 - a12 * m23;
    let d2 = a23 * m13 - a13 * m23;

    // Cubic det(D1 + γ·D2) = 0: the pencil member that becomes rank-deficient
    // (its quadric splits into two real planes).
    let (c1, c2, c3) = (d1.column(0), d1.column(1), d1.column(2));
    let (e1, e2, e3) = (d2.column(0), d2.column(1), d2.column(2));
    let det3 = |a: nalgebra::Vector3<f64>, b: nalgebra::Vector3<f64>, c: nalgebra::Vector3<f64>| {
        Matrix3::from_columns(&[a, b, c]).determinant()
    };
    let coeff0 = d1.determinant();
    let coeff1 = det3(e1.into(), c2.into(), c3.into())
        + det3(c1.into(), e2.into(), c3.into())
        + det3(c1.into(), c2.into(), e3.into());
    let coeff2 = det3(c1.into(), e2.into(), e3.into())
        + det3(e1.into(), c2.into(), e3.into())
        + det3(e1.into(), e2.into(), c3.into());
    let coeff3 = d2.determinant();

    for &gamma_raw in &solve_cubic(coeff3, coeff2, coeff1, coeff0) {
        // Newton polish of the root against the exact cubic.
        let gamma = polish_cubic_root(coeff3, coeff2, coeff1, coeff0, gamma_raw);
        let d0 = d1 + gamma * d2;

        // Eigendecompose the (rank-deficient) quadric; the two planes exist
        // only when the two dominant eigenvalues have opposite sign.
        let eig = d0.symmetric_eigen();
        let mut idx = [0usize, 1, 2];
        idx.sort_by(|&i, &j| {
            eig.eigenvalues[j]
                .abs()
                .total_cmp(&eig.eigenvalues[i].abs())
        });
        let (ip, iq, iz) = (idx[0], idx[1], idx[2]);
        let (sp, sq) = (eig.eigenvalues[ip], eig.eigenvalues[iq]);
        if sp * sq >= 0.0 || sp.abs() < 1e-15 {
            continue;
        }
        let ep = eig.eigenvectors.column(ip).into_owned();
        let eq = eig.eigenvectors.column(iq).into_owned();
        let ez = eig.eigenvectors.column(iz).into_owned();
        // σp·(epᵀΛ)² + σq·(eqᵀΛ)² = 0 ⇒ epᵀΛ = ±w·eqᵀΛ, w = √(−σq/σp).
        let w = (-sq / sp).sqrt();
        if !w.is_finite() {
            continue;
        }

        for &tau in &[1.0f64, -1.0] {
            // The plane's spanning direction (paired with the null vector ez).
            let u = tau * w * ep + eq;
            // Intersect the plane with D1 = 0: quadratic in (s = coord along ez).
            let a_q = (u.transpose() * d1 * u)[(0, 0)];
            let b_q = (u.transpose() * d1 * ez)[(0, 0)];
            let c_q = (ez.transpose() * d1 * ez)[(0, 0)];
            for dir in plane_quadric_dirs(a_q, b_q, c_q, &u, &ez) {
                if let Some(pose) =
                    pose_from_direction(&dir, &y, points, a12, a13, a23, m12, m13, m23)
                {
                    push_unique(&mut out, pose);
                }
            }
        }

        // One valid degenerate pencil member contains the whole intersection;
        // no need to try the remaining cubic roots.
        if !out.is_empty() {
            break;
        }
    }

    for (_, translation) in &mut out {
        *translation *= unit;
    }
    // The product can pass the largest `f64` where the points are near it.
    out.retain(|(_, translation)| translation.iter().all(|v| v.is_finite()));
    out
}

/// The unit [`p3p_solve`] states `points` in: the largest power of two at or
/// below the largest coordinate difference between two of them, or zero for
/// three points that coincide or differ by a subnormal number. A power of two
/// divides a coordinate without rounding it.
fn triple_unit(points: &[Point3<f64>; 3]) -> f64 {
    const EXPONENT_BITS: u64 = 0x7ff0_0000_0000_0000;
    let largest = (points[0] - points[1])
        .amax()
        .max((points[0] - points[2]).amax())
        .max((points[1] - points[2]).amax());
    f64::from_bits(largest.to_bits() & EXPONENT_BITS)
}

/// The ≤ 2 directions on a plane where it meets the quadric `D1 = 0`, from the
/// homogeneous quadratic `a·s₀² + 2b·s₀s₁ + c·s₁² = 0` in the plane's
/// coordinates `(s₀ along u, s₁ along ez)`.
fn plane_quadric_dirs(
    a: f64,
    b: f64,
    c: f64,
    u: &Vector3<f64>,
    ez: &Vector3<f64>,
) -> Vec<Vector3<f64>> {
    let mut dirs = Vec::with_capacity(2);
    // Solve with the better-conditioned variable in the denominator.
    if a.abs() >= c.abs() {
        // s = s₁/s₀ root of c·s² + 2b·s + a = 0; dir = u + s·ez.
        for s in solve_quadratic(c, 2.0 * b, a) {
            dirs.push(u + s * ez);
        }
    } else {
        // s = s₀/s₁ root of a·s² + 2b·s + c = 0; dir = s·u + ez.
        for s in solve_quadratic(a, 2.0 * b, c) {
            dirs.push(s * u + ez);
        }
    }
    dirs
}

/// Recover a world-to-camera pose from a depth-ratio direction: fix the scale
/// against the largest quadric constraint, enforce positive depths, and align
/// the camera-frame points to the world points by Kabsch. `None` when the
/// scale is imaginary, a depth is non-positive, or the alignment is
/// rank-deficient (collinear points).
#[allow(clippy::too_many_arguments)]
fn pose_from_direction(
    dir: &Vector3<f64>,
    y: &[Vector3<f64>; 3],
    points: &[Point3<f64>; 3],
    a12: f64,
    a13: f64,
    a23: f64,
    m12: Matrix3<f64>,
    m13: Matrix3<f64>,
    m23: Matrix3<f64>,
) -> Option<Pose> {
    if !dir.iter().all(|v| v.is_finite()) || dir.norm() < 1e-15 {
        return None;
    }
    // k² = a / (dirᵀ·M·dir); all three pairs are consistent, so pick the
    // best-conditioned denominator.
    let denoms = [
        (a12, (dir.transpose() * m12 * dir)[(0, 0)]),
        (a13, (dir.transpose() * m13 * dir)[(0, 0)]),
        (a23, (dir.transpose() * m23 * dir)[(0, 0)]),
    ];
    let (a_best, d_best) = *denoms
        .iter()
        .max_by(|x, y| x.1.abs().total_cmp(&y.1.abs()))?;
    if d_best.abs() < SCALE_DENOM_EPS {
        return None;
    }
    let k2 = a_best / d_best;
    // Reject non-positive or non-finite scale (NaN fails the `> 0` test).
    if k2 <= 0.0 || !k2.is_finite() {
        return None;
    }
    let k = k2.sqrt();

    // Depths must all be strictly positive. `dir` fixes the line; ±k choose
    // the ray — pick the sign that makes every depth positive.
    let lambda = if dir[0] > 0.0 && dir[1] > 0.0 && dir[2] > 0.0 {
        [k * dir[0], k * dir[1], k * dir[2]]
    } else if dir[0] < 0.0 && dir[1] < 0.0 && dir[2] < 0.0 {
        [-k * dir[0], -k * dir[1], -k * dir[2]]
    } else {
        return None;
    };
    if lambda.iter().any(|&l| l <= 0.0 || !l.is_finite()) {
        return None;
    }

    // Camera-frame points λ·b, then a rigid alignment to the world points.
    let cam = [
        Point3::from(lambda[0] * y[0]),
        Point3::from(lambda[1] * y[1]),
        Point3::from(lambda[2] * y[2]),
    ];
    kabsch(points, &cam)
}

/// Exact three-point rigid alignment: the world-to-camera `(R, t)` with
/// `cam ≈ R·world + t`. `None` when the point cloud is collinear/coincident
/// (rank-deficient cross-covariance).
fn kabsch(world: &[Point3<f64>; 3], cam: &[Point3<f64>; 3]) -> Option<Pose> {
    let world_c = (world[0].coords + world[1].coords + world[2].coords) / 3.0;
    let cam_c = (cam[0].coords + cam[1].coords + cam[2].coords) / 3.0;
    let mut h = Matrix3::zeros();
    for i in 0..3 {
        let p = world[i].coords - world_c;
        let q = cam[i].coords - cam_c;
        h += p * q.transpose();
    }
    let svd = h.svd(true, true);
    let (u, v_t) = (svd.u?, svd.v_t?);
    // Three points are always coplanar, so the cross-covariance is rank 2 by
    // construction (its third singular value is ~0 — the free plane-normal
    // direction, fixed by the determinant correction below). Collinear or
    // coincident points collapse the *second* singular value: that is the
    // rank-deficiency to reject.
    let smax = svd.singular_values[0];
    let s1 = svd.singular_values[1];
    if smax <= 0.0 || s1 < KABSCH_RANK_EPS * smax {
        return None; // collinear / coincident points
    }
    // R = V · diag(1, 1, det(V·Uᵀ)) · Uᵀ, so R is a proper rotation.
    let v = v_t.transpose();
    let ut = u.transpose();
    let mut d = Matrix3::identity();
    d[(2, 2)] = (v * ut).determinant().signum();
    let rot = v * d * ut;
    let rotation =
        UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(rot));
    let translation = cam_c - rot * world_c;
    if !rotation.coords.iter().all(|v| v.is_finite()) || !translation.iter().all(|v| v.is_finite())
    {
        return None;
    }
    Some((rotation, translation))
}

/// Append a pose unless a near-identical one is already present (guards against
/// coincident roots producing the same solution twice). The translations are in
/// the unit of [`triple_unit`].
fn push_unique(out: &mut Vec<Pose>, pose: Pose) {
    for (r, t) in out.iter() {
        if (r.angle_to(&pose.0) < 1e-9) && ((t - pose.1).norm() < 1e-9) {
            return;
        }
    }
    out.push(pose);
}

// ── Robust estimator ───────────────────────────────────────────────────────

/// Tuning for [`estimate_absolute_pose`].
#[derive(Clone, Debug)]
pub struct AbsolutePoseOptions {
    /// Inlier bound on the bearing/prediction angle, radians. Any value below
    /// `π/2` subsumes the cheirality check.
    pub max_angular_error: f64,
    /// Adaptive-termination target: stop once the probability that an
    /// all-inlier sample was drawn reaches this (given the best inlier count).
    pub confidence: f64,
    /// Hard trial cap.
    pub max_iterations: u32,
    /// Reject an estimate supported by fewer inliers than this.
    pub min_inliers: usize,
    /// SplitMix64 seed for the sampler.
    pub seed: u64,
    /// Refit each new best consensus on its inliers (Gauss-Newton on angular
    /// residuals), keeping a refit that does not shrink the consensus and
    /// repeating while the inlier count grows.
    pub local_optimization: bool,
}

impl Default for AbsolutePoseOptions {
    fn default() -> Self {
        Self {
            max_angular_error: 0.01,
            confidence: 0.999,
            max_iterations: 50_000,
            min_inliers: 6,
            seed: 0,
            local_optimization: true,
        }
    }
}

/// Result of [`estimate_absolute_pose`].
#[derive(Clone, Debug)]
pub struct AbsolutePoseEstimate {
    /// World-to-camera rotation (canonical convention).
    pub rotation: UnitQuaternion<f64>,
    /// World-to-camera translation.
    pub translation: Vector3<f64>,
    /// Per-input-correspondence inlier mask.
    pub inliers: Vec<bool>,
    /// Trials actually run.
    pub iterations: u32,
}

/// Whether a point at `x_cam = R·X + t` lies on the camera centre to within
/// rounding, by [`AT_CENTRE_EPS`].
fn at_centre(x_cam: &Vector3<f64>, t: &Vector3<f64>) -> bool {
    x_cam.norm_squared() <= AT_CENTRE_EPS * AT_CENTRE_EPS * t.norm_squared()
}

/// Predicted unit direction `normalize(R·X + t)` in the canonical frame.
/// `None` for a point on the camera centre.
fn predict_dir(r: &UnitQuaternion<f64>, t: &Vector3<f64>, x: &Point3<f64>) -> Option<Vector3<f64>> {
    let g = r * x.coords + t;
    let n = g.norm();
    if at_centre(&g, t) || !n.is_finite() {
        return None;
    }
    Some(g / n)
}

/// Count and mark inliers for a pose, scoring in input order (deterministic).
fn score(
    r: &UnitQuaternion<f64>,
    t: &Vector3<f64>,
    bearings: &[Vector3<f64>],
    points: &[Point3<f64>],
    cos_thresh: f64,
    mask: &mut [bool],
) -> usize {
    let mut count = 0;
    for i in 0..bearings.len() {
        let inlier = match predict_dir(r, t, &points[i]) {
            Some(d) => bearings[i].dot(&d) >= cos_thresh,
            None => false,
        };
        mask[i] = inlier;
        count += inlier as usize;
    }
    count
}

/// Robustly estimate the world-to-camera pose from bearing/point
/// correspondences. Returns `None` when no consensus reaches `min_inliers`.
/// See `specs/core/geometry/absolute-pose.md`.
pub fn estimate_absolute_pose(
    bearings: &[Vector3<f64>],
    points: &[Point3<f64>],
    options: &AbsolutePoseOptions,
) -> Option<AbsolutePoseEstimate> {
    let n = bearings.len();
    if n != points.len() || n < 3 {
        return None;
    }
    let cos_thresh = options.max_angular_error.cos();

    let mut state = options.seed;
    let mut best_count = 0usize;
    let mut best: Option<Pose> = None;
    let mut best_mask = vec![false; n];
    let mut scratch = vec![false; n];

    let mut iterations = 0u32;
    let mut required = options.max_iterations as u64;
    while (iterations as u64) < required && iterations < options.max_iterations {
        iterations += 1;

        // Draw three distinct indices with the seeded sampler.
        let i0 = (splitmix64(&mut state) % n as u64) as usize;
        let mut i1 = (splitmix64(&mut state) % n as u64) as usize;
        while i1 == i0 {
            i1 = (splitmix64(&mut state) % n as u64) as usize;
        }
        let mut i2 = (splitmix64(&mut state) % n as u64) as usize;
        while i2 == i0 || i2 == i1 {
            i2 = (splitmix64(&mut state) % n as u64) as usize;
        }

        let sample_b = [bearings[i0], bearings[i1], bearings[i2]];
        let sample_x = [points[i0], points[i1], points[i2]];
        for (mut r, mut t) in p3p_solve(&sample_b, &sample_x) {
            let mut count = score(&r, &t, bearings, points, cos_thresh, &mut scratch);
            if count > best_count {
                // Local optimization: refit on the inliers, repeating while
                // the count grows.
                if options.local_optimization {
                    (r, t, count) =
                        local_optimize(r, t, bearings, points, cos_thresh, count, &mut scratch);
                }
                best_count = count;
                best = Some((r, t));
                best_mask.copy_from_slice(&scratch);

                // Adaptive termination bound from the current best inlier rate.
                let w = best_count as f64 / n as f64;
                let w3 = w * w * w;
                required = if w3 >= 1.0 {
                    iterations as u64
                } else if w3 <= 0.0 {
                    options.max_iterations as u64
                } else {
                    let num = (1.0 - options.confidence).ln();
                    let den = (1.0 - w3).ln();
                    (num / den).ceil().max(0.0) as u64
                };
            }
        }
    }

    let (rotation, translation) = best?;
    if best_count < options.min_inliers {
        return None;
    }
    Some(AbsolutePoseEstimate {
        rotation,
        translation,
        inliers: best_mask,
        iterations,
    })
}

/// Refit a pose on its inliers and rescore, repeating while the inlier count
/// strictly grows (bounded rounds).
///
/// A refit is accepted when it does not shrink the consensus: on a larger
/// inlier count, or on an equal count when it lowers the [`refine_pose`]
/// cost ([`angular_cost`]) over the inliers it was fitted to. The equal-count case
/// is the common clean one, where the raw 3-point pose already has every true
/// correspondence as an inlier and the refit only improves accuracy; the
/// residual check stops a Gauss-Newton step that did not converge from
/// replacing a better pose. Rounds continue only after a strict gain, since a
/// refit on an unchanged inlier set reproduces the same pose.
///
/// Returns the last accepted pose, its inlier mask (in `scratch`), and its
/// inlier count.
fn local_optimize(
    mut r: UnitQuaternion<f64>,
    mut t: Vector3<f64>,
    bearings: &[Vector3<f64>],
    points: &[Point3<f64>],
    cos_thresh: f64,
    mut count: usize,
    scratch: &mut [bool],
) -> (UnitQuaternion<f64>, Vector3<f64>, usize) {
    const MAX_ROUNDS: usize = 10;
    let mut cur_mask: Vec<bool> = scratch.to_vec();
    for _ in 0..MAX_ROUNDS {
        let inliers: Vec<usize> = (0..bearings.len()).filter(|&i| cur_mask[i]).collect();
        if inliers.len() < 3 {
            break;
        }
        let (rr, tt) = refine_pose(r, t, bearings, points, &inliers);
        let new_count = score(&rr, &tt, bearings, points, cos_thresh, scratch);
        let grew = new_count > count;
        let tied_and_tighter = new_count == count
            && angular_cost(&rr, &tt, bearings, points, &inliers)
                < angular_cost(&r, &t, bearings, points, &inliers);
        if grew || tied_and_tighter {
            r = rr;
            t = tt;
            count = new_count;
            cur_mask.copy_from_slice(scratch);
        } else {
            // The refit shrank the consensus or did not fit its inliers
            // better: keep the last accepted pose and restore its mask.
            scratch.copy_from_slice(&cur_mask);
        }
        if !grew {
            break;
        }
    }
    (r, t, count)
}

/// Sum over `inliers` of `sin²θ_i = 1 − (b_i · d_i)²`, the squared norm of the
/// residual [`refine_pose`] minimizes. A point with no predicted direction
/// contributes the maximum, 1.
fn angular_cost(
    r: &UnitQuaternion<f64>,
    t: &Vector3<f64>,
    bearings: &[Vector3<f64>],
    points: &[Point3<f64>],
    inliers: &[usize],
) -> f64 {
    inliers
        .iter()
        .map(|&i| match predict_dir(r, t, &points[i]) {
            Some(d) => {
                let c = bearings[i].dot(&d);
                1.0 - c * c
            }
            None => 1.0,
        })
        .sum()
}

/// Gauss-Newton refinement of a pose minimizing `Σ sin²θ_i` over `inliers`
/// (the residual is `(I − b·bᵀ)·d`, whose squared norm is `sin²θ`), with a
/// local `SO(3) × R³` parameterization (left-composed rotation-vector
/// increments).
///
/// The ridge of the normal equations is the floor of
/// [`crate::geometry::damping`], so the refit gives the same pose in every
/// scene unit: a unit that is a power of two times another scales the
/// translation's rows and columns by a power of two, which the Cholesky
/// factorization carries through without rounding.
fn refine_pose(
    mut r: UnitQuaternion<f64>,
    mut t: Vector3<f64>,
    bearings: &[Vector3<f64>],
    points: &[Point3<f64>],
    inliers: &[usize],
) -> (UnitQuaternion<f64>, Vector3<f64>) {
    const MAX_ITERS: usize = 10;
    for _ in 0..MAX_ITERS {
        let rot = r.to_rotation_matrix();
        let mut h = Matrix6::<f64>::zeros();
        let mut g = Vector6::<f64>::zeros();
        // The distance to the nearest point used, which a step is compared with.
        let mut nearest = f64::INFINITY;
        for &i in inliers {
            let rot_x = rot * points[i].coords;
            let gv = rot_x + t;
            let ng = gv.norm();
            if at_centre(&gv, &t) {
                continue;
            }
            nearest = nearest.min(ng);
            let d = gv / ng;
            let b = bearings[i];
            // r = (I − b·bᵀ)·d ; ∂r/∂d = (I − b·bᵀ) ; ∂d/∂g = (I − d·dᵀ)/‖g‖.
            let pb = Matrix3::identity() - b * b.transpose();
            let pd = Matrix3::identity() - d * d.transpose();
            let jr_g = pb * pd / ng;
            // ∂g/∂δ (rotation) = −[rot·X]_× ; ∂g/∂t = I.
            let jrot = jr_g * (-skew(&rot_x)); // 3×3, columns 0..3
            let jt = jr_g; // 3×3, columns 3..6 (since ∂g/∂t = I)
            let resid = pb * d; // 3-vector
                                // Stacked 3×6 Jacobian J = [jrot | jt]; accumulate H += Jᵀ·J and
                                // g += Jᵀ·resid over all six parameters uniformly.
            let col = |p: usize| -> Vector3<f64> {
                if p < 3 {
                    jrot.column(p).into_owned()
                } else {
                    jt.column(p - 3).into_owned()
                }
            };
            for a in 0..6 {
                let ja = col(a);
                g[a] += ja.dot(&resid);
                for c in a..6 {
                    let v = ja.dot(&col(c));
                    h[(a, c)] += v;
                    if a != c {
                        h[(c, a)] += v;
                    }
                }
            }
        }
        if nearest == f64::INFINITY {
            break; // no point has a direction
        }
        // Small ridge for conditioning, then solve H·δ = −g.
        let translation_ridge = length_floor([h[(3, 3)], h[(4, 4)], h[(5, 5)]]);
        for k in 0..6 {
            h[(k, k)] += if k < 3 {
                UNITLESS_FLOOR
            } else {
                translation_ridge
            };
        }
        let Some(cholesky) = h.cholesky() else { break };
        let delta = -cholesky.solve(&g);
        let drot = Vector3::new(delta[0], delta[1], delta[2]);
        let dt = Vector3::new(delta[3], delta[4], delta[5]);
        r = UnitQuaternion::from_scaled_axis(drot) * r;
        t += dt;
        if drot.norm() < REFINE_STEP_EPS && dt.norm() < REFINE_STEP_EPS * nearest {
            break;
        }
    }
    (r, t)
}

/// Skew-symmetric matrix `[v]_×` with `[v]_× w = v × w`.
fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)
}

#[cfg(test)]
mod tests;
