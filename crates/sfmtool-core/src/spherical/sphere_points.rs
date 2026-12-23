// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Generation of evenly-distributed points on the unit sphere via Thomson-style
//! repulsion relaxation.
//!
//! [`evenly_distributed_sphere_points`] samples `n` points uniformly on the
//! sphere and then runs an iterative tangent-projected 1/r² repulsion to push
//! them towards an evenly-distributed configuration. A KD-tree restricts the
//! per-point neighbor search to a finite cutoff, giving O(n log n) per
//! iteration instead of O(n²).
//!
//! All functions return points as a flat `Vec<f32>` of length `3 * n` in
//! row-major order: `[x0, y0, z0, x1, y1, z1, ...]`.

use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};
use rand_distr::StandardNormal;
use rayon::prelude::*;
use std::f32::consts::PI;

use crate::spatial::PointCloud3;

/// The most points the functions of this module make or relax.
///
/// The coordinates of this many take 200 MB, and [`relax_sphere_points`] holds
/// several copies of them.
pub const MAX_SPHERE_POINTS: usize = 1 << 24;

/// What the functions of this module refuse.
///
/// Not `Eq`: some variants hold the `f32` they refuse.
#[derive(Debug, Clone, PartialEq)]
pub enum SpherePointsError {
    /// The length of `points` is not a multiple of three.
    PointsNotTriples {
        /// `points.len()`.
        len: usize,
    },
    /// The number of points exceeds [`MAX_SPHERE_POINTS`].
    TooManyPoints {
        /// The number of points.
        n: usize,
    },
    /// A point has a length that is zero or not finite, so it cannot be scaled
    /// to the unit sphere.
    PointLength {
        /// The first such point.
        index: usize,
        /// Its length.
        length: f32,
    },
    /// [`RelaxConfig::step_size`] is NaN, infinite, or so large that the
    /// square of a step overflows.
    StepSize {
        /// Its value.
        step_size: f32,
    },
    /// [`RelaxConfig::cutoff_multiplier`] is NaN.
    CutoffMultiplier,
}

impl std::fmt::Display for SpherePointsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PointsNotTriples { len } => write!(
                f,
                "points must hold three coordinates per point, got {len} values"
            ),
            Self::TooManyPoints { n } => write!(
                f,
                "n = {n} exceeds the {MAX_SPHERE_POINTS} sphere points supported"
            ),
            Self::PointLength { index, length } => write!(
                f,
                "point {index} has length {length}, which cannot be scaled to unit length"
            ),
            Self::StepSize { step_size } => write!(
                f,
                "step_size = {step_size} is not finite, or too large to step by"
            ),
            Self::CutoffMultiplier => write!(f, "cutoff_multiplier is NaN"),
        }
    }
}

impl std::error::Error for SpherePointsError {}

/// Refuse more than [`MAX_SPHERE_POINTS`] points.
fn check_count(n: usize) -> Result<(), SpherePointsError> {
    if n > MAX_SPHERE_POINTS {
        return Err(SpherePointsError::TooManyPoints { n });
    }
    Ok(())
}

/// Configuration for Thomson-style sphere-point relaxation.
///
/// `step_size` and `cutoff_multiplier` are both expressed in units of the
/// characteristic nearest-neighbor spacing `√(4π/n)`, so good defaults are
/// stable across `n`.
#[derive(Debug, Clone)]
pub struct RelaxConfig {
    /// Number of relaxation iterations.
    pub iterations: usize,
    /// Step length per iteration, as a fraction of the characteristic
    /// nearest-neighbor spacing `√(4π/n)`. Finite.
    pub step_size: f32,
    /// Per-point neighbor cutoff radius, as a multiple of the characteristic
    /// nearest-neighbor spacing. Not NaN; infinite is every other point.
    pub cutoff_multiplier: f32,
    /// Optional seed for the initial uniform random sampling. `None` uses the
    /// thread-local RNG (non-reproducible). `Some(s)` makes both
    /// [`random_sphere_points`] and [`evenly_distributed_sphere_points`]
    /// deterministic — bit-for-bit identical results across runs on the same
    /// platform.
    pub seed: Option<u64>,
}

impl Default for RelaxConfig {
    fn default() -> Self {
        Self {
            iterations: 50,
            step_size: 0.05,
            cutoff_multiplier: 5.0,
            seed: None,
        }
    }
}

/// Sample `n` points uniformly on the unit sphere.
///
/// Marsaglia's method: sample three independent N(0, 1) values and normalize.
/// The joint distribution is rotationally symmetric, so the normalized vector
/// is uniform on the sphere. Resamples in the (vanishingly unlikely) case of
/// a near-zero magnitude vector.
///
/// `seed = Some(s)` makes the result deterministic; `seed = None` uses the
/// thread-local RNG.
///
/// Returns a flat `Vec<f32>` of length `3 * n`.
///
/// # Errors
///
/// [`SpherePointsError::TooManyPoints`] when `n` exceeds
/// [`MAX_SPHERE_POINTS`].
pub fn random_sphere_points(n: usize, seed: Option<u64>) -> Result<Vec<f32>, SpherePointsError> {
    check_count(n)?;
    let mut points = Vec::with_capacity(3 * n);
    match seed {
        Some(s) => {
            let mut rng = StdRng::seed_from_u64(s);
            fill_random_sphere_points(&mut rng, n, &mut points);
        }
        None => {
            let mut rng = rand::rng();
            fill_random_sphere_points(&mut rng, n, &mut points);
        }
    }
    Ok(points)
}

fn fill_random_sphere_points<R: Rng + ?Sized>(rng: &mut R, n: usize, points: &mut Vec<f32>) {
    for _ in 0..n {
        loop {
            let x: f32 = rng.sample(StandardNormal);
            let y: f32 = rng.sample(StandardNormal);
            let z: f32 = rng.sample(StandardNormal);
            let norm_sq = x * x + y * y + z * z;
            if norm_sq > 1e-30 {
                let inv_norm = 1.0 / norm_sq.sqrt();
                points.push(x * inv_norm);
                points.push(y * inv_norm);
                points.push(z * inv_norm);
                break;
            }
        }
    }
}

/// Relax points in-place towards an even distribution on the unit sphere.
///
/// At each iteration, each point experiences a 1/r² repulsion from neighbors
/// within `cutoff_multiplier * √(4π/n)`, projected onto the local tangent
/// plane and applied as a fixed-length step of `step_size * √(4π/n)` before
/// being renormalized back onto the unit sphere.
///
/// `points` must have length `3 * n` for some `n`, and each point must be of
/// unit length. No-op for `n < 2`.
///
/// # Errors
///
/// [`SpherePointsError`]: `PointsNotTriples` when the length of `points` is not
/// a multiple of three, `TooManyPoints`, `PointLength` for a point whose length
/// is zero or not finite, and `StepSize` or `CutoffMultiplier` for a setting of
/// `config`. `points` is unchanged by a call that fails.
pub fn relax_sphere_points(
    points: &mut [f32],
    config: &RelaxConfig,
) -> Result<(), SpherePointsError> {
    if !points.len().is_multiple_of(3) {
        return Err(SpherePointsError::PointsNotTriples { len: points.len() });
    }
    let n = points.len() / 3;
    check_count(n)?;
    for (index, p) in points.as_chunks::<3>().0.iter().enumerate() {
        let length = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if !length.is_finite() || length == 0.0 {
            return Err(SpherePointsError::PointLength { index, length });
        }
    }
    // The spacing is at most `√(4π)`, that of one point, so no step is longer
    // than this, and the factor of four leaves room for the point it moves.
    let longest = config.step_size * (4.0 * PI).sqrt();
    if !(4.0 * longest * longest).is_finite() {
        return Err(SpherePointsError::StepSize {
            step_size: config.step_size,
        });
    }
    if config.cutoff_multiplier.is_nan() {
        return Err(SpherePointsError::CutoffMultiplier);
    }
    if n < 2 {
        return Ok(());
    }

    let char_spacing = (4.0 * PI / n as f32).sqrt();
    let cutoff = config.cutoff_multiplier * char_spacing;
    let step_len = config.step_size * char_spacing;

    let mut next = vec![0.0f32; points.len()];

    for _ in 0..config.iterations {
        let cloud = PointCloud3::<f32>::new(points, n);

        next.par_chunks_mut(3).enumerate().for_each(|(i, slot)| {
            let px = points[3 * i];
            let py = points[3 * i + 1];
            let pz = points[3 * i + 2];

            // Sum 1/r² repulsion from neighbors (excluding self).
            // Force direction is (p - q) / |p - q|³ → magnitude 1/r² along the chord.
            // Queried a point at a time, so a cutoff that takes in every
            // point holds one point's neighbors per thread, not all `n²`.
            let (_, neighbors) = cloud.within_radius(&points[3 * i..3 * i + 3], 1, cutoff);
            let mut fx = 0.0f32;
            let mut fy = 0.0f32;
            let mut fz = 0.0f32;
            for &j_u32 in &neighbors {
                let j = j_u32 as usize;
                if j == i {
                    continue;
                }
                let dx = px - points[3 * j];
                let dy = py - points[3 * j + 1];
                let dz = pz - points[3 * j + 2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < 1e-12 {
                    continue;
                }
                let inv_r3 = 1.0 / (r2 * r2.sqrt());
                fx += dx * inv_r3;
                fy += dy * inv_r3;
                fz += dz * inv_r3;
            }

            // Project force onto tangent plane: f_t = f - (f·p) p
            let dot = fx * px + fy * py + fz * pz;
            let tx = fx - dot * px;
            let ty = fy - dot * py;
            let tz = fz - dot * pz;
            let t_norm = (tx * tx + ty * ty + tz * tz).sqrt();

            if t_norm < 1e-10 {
                slot[0] = px;
                slot[1] = py;
                slot[2] = pz;
            } else {
                let scale = step_len / t_norm;
                let mx = px + tx * scale;
                let my = py + ty * scale;
                let mz = pz + tz * scale;
                let m_norm = (mx * mx + my * my + mz * mz).sqrt();
                slot[0] = mx / m_norm;
                slot[1] = my / m_norm;
                slot[2] = mz / m_norm;
            }
        });

        points.copy_from_slice(&next);
    }
    Ok(())
}

/// Generate `n` points evenly distributed on the unit sphere.
///
/// Combines [`random_sphere_points`] (uniform random initialization, seeded
/// by `config.seed`) with [`relax_sphere_points`] (Thomson-style repulsion
/// relaxation). The relaxation step itself is deterministic; setting
/// `config.seed` therefore makes the entire pipeline reproducible.
///
/// # Errors
///
/// As [`random_sphere_points`] and [`relax_sphere_points`].
pub fn evenly_distributed_sphere_points(
    n: usize,
    config: &RelaxConfig,
) -> Result<Vec<f32>, SpherePointsError> {
    let mut points = random_sphere_points(n, config.seed)?;
    relax_sphere_points(&mut points, config)?;
    Ok(points)
}

#[cfg(test)]
mod tests;
