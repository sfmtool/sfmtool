// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Least-squares alignment of two corresponded point sets.
//!
//! Estimates the similarity (or rigid) transform — rotation, translation, and
//! optional uniform scale — that best maps source points onto their target
//! counterparts, via an SVD of the cross-covariance (the classical
//! Kabsch/Umeyama construction). Optional trimming iteratively refits on the
//! best-fitting fraction of correspondences to reject gross mismatches.
//!
//! [`estimate_weighted_alignment`] is the same construction with a weight per
//! correspondence and a scale that is symmetric in the two sets, so that the
//! fit of the target onto the source is exactly the inverse of the fit of the
//! source onto the target.
//!
//! `estimate_alignment_at_rotation` is the same construction with the
//! rotation given, so that only the scale and the translation are fitted.

use nalgebra::{Matrix3, Vector3};

use crate::geometry::RotQuaternion;
use crate::geometry::Se3Transform;

/// Parameters for [`estimate_alignment`].
///
/// [`Default`] is a single-shot similarity fit over every correspondence
/// (`rounds = 1`, `keep_fraction = 1.0`, `estimate_scale = true`).
#[derive(Clone, Copy, Debug)]
pub struct AlignmentParams {
    /// Refit iterations. Each round after the first re-selects the inlier
    /// subset from the smallest-residual correspondences; `1` disables trimming.
    pub rounds: usize,
    /// Fraction of correspondences retained each round after the first.
    /// Ignored when `rounds == 1`.
    pub keep_fraction: f64,
    /// Fit a similarity (scale + rotation + translation) when `true`, or a rigid
    /// transform (scale fixed at 1.0) when `false`.
    pub estimate_scale: bool,
}

impl Default for AlignmentParams {
    fn default() -> Self {
        Self {
            rounds: 1,
            keep_fraction: 1.0,
            estimate_scale: true,
        }
    }
}

/// Estimate the similarity-or-rigid transform aligning `source_points` to
/// `target_points` by least squares over corresponded points.
///
/// Points are flat slices of length `n_points * 3`, row-major
/// (`x0, y0, z0, x1, y1, z1, …`). With the default [`AlignmentParams`] this is
/// the classical single-shot similarity fit; raising `rounds` above 1 trims
/// gross mismatches by iteratively refitting on the `keep_fraction` of
/// correspondences with the smallest residual `‖s·R·src + t − tgt‖` under the
/// previous fit.
///
/// # Errors
/// [`AlignmentError::NoPoints`] when `n_points` is 0, and
/// [`AlignmentError::PointsLength`] when either slice does not hold
/// `n_points * 3` values.
pub fn estimate_alignment(
    source_points: &[f64],
    target_points: &[f64],
    n_points: usize,
    params: AlignmentParams,
) -> Result<Se3Transform, AlignmentError> {
    fit_trimmed(source_points, target_points, n_points, None, params)
}

/// Estimate the scale and translation aligning `source_points` to
/// `target_points` for a given `rotation`, which the fit does not change:
/// [`estimate_alignment`] with the rotation known from elsewhere, such as from
/// the orientations of the cameras whose centres the points are, which fix it
/// better than the centres do. The points, `params` and the trimming are
/// [`estimate_alignment`]'s.
///
/// The scale is the least-squares one for that rotation, so it is zero or
/// negative where the points do not correspond under it; a caller checks.
///
/// # Errors
/// As [`estimate_alignment`].
pub(crate) fn estimate_alignment_at_rotation(
    source_points: &[f64],
    target_points: &[f64],
    n_points: usize,
    rotation: &Matrix3<f64>,
    params: AlignmentParams,
) -> Result<Se3Transform, AlignmentError> {
    fit_trimmed(
        source_points,
        target_points,
        n_points,
        Some(rotation),
        params,
    )
}

/// The trimmed fit of [`estimate_alignment`], with the rotation fitted or, for
/// [`estimate_alignment_at_rotation`], given.
fn fit_trimmed(
    source_points: &[f64],
    target_points: &[f64],
    n_points: usize,
    rotation: Option<&Matrix3<f64>>,
    params: AlignmentParams,
) -> Result<Se3Transform, AlignmentError> {
    if n_points < 1 {
        return Err(AlignmentError::NoPoints);
    }
    check_points_length("source_points", source_points, n_points)?;
    check_points_length("target_points", target_points, n_points)?;
    let keep = (params.keep_fraction.clamp(0.0, 1.0) * n_points as f64).round() as usize;
    let keep = keep.max(1).min(n_points);

    let mut indices: Vec<usize> = (0..n_points).collect();
    let rule = umeyama_or_fixed(params.estimate_scale);
    let mut transform = fit_indexed(source_points, target_points, &indices, None, rotation, rule);
    for _ in 0..params.rounds.saturating_sub(1) {
        // Residual of every correspondence under the current transform.
        let mut resid: Vec<(f64, usize)> = (0..n_points)
            .map(|i| {
                let s = point_at(source_points, i);
                let mapped = transform.scale * (transform.rotation.to_rotation_matrix() * s)
                    + transform.translation;
                let d = (mapped - point_at(target_points, i)).norm();
                (d, i)
            })
            .collect();
        resid.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        indices = resid[..keep].iter().map(|&(_, i)| i).collect();
        indices.sort_unstable();
        transform = fit_indexed(source_points, target_points, &indices, None, rotation, rule);
    }
    Ok(transform)
}

/// Estimate the similarity-or-rigid transform aligning `source_points` to
/// `target_points` by weighted least squares, with a scale symmetric in the
/// two sets.
///
/// Points are flat slices as for [`estimate_alignment`], with one weight per
/// point in `weights`. The rotation is the weighted Kabsch/Umeyama rotation,
/// and the scale is Horn's `s = sqrt(Σ wᵢ‖tᵢ'‖² / Σ wᵢ‖sᵢ'‖²)` over the
/// weighted-centred points rather than Umeyama's
/// `Σ wᵢ tᵢ'·(R sᵢ') / Σ wᵢ‖sᵢ'‖²`. Umeyama's scale fits the target as a
/// function of the source, so swapping the two sets does not give the inverse;
/// Horn's does, so the fit of the target onto the source is exactly the
/// inverse of this one. The scale is never negative. With
/// `estimate_scale = false` it is fixed at 1.
///
/// # Errors
/// [`AlignmentError::NoPoints`] when `weights` is empty,
/// [`AlignmentError::PointsLength`] when either slice does not hold three
/// values per weight, and [`AlignmentError::Weights`] when a weight is
/// negative or not finite, or every weight is zero.
pub fn estimate_weighted_alignment(
    source_points: &[f64],
    target_points: &[f64],
    weights: &[f64],
    estimate_scale: bool,
) -> Result<Se3Transform, AlignmentError> {
    let n_points = weights.len();
    if n_points < 1 {
        return Err(AlignmentError::NoPoints);
    }
    check_points_length("source_points", source_points, n_points)?;
    check_points_length("target_points", target_points, n_points)?;
    let total: f64 = weights.iter().sum();
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) || total <= 0.0 || !total.is_finite() {
        return Err(AlignmentError::Weights);
    }
    let indices: Vec<usize> = (0..n_points).collect();
    let rule = if estimate_scale {
        ScaleRule::Symmetric
    } else {
        ScaleRule::Fixed
    };
    Ok(fit_indexed(
        source_points,
        target_points,
        &indices,
        Some(weights),
        None,
        rule,
    ))
}

/// How [`fit_indexed`] sets the scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScaleRule {
    /// Fixed at 1: a rigid fit.
    Fixed,
    /// Umeyama's `Σ w t'·(R s') / Σ w ‖s'‖²`, the least-squares scale of the
    /// target as a function of the source.
    Umeyama,
    /// Horn's `sqrt(Σ w ‖t'‖² / Σ w ‖s'‖²)`, the same whichever set is the
    /// source.
    Symmetric,
}

fn umeyama_or_fixed(estimate_scale: bool) -> ScaleRule {
    if estimate_scale {
        ScaleRule::Umeyama
    } else {
        ScaleRule::Fixed
    }
}

/// Point at row `i` of a flat `[x0,y0,z0, x1,y1,z1, ...]` slice.
fn point_at(points: &[f64], i: usize) -> Vector3<f64> {
    let base = i * 3;
    Vector3::new(points[base], points[base + 1], points[base + 2])
}

/// SVD similarity/rigid fit over the observations in `indices` (a subset of the
/// points), each weighted by its entry of `weights` (uniform when `None`), with
/// the scale set by `rule` and the rotation the one given, or the SVD's.
///
/// This is the single fit underlying [`estimate_alignment`],
/// [`estimate_alignment_at_rotation`] and [`estimate_weighted_alignment`],
/// which pass it at least one index and
/// weights with a positive sum.
fn fit_indexed(
    source_points: &[f64],
    target_points: &[f64],
    indices: &[usize],
    weights: Option<&[f64]>,
    rotation: Option<&Matrix3<f64>>,
    rule: ScaleRule,
) -> Se3Transform {
    let weight = |i: usize| weights.map_or(1.0, |w| w[i]);
    let total: f64 = indices.iter().map(|&i| weight(i)).sum();

    // Weighted centroids
    let mut src_c = Vector3::zeros();
    let mut tgt_c = Vector3::zeros();
    for &i in indices {
        src_c += weight(i) * point_at(source_points, i);
        tgt_c += weight(i) * point_at(target_points, i);
    }
    src_c /= total;
    tgt_c /= total;

    let rot = rotation.copied().unwrap_or_else(|| {
        // Cross-covariance H = Σ w (src - src_c) (tgt - tgt_c)ᵀ / Σ w
        let mut h = Matrix3::zeros();
        for &i in indices {
            let s = point_at(source_points, i) - src_c;
            let t = point_at(target_points, i) - tgt_c;
            h += (weight(i) / total) * s * t.transpose();
        }
        kabsch_rotation(h)
    });

    // Scale (fixed at 1.0 for a rigid fit)
    let scale = if rule == ScaleRule::Fixed {
        1.0
    } else {
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for &i in indices {
            let s = point_at(source_points, i) - src_c;
            let t = point_at(target_points, i) - tgt_c;
            numerator += weight(i)
                * match rule {
                    ScaleRule::Symmetric => t.dot(&t),
                    _ => t.dot(&(rot * s)),
                };
            denominator += weight(i) * s.dot(&s);
        }
        // When source points have zero variance (single point or all
        // coincident), scale is undetermined — default to 1.0.
        if denominator <= 0.0 {
            1.0
        } else if rule == ScaleRule::Symmetric {
            (numerator / denominator).sqrt()
        } else {
            numerator / denominator
        }
    };

    // translation = tgt_centroid - scale * R * src_centroid
    let translation = tgt_c - scale * (rot * src_c);

    let rotation = RotQuaternion::from_rotation_matrix(rot);
    Se3Transform::new(rotation, translation, scale)
}

/// The rotation taking centred source points onto centred target points with
/// the least squared error, from the SVD of their cross-covariance `h`.
fn kabsch_rotation(h: Matrix3<f64>) -> Matrix3<f64> {
    // SVD
    let svd = h.svd(true, true);
    let u = svd.u.expect("the SVD was asked for U");
    let mut vt = svd.v_t.expect("the SVD was asked for V^T");

    // For rank-deficient H, SVD may pick arbitrary orthonormal completions
    // for nullspace columns of U and V.  We only need to fix these when the
    // rotation is genuinely unconstrained:
    //
    //   Rank 0: all unconstrained → R = I
    //   Rank 1: one axis constrained (collinear) → force the two nullspace
    //           columns of V to match U so the cross-axis rotation is identity
    //   Rank 2+: fully determined by SVD + det correction (the third axis is
    //            fixed by orthonormality), so don't touch it
    let sv = &svd.singular_values;
    let max_sv = sv[0].max(sv[1]).max(sv[2]);
    let rank = if max_sv > 0.0 {
        sv.iter().filter(|&&s| s / max_sv > 1e-10).count()
    } else {
        0
    };
    if rank == 0 {
        vt = u.transpose();
    } else if rank == 1 {
        for i in 0..3 {
            if sv[i] / max_sv < 1e-10 {
                for j in 0..3 {
                    vt[(i, j)] = u[(j, i)];
                }
            }
        }
    }

    // R = V * U^T
    let mut rot = vt.transpose() * u.transpose();

    // Ensure proper rotation (det = +1)
    if rot.determinant() < 0.0 {
        let mut vt_fixed = vt;
        vt_fixed.row_mut(2).scale_mut(-1.0);
        rot = vt_fixed.transpose() * u.transpose();
    }
    rot
}

/// Why [`estimate_alignment`] or [`estimate_weighted_alignment`] refused its
/// input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AlignmentError {
    /// `n_points` is 0; a fit needs at least one correspondence.
    NoPoints,
    /// A point slice does not hold `n_points * 3` values. `array` is the
    /// parameter name.
    PointsLength {
        array: &'static str,
        len: usize,
        n_points: usize,
    },
    /// [`estimate_weighted_alignment`]: a weight is negative or not finite, or
    /// every weight is zero.
    Weights,
}

impl std::fmt::Display for AlignmentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoPoints => write!(f, "an alignment needs at least 1 point"),
            Self::PointsLength {
                array,
                len,
                n_points,
            } => write!(
                f,
                "{array} has {len} values but {n_points} points of 3 values each need {}",
                n_points.saturating_mul(3)
            ),
            Self::Weights => write!(
                f,
                "every weight must be finite and not negative, and at least one positive"
            ),
        }
    }
}

impl std::error::Error for AlignmentError {}

/// `Err` unless `points` holds `n_points * 3` values.
fn check_points_length(
    array: &'static str,
    points: &[f64],
    n_points: usize,
) -> Result<(), AlignmentError> {
    if n_points.checked_mul(3) == Some(points.len()) {
        Ok(())
    } else {
        Err(AlignmentError::PointsLength {
            array,
            len: points.len(),
            n_points,
        })
    }
}

#[cfg(test)]
mod tests;
