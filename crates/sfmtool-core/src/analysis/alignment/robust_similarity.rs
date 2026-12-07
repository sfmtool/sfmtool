// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A robust, weighted similarity fit over correspondences that each carry an
//! uncertainty on both sides.
//!
//! Each correspondence is a place in the source's frame and the same place in
//! the target's, with a 1-σ length on each side, `σ_s` in the source's units
//! and `σ_t` in the target's. Under a similarity `x ↦ s·R·x + t` the
//! **normalised residual** of a correspondence is
//!
//! ```text
//! e = ‖s·R·a + t − b‖ / sqrt(s²·σ_s² + σ_t²)
//! ```
//!
//! a residual in units of its own expected spread. The fit has two stages:
//!
//! 1. **Least median of squares.** [`LMEDS_SAMPLES`] samples of three
//!    correspondences, drawn with a fixed seed, are each fitted exactly, and
//!    the one whose median `e` over every correspondence is smallest is kept.
//!    The median needs no threshold, so the stage has no scale to choose.
//! 2. **Iteratively reweighted least squares.** Each round weights every
//!    correspondence by `w = c(e) / (s²·σ_s² + σ_t²)`, where `c` is the Cauchy
//!    weight `1 / (1 + (e/k)²)` with `k = 2.3849 · 1.4826 · median(e)` (the
//!    Cauchy constant at the median absolute deviation's spread of `e`), and
//!    refits by [`estimate_weighted_alignment`], until the transform stops
//!    changing.
//!
//! **Symmetry.** The normalised residual of the inverse transform on the
//! swapped correspondence is the same number, the IRLS weights differ by the
//! constant `s²`, which a weighted fit ignores, and the weighted fit's scale is
//! Horn's symmetric one. The correspondences are put in an order that depends
//! only on their two places, not on which is the source, so the samples drawn
//! are the same too. The fit of the target onto the source is therefore the
//! inverse of the fit of the source onto the target.
//!
//! `specs/core/analysis/reconstruction-alignment.md` § "The robust fit" is the
//! design.

use nalgebra::{Point3, Vector3};
use rand::rngs::StdRng;
use rand::SeedableRng;

use super::least_squares::estimate_weighted_alignment;
use crate::numeric::median_in_place;
use crate::Se3Transform;

/// Three-point samples the least-median stage draws. With an inlier share
/// `ε`, the chance that none of them is all inliers is `(1 − ε³)^500`: below
/// `10⁻¹⁰` at `ε = 0.4`.
pub const LMEDS_SAMPLES: usize = 500;

/// Fixed seed of the least-median stage, so the same correspondences always
/// fit the same way.
const LMEDS_SEED: u64 = 7;

/// Rounds of the reweighting stage at most. It converges in a few tens on
/// real reconstructions.
const IRLS_MAX_ROUNDS: usize = 100;

/// The reweighting stops when the scale changes by less than this relative
/// amount, and the rotation and translation by less than this relative to the
/// target's extent, in a round.
const IRLS_TOLERANCE: f64 = 1e-12;

/// The median absolute deviation's factor for a normal distribution's spread.
const MAD_TO_SIGMA: f64 = 1.4826;

/// The Cauchy weight's constant, at 95 % efficiency on normal residuals.
const CAUCHY_K: f64 = 2.3849;

/// A correspondence counts as an inlier of the final fit when its normalised
/// residual is within this many spreads, the spread being
/// `1.4826 · median(e)` but never less than 1. A normalised residual is in
/// units of the spread one pixel of noise per ray gives, so a residual within
/// three of them is explained by that noise whatever the others are; without
/// the floor, a pair that fits to within rounding would call the tail of its
/// rounding errors outliers.
pub const INLIER_SPREADS: f64 = 3.0;

/// Smallest ratio of the second to the largest principal spread of a point set
/// that counts as not collinear, whatever the places' uncertainties.
const COLLINEAR_TOLERANCE: f64 = 1e-9;

/// How far a side's places must stand out from one line, against their noise,
/// to fix the rotation about it. With `dᵢ` each place's distance from the
/// places' best-fitting line and `σᵢ` its 1-σ length, `χ² = Σ dᵢ²/σᵢ²` is about
/// `2n`, with a standard deviation of about `2√n`, when the places lie on a
/// line and only their noise spreads them across it: noise in the two
/// directions across the line. What the places hold beyond that is what fixes
/// the rotation about the line, to within about `1/√(χ² − 2n)` radians. A side
/// is refused as collinear when `χ² < 2n + 2·k·√n + k²` with `k` this
/// constant: unless its spread across the line exceeds pure noise by `k`
/// standard deviations, and what remains fixes that rotation to `1/k` radian
/// (a third of a radian), it is fixed only by noise. A `σᵢ` larger than the
/// place's real noise across the line, as a depth uncertainty used for every
/// direction is, only makes the test stricter.
pub const COLLINEAR_SIGMAS: f64 = 3.0;

/// One place in the source's frame and the same place in the target's, each
/// with a 1-σ length in its own frame's units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedCorrespondence {
    pub source: Point3<f64>,
    pub target: Point3<f64>,
    pub source_sigma: f64,
    pub target_sigma: f64,
}

impl WeightedCorrespondence {
    /// The same correspondence read from the target's side.
    pub fn swapped(&self) -> Self {
        Self {
            source: self.target,
            target: self.source,
            source_sigma: self.target_sigma,
            target_sigma: self.source_sigma,
        }
    }

    /// The normalised residual under `transform`:
    /// `‖s·R·a + t − b‖ / sqrt(s²·σ_s² + σ_t²)`.
    pub fn normalised_residual(&self, transform: &Se3Transform) -> f64 {
        let mapped = transform.apply_to_point(&self.source);
        let spread = (transform.scale * self.source_sigma).hypot(self.target_sigma);
        (mapped - self.target).norm() / spread
    }
}

/// The outcome of [`fit_robust_similarity`].
#[derive(Debug, Clone)]
pub struct RobustSimilarity {
    /// Maps the source places onto the target places.
    pub transform: Se3Transform,
    /// Per correspondence, in the order given: whether its normalised residual
    /// is within [`INLIER_SPREADS`] spreads, the spread floored at 1.
    pub inliers: Vec<bool>,
    /// `1.4826 · median(e)` under the final transform.
    pub residual_spread: f64,
}

/// Why [`fit_robust_similarity`] could not fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RobustFitError {
    /// Fewer than three correspondences.
    TooFew { count: usize },
    /// A correspondence's place or 1-σ length is not finite, or a 1-σ length
    /// is not positive.
    NotFinite { index: usize },
    /// The places of one side lie on a line, or do not stand out from one
    /// beyond their own noise by enough to fix the rotation about it
    /// ([`COLLINEAR_SIGMAS`]).
    Collinear { count: usize },
    /// Every sample of three was collinear or fitted no positive scale.
    NoSample { count: usize },
}

impl std::fmt::Display for RobustFitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooFew { count } => write!(
                f,
                "only {count} point correspondence(s); a similarity needs at least 3 \
                 that do not lie on one line"
            ),
            Self::NotFinite { index } => write!(
                f,
                "point correspondence {index} has a place or an uncertainty that is not \
                 a finite positive number"
            ),
            Self::Collinear { count } => write!(
                f,
                "the {count} point correspondences lie on one line, or within a few of \
                 their own uncertainties of one, which leaves the rotation about it free"
            ),
            Self::NoSample { count } => write!(
                f,
                "no sample of 3 among the {count} point correspondences fits a \
                 similarity: every one lies on a line"
            ),
        }
    }
}

impl std::error::Error for RobustFitError {}

/// Fit the similarity (or, with `estimate_scale = false`, the rigid
/// transform) taking the correspondences' source places onto their target
/// places, robust to wrong correspondences and weighted by their
/// uncertainties.
///
/// The fit of the swapped correspondences is the inverse of this one.
///
/// # Errors
/// A [`RobustFitError`] when there are fewer than three correspondences, one
/// is not finite, the places of either side lie on one line, or no sample of
/// three fits.
///
/// ```
/// use nalgebra::{Point3, Vector3};
/// use sfmtool_core::analysis::alignment::{fit_robust_similarity, WeightedCorrespondence};
///
/// let corner = |x: f64, y: f64, z: f64| Point3::new(x, y, z);
/// let places = [corner(0.0, 0.0, 0.0), corner(1.0, 0.0, 0.0), corner(0.0, 1.0, 0.0), corner(0.0, 0.0, 1.0)];
/// let correspondences: Vec<_> = places
///     .iter()
///     .map(|p| WeightedCorrespondence {
///         source: *p,
///         target: Point3::from(p.coords * 2.0 + Vector3::new(1.0, 0.0, 0.0)),
///         source_sigma: 0.01,
///         target_sigma: 0.02,
///     })
///     .collect();
/// let fit = fit_robust_similarity(&correspondences, true).unwrap();
/// assert!((fit.transform.scale - 2.0).abs() < 1e-12);
/// ```
pub fn fit_robust_similarity(
    correspondences: &[WeightedCorrespondence],
    estimate_scale: bool,
) -> Result<RobustSimilarity, RobustFitError> {
    let count = correspondences.len();
    if count < 3 {
        return Err(RobustFitError::TooFew { count });
    }
    for (index, c) in correspondences.iter().enumerate() {
        let finite_place = c
            .source
            .iter()
            .chain(c.target.iter())
            .all(|v| v.is_finite());
        let good_sigma = |s: f64| s.is_finite() && s > 0.0;
        if !finite_place || !good_sigma(c.source_sigma) || !good_sigma(c.target_sigma) {
            return Err(RobustFitError::NotFinite { index });
        }
    }
    let sources: Vec<Point3<f64>> = correspondences.iter().map(|c| c.source).collect();
    let targets: Vec<Point3<f64>> = correspondences.iter().map(|c| c.target).collect();
    let source_sigmas: Vec<f64> = correspondences.iter().map(|c| c.source_sigma).collect();
    let target_sigmas: Vec<f64> = correspondences.iter().map(|c| c.target_sigma).collect();
    let near_line = |places: &[Point3<f64>], sigmas: &[f64]| {
        is_collinear(places) || off_line_chi2(places, sigmas) < near_line_bar(places.len())
    };
    if near_line(&sources, &source_sigmas) || near_line(&targets, &target_sigmas) {
        return Err(RobustFitError::Collinear { count });
    }

    // An order that depends only on each correspondence's two places, the
    // same whichever side is the source, so that both directions draw the same
    // samples.
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&i| symmetric_key(&correspondences[i]));
    let ordered: Vec<WeightedCorrespondence> = order.iter().map(|&i| correspondences[i]).collect();

    let start =
        best_sample_fit(&ordered, estimate_scale).ok_or(RobustFitError::NoSample { count })?;
    let transform = reweight(&ordered, start, estimate_scale);

    let mut residuals: Vec<f64> = correspondences
        .iter()
        .map(|c| c.normalised_residual(&transform))
        .collect();
    let residual_spread = MAD_TO_SIGMA * median_in_place(&mut residuals.clone());
    let bar = INLIER_SPREADS * residual_spread.max(1.0);
    let inliers = residuals.drain(..).map(|e| e <= bar).collect();
    Ok(RobustSimilarity {
        transform,
        inliers,
        residual_spread,
    })
}

/// Whether the points lie on one line: the second principal spread is a
/// negligible part of the largest.
fn is_collinear(points: &[Point3<f64>]) -> bool {
    let n = points.len() as f64;
    let mean = points
        .iter()
        .fold(Vector3::zeros(), |acc, p| acc + p.coords)
        / n;
    let mut scatter = nalgebra::Matrix3::<f64>::zeros();
    for p in points {
        let d = p.coords - mean;
        scatter += d * d.transpose();
    }
    let mut spreads: Vec<f64> = scatter.symmetric_eigenvalues().iter().copied().collect();
    spreads.sort_by(|a, b| b.total_cmp(a));
    !(spreads[0] > 0.0 && spreads[1] > COLLINEAR_TOLERANCE * spreads[0])
}

/// `Σ dᵢ² / σᵢ²`: each point's squared distance from the points' best-fitting
/// line over its own squared 1-σ length.
fn off_line_chi2(points: &[Point3<f64>], sigmas: &[f64]) -> f64 {
    let n = points.len() as f64;
    let mean = points
        .iter()
        .fold(Vector3::zeros(), |acc, p| acc + p.coords)
        / n;
    let mut scatter = nalgebra::Matrix3::<f64>::zeros();
    for p in points {
        let d = p.coords - mean;
        scatter += d * d.transpose();
    }
    let eig = scatter.symmetric_eigen();
    let (mut best, mut axis) = (f64::NEG_INFINITY, Vector3::x());
    for k in 0..3 {
        if eig.eigenvalues[k] > best {
            best = eig.eigenvalues[k];
            axis = eig.eigenvectors.column(k).into_owned();
        }
    }
    points
        .iter()
        .zip(sigmas)
        .map(|(p, s)| {
            let d = p.coords - mean;
            (d - axis * axis.dot(&d)).norm_squared() / (s * s)
        })
        .sum()
}

/// The [`COLLINEAR_SIGMAS`] bar on `Σ dᵢ²/σᵢ²` for `n` places:
/// `2n + 2·k·√n + k²`.
fn near_line_bar(n: usize) -> f64 {
    let n = n as f64;
    let k = COLLINEAR_SIGMAS;
    2.0 * n + 2.0 * k * n.sqrt() + k * k
}

/// A sort key from the bits of a correspondence's two places that is the same
/// for the correspondence and its swap: the two places' hashes, smaller first.
fn symmetric_key(c: &WeightedCorrespondence) -> (u64, u64) {
    let hash = |p: &Point3<f64>| {
        // FNV-1a over the coordinates' bits.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for v in p.iter() {
            for byte in v.to_bits().to_le_bytes() {
                h ^= u64::from(byte);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    };
    let (a, b) = (hash(&c.source), hash(&c.target));
    (a.min(b), a.max(b))
}

/// Flat `[x0, y0, z0, …]` slices of the correspondences' places.
fn flat(correspondences: &[WeightedCorrespondence]) -> (Vec<f64>, Vec<f64>) {
    let mut source = Vec::with_capacity(correspondences.len() * 3);
    let mut target = Vec::with_capacity(correspondences.len() * 3);
    for c in correspondences {
        source.extend_from_slice(c.source.coords.as_slice());
        target.extend_from_slice(c.target.coords.as_slice());
    }
    (source, target)
}

/// The median normalised residual under `transform`.
fn middle_score(correspondences: &[WeightedCorrespondence], transform: &Se3Transform) -> f64 {
    let mut e: Vec<f64> = correspondences
        .iter()
        .map(|c| c.normalised_residual(transform))
        .collect();
    median_in_place(&mut e)
}

/// The least-median-of-squares stage: the exact fit of the sample of three
/// whose median normalised residual is smallest, or `None` when every sample
/// was collinear or fitted no positive scale.
fn best_sample_fit(
    correspondences: &[WeightedCorrespondence],
    estimate_scale: bool,
) -> Option<Se3Transform> {
    let n = correspondences.len();
    let mut rng = StdRng::seed_from_u64(LMEDS_SEED);
    let mut best: Option<(f64, Se3Transform)> = None;
    for _ in 0..LMEDS_SAMPLES {
        let sample: Vec<WeightedCorrespondence> = rand::seq::index::sample(&mut rng, n, 3)
            .iter()
            .map(|i| correspondences[i])
            .collect();
        // Both sides, so that a sample skipped one way is skipped the other.
        let sources: Vec<Point3<f64>> = sample.iter().map(|c| c.source).collect();
        let targets: Vec<Point3<f64>> = sample.iter().map(|c| c.target).collect();
        if is_collinear(&sources) || is_collinear(&targets) {
            continue;
        }
        let (source, target) = flat(&sample);
        let Ok(transform) =
            estimate_weighted_alignment(&source, &target, &[1.0; 3], estimate_scale)
        else {
            continue;
        };
        if !(transform.scale.is_finite() && transform.scale > 0.0) {
            continue;
        }
        let median = middle_score(correspondences, &transform);
        if best.as_ref().is_none_or(|(m, _)| median < *m) {
            best = Some((median, transform));
        }
    }
    best.map(|(_, transform)| transform)
}

/// The reweighting stage, from `start`.
fn reweight(
    correspondences: &[WeightedCorrespondence],
    start: Se3Transform,
    estimate_scale: bool,
) -> Se3Transform {
    let (source, target) = flat(correspondences);
    let extent = correspondences
        .iter()
        .map(|c| c.target.coords.norm())
        .fold(0.0, f64::max)
        .max(f64::MIN_POSITIVE);
    let mut transform = start;
    for _ in 0..IRLS_MAX_ROUNDS {
        let e: Vec<f64> = correspondences
            .iter()
            .map(|c| c.normalised_residual(&transform))
            .collect();
        let k = CAUCHY_K * MAD_TO_SIGMA * median_in_place(&mut e.clone());
        let weights: Vec<f64> = correspondences
            .iter()
            .zip(&e)
            .map(|(c, &e)| {
                let robust = if k > 0.0 {
                    1.0 / (1.0 + (e / k).powi(2))
                } else {
                    1.0
                };
                let spread2 = (transform.scale * c.source_sigma).powi(2) + c.target_sigma.powi(2);
                robust / spread2
            })
            .collect();
        let Ok(next) = estimate_weighted_alignment(&source, &target, &weights, estimate_scale)
        else {
            break;
        };
        let moved = correspondences
            .iter()
            .map(|c| (next.apply_to_point(&c.source) - transform.apply_to_point(&c.source)).norm())
            .fold(0.0, f64::max);
        let scale_change = (next.scale / transform.scale - 1.0).abs();
        transform = next;
        if scale_change < IRLS_TOLERANCE && moved < IRLS_TOLERANCE * extent {
            break;
        }
    }
    transform
}

#[cfg(test)]
mod tests;
