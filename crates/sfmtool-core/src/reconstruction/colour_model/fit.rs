// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The robust fit of the colour calibration: the gains `y` of every view
//! and channel fitted as the sum of the model's terms and one term per point
//! and channel, by iteratively reweighted least squares with a Huber loss.
//!
//! The three channels share no unknown, so each is solved on its own: per
//! image `u = Δt + c_ch`, and per camera the three vignetting coefficients of
//! the channel. The point terms are eliminated: under the weights `w`, a
//! point's term is the weighted mean of its rows' `y − x·β`, so the normal
//! equations left for `β` are those of each row with its point's weighted
//! mean row taken out. They are solved by conjugate gradients without
//! forming the matrix, which costs one pass over the rows per iteration and
//! memory in proportion to the images, where a dense matrix would cost the
//! square of the image count.
//!
//! The arithmetic is `f64`. The system is singular along the model's gauge
//! (a constant added to every image of a connected set is absorbed by the
//! point terms), and the three even powers of the radius are close to
//! collinear over the range a lens covers, so the sums that decide a
//! coefficient cancel most of their size.

use crate::numeric::median_in_place;
use crate::progress::{Cancelled, Progress};

/// The Huber loss's corner, in robust standard deviations of the residuals:
/// the value at which the estimate keeps 95% efficiency on normal residuals.
const HUBER_CORNER: f64 = 1.345;

/// The reweighting passes of one fit.
const IRLS_PASSES: usize = 3;

/// What scales a median absolute deviation to a normal standard deviation.
const MAD_TO_SIGMA: f64 = 1.4826;

/// The basis the vignetting is fitted in, as rows of coefficients of `r²`,
/// `r⁴` and `r⁶`: `r²`, `r⁴ − r²` and `r⁶ − 1.5 r⁴ + 0.6 r²`, which are
/// closer to orthogonal over `r² ∈ [0, 1]` than the powers are, so the
/// conjugate gradients converge in fewer iterations. Each is zero at `r = 0`.
const VIGNETTING_BASIS: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.6, -1.5, 1.0]];

/// One view's row of the fit: `y` for the three channels, with what its
/// model terms multiply.
#[derive(Debug, Clone, Copy)]
pub(super) struct FitRow {
    pub image: u32,
    pub camera: u32,
    /// The view's mean `r²`, `r⁴` and `r⁶`.
    pub radius_powers: [f64; 3],
    /// `−log2(gain)` per channel, finite.
    pub y: [f64; 3],
}

/// Which terms a fit holds.
#[derive(Debug, Clone, Copy)]
pub(super) struct FitTerms<'a> {
    /// Per image, whether its exposure and channel offsets are fitted; an
    /// image left out stays at the identity.
    pub images: &'a [bool],
    /// Per camera, whether its vignetting is fitted.
    pub vignetting: &'a [bool],
}

/// What a fit adds to the model, before recentring.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Increment {
    /// Per image and channel, the increment of `Δt + c_ch`.
    pub image_log2_gains: Vec<[f64; 3]>,
    /// Per camera and channel, the increments of `α_1`, `α_2`, `α_3`.
    pub vignetting: Vec<[[f64; 3]; 3]>,
}

/// `1.4826` times the median absolute deviation of `values` from their
/// median; `NaN` when empty. `values` is left holding the deviations.
pub(super) fn robust_sd(values: &mut [f64]) -> f64 {
    let centre = median_in_place(values);
    for v in values.iter_mut() {
        *v = (*v - centre).abs();
    }
    MAD_TO_SIGMA * median_in_place(values)
}

/// Fit `rows`, grouped by point (`groups[g]` is the range of rows of one
/// point), to the terms of `terms` plus one term per point and channel.
///
/// The nine solves of a fit, three reweighting passes for each of three
/// channels, are iterative, so `progress` is checked for a cancel at every
/// iteration of every one.
///
/// # Errors
///
/// [`Cancelled`] when `progress` was cancelled.
pub(super) fn fit_increment(
    rows: &[FitRow],
    groups: &[std::ops::Range<usize>],
    terms: FitTerms<'_>,
    progress: &Progress<'_>,
) -> Result<Increment, Cancelled> {
    let (images, cameras) = (terms.images.len(), terms.vignetting.len());
    let mut increment = Increment {
        image_log2_gains: vec![[0.0; 3]; images],
        vignetting: vec![[[0.0; 3]; 3]; cameras],
    };
    // Each row's vignetting regressors in the fitted basis, zero for a
    // camera whose vignetting is not fitted.
    let basis: Vec<[f64; 3]> = rows
        .iter()
        .map(|row| {
            if terms.vignetting[row.camera as usize] {
                VIGNETTING_BASIS.map(|b| {
                    b.iter()
                        .zip(row.radius_powers)
                        .map(|(b, p)| b * p)
                        .sum::<f64>()
                })
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let system = System {
        rows,
        groups,
        basis: &basis,
        image_fitted: terms.images,
        images,
        cameras,
        progress,
    };
    for channel in 0..3 {
        let y: Vec<f64> = rows.iter().map(|row| row.y[channel]).collect();
        let solution = system.solve_robust(&y)?;
        for (image, u) in solution[..images].iter().enumerate() {
            increment.image_log2_gains[image][channel] = *u;
        }
        for camera in 0..cameras {
            let b = &solution[images + 3 * camera..images + 3 * camera + 3];
            // Back from the fitted basis to the coefficients of the powers.
            for (power, coefficient) in increment.vignetting[camera][channel].iter_mut().enumerate()
            {
                *coefficient = b
                    .iter()
                    .zip(&VIGNETTING_BASIS)
                    .map(|(b, basis)| b * basis[power])
                    .sum();
            }
        }
    }
    Ok(increment)
}

/// One channel's least-squares system: the unknowns are one per image, then
/// three per camera.
struct System<'a, 'p> {
    rows: &'a [FitRow],
    groups: &'a [std::ops::Range<usize>],
    basis: &'a [[f64; 3]],
    image_fitted: &'a [bool],
    images: usize,
    cameras: usize,
    /// Checked for a cancel at every iteration of a solve.
    progress: &'a Progress<'p>,
}

impl System<'_, '_> {
    fn unknowns(&self) -> usize {
        self.images + 3 * self.cameras
    }

    /// Row `j`'s model value `x·v`.
    fn row_dot(&self, j: usize, v: &[f64]) -> f64 {
        let row = &self.rows[j];
        let camera = self.images + 3 * row.camera as usize;
        let image = if self.image_fitted[row.image as usize] {
            v[row.image as usize]
        } else {
            0.0
        };
        image
            + self.basis[j]
                .iter()
                .zip(&v[camera..camera + 3])
                .map(|(b, v)| b * v)
                .sum::<f64>()
    }

    /// Add `scale · x` of row `j` to `out`.
    fn add_row(&self, j: usize, scale: f64, out: &mut [f64]) {
        let row = &self.rows[j];
        if self.image_fitted[row.image as usize] {
            out[row.image as usize] += scale;
        }
        let camera = self.images + 3 * row.camera as usize;
        for (o, b) in out[camera..camera + 3].iter_mut().zip(self.basis[j]) {
            *o += scale * b;
        }
    }

    /// `Σ w (z − z̄) x` over the rows, `z̄` each point's weighted mean of `z`:
    /// the normal equations' matrix applied to `v` when `z = x·v`, and their
    /// right-hand side when `z = y`.
    fn project(&self, w: &[f64], z: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for group in self.groups {
            let (mut sum_w, mut sum_wz) = (0.0, 0.0);
            for j in group.clone() {
                sum_w += w[j];
                sum_wz += w[j] * z[j];
            }
            if sum_w <= 0.0 {
                continue;
            }
            let mean = sum_wz / sum_w;
            for j in group.clone() {
                self.add_row(j, w[j] * (z[j] - mean), out);
            }
        }
    }

    /// The residuals `y − x·β − s`, `s` each point's weighted mean of
    /// `y − x·β`.
    fn residuals(&self, w: &[f64], y: &[f64], solution: &[f64]) -> Vec<f64> {
        let mut residuals: Vec<f64> = (0..self.rows.len())
            .map(|j| y[j] - self.row_dot(j, solution))
            .collect();
        for group in self.groups {
            let (mut sum_w, mut sum_wr) = (0.0, 0.0);
            for j in group.clone() {
                sum_w += w[j];
                sum_wr += w[j] * residuals[j];
            }
            let mean = if sum_w > 0.0 { sum_wr / sum_w } else { 0.0 };
            for j in group.clone() {
                residuals[j] -= mean;
            }
        }
        residuals
    }

    /// The Huber fit: [`IRLS_PASSES`] weighted solves, the weights of each
    /// taken from the residuals of the one before.
    fn solve_robust(&self, y: &[f64]) -> Result<Vec<f64>, Cancelled> {
        let mut w = vec![1.0; self.rows.len()];
        let mut solution = vec![0.0; self.unknowns()];
        for pass in 0..IRLS_PASSES {
            solution = self.solve(&w, y)?;
            if pass + 1 == IRLS_PASSES {
                break;
            }
            let residuals = self.residuals(&w, y, &solution);
            let scale = robust_sd(&mut residuals.clone());
            let corner = HUBER_CORNER * if scale > 1e-6 { scale } else { 1e-6 };
            for (w, r) in w.iter_mut().zip(&residuals) {
                *w = if r.abs() <= corner {
                    1.0
                } else {
                    corner / r.abs()
                };
            }
        }
        Ok(solution)
    }

    /// A weighted least-squares solution, by conjugate gradients from zero
    /// with a diagonal preconditioner. The system is singular and
    /// consistent: its right-hand side lies in the matrix's range, so the
    /// iteration converges to one of its solutions. An unknown with no row
    /// stays at zero, and what the solution holds along the gauge is taken
    /// out by the recentring that follows every fit.
    fn solve(&self, w: &[f64], y: &[f64]) -> Result<Vec<f64>, Cancelled> {
        let n = self.unknowns();
        let mut rhs = vec![0.0; n];
        self.project(w, y, &mut rhs);
        // A diagonal that bounds the matrix's own from above: each row's
        // squared regressors under its weight.
        let mut diagonal = vec![0.0; n];
        for ((row, basis), w) in self.rows.iter().zip(self.basis).zip(w) {
            if self.image_fitted[row.image as usize] {
                diagonal[row.image as usize] += w;
            }
            let camera = self.images + 3 * row.camera as usize;
            for (d, b) in diagonal[camera..camera + 3].iter_mut().zip(basis) {
                *d += w * b * b;
            }
        }
        let precondition = |r: &[f64], z: &mut [f64]| {
            for ((z, r), d) in z.iter_mut().zip(r).zip(&diagonal) {
                *z = if *d > 0.0 { r / d } else { 0.0 };
            }
        };
        let mut x = vec![0.0; n];
        let mut r = rhs;
        let mut z = vec![0.0; n];
        precondition(&r, &mut z);
        let mut p = z.clone();
        let mut rz: f64 = r.iter().zip(&z).map(|(r, z)| r * z).sum();
        let stop = rz * 1e-24;
        let mut ap = vec![0.0; n];
        let mut xp = vec![0.0; self.rows.len()];
        // In exact arithmetic the solve ends within `n` iterations; the
        // allowance past that is for rounding.
        for _ in 0..2 * n + 20 {
            self.progress.check_cancel()?;
            if rz <= stop || rz == 0.0 {
                break;
            }
            for (j, xp) in xp.iter_mut().enumerate() {
                *xp = self.row_dot(j, &p);
            }
            self.project(w, &xp, &mut ap);
            let pap: f64 = p.iter().zip(&ap).map(|(p, a)| p * a).sum();
            if pap <= 0.0 {
                break;
            }
            let alpha = rz / pap;
            for ((x, p), (r, a)) in x.iter_mut().zip(&p).zip(r.iter_mut().zip(&ap)) {
                *x += alpha * p;
                *r -= alpha * a;
            }
            precondition(&r, &mut z);
            let next: f64 = r.iter().zip(&z).map(|(r, z)| r * z).sum();
            let beta = next / rz;
            rz = next;
            for (p, z) in p.iter_mut().zip(&z) {
                *p = z + beta * *p;
            }
        }
        Ok(x)
    }
}

/// The most reweighting passes of [`huber_location`].
const LOCATION_PASSES: usize = 50;

/// The Huber estimate of the location of `values`: the weighted mean under
/// the weights of [`fit_increment`]'s loss, `1` for a value within
/// [`HUBER_CORNER`] robust standard deviations of the estimate and that
/// bound over its distance beyond. `NaN` when `values` is empty.
///
/// It starts at the median and takes the robust standard deviation once,
/// about the median, so the loss is one convex function and the reweighting
/// descends it; it stops when a pass moves the estimate by under `1e-7`, or
/// after [`LOCATION_PASSES`]. A system of many unknowns has no median to
/// start from, which is why [`fit_increment`] starts from least squares;
/// one unknown has, and from the median a minority of far values has no
/// say in the scale.
pub(super) fn huber_location(values: &[f64]) -> f64 {
    let mut deviations = values.to_vec();
    let mut centre = median_in_place(&mut deviations);
    for (d, v) in deviations.iter_mut().zip(values) {
        *d = (v - centre).abs();
    }
    let scale = MAD_TO_SIGMA * median_in_place(&mut deviations);
    let corner = HUBER_CORNER * if scale > 1e-6 { scale } else { 1e-6 };
    for _ in 0..LOCATION_PASSES {
        let (mut sum_w, mut sum_wv) = (0.0, 0.0);
        for v in values {
            let r = (v - centre).abs();
            let w = if r <= corner { 1.0 } else { corner / r };
            sum_w += w;
            sum_wv += w * v;
        }
        if sum_w <= 0.0 {
            break;
        }
        let next = sum_wv / sum_w;
        let moved = (next - centre).abs();
        centre = next;
        if moved < 1e-7 {
            break;
        }
    }
    centre
}
