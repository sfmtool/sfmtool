// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The robust fit of the colour calibration: the gains `y` of every view
//! and channel fitted as the sum of the model's terms and one term per point
//! and channel, by iteratively reweighted least squares with a Huber loss.
//!
//! Without a response to fit, the three channels share no unknown, so each
//! is solved on its own: per image `u = Δt + c_ch`, and per camera the three
//! vignetting coefficients of the channel. A camera's response coefficient
//! is one number for the three channels, so a fit that holds one solves the
//! three channels as one system with that unknown more per camera. The
//! point terms are eliminated: under the weights `w`, a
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
    /// The view's response regressor per channel: what multiplies the
    /// increment of its camera's response coefficient. Read only where that
    /// camera's response is fitted.
    pub response: [f64; 3],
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
    /// Per camera, whether its response coefficient is fitted; a camera
    /// left out keeps the coefficient it has.
    pub response: &'a [bool],
}

/// What a fit adds to the model, before recentring.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Increment {
    /// Per image and channel, the increment of `Δt + c_ch`.
    pub image_log2_gains: Vec<[f64; 3]>,
    /// Per camera and channel, the increments of `α_1`, `α_2`, `α_3`.
    pub vignetting: Vec<[[f64; 3]; 3]>,
    /// Per camera, the increment of its response coefficient.
    pub response: Vec<f64>,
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
/// Where no camera's response is fitted, each channel is a system of its
/// own, solved as it was before the response term existed, so such a fit
/// gives the same numbers to the bit. Where one is, the three channels are
/// one system, with the Huber weights taking their scale per channel.
///
/// The solves of a fit, three reweighting passes for each system, are
/// iterative, so `progress` is checked for a cancel at every iteration of
/// every one.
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
        response: vec![0.0; cameras],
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
    let block = images + 3 * cameras;
    // One block of a solution into the increment of its channel.
    let mut take = |solution: &[f64], channel: usize| {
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
    };
    if !terms.response.iter().any(|&fitted| fitted) {
        for channel in 0..3 {
            let system = System {
                rows,
                groups: std::borrow::Cow::Borrowed(groups),
                basis: &basis,
                image_fitted: terms.images,
                images,
                cameras,
                channels: &[channel],
                response_fitted: None,
                progress,
            };
            let y: Vec<f64> = rows.iter().map(|row| row.y[channel]).collect();
            let solution = system.solve_robust(&y)?;
            take(&solution, channel);
        }
        return Ok(increment);
    }
    // The three channels as one system: its rows are the rows of channel 0,
    // then those of channel 1, then those of channel 2, each point's rows of
    // one channel a group.
    let n = rows.len();
    let joint_groups: Vec<std::ops::Range<usize>> = (0..3)
        .flat_map(|k| {
            groups
                .iter()
                .map(move |group| group.start + k * n..group.end + k * n)
        })
        .collect();
    let system = System {
        rows,
        groups: std::borrow::Cow::Owned(joint_groups),
        basis: &basis,
        image_fitted: terms.images,
        images,
        cameras,
        channels: &[0, 1, 2],
        response_fitted: Some(terms.response),
        progress,
    };
    let y: Vec<f64> = (0..3)
        .flat_map(|channel| rows.iter().map(move |row| row.y[channel]))
        .collect();
    let solution = system.solve_robust(&y)?;
    for channel in 0..3 {
        take(&solution[channel * block..(channel + 1) * block], channel);
    }
    increment.response.copy_from_slice(&solution[3 * block..]);
    Ok(increment)
}

/// A least-squares system of one channel or of the three together. Its
/// rows are the fit's rows once for each of its channels, channel after
/// channel: system row `s` is fit row `s % n` in the channel
/// `channels[s / n]`, with `n` the number of fit rows. Its unknowns are a
/// block per channel, one per image then three per camera, and after the
/// blocks one response coefficient per camera where the system holds the
/// response.
struct System<'a, 'p> {
    rows: &'a [FitRow],
    /// The ranges of system rows that share a point term: each point's rows
    /// of one channel.
    groups: std::borrow::Cow<'a, [std::ops::Range<usize>]>,
    basis: &'a [[f64; 3]],
    image_fitted: &'a [bool],
    images: usize,
    cameras: usize,
    /// The channels the system holds, in the order of its row blocks.
    channels: &'a [usize],
    /// Per camera, whether its response coefficient is an unknown; `None`
    /// for a system without the response.
    response_fitted: Option<&'a [bool]>,
    /// Checked for a cancel at every iteration of a solve.
    progress: &'a Progress<'p>,
}

impl System<'_, '_> {
    /// The unknowns of one channel's block.
    fn block(&self) -> usize {
        self.images + 3 * self.cameras
    }

    fn unknowns(&self) -> usize {
        self.channels.len() * self.block()
            + if self.response_fitted.is_some() {
                self.cameras
            } else {
                0
            }
    }

    fn system_rows(&self) -> usize {
        self.channels.len() * self.rows.len()
    }

    /// System row `s` as its fit row, the start of its channel's block of
    /// unknowns, and where its camera's response coefficient is with what
    /// multiplies it, where that coefficient is an unknown.
    fn row(&self, s: usize) -> (usize, usize, Option<(usize, f64)>) {
        let n = self.rows.len();
        let (k, j) = (s / n, s % n);
        let row = &self.rows[j];
        let response = self.response_fitted.and_then(|fitted| {
            fitted[row.camera as usize].then(|| {
                (
                    self.channels.len() * self.block() + row.camera as usize,
                    row.response[self.channels[k]],
                )
            })
        });
        (j, k * self.block(), response)
    }

    /// System row `s`'s model value `x·v`.
    fn row_dot(&self, s: usize, v: &[f64]) -> f64 {
        let (j, block, response) = self.row(s);
        let row = &self.rows[j];
        let camera = block + self.images + 3 * row.camera as usize;
        let image = if self.image_fitted[row.image as usize] {
            v[block + row.image as usize]
        } else {
            0.0
        };
        let value = image
            + self.basis[j]
                .iter()
                .zip(&v[camera..camera + 3])
                .map(|(b, v)| b * v)
                .sum::<f64>();
        match response {
            Some((at, regressor)) => value + regressor * v[at],
            None => value,
        }
    }

    /// Add `scale · x` of system row `s` to `out`.
    fn add_row(&self, s: usize, scale: f64, out: &mut [f64]) {
        let (j, block, response) = self.row(s);
        let row = &self.rows[j];
        if self.image_fitted[row.image as usize] {
            out[block + row.image as usize] += scale;
        }
        let camera = block + self.images + 3 * row.camera as usize;
        for (o, b) in out[camera..camera + 3].iter_mut().zip(self.basis[j]) {
            *o += scale * b;
        }
        if let Some((at, regressor)) = response {
            out[at] += scale * regressor;
        }
    }

    /// `Σ w (z − z̄) x` over the rows, `z̄` each point's weighted mean of `z`:
    /// the normal equations' matrix applied to `v` when `z = x·v`, and their
    /// right-hand side when `z = y`.
    fn project(&self, w: &[f64], z: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for group in self.groups.iter() {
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
        let mut residuals: Vec<f64> = (0..self.system_rows())
            .map(|j| y[j] - self.row_dot(j, solution))
            .collect();
        for group in self.groups.iter() {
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
    /// taken from the residuals of the one before, with the scale of the
    /// residuals taken per channel.
    fn solve_robust(&self, y: &[f64]) -> Result<Vec<f64>, Cancelled> {
        let n = self.rows.len();
        let mut w = vec![1.0; self.system_rows()];
        let mut solution = vec![0.0; self.unknowns()];
        for pass in 0..IRLS_PASSES {
            solution = self.solve(&w, y)?;
            if pass + 1 == IRLS_PASSES {
                break;
            }
            let residuals = self.residuals(&w, y, &solution);
            for k in 0..self.channels.len() {
                let of_channel = k * n..(k + 1) * n;
                let scale = robust_sd(&mut residuals[of_channel.clone()].to_vec());
                let corner = HUBER_CORNER * if scale > 1e-6 { scale } else { 1e-6 };
                for (w, r) in w[of_channel.clone()].iter_mut().zip(&residuals[of_channel]) {
                    *w = if r.abs() <= corner {
                        1.0
                    } else {
                        corner / r.abs()
                    };
                }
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
        for (s, w) in w.iter().enumerate() {
            let (j, block, response) = self.row(s);
            let (row, basis) = (&self.rows[j], &self.basis[j]);
            if self.image_fitted[row.image as usize] {
                diagonal[block + row.image as usize] += w;
            }
            let camera = block + self.images + 3 * row.camera as usize;
            for (d, b) in diagonal[camera..camera + 3].iter_mut().zip(basis) {
                *d += w * b * b;
            }
            if let Some((at, regressor)) = response {
                diagonal[at] += w * regressor * regressor;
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
        let mut xp = vec![0.0; self.system_rows()];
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
