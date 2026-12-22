// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The masked fit's tilt: one height gradient across the selected cells, with
//! a free offset per view, fitted to the views' residual shifts.
//!
//! Each view `k` and selected cell at in-plane position `p` (scene units
//! along the grid's axes) gives the two equations `e_k(p) = o_k + (g · p) b_k(p)`:
//! the residual shift `e` is the view's own offset `o_k` plus the parallax
//! `b_k` of the height `g · p` the tilted plane puts the cell at. The
//! unknowns are the tilt `g` and every view's offset, weighted by each cell's
//! information divided by [`MaskedPlaneNormalOptions::overlap`] (neighbouring
//! cells share half their samples) and by the noise scale squared, and
//! reweighted by Huber's rule on each row's whitened residual. The offsets
//! are eliminated for the tilt's covariance by the Grown Plane step's
//! [`schur_tilt`].

use nalgebra::{DMatrix, DVector, Matrix2};

use super::super::grown_plane::solve::schur_tilt;
use super::cells::{quad, Analysis, CellGrid};
use super::MaskedPlaneNormalOptions;
use crate::progress::Progress;

/// The tilt fitted to one round's selected cells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct TiltFit {
    /// The height gradient along the grid's `x` and `y` axes: the plane's
    /// normal `n` becomes `n − g_x x − g_y y`, normalised.
    pub(super) g: [f64; 2],
    /// Its covariance, inflated by the χ² per degree of freedom where that is
    /// over 1.
    pub(super) covariance: Matrix2<f64>,
    /// The fit's χ² per degree of freedom.
    pub(super) chi2_per_dof: f64,
    /// How many views had a selected cell.
    pub(super) views: usize,
}

/// Fit the tilt to the cells `selected` says, over every view that measured
/// one; `None` where no view did or the normal equations are singular, or
/// where `progress` was cancelled between two of its iterations.
pub(super) fn fit_tilt(
    analysis: &Analysis,
    selected: &[bool],
    grid: &CellGrid,
    options: &MaskedPlaneNormalOptions,
    progress: &Progress<'_>,
) -> Option<TiltFit> {
    let views = analysis.ok.len();
    let used: Vec<usize> = (0..views)
        .filter(|&v| (0..selected.len()).any(|k| selected[k] && analysis.ok[v][k]))
        .collect();
    if used.is_empty() {
        return None;
    }
    let params = 2 + 2 * used.len();
    let weight = 1.0 / (options.overlap * analysis.scale * analysis.scale);
    // One row pair per selected cell a used view measured: (view slot, cell).
    let rows: Vec<(usize, usize)> = used
        .iter()
        .enumerate()
        .flat_map(|(slot, &v)| {
            (0..selected.len())
                .filter(move |&k| selected[k] && analysis.ok[v][k])
                .map(move |k| (slot, k))
        })
        .collect();
    let row_of = |slot: usize, k: usize| {
        let v = used[slot];
        let [x, y] = grid.centre(k).map(|c| c * grid.spacing);
        let b = analysis.parallax[v][k];
        let w = analysis.information[v][k].map(|a| a * weight);
        // The two equations' coefficients: [g_x, g_y, o_x, o_y].
        let a = [
            [b[0] * x, b[0] * y, 1.0, 0.0],
            [b[1] * x, b[1] * y, 0.0, 1.0],
        ];
        (a, w, analysis.residual[v][k])
    };
    let mut huber = vec![1.0; rows.len()];
    let mut solution = None;
    for _ in 0..options.fit_iterations.max(1) {
        if progress.is_cancelled() {
            return None;
        }
        let mut n = DMatrix::<f64>::zeros(params, params);
        let mut rhs = DVector::<f64>::zeros(params);
        for (r, &(slot, k)) in rows.iter().enumerate() {
            let (a, w, e) = row_of(slot, k);
            let w = w.map(|c| c * huber[r]);
            let cols = [0, 1, 2 + 2 * slot, 3 + 2 * slot];
            // Aᵀ W A and Aᵀ W e over the four columns this row touches.
            for i in 0..4 {
                let ai = [a[0][i], a[1][i]];
                rhs[cols[i]] += quad(ai, w, e);
                for j in 0..4 {
                    n[(cols[i], cols[j])] += quad(ai, w, [a[0][j], a[1][j]]);
                }
            }
        }
        let trace = n.trace().max(1e-12);
        for i in 0..params {
            n[(i, i)] += 1e-9 * trace;
        }
        let x = n.clone().try_inverse().map(|inv| inv * &rhs)?;
        if !x.iter().all(|v| v.is_finite()) {
            return None;
        }
        // Each row's whitened residual sets its Huber weight.
        for (r, &(slot, k)) in rows.iter().enumerate() {
            let (a, w, e) = row_of(slot, k);
            let res = residual_of(&a, &x, slot, e);
            let q = quad(res, w, res).max(0.0).sqrt();
            huber[r] = if q <= options.huber {
                1.0
            } else {
                options.huber / q.max(1e-9)
            };
        }
        solution = Some((n, x));
    }
    let (n, x) = solution?;
    let (mut chi2, mut rank) = (0.0, 0usize);
    for (r, &(slot, k)) in rows.iter().enumerate() {
        let (a, w, e) = row_of(slot, k);
        let res = residual_of(&a, &x, slot, e);
        chi2 += huber[r] * quad(res, w, res);
        let ([l1, l2], _) = super::super::pairwise_flow::texture::eigen(w);
        rank += usize::from(l1 > 1e-9) + usize::from(l2 > 1e-9);
    }
    let dof = rank.saturating_sub(params).max(1) as f64;
    let chi2_per_dof = chi2 / dof;
    let information = schur_tilt(&n);
    let covariance = information
        .try_inverse()
        .unwrap_or(Matrix2::from_element(f64::INFINITY))
        * chi2_per_dof.max(1.0);
    Some(TiltFit {
        g: [x[0], x[1]],
        covariance,
        chi2_per_dof,
        views: used.len(),
    })
}

/// A row pair's residual `e − A x` at the solution `x`.
fn residual_of(a: &[[f64; 4]; 2], x: &DVector<f64>, slot: usize, e: [f64; 2]) -> [f64; 2] {
    let p = [x[0], x[1], x[2 + 2 * slot], x[3 + 2 * slot]];
    let at = |row: &[f64; 4]| row.iter().zip(&p).map(|(c, v)| c * v).sum::<f64>();
    [e[0] - at(&a[0]), e[1] - at(&a[1])]
}

/// `σ` along the weakest and strongest directions of a tilt covariance,
/// degrees.
pub(super) fn sigmas_deg(covariance: &Matrix2<f64>) -> [f64; 2] {
    let sym = (covariance + covariance.transpose()) * 0.5;
    if !sym.iter().all(|v| v.is_finite()) {
        return [f64::INFINITY; 2];
    }
    let e = sym.symmetric_eigen().eigenvalues;
    let (big, small) = (e[0].max(e[1]), e[0].min(e[1]));
    let deg = |v: f64| v.max(0.0).sqrt().atan().to_degrees();
    [deg(big), deg(small)]
}

/// `σ` along the unit direction `d` of a tilt covariance, degrees.
pub(super) fn sigma_along_deg(covariance: &Matrix2<f64>, d: [f64; 2]) -> f64 {
    let v = d[0] * (covariance[(0, 0)] * d[0] + covariance[(0, 1)] * d[1])
        + d[1] * (covariance[(1, 0)] * d[0] + covariance[(1, 1)] * d[1]);
    v.max(0.0).sqrt().atan().to_degrees()
}
