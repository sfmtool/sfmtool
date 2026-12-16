// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The reduced camera system of the bundle adjustment's LM solve: its camera
//! normal equations at each linearization ([`camera_normal_equations`]), and
//! at each damping-ladder rung the Schur elimination of the points into its
//! lower triangle ([`eliminate_points`]) and its solution by a blocked
//! Cholesky factorization, with LU where that fails ([`solve_reduced`]).
//!
//! Each runs on the rayon pool and gives the same result whatever the thread
//! count: every entry is computed by one task, in an order fixed by the
//! system's layout alone. The design is in
//! `specs/core/geometry/bundle-adjustment.md` § "The solve".

use nalgebra::{DMatrix, DMatrixViewMut, DVector, Matrix3, SMatrix, Vector3};
use rayon::prelude::*;

use super::{image_block_cols, ObsBlocks};
use crate::progress::{Cancelled, Progress};

/// How many points the Schur elimination takes between two polls of the
/// cancel flag, in each of its tasks: on a 333-image, 18,000-point
/// reconstruction a rung's elimination took seconds before it was parallel,
/// and a poll every 1024 points ends it within a fraction of that.
pub(super) const CANCEL_POLL_POINTS: usize = 1024;

/// The width of the square tiles the Cholesky factorization of the reduced
/// system works in ([`cholesky_in_place`]). On a 2,002-column system from a
/// 333-image reconstruction, on 32 threads, 64 factored in 0.053 s, against
/// 0.058 s at 96, 0.066 s at 128, 0.072 s at 32 and 0.11 s at 256.
pub(super) const CHOLESKY_TILE: usize = 64;

/// What the Schur elimination of the points into the reduced camera system
/// reads at one damping-ladder rung ([`eliminate_points`]).
pub(super) struct PointElimination<'a, const CAM_COLS: usize> {
    /// Each compact point's observations, as indices into `blocks`, in
    /// increasing order.
    pub(super) pt_obs: &'a [Vec<usize>],
    /// Each compact image's points, in increasing order, once each
    /// ([`image_points`]).
    pub(super) img_pts: &'a [Vec<usize>],
    /// Which points are held, and so have no block to eliminate.
    pub(super) cp_held: &'a [bool],
    /// Each point's damped block, inverted.
    pub(super) v_inv: &'a [Matrix3<f64>],
    /// Each point's gradient.
    pub(super) g_p: &'a [Vector3<f64>],
    /// Each observation's camera-point block `W = J_cᵀ J_p`.
    pub(super) w_cp: &'a [SMatrix<f64, CAM_COLS, 3>],
    /// Each observation's reference-column rows of `W`; empty unless a ranged
    /// point is in the solve.
    pub(super) w_ref: &'a [Vec<(usize, Vector3<f64>)>],
    /// Each observation's blocks, read for the reduced-system column of each
    /// camera-block column.
    pub(super) blocks: &'a [ObsBlocks<CAM_COLS>],
    /// Each observation's compact image.
    pub(super) obs_ci: &'a [usize],
    /// Width of the reduced system's lens head, after which each image's
    /// block of `image_block_cols(CAM_COLS)` columns follows.
    pub(super) n_shared: usize,
}

/// Each compact image's points, in increasing order and once each, from each
/// point's observations `pt_obs` and each observation's compact image
/// `obs_ci`.
pub(super) fn image_points(
    pt_obs: &[Vec<usize>],
    obs_ci: &[usize],
    n_im: usize,
) -> Vec<Vec<usize>> {
    let mut img_pts: Vec<Vec<usize>> = vec![Vec::new(); n_im];
    for (p, obs) in pt_obs.iter().enumerate() {
        for &a in obs {
            let pts = &mut img_pts[obs_ci[a]];
            if pts.last() != Some(&p) {
                pts.push(p);
            }
        }
    }
    img_pts
}

/// The camera side of the normal equations, `JᵀJ` and `Jᵀr` over the reduced
/// system's `d` slots, from each observation's blocks: the camera block's
/// products and, for a ranged point's observation, those of its reference
/// columns, both triangles.
///
/// Split by columns as [`eliminate_points`] is: each compact image is one
/// task and owns its columns and their gradient entries, and one more task
/// owns the lens head. An image's task visits the observations `img_obs`
/// lists for it, those taken in the image, together with any whose reference
/// columns lie in its columns; the lens task visits every observation. Each
/// task adds an observation's products to the entries it owns in the order
/// a single loop over the observations would (row, then column, then the
/// reference columns'), so the result is that loop's, bit for bit, whatever
/// the thread count.
pub(super) fn camera_normal_equations<const CAM_COLS: usize>(
    blocks: &[ObsBlocks<CAM_COLS>],
    img_obs: &[Vec<usize>],
    n_shared: usize,
    d: usize,
) -> (DMatrix<f64>, DVector<f64>) {
    let img_cols = image_block_cols(CAM_COLS);
    let ranged_obs;
    let img_obs: &[Vec<usize>] = if blocks.iter().all(|b| b.ref_cols.is_empty()) {
        img_obs
    } else {
        let mut out = img_obs.to_vec();
        for (k, b) in blocks.iter().enumerate() {
            for &(slot, _) in &b.ref_cols {
                debug_assert!(slot >= n_shared, "a reference column in the lens head");
                out[(slot - n_shared) / img_cols].push(k);
            }
        }
        for list in &mut out {
            list.sort_unstable();
            list.dedup();
        }
        ranged_obs = out;
        &ranged_obs
    };
    let mut h = DMatrix::<f64>::zeros(d, d);
    let mut g = DVector::<f64>::zeros(d);
    let (lens_cols, image_cols) = h.as_mut_slice().split_at_mut(n_shared * d);
    let (lens_g, image_g) = g.as_mut_slice().split_at_mut(n_shared);
    rayon::join(
        || accumulate_columns(blocks, 0, d, lens_cols, lens_g, 0..blocks.len()),
        || {
            image_cols
                .par_chunks_mut(img_cols * d)
                .zip(image_g.par_chunks_mut(img_cols))
                .zip(img_obs.par_iter())
                .enumerate()
                .for_each(|(ci, ((cols, g), obs))| {
                    let lo = n_shared + img_cols * ci;
                    accumulate_columns(blocks, lo, d, cols, g, obs.iter().copied());
                })
        },
    );
    (h, g)
}

/// One task of [`camera_normal_equations`]: the columns `lo..lo + g.len()`
/// of the `d`-row `JᵀJ`, held column-major in `cols`, and the same entries of
/// `Jᵀr`, `g`, over the observations `obs`.
fn accumulate_columns<const CAM_COLS: usize>(
    blocks: &[ObsBlocks<CAM_COLS>],
    lo: usize,
    d: usize,
    cols: &mut [f64],
    g: &mut [f64],
    obs: impl Iterator<Item = usize>,
) {
    let hi = lo + g.len();
    let own = |slot: usize| (lo..hi).contains(&slot);
    let mut owned: Vec<usize> = Vec::with_capacity(CAM_COLS);
    for k in obs {
        let b = &blocks[k];
        let idx = &b.idx;
        owned.clear();
        owned.extend((0..CAM_COLS).filter(|&c| own(idx[c])));
        for (a, &ia) in idx.iter().enumerate() {
            let ja = b.cam_j.column(a);
            if own(ia) {
                g[ia - lo] += ja.dot(&b.res);
            }
            for &c in &owned {
                cols[(idx[c] - lo) * d + ia] += ja.dot(&b.cam_j.column(c));
            }
        }
        // The reference columns are extra columns of the same camera-side
        // Jacobian, so they carry the same three products: their own square,
        // their cross terms with the observing camera's block (both
        // triangles, which is what makes an observing camera that is its own
        // reference come out right), and their gradient entry.
        for &(ij, cj) in &b.ref_cols {
            if own(ij) {
                g[ij - lo] += cj.dot(&b.res);
            }
            for (a, &ia) in idx.iter().enumerate() {
                let v = cj[0] * b.cam_j[(0, a)] + cj[1] * b.cam_j[(1, a)];
                if own(ij) {
                    cols[(ij - lo) * d + ia] += v;
                }
                if own(ia) {
                    cols[(ia - lo) * d + ij] += v;
                }
            }
            for &(il, cl) in &b.ref_cols {
                if own(il) {
                    cols[(il - lo) * d + ij] += cj.dot(&cl);
                }
            }
        }
    }
}

/// Each compact image's points as [`image_points`] lists them, together with
/// the ranged points one of whose reference rows lies in that image's
/// columns: every point whose elimination writes that image's columns.
fn reached_points<const CAM_COLS: usize>(e: &PointElimination<'_, CAM_COLS>) -> Vec<Vec<usize>> {
    let img_cols = image_block_cols(CAM_COLS);
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); e.img_pts.len()];
    for (p, obs) in e.pt_obs.iter().enumerate() {
        for &a in obs {
            let refs = e.w_ref[a].iter().map(|&(slot, _)| {
                debug_assert!(slot >= e.n_shared, "a reference row in the lens head");
                (slot - e.n_shared) / img_cols
            });
            for ci in std::iter::once(e.obs_ci[a]).chain(refs) {
                if out[ci].last() != Some(&p) {
                    out[ci].push(p);
                }
            }
        }
    }
    out
}

/// Calls `f` with the reduced-system slot and the row of `W` of each row of
/// observation `a`'s point block: its camera rows in camera-block order, then
/// its reference rows.
#[inline]
fn for_each_row<const CAM_COLS: usize>(
    e: &PointElimination<'_, CAM_COLS>,
    a: usize,
    mut f: impl FnMut(usize, Vector3<f64>),
) {
    let w = &e.w_cp[a];
    for (r, &slot) in e.blocks[a].idx.iter().enumerate() {
        f(slot, Vector3::new(w[(r, 0)], w[(r, 1)], w[(r, 2)]));
    }
    if let Some(refs) = e.w_ref.get(a) {
        for &(slot, row) in refs {
            f(slot, row);
        }
    }
}

/// Subtract the points' Schur complement from the lower triangle of the
/// damped reduced system: `S −= Σ_p W_p V_p⁻¹ W_pᵀ` on and below the
/// diagonal, and `g −= Σ_p W_p V_p⁻¹ g_p`, over every point that is not held.
/// The strict upper triangle of `S` is left as it was; [`solve_reduced`]
/// reads only the lower.
///
/// `W_p` here is all of point `p`'s rows, each a reduced-system slot and a
/// row `w` of three: every row of each observation's camera block and each of
/// its reference rows. Entry `(i, j)` of the point's term is `w_i · V_p⁻¹
/// w_j`, and summed over the rows `j` that share column `c` it is `w_i · y_c`
/// with `y_c = V_p⁻¹ Σ_j w_j`, so each point forms one `y_c` per column it
/// reaches rather than one block per pair of observations.
///
/// `S` is column-major, and the elimination splits it by columns: each
/// compact image is one task and owns its `image_block_cols(CAM_COLS)`
/// columns and their gradient entries, and one more task owns the lens head.
/// A task visits, in increasing order, the points whose rows reach its
/// columns: an image's task those the image observes and those with a
/// reference row in its columns, the lens task every point. Every entry is
/// then written by one task, in the order point, observation, row, so the
/// result is the same whatever the thread count.
///
/// Polls `progress` every [`CANCEL_POLL_POINTS`] points in each task, and
/// returns [`Cancelled`] with `S` and `g` part-way when it was cancelled; the
/// caller then discards both.
pub(super) fn eliminate_points<const CAM_COLS: usize>(
    e: &PointElimination<'_, CAM_COLS>,
    s: &mut DMatrix<f64>,
    g_red: &mut DVector<f64>,
    progress: &Progress<'_>,
) -> Result<(), Cancelled> {
    let d = s.nrows();
    let img_cols = image_block_cols(CAM_COLS);
    let n_shared = e.n_shared;
    let ranged_pts;
    let img_pts: &[Vec<usize>] = if e.w_ref.is_empty() {
        e.img_pts
    } else {
        ranged_pts = reached_points(e);
        &ranged_pts
    };
    let (lens_cols, image_cols) = s.as_mut_slice().split_at_mut(n_shared * d);
    let (lens_g, image_g) = g_red.as_mut_slice().split_at_mut(n_shared);
    let (lens, images) = rayon::join(
        || eliminate_columns(e, 0, d, lens_cols, lens_g, 0..e.pt_obs.len(), progress),
        || {
            image_cols
                .par_chunks_mut(img_cols * d)
                .zip(image_g.par_chunks_mut(img_cols))
                .zip(img_pts.par_iter())
                .enumerate()
                .try_for_each(|(ci, ((cols, g), pts))| {
                    let lo = n_shared + img_cols * ci;
                    eliminate_columns(e, lo, d, cols, g, pts.iter().copied(), progress)
                })
        },
    );
    lens.and(images)
}

/// One task of [`eliminate_points`]: the columns `lo..lo + g.len()` of the
/// `d`-row reduced system, held column-major in `cols`, and the same entries of the
/// gradient, `g`, over the points `pts`, which hold every point whose rows
/// reach those columns.
fn eliminate_columns<const CAM_COLS: usize>(
    e: &PointElimination<'_, CAM_COLS>,
    lo: usize,
    d: usize,
    cols: &mut [f64],
    g: &mut [f64],
    pts: impl Iterator<Item = usize>,
    progress: &Progress<'_>,
) -> Result<(), Cancelled> {
    let width = g.len();
    let hi = lo + width;
    // `y[c]` accumulates the rows in column `lo + c`, then holds `V_p⁻¹` of
    // their sum; `reached` lists the columns the point reaches.
    let mut y = vec![Vector3::<f64>::zeros(); width];
    let mut reached: Vec<usize> = Vec::new();
    for (n, p) in pts.enumerate() {
        if n % CANCEL_POLL_POINTS == 0 {
            progress.check_cancel()?;
        }
        // A held point is eliminated by having no block to eliminate.
        if e.cp_held[p] {
            continue;
        }
        let obs = &e.pt_obs[p];
        for &a in obs {
            for_each_row(e, a, |slot, w| {
                if (lo..hi).contains(&slot) {
                    let c = slot - lo;
                    if !reached.contains(&c) {
                        reached.push(c);
                    }
                    y[c] += w;
                }
            });
        }
        if reached.is_empty() {
            continue;
        }
        let v_inv = &e.v_inv[p];
        let y_g = v_inv * e.g_p[p];
        for &c in &reached {
            y[c] = v_inv * y[c];
        }
        for &a in obs {
            for_each_row(e, a, |slot, w| {
                // Rows above every column of the task are in the upper
                // triangle.
                if slot < lo {
                    return;
                }
                if slot < hi {
                    g[slot - lo] -= w.dot(&y_g);
                }
                for &c in &reached {
                    if slot >= lo + c {
                        cols[c * d + slot] -= w.dot(&y[c]);
                    }
                }
            });
        }
        for &c in &reached {
            y[c] = Vector3::zeros();
        }
        reached.clear();
    }
    Ok(())
}

/// Solve the damped reduced system `S δ = −g`, reading only the lower
/// triangle of `S`: by the blocked Cholesky factorization
/// [`cholesky_in_place`], and, where that finds `S` not positive definite or
/// gives a solution that is not finite, by LU on `S` with its upper triangle
/// mirrored from the lower. `Ok(None)` when LU finds `S` singular too.
///
/// Polls `progress` between the factorization's panels and before the LU,
/// and returns [`Cancelled`] when it was cancelled.
pub(super) fn solve_reduced(
    s: &DMatrix<f64>,
    g: &DVector<f64>,
    progress: &Progress<'_>,
) -> Result<Option<DVector<f64>>, Cancelled> {
    let rhs = -g;
    let mut a = s.clone();
    if cholesky_in_place(&mut a, progress)? {
        let mut x = rhs.clone();
        a.solve_lower_triangular_unchecked_mut(&mut x);
        a.tr_solve_lower_triangular_unchecked_mut(&mut x);
        if x.iter().all(|v| v.is_finite()) {
            return Ok(Some(x));
        }
    }
    progress.check_cancel()?;
    a.copy_from(s);
    a.fill_upper_triangle_with_lower_triangle();
    Ok(a.lu().solve(&rhs))
}

/// Factor the symmetric matrix whose lower triangle `a` holds as `L Lᵀ`, in
/// place: on `Ok(true)`, `a`'s lower triangle, its diagonal included, is `L`.
/// `Ok(false)` when the matrix is not positive definite, or a diagonal tile's
/// factor is not finite; `a` is then part-way. The strict upper triangle is
/// never read, and only the diagonal tiles' parts of it are written.
///
/// Right-looking and blocked in [`CHOLESKY_TILE`]-wide panels. For each
/// panel, the diagonal tile is factored serially, the rows below it are
/// solved against that factor in parallel, one row at a time, and the
/// trailing matrix takes `A₂₂ −= L₂₁ L₂₁ᵀ` in parallel, one tile column at a
/// time, each a matrix product of fixed shape. Each entry is computed by one
/// task in an order the tiling alone fixes, so the factor is the same
/// whatever the thread count.
///
/// Polls `progress` before each panel.
pub(super) fn cholesky_in_place(
    a: &mut DMatrix<f64>,
    progress: &Progress<'_>,
) -> Result<bool, Cancelled> {
    let n = a.nrows();
    let mut k = 0;
    while k < n {
        progress.check_cancel()?;
        let b = CHOLESKY_TILE.min(n - k);
        let Some(chol) = a.view((k, k), (b, b)).into_owned().cholesky() else {
            return Ok(false);
        };
        let l11 = chol.unpack();
        if !l11.iter().all(|v| v.is_finite()) {
            return Ok(false);
        }
        a.view_mut((k, k), (b, b)).copy_from(&l11);
        let m = n - k - b;
        if m == 0 {
            break;
        }
        // `L₂₁ᵀ = L₁₁⁻¹ A₂₁ᵀ`, each column of `A₂₁ᵀ` solved on its own.
        let mut l21t: DMatrix<f64> = a.view((k + b, k), (m, b)).transpose();
        l21t.as_mut_slice()
            .par_chunks_mut(b * CHOLESKY_TILE)
            .for_each(|chunk| {
                let width = chunk.len() / b;
                let mut x = DMatrixViewMut::from_slice(chunk, b, width);
                l11.solve_lower_triangular_unchecked_mut(&mut x);
            });
        let l21 = l21t.transpose();
        a.view_mut((k + b, k), (m, b)).copy_from(&l21);
        // `A₂₂ −= L₂₁ L₂₁ᵀ` on and below the diagonal, one tile column of
        // the trailing matrix per task.
        let (_, trailing) = a.as_mut_slice().split_at_mut((k + b) * n);
        trailing
            .par_chunks_mut(CHOLESKY_TILE * n)
            .enumerate()
            .for_each(|(t, chunk)| {
                let j0 = t * CHOLESKY_TILE;
                let width = chunk.len() / n;
                let mut tile = DMatrixViewMut::from_slice(chunk, n, width);
                let mut below = tile.rows_mut(k + b + j0, m - j0);
                below.gemm(-1.0, &l21.rows(j0, m - j0), &l21t.columns(j0, width), 1.0);
            });
        k += b;
    }
    Ok(true)
}
