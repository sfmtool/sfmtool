// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! How much a render's texture says about where it lies: the structure
//! tensor of the image gradients, which a shift read over a window is
//! measured along, kept where it is significant against the image's noise.
//!
//! - A render's **structure tensor** at a sample, `T = Σ ∇I ∇Iᵀ`, is summed
//!   over a square window centred on it ([`structure_tensors`]).
//! - Each tensor keeps only what is significant against noise: a threshold
//!   is subtracted from both eigenvalues, and an eigenvalue below zero is set
//!   to zero ([`significant`]). The noise's own level is
//!   [`immerkaer_sigma`]'s.
//! - A floor on a shift's precision bounds the information it is given
//!   ([`floored`]).
//!
//! The grey values, gradients and tensors are `f32`, as the crops are: a box
//! sum's products are summed in a row and then across rows, so its error is
//! bounded by about `(rows + columns) · 2⁻²⁴` of its terms' sum, far below
//! the precision of a shift's information. The information itself is `f64`,
//! since it feeds the cells' heights and the tilt fit, whose normal
//! equations run in `f64`.

use crate::features::optical_flow::GrayImage;

/// A 2×2 symmetric matrix `[[xx, xy], [xy, yy]]` as `[xx, xy, yy]`.
pub(super) type Sym2 = [f64; 3];

/// Per sample of `image`, the structure tensor summed over the
/// `window × window` square centred on it (`[xx, xy, yy]`), clipped at the
/// image's edges. The gradient is the central difference, and zero where
/// either neighbour is off the image or not `valid`, so the photograph's edge
/// adds no false structure.
pub(super) fn structure_tensors(image: &GrayImage, valid: &[bool], window: usize) -> Vec<[f32; 3]> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let data = image.data();
    let ok = |c: usize, r: usize| valid[r * w + c];
    let mut products = vec![[0.0f32; 3]; w * h];
    for r in 0..h {
        for c in 0..w {
            let gx = if c > 0 && c + 1 < w && ok(c - 1, r) && ok(c + 1, r) {
                0.5 * (data[r * w + c + 1] - data[r * w + c - 1])
            } else {
                0.0
            };
            let gy = if r > 0 && r + 1 < h && ok(c, r - 1) && ok(c, r + 1) {
                0.5 * (data[(r + 1) * w + c] - data[(r - 1) * w + c])
            } else {
                0.0
            };
            products[r * w + c] = [gx * gx, gx * gy, gy * gy];
        }
    }
    box_sum(&products, w, h, window)
}

/// The sum of `values` over the `window × window` square centred on each
/// sample (offsets `−⌊window/2⌋ ..< window − ⌊window/2⌋`), clipped at the
/// edges: along each row, then along each column.
fn box_sum(values: &[[f32; 3]], w: usize, h: usize, window: usize) -> Vec<[f32; 3]> {
    let before = window / 2;
    let after = window - before;
    let span = |i: usize, n: usize| (i.saturating_sub(before), (i + after).min(n));
    let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    let mut rows = vec![[0.0f32; 3]; w * h];
    for r in 0..h {
        for c in 0..w {
            let (lo, hi) = span(c, w);
            rows[r * w + c] = values[r * w + lo..r * w + hi]
                .iter()
                .fold([0.0; 3], |s, &v| add(s, v));
        }
    }
    let mut out = vec![[0.0f32; 3]; w * h];
    for r in 0..h {
        let (lo, hi) = span(r, h);
        for c in 0..w {
            out[r * w + c] = (lo..hi).fold([0.0; 3], |s, k| add(s, rows[k * w + c]));
        }
    }
    out
}

/// The eigenvalues of the symmetric `t`, larger first, and the unit
/// eigenvector of the larger.
pub(super) fn eigen(t: Sym2) -> ([f64; 2], [f64; 2]) {
    let [xx, xy, yy] = t;
    let mean = 0.5 * (xx + yy);
    let half = 0.5 * (xx - yy);
    let root = half.hypot(xy);
    let (l1, l2) = (mean + root, mean - root);
    // Of the two equivalent forms of the eigenvector, the one that adds two
    // terms of the same sign, so neither subtracts nearly equal numbers.
    let v = if half >= 0.0 {
        [half + root, xy]
    } else {
        [xy, root - half]
    };
    let norm = v[0].hypot(v[1]);
    let v = if norm > 0.0 {
        [v[0] / norm, v[1] / norm]
    } else {
        [1.0, 0.0]
    };
    ([l1, l2], v)
}

/// `t` with each eigenvalue `λ` replaced by `f(λ)`.
fn map_eigen(t: Sym2, f: impl Fn(f64) -> f64) -> Sym2 {
    let ([l1, l2], [a, b]) = eigen(t);
    let (m1, m2) = (f(l1), f(l2));
    // m2·I + (m1 − m2)·e₁e₁ᵀ.
    let d = m1 - m2;
    [m2 + d * a * a, d * a * b, m2 + d * b * b]
}

/// The tensor `t` with `threshold` subtracted from both eigenvalues and an
/// eigenvalue below zero set to zero: what is significant against noise.
pub(super) fn significant(t: Sym2, threshold: f64) -> Sym2 {
    map_eigen(t, |l| (l - threshold).max(0.0))
}

/// `information` with each eigenvalue `λ` replaced by `λ / (1 + f² λ)`, so
/// that the covariance it stands for grows by `f²` along every direction:
/// `floor` is the least standard deviation a shift is given, in samples. A
/// floor of zero changes nothing.
pub(super) fn floored(information: Sym2, floor: f64) -> Sym2 {
    let f2 = floor * floor;
    map_eigen(information, |l| {
        let l = l.max(0.0);
        l / (1.0 + f2 * l)
    })
}

/// The standard deviation of the white noise in `image`, by Immerkaer's
/// estimator: the mean absolute response to the Laplacian difference kernel
/// `[[1, -2, 1], [-2, 4, -2], [1, -2, 1]]`, times `√(π/2) / 6`, over the
/// samples whose whole three-by-three neighbourhood is `valid`. The kernel
/// cancels any plane and most smooth texture, so what it sees is the noise.
/// `None` with fewer than 50 such samples.
///
/// (J. Immerkaer, "Fast Noise Variance Estimation", CVIU 64(2), 1996.)
///
/// In `f32`, each row summed and then the row sums: the grey values are in
/// `[0, 1]` and the estimate only scales the noise bars, which need two
/// significant digits, while the blocked sum's error is about
/// `(rows + columns) · 2⁻²⁴` of the total, under `10⁻⁴` for the largest
/// crop the step renders.
pub(super) fn immerkaer_sigma(image: &GrayImage, valid: &[bool]) -> Option<f64> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let data = image.data();
    let (mut sum, mut count) = (0.0f32, 0usize);
    for r in 1..h.saturating_sub(1) {
        let mut row = 0.0f32;
        for c in 1..w.saturating_sub(1) {
            let ok = (r - 1..=r + 1).all(|y| (c - 1..=c + 1).all(|x| valid[y * w + x]));
            if !ok {
                continue;
            }
            let at = |y: usize, x: usize| data[y * w + x];
            let corners = at(r - 1, c - 1) + at(r - 1, c + 1) + at(r + 1, c - 1) + at(r + 1, c + 1);
            let edges = at(r - 1, c) + at(r + 1, c) + at(r, c - 1) + at(r, c + 1);
            row += (corners - 2.0 * edges + 4.0 * at(r, c)).abs();
            count += 1;
        }
        sum += row;
    }
    (count >= 50)
        .then(|| (std::f64::consts::FRAC_PI_2).sqrt() * f64::from(sum) / count as f64 / 6.0)
}

#[cfg(test)]
mod tests;
