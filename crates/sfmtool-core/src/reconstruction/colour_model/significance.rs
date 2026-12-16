// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The significance test of a camera's vignetting curve: Hotelling's
//! statistic of the curve's three channel values against their jackknife
//! covariance, and the upper tail of the `F` distribution it is referred to.
//!
//! The arithmetic is `f64`: the covariance is a sum of products of
//! differences between refits that agree to a few hundredths of a stop, and
//! its inverse divides by the smallest of its three eigenvalues.

use nalgebra::{Matrix3, Vector3};

/// What the jackknife gives of one camera's vignetting: the statistic of the
/// three channel values taken together, and each channel's standard error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CurveSignificance {
    /// `F`: Hotelling's `T²` of the values scaled to the `F` distribution
    /// with 3 and `G − 3` degrees of freedom, `G` the number of refits.
    pub f: f64,
    /// The probability that an `F` variable with those degrees of freedom is
    /// at least `f`.
    pub p: f64,
    /// Per channel, the jackknife standard error of the value.
    pub standard_errors: [f64; 3],
}

/// The significance of `values`, the three channel values of the fit on
/// every point, given `refits`, the same values in each of the `G` refits
/// that leave out one group. `refits` holds at least four entries
/// (`G − 3 ≥ 1`); the caller gives a camera in fewer groups its outcome
/// without calling this.
///
/// With `v̄` the mean of the refits' values, the jackknife covariance of the
/// values is `S = (G − 1) / G · Σ_g (v_g − v̄)(v_g − v̄)ᵀ`, and
/// `T² = vᵀ S⁻¹ v`. Taking `S` as an estimate of the values' covariance with
/// `G − 1` degrees of freedom, as the sample covariance of `G` independent
/// normal draws is, `F = (G − 3) / (3 (G − 1)) · T²` has the `F`
/// distribution with 3 and `G − 3` degrees of freedom when the true values
/// are zero (Hotelling).
///
/// `S` is inverted through its eigenvalues, each held to at least `1e-12`
/// of the largest, so a direction the refits do not vary along counts as
/// varying a millionth as much as the direction they vary along most,
/// rather than dividing by zero. Where the refits do not vary at all, `F`
/// is `0` for values that are all zero and infinite otherwise, as
/// `response_z` is for a standard error of zero.
///
/// Where a value, a refit's value or an entry of `S` is not finite, nothing
/// can be read: `F` is `NaN` and `p` is `1`, so the curve passes no bar.
pub(super) fn curve_significance(values: [f64; 3], refits: &[[f64; 3]]) -> CurveSignificance {
    let g = refits.len() as f64;
    let mean = refits
        .iter()
        .fold(Vector3::zeros(), |sum, v| sum + Vector3::from(*v))
        / g;
    let mut covariance = Matrix3::zeros();
    for refit in refits {
        let d = Vector3::from(*refit) - mean;
        covariance += d * d.transpose();
    }
    covariance *= (g - 1.0) / g;
    let standard_errors = [0, 1, 2].map(|c| covariance[(c, c)].sqrt());
    let v = Vector3::from(values);
    let finite = v.iter().all(|x| x.is_finite())
        && refits.iter().flatten().all(|x| x.is_finite())
        && covariance.iter().all(|x| x.is_finite());
    if !finite {
        return CurveSignificance {
            f: f64::NAN,
            p: 1.0,
            standard_errors,
        };
    }
    let eigen = covariance.symmetric_eigen();
    let largest = eigen.eigenvalues.iter().fold(0.0_f64, |m, &l| m.max(l));
    let t2 = if v == Vector3::zeros() {
        0.0
    } else if largest > 0.0 {
        let floor = 1e-12 * largest;
        (0..3)
            .map(|k| {
                let along = eigen.eigenvectors.column(k).dot(&v);
                along * along / eigen.eigenvalues[k].max(floor)
            })
            .sum()
    } else {
        f64::INFINITY
    };
    let denominator = refits.len().saturating_sub(3) as u32;
    let f = (g - 3.0) / (3.0 * (g - 1.0)) * t2;
    CurveSignificance {
        f,
        p: f_upper_tail(f, 3, denominator),
        standard_errors,
    }
}

/// The probability that a variable with the `F` distribution of `d1` and
/// `d2` degrees of freedom, each at least 1, is at least `f`: `1` for an `f`
/// of zero or less or `NaN`, and `0` for an infinite one.
///
/// It is `I_x(d2 / 2, d1 / 2)` at `x = d2 / (d2 + d1 f)`, with `I` the
/// regularized incomplete beta function.
pub(super) fn f_upper_tail(f: f64, d1: u32, d2: u32) -> f64 {
    if f.is_nan() || f <= 0.0 {
        return 1.0;
    }
    if f == f64::INFINITY {
        return 0.0;
    }
    let (d1, d2) = (d1.max(1), d2.max(1));
    let x = f64::from(d2) / (f64::from(d2) + f64::from(d1) * f);
    regularized_incomplete_beta(d2, d1, x)
}

/// `ln Γ(twice / 2)` for a whole `twice` of 1 or more, by the recurrence
/// `Γ(x + 1) = x Γ(x)` from `Γ(1) = 1` or `Γ(1/2) = √π`.
fn ln_gamma_of_half(twice: u32) -> f64 {
    let even = twice.is_multiple_of(2);
    let mut x = if even { 1.0 } else { 0.5 };
    let mut ln = if even {
        0.0
    } else {
        0.5 * std::f64::consts::PI.ln()
    };
    while 2.0 * x < f64::from(twice) {
        ln += x.ln();
        x += 1.0;
    }
    ln
}

/// `I_x(a, b)`, the regularized incomplete beta function, for
/// `a = twice_a / 2` and `b = twice_b / 2` and `x` in `[0, 1]`, by the
/// continued fraction of the function or of its complement, whichever
/// converges faster at `x`.
fn regularized_incomplete_beta(twice_a: u32, twice_b: u32, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let (a, b) = (0.5 * f64::from(twice_a), 0.5 * f64::from(twice_b));
    let ln_front =
        ln_gamma_of_half(twice_a + twice_b) - ln_gamma_of_half(twice_a) - ln_gamma_of_half(twice_b)
            + a * x.ln()
            + b * (1.0 - x).ln();
    let front = ln_front.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_continued_fraction(a, b, x) / a
    } else {
        1.0 - front * beta_continued_fraction(b, a, 1.0 - x) / b
    }
}

/// The continued fraction of the incomplete beta function, by Lentz's
/// method: it converges to `f64` precision within a few tens of terms for
/// `x < (a + 1) / (a + b + 2)`.
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let hold = |v: f64| if v.abs() < TINY { TINY } else { v };
    let mut c = 1.0;
    let mut d = 1.0 / hold(1.0 - (a + b) * x / (a + 1.0));
    let mut h = d;
    for m in 1..=300 {
        let m = f64::from(m);
        let even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        d = 1.0 / hold(1.0 + even * d);
        c = hold(1.0 + even / c);
        h *= d * c;
        let odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        d = 1.0 / hold(1.0 + odd * d);
        c = hold(1.0 + odd / c);
        let step = d * c;
        h *= step;
        if (step - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}
