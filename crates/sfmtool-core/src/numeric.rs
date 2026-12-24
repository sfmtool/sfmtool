// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Scalar primitives that must compute the same number everywhere: the
//! crate's one median, its one quantile, the variance of a median of normal
//! values, and the one RNG step behind its deterministic sampling.
//!
//! Crate-level rather than filed under one group because the callers are not
//! related: the growth and pose-verification kernels ([`crate::geometry`]),
//! the adjacency and census passes ([`crate::analysis`]), the two patch IRLS
//! loops ([`crate::patch`]) and the covisibility sampler
//! ([`crate::features`]) all want the same number. The median and quantile
//! entry points are `pub` so that the bindings in `sfmtool-py` and the viewer
//! in `sfm-explorer` reach this implementation rather than spelling their own
//! beside it.
//!
//! The median and quantile functions are generic over [`Float`], which is
//! `f32` and `f64`: each computes in the type of its values and returns that
//! type, so `f32` data is not widened to take its median. The quantile of a
//! population given as counts of whole numbers is `f64`. Every median and
//! quantile orders by the type's `total_cmp` and gives `NaN` for empty input;
//! the even-count median and the quantile's interpolation are `numpy`'s.
//! `specs/core/numeric.md` gives the exact numbers each function computes,
//! which one to call, the `splitmix64` sequence and the tests that keep the
//! workspace to this one median and quantile.
//! `specs/STANDARDS.md` § "Medians and quantiles come from one module" says
//! why there is only one; the scans in `numeric/tests.rs` fail on a second
//! copy, so add a caller, not a copy.

/// Length at or above which [`median_in_place`] uses quickselect rather than
/// a full sort. Both give the same result at every length; this is where
/// quickselect becomes the faster one. `specs/core/numeric.md` §
/// "Implementation notes" gives the measurements.
const SELECT_MIN_LEN: usize = 32;

/// The value types the median and quantile functions take: `f32` and `f64`.
///
/// Sealed: the functions need the type's `total_cmp`, its NaN and its
/// arithmetic, which the two primitive float types have and no other type is
/// promised to. Each function computes in the type it is given, as
/// `numpy.median` and `numpy.quantile` compute in their array's dtype.
pub trait Float: sealed::FloatOps {}
impl<T: sealed::FloatOps> Float for T {}

mod sealed {
    use std::cmp::Ordering;
    use std::ops::{Add, Mul, Sub};

    /// What the median and quantile functions use of their value type.
    pub trait FloatOps:
        Copy + PartialEq + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
    {
        /// The quiet NaN an empty population gives.
        const NAN: Self;
        /// `0.5`, the weight of each middle value in an even-count median.
        const HALF: Self;

        /// The type's IEEE 754 total order.
        fn total_cmp(&self, other: &Self) -> Ordering;

        /// Neither infinite nor NaN.
        fn is_finite(self) -> bool;

        /// `value` rounded to the nearest value of the type.
        fn from_f64(value: f64) -> Self;
    }

    impl FloatOps for f32 {
        const NAN: Self = f32::NAN;
        const HALF: Self = 0.5;

        #[inline]
        fn total_cmp(&self, other: &Self) -> Ordering {
            f32::total_cmp(self, other)
        }

        #[inline]
        fn is_finite(self) -> bool {
            f32::is_finite(self)
        }

        #[inline]
        fn from_f64(value: f64) -> Self {
            value as f32
        }
    }

    impl FloatOps for f64 {
        const NAN: Self = f64::NAN;
        const HALF: Self = 0.5;

        #[inline]
        fn total_cmp(&self, other: &Self) -> Ordering {
            f64::total_cmp(self, other)
        }

        #[inline]
        fn is_finite(self) -> bool {
            f64::is_finite(self)
        }

        #[inline]
        fn from_f64(value: f64) -> Self {
            value
        }
    }
}

/// Median of `values`, reordering it in place; `NaN` when empty.
///
/// Even counts average the two middle values, as `0.5 · (lo + hi)` in `T`.
/// Ordering is the type's `total_cmp`, such as [`f64::total_cmp`]
/// (`specs/core/numeric.md` § "Ordering and NaN"), so NaN
/// sorts above every finite value and a NaN result means either that NaN
/// reached the middle of the population or that `−∞` and `+∞` are the two
/// middle values.
///
/// Prefer this over [`median`] wherever the caller already owns a scratch
/// buffer; the IRLS loops reuse one across iterations.
///
/// `values` is left permuted — **sorted** on the short path and merely
/// **partitioned around the median** on the long one. No caller relies on the
/// order afterwards; they either overwrite the buffer or drop it. Do not add
/// one that does.
pub fn median_in_place<T: Float>(values: &mut [T]) -> T {
    if values.is_empty() {
        return T::NAN;
    }
    let n = values.len();
    // The same index for odd `n`, which is how one expression covers both the
    // odd-count middle and the even-count average.
    let (lo_idx, hi_idx) = ((n - 1) / 2, n / 2);

    if n < SELECT_MIN_LEN {
        values.sort_unstable_by(T::total_cmp);
        return T::HALF * (values[lo_idx] + values[hi_idx]);
    }

    // Quickselect places the `hi_idx`-th order statistic and partitions around
    // it; `total_cmp` is a total order, so that statistic — and therefore the
    // median — is the same value a full sort would have selected.
    let (below, at_hi, _) = values.select_nth_unstable_by(hi_idx, T::total_cmp);
    let hi = *at_hi;
    if lo_idx == hi_idx {
        return hi;
    }
    // Even count: `below` holds every value at or under `hi`, so its maximum is
    // the lower of the two middles. `max_by(total_cmp)` rather than `f64::max`,
    // which skips NaN and would silently pick the wrong element.
    let lo = below
        .iter()
        .copied()
        .max_by(T::total_cmp)
        .expect("even length ≥ SELECT_MIN_LEN leaves a non-empty low partition");
    T::HALF * (lo + hi)
}

/// Median of `values`, copying to sort; `NaN` when empty.
///
/// The borrowing counterpart to [`median_in_place`], for callers holding a
/// shared slice they cannot disturb. Identical semantics otherwise.
pub fn median<T: Float>(values: &[T]) -> T {
    let mut scratch = values.to_vec();
    median_in_place(&mut scratch)
}

/// For each of `values`, the median of the others: `out[k]` is the median of
/// `values` with element `k` left out, and `NaN` for a single value, whose
/// others are empty.
///
/// Each result is the number [`median`] gives for the slice without that
/// element, by the same rule: ordering is the type's `total_cmp` and an even
/// count averages the two middle values as `0.5 · (lo + hi)`. The values are
/// sorted once, into `order` (their indexes, ascending by value), and each
/// leave-one-out median is read from the sorted order, so `n` values cost one
/// sort of `n` rather than `n` sorts of `n − 1`. The colour calibration reads
/// one per texel, channel and view of a point
/// (`specs/core/reconstruction/colour-model.md`).
///
/// `order` is scratch the caller can reuse; its contents on entry are
/// ignored. `out` is as long as `values`; where it is shorter, only the
/// results it has room for are written, and nothing panics.
pub fn leave_one_out_medians<T: Float>(values: &[T], order: &mut Vec<usize>, out: &mut [T]) {
    let n = values.len();
    order.clear();
    order.extend(0..n);
    order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]));
    // The others number `m = n - 1`.
    let Some(m) = n.checked_sub(1).filter(|&m| m > 0) else {
        out.iter_mut().take(n).for_each(|o| *o = T::NAN);
        return;
    };
    // The two middle ranks among the others, as `median_in_place` takes them.
    let (lo_rank, hi_rank) = ((m - 1) / 2, m / 2);
    // The value at rank `r` of the others when the element at rank `k` of
    // the whole is left out: the ranks at and past `k` move up by one.
    let at = |r: usize, k: usize| values[order[if r < k { r } else { r + 1 }]];
    for (k, &index) in order.iter().enumerate() {
        if let Some(o) = out.get_mut(index) {
            *o = T::HALF * (at(lo_rank, k) + at(hi_rank, k));
        }
    }
}

/// Linearly interpolated `q`-quantile of an ascending slice; `NaN` when empty.
///
/// `q` is in `[0, 1]`. This is `numpy.quantile`'s default (`linear`) method,
/// computed with numpy's own interpolation arithmetic (`_lerp`): the position
/// `q · (n − 1)`, its fraction `t` and the weights `t` and `1 − t` in `f64`,
/// then the weights rounded to `T` and the interpolation in `T`, as numpy
/// does for a `float32` array and a scalar `q`. So whenever
/// the two order statistics `a` and `b` differ by a finite amount the result
/// is numpy's bit for bit. Where `b − a` is not finite the result is decided
/// directly rather than taken from `∞ − ∞`: at `t = 0` it is `a`; otherwise,
/// between a finite value and an infinity it is the infinity, and `−∞`
/// against `+∞`, or a NaN at either rank, gives NaN. Two finite values whose
/// difference overflows give a finite result. `specs/core/numeric.md` §
/// "The quantile" gives the arithmetic and every infinite case.
pub fn quantile_of_sorted<T: Float>(sorted: &[T], q: f64) -> T {
    let n = sorted.len();
    if n == 0 {
        return T::NAN;
    }
    let position = q * (n - 1) as f64;
    let low = (position.floor() as usize).min(n - 1);
    let high = (low + 1).min(n - 1);
    let t = position - low as f64;
    interpolate_order_statistics(sorted[low], sorted[high], t)
}

/// The value the share `t` of the way from the order statistic `a` to the
/// next one, `b`, by the arithmetic [`quantile_of_sorted`] documents: the
/// weights `t` and `1 − t` taken in `f64` and rounded to `T`, the branch
/// chosen on the `f64` fraction, and the interpolation done in `T`, as numpy
/// does for a scalar `q`.
fn interpolate_order_statistics<T: Float>(a: T, b: T, t: f64) -> T {
    let (w_high, w_low) = (T::from_f64(t), T::from_f64(1.0 - t));
    let gap = b - a;
    if gap.is_finite() {
        if t >= 0.5 {
            b - gap * w_low
        } else {
            a + gap * w_high
        }
    } else if a.is_finite() && b.is_finite() {
        // `b − a` overflowed. `a` and `b` then have opposite signs, so the
        // weighted sum cannot overflow.
        a * w_low + b * w_high
    } else if t == 0.0 || a == b || b.is_finite() {
        // The rank itself, two equal infinities, or `−∞` below a finite `b`.
        a
    } else if a.is_finite() {
        // `+∞` above a finite `a`, with `t > 0`.
        b
    } else {
        // `−∞` below `+∞`, or a NaN.
        T::NAN
    }
}

/// [`quantile_of_sorted`] of `values`, sorting it in place with the type's
/// `total_cmp`; `NaN` when empty.
///
/// `values` is left sorted.
pub fn quantile_in_place<T: Float>(values: &mut [T], q: f64) -> T {
    values.sort_unstable_by(T::total_cmp);
    quantile_of_sorted(values, q)
}

/// [`quantile_of_sorted`] of `values`, copying to sort; `NaN` when empty.
///
/// The borrowing counterpart to [`quantile_in_place`], for callers holding a
/// shared slice they cannot disturb.
pub fn quantile<T: Float>(values: &[T], q: f64) -> T {
    let mut scratch = values.to_vec();
    quantile_in_place(&mut scratch, q)
}

/// [`quantile_of_sorted`] of a population given as counts: `counts[v]` is
/// how many times the whole number `v` occurs. `NaN` when every count is
/// zero.
///
/// It is the number [`quantile_in_place`] gives for the values written out,
/// to the last bit, without writing them out: the colour calibration takes
/// a quantile of the 8-bit values of every texel it uses, which number in
/// the tens of millions (`specs/core/reconstruction/colour-model.md`).
///
/// Not generic over [`Float`]: the order statistics are whole numbers, held
/// exactly in `f64`, and the result is the `f64` that `numpy.quantile`
/// gives for an integer array.
pub fn quantile_of_counts(counts: &[u64], q: f64) -> f64 {
    let n: u64 = counts.iter().sum();
    if n == 0 {
        return f64::NAN;
    }
    let position = q * (n - 1) as f64;
    let low = (position.floor() as u64).min(n - 1);
    let high = (low + 1).min(n - 1);
    let t = position - low as f64;
    // The value at a rank: the first whose counts reach past it.
    let at = |rank: u64| {
        let mut passed = 0;
        for (value, &count) in counts.iter().enumerate() {
            passed += count;
            if passed > rank {
                return value as f64;
            }
        }
        f64::NAN
    };
    interpolate_order_statistics(at(low), at(high), t)
}

/// The variance of the median of `m` independent normal values over the
/// variance of one, for `m` from 1 to 32, the median of an even count being
/// the mean of the two middle values. Each was read by numerical integration
/// over the density of the middle order statistics, the two middle ones
/// jointly for an even count. The value for three is `1 − √3/π`.
const MEDIAN_VARIANCES: [f32; 32] = [
    1.0, 0.5, 0.448_671, 0.298_200, 0.286_834, 0.214_743, 0.210_447, 0.168_182, 0.166_101,
    0.138_328, 0.137_162, 0.117_518, 0.116_799, 0.102_170, 0.101_695, 0.090_378, 0.090_047,
    0.081_032, 0.080_791, 0.073_441, 0.073_260, 0.067_152, 0.067_012, 0.061_857, 0.061_746,
    0.057_337, 0.057_247, 0.053_434, 0.053_359, 0.050_028, 0.049_966, 0.047_031,
];

/// The variance of the median of `m` independent normal values over the
/// variance of one: [`MEDIAN_VARIANCES`] up to 32, and past it
/// `(π/2 − c/m)/m`, with `c` 0.677 for an odd count and 2.12 for an even
/// one, which the integrated values from 33 to 64 fit to within 0.03% of the
/// variance. An even count's `m` times its variance is the smaller, its
/// median being the mean of two values rather than one; both tend to `π/2`.
/// `m = 0` is taken as 1.
pub(crate) fn median_variance(m: usize) -> f32 {
    match m {
        0 => 1.0,
        m if m <= MEDIAN_VARIANCES.len() => MEDIAN_VARIANCES[m - 1],
        m => {
            let c = if m % 2 == 1 { 0.677 } else { 2.12 };
            let m = m as f32;
            (std::f32::consts::FRAC_PI_2 - c / m) / m
        }
    }
}

/// SplitMix64 step: advance `state` and return the mixed output.
///
/// The deterministic RANSAC samplers seed one of these per kernel, so the exact
/// bit mixing is part of every sampling-dependent result. Crate-level for the
/// same reason the median is: the geometry kernels' minimal samples, the
/// covisibility sampler and the patch cluster-consistency draws are unrelated
/// callers that must nonetheless step the same generator.
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests;
