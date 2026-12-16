// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Scalar primitives that must compute the same number everywhere: the
//! crate's one median, its one quantile, and the one RNG step behind its
//! deterministic sampling.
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
//! Every median and quantile orders by [`f64::total_cmp`] and gives `NaN` for
//! empty input; the even-count median and the quantile's interpolation are
//! `numpy`'s. `specs/core/numeric.md` gives the exact numbers each function
//! computes, which one to call, the `splitmix64` sequence and the tests that
//! keep the workspace to this one median and quantile.
//! `specs/STANDARDS.md` § "Medians and quantiles come from one module" says
//! why there is only one; the scans in `numeric/tests.rs` fail on a second
//! copy, so add a caller, not a copy.

/// Length at or above which [`median_in_place`] uses quickselect rather than
/// a full sort. Both give the same result at every length; this is where
/// quickselect becomes the faster one. `specs/core/numeric.md` §
/// "Implementation notes" gives the measurements.
const SELECT_MIN_LEN: usize = 32;

/// Median of `values`, reordering it in place; `NaN` when empty.
///
/// Even counts average the two middle values. Ordering is
/// [`f64::total_cmp`] (`specs/core/numeric.md` § "Ordering and NaN"), so NaN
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
pub fn median_in_place(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let n = values.len();
    // The same index for odd `n`, which is how one expression covers both the
    // odd-count middle and the even-count average.
    let (lo_idx, hi_idx) = ((n - 1) / 2, n / 2);

    if n < SELECT_MIN_LEN {
        values.sort_unstable_by(f64::total_cmp);
        return 0.5 * (values[lo_idx] + values[hi_idx]);
    }

    // Quickselect places the `hi_idx`-th order statistic and partitions around
    // it; `total_cmp` is a total order, so that statistic — and therefore the
    // median — is the same value a full sort would have selected.
    let (below, at_hi, _) = values.select_nth_unstable_by(hi_idx, f64::total_cmp);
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
        .max_by(f64::total_cmp)
        .expect("even length ≥ SELECT_MIN_LEN leaves a non-empty low partition");
    0.5 * (lo + hi)
}

/// Median of `values`, copying to sort; `NaN` when empty.
///
/// The borrowing counterpart to [`median_in_place`], for callers holding a
/// shared slice they cannot disturb. Identical semantics otherwise.
pub fn median(values: &[f64]) -> f64 {
    let mut scratch = values.to_vec();
    median_in_place(&mut scratch)
}

/// For each of `values`, the median of the others: `out[k]` is the median of
/// `values` with element `k` left out, and `NaN` for a single value, whose
/// others are empty.
///
/// Each result is the number [`median`] gives for the slice without that
/// element, by the same rule: ordering is [`f64::total_cmp`] and an even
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
pub fn leave_one_out_medians(values: &[f64], order: &mut Vec<usize>, out: &mut [f64]) {
    let n = values.len();
    order.clear();
    order.extend(0..n);
    order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]));
    // The others number `m = n - 1`.
    let Some(m) = n.checked_sub(1).filter(|&m| m > 0) else {
        out.iter_mut().take(n).for_each(|o| *o = f64::NAN);
        return;
    };
    // The two middle ranks among the others, as `median_in_place` takes them.
    let (lo_rank, hi_rank) = ((m - 1) / 2, m / 2);
    // The value at rank `r` of the others when the element at rank `k` of
    // the whole is left out: the ranks at and past `k` move up by one.
    let at = |r: usize, k: usize| values[order[if r < k { r } else { r + 1 }]];
    for (k, &index) in order.iter().enumerate() {
        if let Some(o) = out.get_mut(index) {
            *o = 0.5 * (at(lo_rank, k) + at(hi_rank, k));
        }
    }
}

/// Linearly interpolated `q`-quantile of an ascending slice; `NaN` when empty.
///
/// `q` is in `[0, 1]`. This is `numpy.quantile`'s default (`linear`) method,
/// computed with numpy's own interpolation arithmetic (`_lerp`), so whenever
/// the two order statistics `a` and `b` differ by a finite amount the result
/// is numpy's bit for bit. Where `b − a` is not finite the result is decided
/// directly rather than taken from `∞ − ∞`: at `t = 0` it is `a`; otherwise,
/// between a finite value and an infinity it is the infinity, and `−∞`
/// against `+∞`, or a NaN at either rank, gives NaN. Two finite values whose
/// difference overflows give a finite result. `specs/core/numeric.md` §
/// "The quantile" gives the arithmetic and every infinite case.
pub fn quantile_of_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let position = q * (n - 1) as f64;
    let low = (position.floor() as usize).min(n - 1);
    let high = (low + 1).min(n - 1);
    let t = position - low as f64;
    interpolate_order_statistics(sorted[low], sorted[high], t)
}

/// The value the share `t` of the way from the order statistic `a` to the
/// next one, `b`, by the arithmetic [`quantile_of_sorted`] documents.
fn interpolate_order_statistics(a: f64, b: f64, t: f64) -> f64 {
    let gap = b - a;
    if gap.is_finite() {
        if t >= 0.5 {
            b - gap * (1.0 - t)
        } else {
            a + gap * t
        }
    } else if a.is_finite() && b.is_finite() {
        // `b − a` overflowed. `a` and `b` then have opposite signs, so the
        // weighted sum cannot overflow.
        a * (1.0 - t) + b * t
    } else if t == 0.0 || a == b || b.is_finite() {
        // The rank itself, two equal infinities, or `−∞` below a finite `b`.
        a
    } else if a.is_finite() {
        // `+∞` above a finite `a`, with `t > 0`.
        b
    } else {
        // `−∞` below `+∞`, or a NaN.
        f64::NAN
    }
}

/// [`quantile_of_sorted`] of `values`, sorting it in place with
/// [`f64::total_cmp`]; `NaN` when empty.
///
/// `values` is left sorted.
pub fn quantile_in_place(values: &mut [f64], q: f64) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    quantile_of_sorted(values, q)
}

/// [`quantile_of_sorted`] of `values`, copying to sort; `NaN` when empty.
///
/// The borrowing counterpart to [`quantile_in_place`], for callers holding a
/// shared slice they cannot disturb.
pub fn quantile(values: &[f64], q: f64) -> f64 {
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
