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
//!
//! ## Why the median is centralized
//!
//! There were six `median` implementations here with **three incompatible NaN
//! policies**, and they agreed only on clean data:
//!
//! - three sorted with [`f64::total_cmp`] (a total order, NaN last),
//! - two with `partial_cmp().unwrap_or(Ordering::Equal)`, which is not a valid
//!   total order when a NaN is present — the sort is then free to produce any
//!   permutation, so the result was unspecified rather than merely surprising,
//! - one with `partial_cmp().unwrap()`, which **panicked** on a NaN input.
//!
//! Their empty-slice behaviour disagreed too: `0.0`, `None`, `NaN`, and one
//! that only `debug_assert!`ed and so indexed out of bounds in release.
//!
//! Three of the six were reachable from the same photometric pipeline, which
//! is what made the divergence worth removing: the same residual population
//! could be summarized three different ways depending on which module got to
//! it, and none of the differences would fail to compile.
//!
//! ## The rule
//!
//! One rule, applied everywhere, chosen to match what the callers already do
//! with the answer:
//!
//! - **Ordering is [`f64::total_cmp`]** — a genuine total order, so the sort is
//!   deterministic whatever the input contains and no comparison can panic.
//!   NaN sorts above every finite value (and `−NaN` below every finite value),
//!   so a NaN median means either that NaN reached the *middle* of the
//!   population, not merely that one was present, or that `−∞` and `+∞` are
//!   the two middle values it averages. A minority of NaNs therefore leaves
//!   the median finite, which is the robustness a median is chosen for.
//! - **Empty input yields NaN.** Every caller in the crate already tests the
//!   result with `is_finite()` / `is_nan()` and has a defined path for "no
//!   answer" — the surfel-normals IRLS substitutes its sigma floor
//!   (`specs/core/analysis/adjacency-surfel-normals.md` documents this: "the floor also
//!   replaces a non-finite median"), the keypoint localizer drops its
//!   relative-ZNCC bar to `−∞`, and the pair vetter rejects the pair. NaN
//!   routes an empty population into those same paths instead of inventing a
//!   number for it.
//! - **Even counts average the two middle values** (numpy convention), which
//!   all six already did. This is `numpy.median`'s rule, so a binding that
//!   used to compute its own "numpy median" gets the same answers from
//!   [`median_in_place`] — with the NaN and empty cases defined instead of
//!   panicking.
//!
//! There is one median in this workspace and it is here. `numeric/tests.rs`
//! enforces that mechanically: it scans the crates for `fn …median…`
//! definitions and fails on any that is not in its allowlist of the few that
//! are genuinely a different operation, and it scans their lines for the
//! inline shapes of one (a `select_nth_unstable` call, an index at `n / 2`).
//! Add a caller, not a copy.
//!
//! ## The quantile
//!
//! The same holds for quantiles. [`quantile_of_sorted`], [`quantile_in_place`]
//! and [`quantile`] follow the median's rules — [`f64::total_cmp`] ordering
//! and `NaN` for empty input — and interpolate linearly between order
//! statistics with numpy's own arithmetic, so a trim threshold computed here
//! matches the numpy prototype it was ported from bit for bit. They replaced
//! five private copies, which with the earlier shared one used three
//! different arithmetic forms; one of them sorted with
//! `partial_cmp().unwrap_or(Ordering::Equal)` and returned `0.0` for an empty
//! slice. The same scan in `numeric/tests.rs`
//! covers `fn …quantile…` and `fn …percentile…`.

/// Length at or above which quickselect beats a full sort.
///
/// Both are correct at every length; this is purely where the constant factors
/// cross. Measured on this workload (random `f64`, warm cache), full sort wins
/// below ~16 and quickselect wins from ~32 — 2.1× at 32, 2.6× at 128, 4.3× at
/// 512, 10× at 65536 — so the threshold sits at the top of the ambiguous band.
/// It matters because the callers straddle it: the photometric IRLS loops take
/// a median per patch per iteration over a handful of views (the hot, small
/// case), while the census, adjacency and growth medians scale with the
/// reconstruction (the large, asymptotic case).
const SELECT_MIN_LEN: usize = 32;

/// Median of `values`, reordering it in place; `NaN` when empty.
///
/// Even counts average the two middle values. See the [module docs](self) for
/// the NaN rule — briefly: ordering is [`f64::total_cmp`], so NaN sorts above
/// every finite value and a NaN result means either that NaN reached the
/// middle of the population or that `−∞` and `+∞` are the two middle values.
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
/// computed with numpy's own interpolation arithmetic (`_lerp`): from the lower
/// order statistic `a` when the fraction `t` is under one half, `a + (b − a)·t`,
/// and from the upper one `b` otherwise, `b − (b − a)·(1 − t)`. Both forms give
/// the same real number, but they round differently, and the second is the
/// one that returns `b` exactly at `t = 1`. Matching numpy to the last bit
/// means a threshold computed here equals the one a reference prototype in
/// numpy computed, and a number printed beside a median is what a reader
/// checking it in a notebook gets.
///
/// The empty-input rule is the median's: `NaN`, never an invented number. A
/// slice sorted with [`f64::total_cmp`] carries its NaNs at the top, so a NaN
/// quantile means either that NaN reached that rank of the population or
/// that the rank falls between `−∞` and `+∞`, as below.
///
/// When `a` or `b` is infinite, numpy's arithmetic can give NaN from `∞ − ∞`
/// where the answer is a number, so that case is decided directly: at `t = 0`
/// the result is `a`; between two equal infinities it is that infinity;
/// between a finite value and an infinity it is the infinity for any `t > 0`.
/// Only `−∞` against `+∞`, or a NaN input, gives NaN. A residual of `∞` marks
/// a point outside the camera's domain, so a trim bound that falls between a
/// finite residual and an infinite one is `∞` and keeps every residual.
/// Whenever `b − a` is finite the result is numpy's, bit for bit. Two finite
/// values whose difference overflows are interpolated as `a·(1 − t) + b·t`,
/// which stays finite, where numpy's arithmetic would give an infinity.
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
