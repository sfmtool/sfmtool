// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Median and quantile tests, weighted toward the cases the merged copies
//! disagreed on.
//!
//! The clean-data cases are the cheap half — the copies already agreed there.
//! What needs pinning is the part that was previously unspecified: what a NaN
//! in the population does, and what an empty one returns. Those are the
//! contract now, so they get named tests rather than being left to whichever
//! comparator a given copy happened to use.
//!
//! The contract tests are written once, in [`contract_tests`], and run for
//! each [`Float`](super::Float) type, `f32` and `f64`. Every call in them
//! names the type (`median::<F>`), so a float literal cannot fall back to
//! `f64` in the `f32` module. The numpy reference values differ by type and
//! have a test each.

use super::{median, median_in_place, quantile_in_place, quantile_of_counts, quantile_of_sorted};

/// The contract tests for one value type `$t`, in a module named `$module`.
macro_rules! contract_tests {
    ($module:ident, $t:ty) => {
        mod $module {
            use super::super::{
                leave_one_out_medians, median, median_in_place, quantile, quantile_in_place,
                quantile_of_sorted, splitmix64, SELECT_MIN_LEN,
            };

            type F = $t;

            /// Straightforward full-sort median, used to hold the optimized
            /// implementation to account across the quickselect threshold.
            fn reference_median(values: &[F]) -> F {
                if values.is_empty() {
                    return F::NAN;
                }
                let mut sorted = values.to_vec();
                sorted.sort_unstable_by(F::total_cmp);
                let n = sorted.len();
                0.5 * (sorted[(n - 1) / 2] + sorted[n / 2])
            }

            #[test]
            fn an_odd_count_takes_the_middle_value() {
                assert_eq!(median::<F>(&[3.0, 1.0, 2.0]), 2.0);
                assert_eq!(median::<F>(&[5.0]), 5.0);
            }

            #[test]
            fn an_even_count_averages_the_two_middle_values() {
                assert_eq!(median::<F>(&[1.0, 2.0, 3.0, 4.0]), 2.5);
                assert_eq!(median::<F>(&[10.0, 20.0]), 15.0);
            }

            /// The numpy convention the six copies already shared, spelled out
            /// on a case where the mean and the median differ, so a
            /// "sum / len" regression fails.
            #[test]
            fn the_even_count_average_is_not_the_population_mean() {
                assert_eq!(median::<F>(&[0.0, 1.0, 2.0, 100.0]), 1.5);
            }

            /// `median_in_place` permutes rather than consumes: the caller's
            /// buffer still holds the same multiset afterwards. Deliberately
            /// *not* asserting that the slice comes back sorted — it does on
            /// the short path and does not on the quickselect one, and no
            /// caller may depend on either.
            #[test]
            fn median_in_place_permutes_without_losing_values() {
                for len in [3_usize, SELECT_MIN_LEN, SELECT_MIN_LEN + 1] {
                    let original: Vec<F> = (0..len).map(|i| ((i * 37) % len) as F).collect();
                    let mut values = original.clone();
                    median_in_place::<F>(&mut values);

                    let mut got = values;
                    let mut want = original;
                    got.sort_unstable_by(F::total_cmp);
                    want.sort_unstable_by(F::total_cmp);
                    assert_eq!(got, want, "len {len}");
                }
            }

            #[test]
            fn the_two_entry_points_agree() {
                let values: [F; 4] = [7.0, 2.0, 9.0, 4.0];
                let mut scratch = values;
                assert_eq!(median::<F>(&values), median_in_place::<F>(&mut scratch));
            }

            /// Empty is `NaN`, not `0.0` and not a panic. Three of the merged
            /// copies already did this; one returned `0.0`, one returned
            /// `None`, and one only `debug_assert!`ed the non-empty
            /// precondition and so indexed out of bounds in a release build.
            #[test]
            fn an_empty_population_is_nan() {
                assert!(median::<F>(&[]).is_nan());
                assert!(median_in_place::<F>(&mut []).is_nan());
            }

            /// A NaN minority sorts above the finite values and leaves the
            /// median finite — the robustness the callers pick a median for.
            /// Previously this was a panic in one copy and an unspecified
            /// permutation in two others.
            #[test]
            fn a_nan_minority_leaves_the_median_finite() {
                assert_eq!(median::<F>(&[1.0, 2.0, 3.0, F::NAN]), 2.5);
                assert_eq!(median::<F>(&[1.0, 2.0, F::NAN]), 2.0);
            }

            /// A NaN majority reaches the middle and propagates, which is the
            /// signal every caller already tests for with `is_finite()` /
            /// `is_nan()`.
            #[test]
            fn a_nan_majority_propagates() {
                assert!(median::<F>(&[1.0, F::NAN, F::NAN]).is_nan());
                assert!(median::<F>(&[F::NAN]).is_nan());
            }

            /// `total_cmp` orders `−NaN` below every finite value, unlike
            /// `+NaN`. Pinned so the asymmetry is a documented property rather
            /// than a surprise.
            #[test]
            fn a_negative_nan_sorts_below_the_finite_values() {
                let values: [F; 4] = [1.0, 2.0, 3.0, -F::NAN];
                assert_eq!(median::<F>(&values), 1.5);
            }

            /// Infinities are ordinary values to `total_cmp` and must not be
            /// confused with the empty/NaN signal; the census and adjacency
            /// callers pass populations that can contain one.
            #[test]
            fn infinities_order_as_ordinary_extremes() {
                assert_eq!(median::<F>(&[F::NEG_INFINITY, 5.0, F::INFINITY]), 5.0);
                assert_eq!(median::<F>(&[1.0, F::INFINITY]), F::INFINITY);
            }

            /// Sorting must not be order-dependent: every permutation of one
            /// population yields the same median. This is what the invalid
            /// `unwrap_or(Equal)` comparator could not guarantee once a NaN was
            /// present.
            #[test]
            fn the_result_is_independent_of_input_order() {
                let base: [F; 5] = [F::NAN, 4.0, 1.0, 3.0, 2.0];
                let expected = median::<F>(&base);
                assert_eq!(expected, 3.0);

                let permutations: [[F; 5]; 4] = [
                    [1.0, 2.0, 3.0, 4.0, F::NAN],
                    [4.0, 3.0, 2.0, 1.0, F::NAN],
                    [2.0, F::NAN, 1.0, 4.0, 3.0],
                    [3.0, 1.0, F::NAN, 2.0, 4.0],
                ];
                for permutation in permutations {
                    assert_eq!(median::<F>(&permutation), expected);
                }
            }

            /// Signed zeros are distinct bit patterns to `total_cmp` but must
            /// still compare equal numerically in the result.
            #[test]
            fn signed_zeros_average_to_zero() {
                assert_eq!(median::<F>(&[-0.0, 0.0]), 0.0);
            }

            /// The two internal paths — full sort below [`SELECT_MIN_LEN`],
            /// quickselect at or above it — must agree with a plain sort at
            /// every length, on both parities and in both orderings.
            /// `total_cmp` makes the k-th order statistic unique, so "agrees"
            /// here means bit-identical, not merely close.
            #[test]
            fn the_quickselect_path_matches_a_full_sort_at_every_length() {
                for len in 1..=(SELECT_MIN_LEN * 2 + 3) {
                    // A shuffled-but-deterministic population; the stride is
                    // coprime with most lengths, so the input order is not
                    // already sorted.
                    let ascending: Vec<F> = (0..len).map(|i| ((i * 37) % len) as F).collect();
                    let descending: Vec<F> = ascending.iter().rev().copied().collect();

                    for population in [&ascending, &descending] {
                        let mut buf = population.clone();
                        assert_eq!(
                            median_in_place::<F>(&mut buf),
                            reference_median(population),
                            "len {len}"
                        );
                    }
                }
            }

            /// The NaN rule has to survive the threshold too: the quickselect
            /// path orders by the same `total_cmp`, so a NaN minority stays out
            /// of the middle there as well. Pinned separately because this path
            /// finds the median by partitioning rather than by sorting, and a
            /// `max` slip in the even-count branch would skip the NaN instead
            /// of ordering it.
            #[test]
            fn the_quickselect_path_applies_the_same_nan_rule() {
                for len in [SELECT_MIN_LEN, SELECT_MIN_LEN + 1, SELECT_MIN_LEN * 2] {
                    for nans in [1_usize, 2, len / 4] {
                        let mut population: Vec<F> = (0..len - nans).map(|i| i as F).collect();
                        population.extend(std::iter::repeat_n(F::NAN, nans));

                        let mut buf = population.clone();
                        let got = median_in_place::<F>(&mut buf);
                        let want = reference_median(&population);
                        assert_eq!(got, want, "len {len}, {nans} NaNs");
                        assert!(got.is_finite(), "a NaN minority must not reach the middle");
                    }
                }
            }

            /// The quantile's exact cases, which hold in either type: ranks
            /// themselves, a midpoint, and both sides of the `t = 0.5` split
            /// where the arithmetic is exact.
            #[test]
            fn the_quantile_reads_ranks_and_exact_interpolations() {
                assert_eq!(quantile_of_sorted::<F>(&[1.0, 2.0, 3.0, 4.0], 0.5), 2.5);
                assert_eq!(
                    quantile_of_sorted::<F>(&[1.0, 2.0, 3.0, 4.0, 5.0], 0.5),
                    3.0
                );
                assert_eq!(quantile_of_sorted::<F>(&[2.0, 10.0], 0.25), 4.0);
                assert_eq!(quantile_of_sorted::<F>(&[2.0, 10.0], 0.75), 8.0);
                assert_eq!(quantile_of_sorted::<F>(&[7.0], 0.3), 7.0);
                assert_eq!(quantile_of_sorted::<F>(&[1.0, 2.0], 1.0), 2.0);
                assert_eq!(quantile_of_sorted::<F>(&[1.0, 2.0], 0.0), 1.0);
            }

            #[test]
            fn an_empty_quantile_is_nan() {
                assert!(quantile_of_sorted::<F>(&[], 0.5).is_nan());
                assert!(quantile::<F>(&[], 0.9).is_nan());
                assert!(quantile_in_place::<F>(&mut [], 0.1).is_nan());
            }

            #[test]
            fn an_infinite_order_statistic_is_not_turned_into_nan() {
                let inf = F::INFINITY;
                // At the rank itself, and between two equal infinities.
                assert_eq!(quantile_of_sorted::<F>(&[1.0, inf], 1.0), inf);
                assert_eq!(quantile_of_sorted::<F>(&[1.0, inf, inf], 0.75), inf);
                // An infinite gap, on both sides of the `t >= 0.5` split.
                assert_eq!(quantile_of_sorted::<F>(&[1.0, inf], 0.25), inf);
                assert_eq!(quantile_of_sorted::<F>(&[1.0, inf], 0.75), inf);
                // A finite rank below an infinite neighbour.
                assert_eq!(quantile_of_sorted::<F>(&[1.0, 2.0, inf], 0.5), 2.0);
                // `−∞` below a finite value, on both sides of the split (numpy
                // gives NaN below it and `−∞` above it).
                assert_eq!(quantile_of_sorted::<F>(&[-inf, 1.0], 0.25), -inf);
                assert_eq!(quantile_of_sorted::<F>(&[-inf, 1.0], 0.75), -inf);
                assert_eq!(quantile_of_sorted::<F>(&[-inf, -inf, 1.0], 0.25), -inf);
                // `−∞` against `+∞` has no answer.
                assert!(quantile_of_sorted::<F>(&[-inf, inf], 0.5).is_nan());
                // The `resect_images` trim: `KEEP_FRACTION = 0.6` of four
                // residuals falls at t = 0.8 between a finite residual and `∞`,
                // and the bound keeps all.
                let residuals: [F; 4] = [0.5, 1.0, inf, inf];
                let bound = quantile::<F>(&residuals, 0.6);
                assert_eq!(bound, inf);
                assert_eq!(residuals.iter().filter(|&&r| r <= bound).count(), 4);
            }

            #[test]
            fn finite_bounds_whose_gap_overflows_still_interpolate() {
                let m = F::MAX;
                assert_eq!(quantile_of_sorted::<F>(&[-m, m], 0.0), -m);
                assert_eq!(quantile_of_sorted::<F>(&[-m, m], 0.5), 0.0);
                let r = quantile_of_sorted::<F>(&[-m, m], 0.75);
                assert!((r / (m * 0.5) - 1.0).abs() < 4.0 * F::EPSILON, "{r}");
                assert_eq!(quantile_of_sorted::<F>(&[-m, m], 1.0), m);
            }

            #[test]
            fn a_signed_zero_keeps_numpys_sign() {
                // numpy computes `a + 0·t` and `b − 0·(1 − t)`, which give +0.0
                // here.
                assert!(quantile_of_sorted::<F>(&[-0.0, 0.0], 0.75).is_sign_positive());
                assert!(quantile_of_sorted::<F>(&[-0.0, 1.0], 0.0).is_sign_positive());
            }

            #[test]
            fn a_nan_minority_stays_above_a_low_quantile() {
                // `total_cmp` sorts NaN to the top, so it reaches only the
                // quantiles at the rank it occupies.
                let values: [F; 5] = [4.0, F::NAN, 1.0, 3.0, 2.0];
                assert_eq!(quantile::<F>(&values, 0.5), 3.0);
                assert!(quantile::<F>(&values, 1.0).is_nan());
                let mut scratch = values.to_vec();
                assert_eq!(quantile_in_place::<F>(&mut scratch, 0.25), 2.0);
                assert_eq!(&scratch[..4], &[1.0, 2.0, 3.0, 4.0]);
            }

            /// Each leave-one-out median is the shared median of the slice
            /// without that element, for odd and even counts, ties, infinities
            /// and NaN, and whatever the scratch held before.
            #[test]
            fn leave_one_out_medians_are_the_medians_of_the_others() {
                let mut state = 7u64;
                let mut order = vec![99, 3];
                for n in 0..=9 {
                    for round in 0..20 {
                        let mut values: Vec<F> =
                            (0..n).map(|_| (splitmix64(&mut state) % 7) as F).collect();
                        if round % 5 == 1 && n > 2 {
                            values[0] = F::NAN;
                            values[1] = F::INFINITY;
                        }
                        let mut out: Vec<F> = vec![-1.0; n];
                        leave_one_out_medians::<F>(&values, &mut order, &mut out);
                        for (k, got) in out.iter().enumerate() {
                            let mut others = values.clone();
                            others.remove(k);
                            let expected = median::<F>(&others);
                            assert_eq!(
                                got.to_bits(),
                                expected.to_bits(),
                                "{values:?} without element {k}"
                            );
                        }
                    }
                }
                // A single value has no others, and a short `out` takes what
                // fits.
                let mut out: [F; 1] = [0.0];
                leave_one_out_medians::<F>(&[4.0], &mut order, &mut out);
                assert!(out[0].is_nan());
                let mut short: [F; 2] = [0.0; 2];
                leave_one_out_medians::<F>(&[1.0, 5.0, 9.0], &mut order, &mut short);
                assert_eq!(short, [7.0, 5.0]);
            }
        }
    };
}

contract_tests!(f32_contract, f32);
contract_tests!(f64_contract, f64);

#[test]
fn the_f64_quantile_matches_numpy_linear_to_the_last_bit() {
    // `np.quantile` reference values (default linear method). numpy returns
    // 3.8499999999999996 here, not 3.85: the `t >= 0.5` branch of its `_lerp`
    // works from the upper order statistic.
    assert_eq!(
        quantile_of_sorted(&[1.0, 2.0, 3.0, 4.0], 0.95),
        3.849_999_999_999_999_6
    );
    // The `t >= 0.5` branch: 10 − 8·(1 − 0.9).
    assert_eq!(
        quantile_of_sorted(&[2.0, 10.0], 0.9),
        10.0 - 8.0 * (1.0 - 0.9)
    );
}

#[test]
fn a_quantile_of_counts_is_the_quantile_of_the_values_written_out() {
    // Values 0 to 9 with uneven counts, some of them zero.
    let counts = [3_u64, 0, 7, 1, 0, 0, 12, 2, 0, 5];
    let mut values: Vec<f64> = (counts.iter().enumerate())
        .flat_map(|(value, &count)| std::iter::repeat_n(value as f64, count as usize))
        .collect();
    for q in [0.0, 0.01, 0.1, 0.25, 0.5, 0.731, 0.9, 0.99, 1.0] {
        let expected = quantile_in_place(&mut values, q);
        assert_eq!(
            quantile_of_counts(&counts, q).to_bits(),
            expected.to_bits(),
            "q = {q}"
        );
    }
    // A rank that falls between two different values interpolates.
    assert_eq!(quantile_of_counts(&[1, 1], 0.25), 0.25);
    assert!(quantile_of_counts(&[0, 0, 0], 0.5).is_nan());
    assert!(quantile_of_counts(&[], 0.5).is_nan());
}

/// `np.quantile` of a `float32` array computes the fraction `t` and `1 − t`
/// in `f64`, rounds them to `f32`, and interpolates in `f32`. The values are
/// numpy's, as bit patterns; the last two are populations where rounding `t`
/// first and taking `1 − t` in `f32` gives a different `f32`
/// (`5034.2397` and `2045.5599`).
#[test]
fn the_f32_quantile_matches_numpy_linear_to_the_last_bit() {
    let cases: [(&[f32], f64, u32); 6] = [
        (&[1.0, 2.0, 3.0, 4.0], 0.95, 1081501286),
        (&[1.0, 2.0, 3.0, 4.0], 0.5, 1075838976),
        (&[2.0, 10.0], 0.9, 1091777331),
        (&[2.0, 10.0], 0.25, 1082130432),
        (&[1392.0, 3576.0, 5312.0], 0.92, 1167938028),
        (
            &[
                388.0, 1152.0, 2156.0, 2528.0, 2600.0, 2960.0, 3056.0, 3240.0,
            ],
            0.27,
            1157607916,
        ),
    ];
    for (sorted, q, bits) in cases {
        assert_eq!(
            quantile_of_sorted::<f32>(sorted, q).to_bits(),
            bits,
            "{sorted:?} at {q}"
        );
    }
}

/// An `f32` median is the `f32` arithmetic numpy's `float32` median does:
/// the even-count mean `0.5 · (lo + hi)` rounds once, in `f32`, and gives the
/// value `f64` arithmetic rounded to `f32` gives, since halving is exact.
#[test]
fn an_f32_median_equals_the_f64_median_rounded() {
    let values: [f32; 4] = [0.1, 0.7, 0.3, 1e7];
    let wide: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    assert_eq!(median(&values), median(&wide) as f32);
    let mut scratch = values;
    assert_eq!(median_in_place(&mut scratch), median(&wide) as f32);
}

/// Every `fn …median…` in the workspace's non-test sources, with why it is not
/// a second copy of [`median_in_place`].
///
/// Paths are relative to `crates/`.
const MEDIAN_ALLOWLIST: &[(&str, &str, &str)] = &[
    (
        "sfmtool-core/src/geometry/bundle_adjust.rs",
        "weighted_median",
        "a different operation: the median under per-sample weights, which the \
         per-image prior's derivation weighs each image's deviation by",
    ),
    (
        "sfmtool-core/src/geometry/bundle_adjust/inclusion.rs",
        "median_noise",
        "delegates: the noise estimate of the bundle adjustment's decision steps, \
         the shared median of the residual norms it gathers",
    ),
    (
        "sfmtool-core/src/analysis/reprojection_noise.rs",
        "median_noise_px",
        "delegates: a reconstruction's residual norms handed to `median_noise`",
    ),
    (
        "sfmtool-core/src/reconstruction/edited.rs",
        "base_median_noise_px",
        "delegates: the base's `median_noise_px`, kept once measured",
    ),
    (
        "sfmtool-core/src/numeric.rs",
        "median_in_place",
        "the shared median itself",
    ),
    (
        "sfmtool-core/src/numeric.rs",
        "median",
        "the borrowing counterpart of the shared median",
    ),
    (
        "sfmtool-core/src/numeric.rs",
        "leave_one_out_medians",
        "the shared median of each value's others, read from one sort of them all",
    ),
    (
        "sfmtool-core/src/numeric.rs",
        "median_variance",
        "a different operation: the variance of the median of `m` normal values \
         over one value's, a constant of `m`, not a median of data",
    ),
    (
        "sfm-explorer/src/display_transform.rs",
        "scale_node_to_median_measurement",
        "delegates: the edit that applies the median `distance_measurement_scale` takes with the shared median",
    ),
    (
        "sfm-explorer/src/mcp/edit.rs",
        "scale_reconstruction_to_median_measurement",
        "delegates: the wire's name for that edit",
    ),
    (
        "sfm-explorer/src/scene_graph/menus.rs",
        "show_scale_to_median_measurement_entry",
        "draws the menu entry named for that edit; computes nothing",
    ),
    (
        "sfm-explorer/src/state/edits.rs",
        "median_projected_radius",
        "delegates: the shared median of the projected patch radii it gathers",
    ),
    (
        "sfmtool-py/src/geometry/bundle_adjust_inclusion.rs",
        "median_noise",
        "delegates: the Python binding of the decision steps' noise estimate, which calls it",
    ),
    (
        "sfmtool-core/src/reconstruction/bundle_adjust.rs",
        "median_residual",
        "delegates: the shared median of the finite residuals of the points that survived",
    ),
    (
        "sfmtool-core/src/reconstruction/bundle_adjust.rs",
        "median_finite",
        "delegates: the shared median of every residual that projected, the population the reported before and after lines are measured over",
    ),
    (
        "sfmtool-core/src/reconstruction/triangulation/retriangulate.rs",
        "median_shift",
        "delegates: the shared median of the distances the per-point statuses say a finite point travelled",
    ),
    (
        "sfmtool-core/src/bench/refit_points.rs",
        "median_shift",
        "delegates: the shared median of the distances the per-point statuses say a refit point that stayed finite travelled",
    ),
    (
        "sfmtool-core/src/bench/refine_normals.rs",
        "median_turn_deg",
        "delegates: the shared median of the turns the per-point statuses say a turned patch was given",
    ),
    (
        "sfmtool-core/src/geometry/focal_vote.rs",
        "log_median",
        "delegates: the shared median of the logs, exponentiated",
    ),
    (
        "sfmtool-core/src/geometry/focal_vote.rs",
        "median_draw",
        "delegates: the value is `log_median` of the draws' focals; what it adds is which draw sits at the lower middle, an argument the shared median does not return",
    ),
    (
        "sfmtool-core/src/geometry/focal_vote.rs",
        "median_of_draws",
        "delegates: reduces a pair's draws through `median_draw`",
    ),
    (
        "sfmtool-core/src/geometry/translation_averaging.rs",
        "median_floor",
        "delegates: the shared median with a positive floor",
    ),
    (
        "sfmtool-core/src/bench/track_at_pixel/finish.rs",
        "median_zncc",
        "delegates: the shared median of the `in` observations' plain ZNCCs against the \
         stored bitmap, the reference left out, negative infinity when none has one",
    ),
    (
        "sfmtool-core/src/bench/track_at_pixel/finish.rs",
        "median_zncc_middle",
        "delegates: the shared median of the `in` observations' middle ZNCCs, NaN when none has one",
    ),
    (
        "sfmtool-core/src/spherical/photometric_ransac.rs",
        "per_pixel_median",
        "delegates: the shared median per pixel over an f32 scratch",
    ),
    (
        "sfmtool-core/src/features/kdforest/build.rs",
        "median_value",
        "a different operation: a generic split pivot over `ForestScalar` \
         (u8 descriptors as well as f32), taking the upper middle by \
         quickselect and never averaging — averaging would invent a \
         coordinate the tree cannot split on",
    ),
    (
        "sfmtool-sfmr-format/src/depth_stats.rs",
        "median_sorted",
        "a different crate, and one this crate depends on rather than the \
         other way round, so it cannot reach `sfmtool_core::numeric`; it \
         also takes an already-sorted slice",
    ),
    (
        "sfmtool-core/src/analysis/scene_scale.rs",
        "iteratively_trimmed_median",
        "a different operation: repeated trimming of a sorted prefix, which \
         must keep an actual sample each pass so the prefix never empties",
    ),
];

/// Every `fn …quantile…` or `fn …percentile…` in the workspace's non-test
/// sources, with why it is not a second copy of [`quantile_of_sorted`].
///
/// Paths are relative to `crates/`.
const QUANTILE_ALLOWLIST: &[(&str, &str, &str)] = &[
    (
        "sfmtool-core/src/numeric.rs",
        "quantile_of_counts",
        "the shared quantile, of a population given as counts of whole numbers",
    ),
    (
        "sfmtool-core/src/numeric.rs",
        "quantile_of_sorted",
        "the shared quantile itself",
    ),
    (
        "sfmtool-core/src/numeric.rs",
        "quantile_in_place",
        "the shared quantile, sorting in place",
    ),
    (
        "sfmtool-core/src/numeric.rs",
        "quantile",
        "the shared quantile, copying to sort",
    ),
    (
        "sfmtool-core/src/reconstruction/move_camera.rs",
        "residual_quantiles_px",
        "delegates: the shared median and 90th percentile of a pose's residuals",
    ),
];

/// Recursively collect `.rs` files under `dir`, skipping test modules.
fn rs_sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let entries = std::fs::read_dir(dir).expect("readable source directory");
    for entry in entries {
        let path = entry.expect("readable directory entry").path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if path.is_dir() {
            if name != "target" && name != "tests" {
                rs_sources(&path, out);
            }
        } else if name.ends_with(".rs") && name != "tests.rs" {
            out.push(path);
        }
    }
}

/// The `fn` items in the workspace's non-test sources whose name contains any
/// of `words`, as `path: fn name`, that are not on `allowlist`.
fn unlisted_definitions(words: &[&str], allowlist: &[(&str, &str, &str)]) -> Vec<String> {
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/ is the parent of this crate");
    let mut sources = Vec::new();
    rs_sources(crates, &mut sources);
    assert!(
        sources.len() > 100,
        "expected to scan the workspace sources, found {} files",
        sources.len()
    );

    let mut unlisted = Vec::new();
    for path in &sources {
        let rel = path
            .strip_prefix(crates)
            .expect("scanned under crates/")
            .to_string_lossy()
            .replace('\\', "/");
        for line in std::fs::read_to_string(path)
            .expect("readable source")
            .lines()
        {
            let Some(name) = fn_name(line) else { continue };
            let lower = name.to_ascii_lowercase();
            if !words.iter().any(|w| lower.contains(w)) {
                continue;
            }
            if !allowlist.iter().any(|(p, f, _)| *p == rel && *f == name) {
                unlisted.push(format!("{rel}: fn {name}"));
            }
        }
    }
    unlisted
}

/// The mechanical half of "one median in this workspace".
///
/// The module docs have said so since the six copies were merged, and a doc
/// comment is exactly what the next new median will not read: the copy this
/// test was written for landed thirteen days after that merge, in a crate
/// that already imported the shared one. So the rule is enforced by reading
/// the sources: any `fn` whose name contains `median` outside this file's
/// allowlist fails, and the fix is normally to call [`median_in_place`]
/// rather than to extend the list. Extending it is for an operation that is
/// genuinely not this median — say so in the reason, which is the review
/// this test is really asking for.
///
/// Test modules are exempt: an independent reference implementation is how
/// this file checks the real one (see `reference_median` in
/// [`contract_tests`]).
#[test]
fn the_workspace_has_one_median() {
    let unlisted = unlisted_definitions(&["median"], MEDIAN_ALLOWLIST);
    assert!(
        unlisted.is_empty(),
        "new median implementations outside `crate::numeric`:\n  {}\n\
         Call `sfmtool_core::numeric::median_in_place` instead — it is `pub`, \
         so the bindings reach it too. If this really is a different \
         operation, add it to MEDIAN_ALLOWLIST in numeric/tests.rs with the \
         reason.",
        unlisted.join("\n  ")
    );
}

/// The same scan for quantiles: any `fn` whose name contains `quantile` or
/// `percentile` outside [`QUANTILE_ALLOWLIST`] fails. Five private copies
/// had built up before this test existed.
#[test]
fn the_workspace_has_one_quantile() {
    let unlisted = unlisted_definitions(&["quantile", "percentile"], QUANTILE_ALLOWLIST);
    assert!(
        unlisted.is_empty(),
        "new quantile implementations outside `crate::numeric`:\n  {}\n\
         Call `sfmtool_core::numeric::quantile` (or `quantile_in_place` / \
         `quantile_of_sorted`), `crate::numeric::…` inside sfmtool-core, \
         instead. If this really is a different \
         operation, add it to QUANTILE_ALLOWLIST in numeric/tests.rs with the \
         reason.",
        unlisted.join("\n  ")
    );
}

/// Every line of the workspace's non-test sources that has an
/// [`order_statistic_shape`] and is not a median or quantile of a population,
/// as `(path, fragment of the line, why)`.
///
/// Paths are relative to `crates/`. `numeric.rs` itself is exempt.
const ORDER_STATISTIC_ALLOWLIST: &[(&str, &str, &str)] = &[
    (
        "sfmtool-core/src/analysis/cluster_radii.rs",
        "order.select_nth_unstable_by(n - 1, cmp)",
        "a top-k cut: the ids of the `n` largest radii, sorted by id afterwards",
    ),
    (
        "sfmtool-core/src/features/kdforest/build.rs",
        "idx.select_nth_unstable_by(pool - 1, cmp)",
        "a top-k cut: the `pool` dimensions of largest variance",
    ),
    (
        "sfmtool-core/src/features/kdforest/build.rs",
        "vals.select_nth_unstable_by(mid,",
        "`median_value`, on MEDIAN_ALLOWLIST: a split pivot that must be an \
         actual coordinate",
    ),
    (
        "sfmtool-core/src/features/sift/mod.rs",
        "keypoints.select_nth_unstable_by(cap - 1,",
        "a top-k cut: the scale of the `cap`-th largest keypoint, the bound \
         the feature cap keeps keypoints above",
    ),
    (
        "sfmtool-core/src/features/sift/mod.rs",
        "pool.select_nth_unstable_by(cap, candidate_order)",
        "a top-k cut: the `cap` best candidate keypoints",
    ),
    (
        "sfmtool-core/src/features/sift/mod.rs",
        "new.select_nth_unstable_by(room, candidate_order)",
        "a top-k cut: the best candidates that fit the room left under the cap",
    ),
    (
        "sfmtool-core/src/geometry/bundle_adjust/image_subset/carry.rs",
        "near.select_nth_unstable_by(CARRY_NEIGHBOURS, order)",
        "a top-k cut: the nearest images an image is carried by",
    ),
    (
        "sfmtool-core/src/geometry/focal_vote.rs",
        "let rep = sorted[(sorted.len() - 1) / 2].0;",
        "`median_draw`, on MEDIAN_ALLOWLIST: which draw sits at the lower \
         middle, an index the shared median does not return; the value is \
         `log_median`'s",
    ),
    (
        "sfmtool-core/src/geometry/bundle_adjust/image_subset/spread.rs",
        "group.select_nth_unstable_by(half,",
        "a split of a cell's points into halves of equal count: the two sets \
         of points are used, not the coordinate between them",
    ),
    (
        "sfmtool-core/src/analysis/scene_scale.rs",
        "sorted[len / 2]",
        "`iteratively_trimmed_median`, on MEDIAN_ALLOWLIST: each pass must \
         keep an actual sample",
    ),
    (
        "sfmtool-sfmr-format/src/depth_stats.rs",
        "sorted[n / 2",
        "`median_sorted`, on MEDIAN_ALLOWLIST: a crate `sfmtool-core` depends \
         on, so it cannot reach `numeric`",
    ),
];

/// Whether `line` selects an order statistic by hand: a `select_nth_unstable`
/// call, an index at half a length (`[n / 2]`, `[n / 2 - 1]`), or an index at
/// an integer fraction of one (`[n * 9 / 10]`, `[(n * 95) / 100]`).
///
/// Like [`fn_name`], it reads text, not Rust: the shapes are matched with the
/// whitespace removed, and a comment line is skipped.
fn order_statistic_shape(line: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with("//") {
        return false;
    }
    if trimmed.contains("select_nth_unstable") {
        return true;
    }
    let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.contains("/2]") || compact.contains("/2-1]") {
        return true;
    }
    // `*<int>/<int>` or `*<int>)/<int>` followed by `]` or `)`, inside an index.
    let bytes = compact.as_bytes();
    let digits_from = |mut i: usize| {
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        (i > start).then_some(i)
    };
    compact.contains('[')
        && (0..bytes.len()).any(|i| {
            if bytes[i] != b'*' {
                return false;
            }
            let Some(mut j) = digits_from(i + 1) else {
                return false;
            };
            if bytes.get(j) == Some(&b')') {
                j += 1;
            }
            if bytes.get(j) != Some(&b'/') {
                return false;
            }
            digits_from(j + 1).is_some_and(|k| matches!(bytes.get(k), Some(b']' | b')' | b'.')))
        })
}

/// The second half of "one median and one quantile": the hand-written ones
/// had no `fn` of their own for the name scans to see. Twelve were inline
/// order statistics — an upper-middle median by `select_nth_unstable`, a
/// percentile by `[n * 4 / 5]` — four of which gave a different median from
/// [`median_in_place`] on an even count. Any line with one of those shapes
/// outside [`ORDER_STATISTIC_ALLOWLIST`] fails; a top-k cut, which is not an
/// order statistic of a population, goes on the list with its reason.
#[test]
fn the_workspace_selects_no_order_statistic_by_hand() {
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/ is the parent of this crate");
    let mut sources = Vec::new();
    rs_sources(crates, &mut sources);

    let mut unlisted = Vec::new();
    for path in &sources {
        let rel = path
            .strip_prefix(crates)
            .expect("scanned under crates/")
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "sfmtool-core/src/numeric.rs" {
            continue;
        }
        let text = std::fs::read_to_string(path).expect("readable source");
        for (number, line) in text.lines().enumerate() {
            if !order_statistic_shape(line) {
                continue;
            }
            let listed = ORDER_STATISTIC_ALLOWLIST
                .iter()
                .any(|(p, fragment, _)| *p == rel && line.contains(fragment));
            if !listed {
                unlisted.push(format!("{rel}:{}: {}", number + 1, line.trim()));
            }
        }
    }
    assert!(
        unlisted.is_empty(),
        "order statistics selected by hand outside `crate::numeric`:\n  {}\n\
         Call `sfmtool_core::numeric::median_in_place` or `quantile_in_place` \
         instead. If this is not a median or quantile of a population (a \
         top-k cut, say), add it to ORDER_STATISTIC_ALLOWLIST in \
         numeric/tests.rs with the reason.",
        unlisted.join("\n  ")
    );
}

#[test]
fn the_order_statistic_scan_sees_each_shape() {
    for line in [
        "let (_, m, _) = v.select_nth_unstable_by(mid, f64::total_cmp);",
        "let m = d[d.len() / 2];",
        "0.5 * (buf[n / 2 - 1] + buf[n / 2])",
        "Some(nn[nn.len() * 9 / 10])",
        "\"p95\": errors[((n * 95) / 100).min(n - 1)] as f64,",
        "(center, dists[n * 4 / 5].max(0.1))",
    ] {
        assert!(order_statistic_shape(line), "missed: {line}");
    }
    for line in [
        "// let m = d[d.len() / 2];",
        "let half = n / 2;",
        "let x = a * 3 / 4;",
        "let p = pixels[i * 3 + c];",
    ] {
        assert!(!order_statistic_shape(line), "false positive: {line}");
    }
}

/// The name defined by a `fn` item on `line`, or `None` if it defines none.
///
/// Deliberately crude — it reads declarations, not Rust — but it sees every
/// form a median has been written in here: bare, `pub`, `pub(crate)`,
/// `pub(super)`, `#[inline]`-preceded (the attribute is its own line), and
/// generic. A `fn` inside a string or comment would be a false positive; none
/// exists, and one would be visible in the failure message.
fn fn_name(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("pub").map_or_else(
        || line.trim_start(),
        |r| r.trim_start_matches(|c| c != ' ').trim_start(),
    );
    let rest = rest.strip_prefix("fn ")?;
    let end = rest.find(|c: char| !c.is_alphanumeric() && c != '_')?;
    Some(&rest[..end])
}
