// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the randomized kd-tree forest.

use super::*;
use crate::features::feature_match::descriptor::descriptor_distance_l2_squared;
use rand::rngs::StdRng;
use rand::RngExt;
use rand::SeedableRng;

#[test]
fn balanced_default_uses_sixteen_feature_leaves() {
    assert_eq!(KdForestParams::balanced().leaf_size, 16);
    assert_eq!(KdForestParams::default().leaf_size, 16);
}

/// Random `u8` point set, flat row-major.
fn random_u8(n: usize, dim: usize, seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n * dim)
        .map(|_| rng.random_range(0..=u8::MAX))
        .collect()
}

/// Brute-force exact nearest neighbor (top-1) index for one query.
fn brute_force_nn(points: &[u8], dim: usize, query: &[u8]) -> u32 {
    let n = points.len() / dim;
    let mut best = 0u32;
    let mut best_d = i64::MAX;
    for i in 0..n {
        let d = descriptor_distance_l2_squared(query, &points[i * dim..(i + 1) * dim]);
        if d < best_d {
            best_d = d;
            best = i as u32;
        }
    }
    best
}

/// Exact squared distance to the true nearest neighbor of `query`.
fn brute_force_min_distsq(points: &[u8], dim: usize, query: &[u8]) -> i64 {
    let n = points.len() / dim;
    (0..n)
        .map(|i| descriptor_distance_l2_squared(query, &points[i * dim..(i + 1) * dim]))
        .min()
        .unwrap_or(i64::MAX)
}

/// Top-1 recall of the forest vs exact brute force, distance-based so that ties
/// (a different point at the same distance) count as hits. The forest is
/// approximate (FLANN-style additive bound), so tests assert a high recall
/// threshold rather than exactness — except the single-leaf case, which is
/// exact by construction.
fn recall_at_1(
    forest: &KdForestU8,
    points: &[u8],
    dim: usize,
    queries: &[u8],
    budget: usize,
) -> f64 {
    let nq = queries.len() / dim;
    let hits = queries
        .chunks(dim)
        .filter(|q| {
            let got = forest.search(q, 1, budget, None).unwrap();
            let exact = brute_force_min_distsq(points, dim, q) as f32;
            !got.is_empty() && (got[0].dist_sq - exact).abs() <= 1.0
        })
        .count();
    hits as f64 / nq as f64
}

#[test]
fn single_leaf_search_is_exact() {
    // The genuine exactness ceiling: with one tree whose root is a single leaf
    // (leaf_size >= n), the search scans every point with no pruning, so it is
    // exact by construction. This validates the bounded result set, distance
    // reporting, and k-selection independent of the approximate tree descent.
    let dim = 16;
    let n = 200;
    let points = random_u8(n, dim, 42);
    let params = KdForestParams {
        num_trees: 1,
        split_dim_candidates: 5,
        leaf_size: n,
        max_leaf_checks: n,
        seed: 7,
    };
    let forest = KdForestU8::build(&points, n, dim, params, &Progress::none())
        .expect("nothing asked it to stop");

    let queries = random_u8(50, dim, 99);
    for q in queries.chunks(dim) {
        let nbrs = forest.search(q, 1, n, None).unwrap();
        assert_eq!(nbrs.len(), 1);
        let exact = brute_force_min_distsq(&points, dim, q) as f32;
        assert_eq!(nbrs[0].dist_sq, exact);
    }
}

#[test]
fn deep_tree_full_budget_high_recall() {
    // A real (deep) tree with an exhaustive budget recovers almost all true
    // neighbors. The additive priority bound is approximate (it can over-prune
    // when an axis re-splits), so this asserts high recall, not exactness.
    let dim = 16;
    let n = 200;
    let points = random_u8(n, dim, 42);
    let params = KdForestParams {
        num_trees: 1,
        split_dim_candidates: 5,
        leaf_size: 1,
        max_leaf_checks: n,
        seed: 7,
    };
    let forest = KdForestU8::build(&points, n, dim, params, &Progress::none())
        .expect("nothing asked it to stop");
    let queries = random_u8(50, dim, 99);
    assert!(recall_at_1(&forest, &points, dim, &queries, n) >= 0.95);
}

#[test]
fn many_trees_full_budget_high_recall() {
    // Multiple trees with an exhaustive budget: each shared point is scored at
    // most once (a broken cross-tree dedup that dropped points would tank
    // recall well below this threshold).
    let dim = 32;
    let n = 300;
    let points = random_u8(n, dim, 1234);
    let params = KdForestParams {
        num_trees: 6,
        split_dim_candidates: 5,
        leaf_size: 8,
        max_leaf_checks: n,
        seed: 3,
    };
    let forest = KdForestU8::build(&points, n, dim, params, &Progress::none())
        .expect("nothing asked it to stop");
    let queries = random_u8(40, dim, 555);
    assert!(recall_at_1(&forest, &points, dim, &queries, n) >= 0.95);
}

#[test]
fn reported_distance_matches_brute_force() {
    let dim = 24;
    let n = 150;
    let points = random_u8(n, dim, 88);
    // Single leaf => the exact-duplicate query is guaranteed to find itself.
    let params = KdForestParams {
        leaf_size: n,
        ..KdForestParams::balanced()
    };
    let forest = KdForestU8::build(&points, n, dim, params, &Progress::none())
        .expect("nothing asked it to stop");
    let q = &points[10 * dim..11 * dim]; // a query equal to an indexed point
    let nbrs = forest.search(q, 1, n, None).unwrap();
    assert_eq!(nbrs[0].index, 10);
    assert_eq!(nbrs[0].dist_sq, 0.0);

    let q2 = random_u8(1, dim, 17);
    let nbrs2 = forest.search(&q2, 1, n, None).unwrap();
    let expected = descriptor_distance_l2_squared(
        &q2,
        &points[nbrs2[0].index as usize * dim..(nbrs2[0].index as usize + 1) * dim],
    ) as f32;
    assert_eq!(nbrs2[0].dist_sq, expected);
}

#[test]
fn determinism_same_seed() {
    let dim = 20;
    let n = 250;
    let points = random_u8(n, dim, 2024);
    let queries = random_u8(60, dim, 4040);

    let f1 = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let f2 = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");

    let r1 = f1
        .search_batch(&queries, 60, 3, 100, None, &Progress::none())
        .expect("nothing asked it to stop");
    let r2 = f2
        .search_batch(&queries, 60, 3, 100, None, &Progress::none())
        .expect("nothing asked it to stop");
    assert_eq!(r1, r2, "same seed must give identical results");
}

#[test]
fn precision_monotone_in_budget() {
    // Measured top-1 precision must not decrease as the budget grows.
    let dim = 32;
    let n = 500;
    let points = random_u8(n, dim, 314);
    let forest = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");

    let nq = 120;
    let queries = random_u8(nq, dim, 271);
    let exact: Vec<u32> = queries
        .chunks(dim)
        .map(|q| brute_force_nn(&points, dim, q))
        .collect();

    let precision_at = |budget: usize| -> f64 {
        let got = forest
            .search_batch(&queries, nq, 1, budget, None, &Progress::none())
            .expect("nothing asked it to stop");
        let hits = (0..nq).filter(|&i| got[i] == exact[i]).count();
        hits as f64 / nq as f64
    };

    let budgets = [4usize, 16, 64, 256, n];
    let mut prev = 0.0;
    for &b in &budgets {
        let p = precision_at(b);
        assert!(
            p + 1e-9 >= prev,
            "precision dropped from {prev} to {p} at budget {b}"
        );
        prev = p;
    }
    // An exhaustive budget recovers (almost) all true neighbors. The bound is
    // approximate, so this is a high-recall floor rather than exactly 1.0.
    assert!(precision_at(n) >= 0.98);
}

#[test]
fn max_dist_cutoff_respected() {
    let dim = 8;
    // Two clusters: near origin and far away.
    let mut points: Vec<u8> = Vec::new();
    for _ in 0..10 {
        points.extend(std::iter::repeat_n(1u8, dim));
    }
    for _ in 0..10 {
        points.extend(std::iter::repeat_n(200u8, dim));
    }
    let n = points.len() / dim;
    let forest = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::accurate(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");

    let query = vec![0u8; dim];
    // Radius that only reaches the near cluster (dist to near ~ sqrt(8)).
    let nbrs = forest.search(&query, 20, n, Some(10.0)).unwrap();
    assert!(!nbrs.is_empty());
    for nb in &nbrs {
        assert!(nb.index < 10, "cutoff admitted a far-cluster point");
        assert!(nb.dist_sq <= 100.0 + 1e-3);
    }
}

#[test]
fn max_dist_excludes_points_just_past_the_cutoff() {
    // From the origin: squared distances 6 (≈ 2.45) and 7 (≈ 2.65). With
    // `max_dist = 2.5` only the first is within the cutoff.
    let dim = 8;
    let mut points = vec![0u8; 2 * dim];
    points[..6].fill(1);
    points[dim..dim + 7].fill(1);
    let forest = KdForestU8::build(
        &points,
        2,
        dim,
        KdForestParams::accurate(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let query = vec![0u8; dim];
    let nbrs = forest.search(&query, 2, 2, Some(2.5)).unwrap();
    assert_eq!(nbrs.len(), 1);
    assert_eq!(nbrs[0].index, 0);
    assert_eq!(nbrs[0].dist_sq, 6.0);
    // A cutoff of exactly sqrt(7) admits the squared distance 7.
    let nbrs = forest.search(&query, 2, 2, Some(7f32.sqrt())).unwrap();
    assert_eq!(nbrs.len(), 2);
}

#[test]
fn fewer_than_k_padding() {
    let dim = 4;
    let points: Vec<u8> = vec![0, 0, 0, 0, 5, 5, 5, 5];
    let forest = KdForestU8::build(
        &points,
        2,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    // Ask for more neighbors than exist.
    let nbrs = forest.search(&[0, 0, 0, 0], 5, 100, None).unwrap();
    assert_eq!(nbrs.len(), 2);
    // Batch form pads with u32::MAX.
    let batch = forest
        .search_batch(&[0, 0, 0, 0], 1, 5, 100, None, &Progress::none())
        .expect("nothing asked it to stop");
    assert_eq!(batch.len(), 5);
    assert_eq!(batch[2], u32::MAX);
    assert_eq!(batch[3], u32::MAX);
}

#[test]
fn duplicate_coordinates_build_and_query() {
    // Many points sharing coordinates on several axes (mimics SIFT edges):
    // construction must terminate and queries must stay exact under a full
    // budget despite the duplicate-heavy median splits.
    let dim = 12;
    let n = 400;
    let mut rng = StdRng::seed_from_u64(9);
    let mut points = Vec::with_capacity(n * dim);
    for _ in 0..n {
        for d in 0..dim {
            // Half the axes are constant across all points.
            points.push(if d % 2 == 0 {
                50
            } else {
                rng.random_range(0..=u8::MAX)
            });
        }
    }
    let forest = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let queries = random_u8(30, dim, 21);
    // Construction must terminate despite the duplicate-heavy median splits, and
    // a full budget still recovers the great majority of true neighbors.
    assert!(recall_at_1(&forest, &points, dim, &queries, n) >= 0.9);
}

#[test]
fn empty_and_zero_k() {
    let dim = 4;
    let forest = KdForestU8::build(&[], 0, dim, KdForestParams::balanced(), &Progress::none())
        .expect("nothing asked it to stop");
    assert!(forest.is_empty());
    assert!(forest
        .search(&[0, 0, 0, 0], 1, 10, None)
        .unwrap()
        .is_empty());

    let pts = vec![1u8, 2, 3, 4];
    let f2 = KdForestU8::build(&pts, 1, dim, KdForestParams::balanced(), &Progress::none())
        .expect("nothing asked it to stop");
    assert!(f2.search(&[1, 2, 3, 4], 0, 10, None).unwrap().is_empty());
}

#[test]
fn calibration_finds_a_budget() {
    let dim = 32;
    let n = 600;
    let points = random_u8(n, dim, 4242);
    let forest = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");

    let nq = 80;
    let sample = random_u8(nq, dim, 1357);
    let exact: Vec<u32> = sample
        .chunks(dim)
        .map(|q| brute_force_nn(&points, dim, q))
        .collect();

    let budget = forest
        .calibrate_max_leaf_checks(&sample, &exact, 0.9, &Progress::none())
        .expect("nothing asked it to stop");
    assert!(budget >= 1 && budget <= n);

    // The fitted budget meets the target on the sample.
    let got = forest
        .search_batch(&sample, nq, 1, budget, None, &Progress::none())
        .expect("nothing asked it to stop");
    let hits = (0..nq).filter(|&i| got[i] == exact[i]).count() as f64 / nq as f64;
    assert!(
        hits >= 0.9 - 1e-9,
        "calibrated precision {hits} below target"
    );
}

#[test]
fn f32_forest_basic() {
    let dim = 3;
    let points: Vec<f32> = vec![
        0.0, 0.0, 0.0, //
        10.0, 0.0, 0.0, //
        0.0, 10.0, 0.0, //
        0.5, 0.5, 0.0, //
    ];
    let forest = KdForestF32::build(
        &points,
        4,
        dim,
        KdForestParams::accurate(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let nbrs = forest.search(&[0.1, 0.1, 0.0], 2, 64, None).unwrap();
    assert_eq!(nbrs[0].index, 0);
    assert_eq!(nbrs[1].index, 3);
    assert!(nbrs[0].dist_sq < nbrs[1].dist_sq);
}

/// Random `f32` point set in `[0, 1)`, flat row-major.
fn random_f32(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n * dim)
        .map(|_| rng.random_range(0.0f32..1.0))
        .collect()
}

#[test]
fn f32_single_leaf_is_exact() {
    // f32 engine, single leaf => exact. Validates the floating squared-L2 path,
    // OrdF32 ordering, and reported distances against an f32 brute force.
    let dim = 8;
    let n = 120;
    let points = random_f32(n, dim, 2024);
    let params = KdForestParams {
        num_trees: 1,
        leaf_size: n,
        ..KdForestParams::balanced()
    };
    let forest = KdForestF32::build(&points, n, dim, params, &Progress::none())
        .expect("nothing asked it to stop");
    let queries = random_f32(40, dim, 7);
    for q in queries.chunks(dim) {
        let exact = (0..n)
            .map(|i| {
                q.iter()
                    .zip(&points[i * dim..(i + 1) * dim])
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
            })
            .fold(f32::INFINITY, f32::min);
        let nbrs = forest.search(q, 1, n, None).unwrap();
        assert!((nbrs[0].dist_sq - exact).abs() <= 1e-4 * exact.max(1.0));
    }
}

#[test]
fn f32_max_dist_cutoff() {
    // The f32 cutoff path (no integer rounding, unlike u8) must admit only the
    // near cluster and pad the rest.
    let dim = 4;
    let mut points: Vec<f32> = Vec::new();
    for _ in 0..8 {
        points.extend([0.1f32; 4]);
    }
    for _ in 0..8 {
        points.extend([100.0f32; 4]);
    }
    let n = points.len() / dim;
    let forest = KdForestF32::build(
        &points,
        n,
        dim,
        KdForestParams::accurate(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let nbrs = forest
        .search(&[0.0, 0.0, 0.0, 0.0], 20, n, Some(1.0))
        .unwrap();
    assert!(!nbrs.is_empty());
    for nb in &nbrs {
        assert!(nb.index < 8, "cutoff admitted a far-cluster point");
        assert!(nb.dist_sq <= 1.0 + 1e-6);
    }
}

#[test]
fn with_distances_padding() {
    let dim = 4;
    let points: Vec<u8> = vec![0, 0, 0, 0, 9, 9, 9, 9];
    let forest = KdForestU8::build(
        &points,
        2,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let (idx, dist) = forest
        .search_batch_with_distances(&[0, 0, 0, 0], 1, 3, 100, None, &Progress::none())
        .expect("nothing asked it to stop");
    assert_eq!(idx.len(), 3);
    assert_eq!(dist.len(), 3);
    assert_eq!(idx[0], 0);
    assert_eq!(dist[0], 0.0);
    assert_eq!(idx[2], u32::MAX);
    assert_eq!(dist[2], f32::INFINITY);
}

// ── Reporting and cancellation ──────────────────────────────────────────

/// Every fraction a build of `params` reported, in the order it reported them.
fn fractions_of_a_build(
    points: &[u8],
    n: usize,
    dim: usize,
    params: KdForestParams,
) -> (Vec<f32>, KdForestU8) {
    use crate::progress::{Event, Progress};
    use std::sync::Mutex;

    let seen = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Fraction { of_whole } = event {
            seen.lock().unwrap().push(of_whole);
        }
    };
    let forest = KdForestU8::build(points, n, dim, params, &Progress::to(&sink))
        .expect("nothing asked it to stop");
    (seen.into_inner().unwrap(), forest)
}

/// The reporting build says where it has got to, and builds the very forest
/// the silent one does.
#[test]
fn a_reporting_build_climbs_to_the_end_and_builds_the_same_forest() {
    let dim = 16;
    let n = 4_000;
    let points = random_u8(n, dim, 77);
    let (fractions, reported) = fractions_of_a_build(&points, n, dim, KdForestParams::balanced());

    assert!(!fractions.is_empty(), "a build that said nothing");
    assert!(
        fractions.iter().all(|f| (0.0..=1.0).contains(f)),
        "{fractions:?}"
    );
    assert_eq!(
        fractions.last().copied(),
        Some(1.0),
        "a finished build ends at its end"
    );

    // Leaves are placed on rayon's workers, across trees and within one, so
    // two reports can be made in one order and reach the sink in the other;
    // the counter drops a report of a smaller count, so the sink never sees
    // the fractions fall, with four trees or with one built across threads.
    let one_tree = KdForestParams {
        num_trees: 1,
        ..KdForestParams::balanced()
    };
    let (ordered, _) = fractions_of_a_build(&points, n, dim, one_tree);
    for fractions in [&fractions, &ordered] {
        assert!(
            fractions.windows(2).all(|w| w[1] >= w[0]),
            "the fractions ran backwards: {fractions:?}"
        );
    }
    assert_eq!(ordered.last().copied(), Some(1.0));

    // Same parameters and the same seed, so the two forests are the same
    // forest: every tree's leaf order and every leaf boundary.
    let silent = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    assert_eq!(reported.num_trees(), silent.num_trees());
    for tree in 0..silent.num_trees() {
        assert_eq!(reported.tree_leaves(tree), silent.tree_leaves(tree));
    }
    let queries = random_u8(40, dim, 78);
    assert_eq!(
        reported
            .search_batch(&queries, 40, 3, 100, None, &Progress::none())
            .expect("nothing asked it to stop"),
        silent
            .search_batch(&queries, 40, 3, 100, None, &Progress::none())
            .expect("nothing asked it to stop"),
    );
}

/// A build that is asked to stop stops, and hands back nothing: a forest
/// missing the trees that had not finished is not a forest.
#[test]
fn a_build_that_is_asked_to_stop_hands_back_nothing() {
    use crate::progress::Progress;
    use std::sync::atomic::{AtomicBool, Ordering};

    let dim = 16;
    let n = 4_000;
    let points = random_u8(n, dim, 79);
    let flag = AtomicBool::new(true);
    let stopped = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none().cancelled_by(&flag),
    );
    assert_eq!(stopped.err(), Some(KdForestError::Cancelled));

    // And the same flag unset builds the forest, so what stopped it was the
    // flag rather than the arguments.
    flag.store(false, Ordering::Relaxed);
    let forest = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none().cancelled_by(&flag),
    )
    .expect("nothing is asking it to stop now");
    assert_eq!(forest.len(), n);
}

/// The ordered batch counts its answered queries up to the whole batch, in
/// increasing order, answers what the silent batch answers, and stops with
/// `Cancelled` and no table when asked to.
#[test]
fn an_ordered_batch_counts_its_queries_and_stops_when_asked() {
    use crate::progress::{Event, Progress};
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    let dim = 8;
    let n = 3_000;
    let points = random_u8(n, dim, 80);
    let forest = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let order = forest.locality_order();

    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            assert_eq!(unit, "descriptor");
            assert_eq!(total, Some(n as u64));
            counts.lock().unwrap().push(done);
        }
    };
    let reported = forest
        .search_batch_with_distances_ordered(&points, n, 3, 64, None, order, &Progress::to(&sink))
        .expect("nothing asked it to stop");
    let counts = counts.into_inner().unwrap();
    // Two steps of 1,024 queries, then the whole batch.
    assert_eq!(counts, [1024, 2048, n as u64]);

    let silent = forest
        .search_batch_with_distances_ordered(&points, n, 3, 64, None, order, &Progress::none())
        .expect("nothing asked it to stop");
    assert_eq!(reported, silent);
    assert_eq!(
        silent,
        forest
            .search_batch_with_distances(&points, n, 3, 64, None, &Progress::none())
            .expect("nothing asked it to stop")
    );

    let flag = AtomicBool::new(true);
    let stopped = forest.search_batch_with_distances_ordered(
        &points,
        n,
        3,
        64,
        None,
        order,
        &Progress::none().cancelled_by(&flag),
    );
    assert_eq!(stopped.err(), Some(KdForestError::Cancelled));
}

/// Both unordered batches count their answered queries up to the whole batch,
/// in increasing order, answer what they answer without a sink, and stop with
/// `Cancelled` and no table when asked to.
#[test]
fn the_unordered_batches_count_their_queries_and_stop_when_asked() {
    use crate::progress::{Event, Progress};
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    let dim = 8;
    let n = 2_500;
    let points = random_u8(n, dim, 81);
    let forest = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");

    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            assert_eq!(unit, "descriptor");
            assert_eq!(total, Some(n as u64));
            counts.lock().unwrap().push(done);
        }
    };
    let reported = forest
        .search_batch_with_distances(&points, n, 2, 64, None, &Progress::to(&sink))
        .expect("nothing asked it to stop");
    let reported_indices = forest
        .search_batch(&points, n, 2, 64, None, &Progress::to(&sink))
        .expect("nothing asked it to stop");
    // Two steps of 1,024 queries, then the whole batch, once per call.
    let counts = counts.into_inner().unwrap();
    assert_eq!(counts, [1024, 2048, n as u64, 1024, 2048, n as u64]);

    let silent = forest
        .search_batch_with_distances(&points, n, 2, 64, None, &Progress::none())
        .expect("nothing asked it to stop");
    assert_eq!(reported, silent);
    assert_eq!(reported_indices, silent.0);

    let flag = AtomicBool::new(true);
    let stopped = &Progress::none().cancelled_by(&flag);
    assert_eq!(
        forest
            .search_batch_with_distances(&points, n, 2, 64, None, stopped)
            .err(),
        Some(KdForestError::Cancelled)
    );
    assert_eq!(
        forest.search_batch(&points, n, 2, 64, None, stopped).err(),
        Some(KdForestError::Cancelled)
    );
}

/// Calibration counts its passes, at most one plus the bits in `n_points`,
/// in increasing order, and stops with `Cancelled` when asked to.
#[test]
fn calibration_counts_its_passes_and_stops_when_asked() {
    use crate::progress::{Event, Progress};
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    let dim = 8;
    let n = 1_000;
    let points = random_u8(n, dim, 82);
    let forest = KdForestU8::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let nq = 40;
    let sample = random_u8(nq, dim, 83);
    let exact: Vec<u32> = sample
        .chunks(dim)
        .map(|q| brute_force_nn(&points, dim, q))
        .collect();

    // 1,000 has 10 bits, so the search takes at most 11 passes.
    let most = 11;
    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            assert_eq!(unit, "pass");
            assert_eq!(total, Some(most));
            counts.lock().unwrap().push(done);
        }
    };
    let budget = forest
        .calibrate_max_leaf_checks(&sample, &exact, 0.9, &Progress::to(&sink))
        .expect("nothing asked it to stop");
    let counts = counts.into_inner().unwrap();
    // The first pass at the whole corpus, then one per halving.
    assert!(counts.len() >= 2, "too few passes: {counts:?}");
    assert!(counts.len() as u64 <= most, "too many passes: {counts:?}");
    assert_eq!(counts, (1..=counts.len() as u64).collect::<Vec<_>>());
    assert_eq!(
        budget,
        forest
            .calibrate_max_leaf_checks(&sample, &exact, 0.9, &Progress::none())
            .expect("nothing asked it to stop")
    );

    let flag = AtomicBool::new(true);
    assert_eq!(
        forest
            .calibrate_max_leaf_checks(&sample, &exact, 0.9, &Progress::none().cancelled_by(&flag))
            .err(),
        Some(KdForestError::Cancelled)
    );
}

// ── Refused input ───────────────────────────────────────────────────────

/// The argument an error names and its reason, for a call that refused its
/// input.
fn refused<T>(result: Result<T, KdForestError>) -> (&'static str, String) {
    match result.err() {
        Some(KdForestError::InvalidInput { name, reason }) => (name, reason),
        other => panic!("expected refused input, got {other:?}"),
    }
}

/// Four points of dimension 2 in two trees.
fn small_forest() -> KdForestU8 {
    let params = KdForestParams {
        num_trees: 2,
        ..KdForestParams::balanced()
    };
    KdForestU8::build(&[0, 0, 1, 1, 2, 2, 9, 9], 4, 2, params, &Progress::none()).unwrap()
}

#[test]
fn a_build_refuses_each_bad_argument() {
    let balanced = KdForestParams::balanced();
    let build = |points: &[u8], n, dim, params| {
        refused(KdForestU8::build(points, n, dim, params, &Progress::none()))
    };
    let wide = u16::MAX as usize + 1;
    assert_eq!(
        build(&[0; 7], 4, 2, balanced),
        (
            "points",
            "must hold 4 rows of 2 values, got 7 values".into()
        )
    );
    assert_eq!(
        build(&[], 1 << 31, 2, balanced),
        (
            "n_points",
            "must be at most 2147483647, the most a tree's u32 indexes allow, got 2147483648"
                .into()
        )
    );
    for dim in [0, wide] {
        let (name, reason) = build(&vec![0; dim], 1, dim, balanced);
        assert_eq!(name, "dim");
        assert!(
            reason.ends_with(&format!("from 1 to 65535, got {dim}")),
            "{reason}"
        );
    }
    for (name, params) in [
        (
            "num_trees",
            KdForestParams {
                num_trees: 0,
                ..balanced
            },
        ),
        (
            "split_dim_candidates",
            KdForestParams {
                split_dim_candidates: 0,
                ..balanced
            },
        ),
        (
            "leaf_size",
            KdForestParams {
                leaf_size: 0,
                ..balanced
            },
        ),
        (
            "num_trees",
            KdForestParams {
                num_trees: KdForestParams::MAX_NUM_TREES + 1,
                ..balanced
            },
        ),
    ] {
        assert_eq!(build(&[0; 8], 4, 2, params).0, name);
        assert_eq!(refused(params.validate()).0, name);
    }
    // The most trees there may be, and the widest dimension, build.
    let most = KdForestParams {
        num_trees: KdForestParams::MAX_NUM_TREES,
        ..balanced
    };
    let forest = KdForestU8::build(&[0; 8], 4, 2, most, &Progress::none()).unwrap();
    assert_eq!(forest.num_trees(), KdForestParams::MAX_NUM_TREES);
    let widest = u16::MAX as usize;
    assert!(KdForestU8::build(&vec![0; widest], 1, widest, balanced, &Progress::none()).is_ok());
}

/// Every search refuses a wrong query length and a cutoff that is no distance,
/// and the batches a `k` above the limit, which a single search answers with the
/// points there are.
#[test]
fn a_search_refuses_each_bad_argument() {
    let forest = small_forest();
    let none = &Progress::none();
    let batch = |queries: &[u8], n, k, max_dist| {
        let with_distances =
            refused(forest.search_batch_with_distances(queries, n, k, 8, max_dist, none));
        let ordered = forest.search_batch_with_distances_ordered(
            queries,
            n,
            k,
            8,
            max_dist,
            &(0..n as u32).collect::<Vec<_>>(),
            none,
        );
        assert_eq!(refused(ordered), with_distances);
        assert_eq!(
            refused(forest.search_batch(queries, n, k, 8, max_dist, none)),
            with_distances
        );
        with_distances
    };
    assert_eq!(
        batch(&[0; 5], 3, 1, None),
        (
            "queries",
            "must hold 3 rows of 2 values, got 5 values".into()
        )
    );
    assert_eq!(refused(forest.search(&[0; 3], 1, 8, None)).0, "query");
    for k in [MAX_NEIGHBORS + 1, usize::MAX] {
        assert_eq!(
            batch(&[0; 4], 2, k, None),
            ("k", format!("must be at most 1024, got {k}"))
        );
        assert_eq!(forest.search(&[0, 0], k, 8, None).unwrap().len(), 4);
    }
    let (ids, _) = forest
        .search_batch_with_distances(&[0; 4], 2, MAX_NEIGHBORS, 8, None, none)
        .unwrap();
    assert_eq!(ids.len(), 2 * MAX_NEIGHBORS);
    for max_dist in [-1.0, f32::NAN] {
        assert_eq!(batch(&[0; 4], 2, 1, Some(max_dist)).0, "max_dist");
        assert_eq!(
            refused(forest.search(&[0, 0], 1, 8, Some(max_dist))).0,
            "max_dist"
        );
    }
}

#[test]
fn an_order_that_is_no_permutation_is_refused() {
    let forest = small_forest();
    let queries = [0u8, 0, 2, 2, 9, 9];
    let search = |order: &[u32]| {
        forest.search_batch_with_distances_ordered(
            &queries,
            3,
            1,
            8,
            None,
            order,
            &Progress::none(),
        )
    };
    for (order, what) in [
        (&[0, 1][..], "has 2 entries"),
        (&[0, 1, 3], "entry 2 is 3"),
        (&[0, 1, 0], "entry 2 repeats 0"),
    ] {
        assert_eq!(
            refused(search(order)),
            (
                "order",
                format!("must be a permutation of 0..3, but {what}")
            )
        );
    }
    assert_eq!(search(&[2, 0, 1]).unwrap().0, [0, 2, 3]);
}

#[test]
fn a_tree_past_the_last_is_refused() {
    let forest = small_forest();
    assert_eq!(forest.tree_leaves(1).unwrap().0.len(), 4);
    assert_eq!(
        refused(forest.tree_leaves(2)),
        (
            "tree",
            "is out of range: the forest has 2 trees, got 2".into()
        )
    );
}

#[test]
fn a_calibration_refuses_each_bad_argument() {
    let forest = small_forest();
    let calibrate = |sample: &[u8], exact: &[u32], target| {
        refused(forest.calibrate_max_leaf_checks(sample, exact, target, &Progress::none())).0
    };
    assert_eq!(calibrate(&[0; 3], &[0, 1], 0.9), "sample_queries");
    assert_eq!(calibrate(&[0; 4], &[0, 4], 0.9), "exact_nn");
    for target in [-0.1, 1.1, f64::NAN] {
        assert_eq!(calibrate(&[0; 4], &[0, 1], target), "target_precision");
    }
}

/// A NaN or infinite coordinate has no place in the distance order, so an
/// `f32` build and every search refuse it.
#[test]
fn f32_coordinates_that_are_not_finite_are_refused() {
    let none = &Progress::none();
    let params = KdForestParams::balanced();
    let forest = KdForestF32::build(&[0.0, 0.0, 1.0, 1.0], 2, 2, params, none).unwrap();
    for bad in [f32::NAN, f32::INFINITY] {
        let values = [0.0, 0.0, 1.0, bad];
        assert_eq!(
            refused(KdForestF32::build(&values, 2, 2, params, none)),
            ("points", format!("must be finite, but value 3 is {bad}"))
        );
        assert_eq!(
            refused(forest.search_batch(&values, 2, 1, 8, None, none)).0,
            "queries"
        );
        assert_eq!(refused(forest.search(&values[2..], 1, 8, None)).0, "query");
        let calibrated = forest.calibrate_max_leaf_checks(&values, &[0, 1], 0.9, none);
        assert_eq!(refused(calibrated).0, "sample_queries");
    }
}

/// Behind [`NeighborIndex`] refused input and a cancel stay two errors, as
/// they are for the file-backed forest.
#[test]
fn the_index_error_tells_refused_input_from_a_cancel() {
    use std::sync::atomic::AtomicBool;

    let forest = small_forest();
    let index: &dyn NeighborIndex<u8> = &forest;
    let refused = index.search_batch_with_distances(&[0; 3], 1, 1, 8, None, &Progress::none());
    match refused.unwrap_err() {
        KdfError::InvalidQuery(why) => {
            assert_eq!(why, "queries must hold 1 rows of 2 values, got 3 values")
        }
        other => panic!("{other:?}"),
    }
    let flag = AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&flag);
    let stopped = index.search_batch_with_distances(&[0; 2], 1, 1, 8, None, &progress);
    assert!(matches!(stopped, Err(KdfError::Cancelled(_))));
}
