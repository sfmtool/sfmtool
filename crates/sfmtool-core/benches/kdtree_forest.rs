// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Benchmarks for the randomized kd-tree forest ANN index.
//!
//! Measures build time vs the number of trees, query throughput vs the
//! per-query budget (`L_max`), a batched 1-NN search against the exact
//! brute-force scanner, and a file-backed (`.kdf`) batch against the same batch
//! in memory. Uses synthetic 128-D `u8` descriptors (the SIFT shape) so the
//! bench is self-contained.
//!
//! Run with:
//!   cargo bench -p sfmtool-core --bench kdtree_forest

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use sfmtool_core::features::feature_match::descriptor::descriptor_distance_l2_squared;
use sfmtool_core::features::kdforest::{
    KdForestParams, KdForestU8, KdfOpenOptions, KdfWriteOptions, LazyKdForestU8,
};
use sfmtool_core::progress::Progress;
use std::hint::black_box;

const DIM: usize = 128;

/// Deterministic xorshift descriptor generator.
fn descriptors(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    let mut out = Vec::with_capacity(n * DIM);
    for _ in 0..n * DIM {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push((x & 0xFF) as u8);
    }
    out
}

fn bench_build(c: &mut Criterion) {
    let n = 20_000;
    let points = descriptors(n, 1);
    let mut group = c.benchmark_group("kdforest_build");
    for &t in &[1usize, 4, 8, 16] {
        let params = KdForestParams {
            num_trees: t,
            ..KdForestParams::balanced()
        };
        group.bench_with_input(BenchmarkId::from_parameter(t), &t, |b, _| {
            b.iter(|| {
                black_box(
                    KdForestU8::build(&points, n, DIM, params, &Progress::none())
                        .expect("nothing asked it to stop"),
                )
            });
        });
    }
    group.finish();
}

fn bench_query(c: &mut Criterion) {
    let n = 20_000;
    let points = descriptors(n, 1);
    let queries = descriptors(2_000, 2);
    let forest = KdForestU8::build(
        &points,
        n,
        DIM,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");

    let mut group = c.benchmark_group("kdforest_query_batch_2k");
    for &budget in &[32usize, 128, 512, 2048] {
        group.bench_with_input(
            BenchmarkId::from_parameter(budget),
            &budget,
            |b, &budget| {
                b.iter(|| {
                    black_box(
                        forest
                            .search_batch(&queries, 2_000, 2, budget, None, &Progress::none())
                            .expect("nothing asked it to stop"),
                    )
                });
            },
        );
    }
    group.finish();
}

fn bench_vs_bruteforce(c: &mut Criterion) {
    let n = 5_000;
    let points = descriptors(n, 1);
    let queries = descriptors(500, 2);
    let forest = KdForestU8::build(
        &points,
        n,
        DIM,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");

    // Both find the single nearest neighbor so the comparison is equal work.
    let mut group = c.benchmark_group("kdforest_match_500_queries");
    group.bench_function("forest_L128", |b| {
        b.iter(|| {
            black_box(
                forest
                    .search_batch(&queries, 500, 1, 128, None, &Progress::none())
                    .expect("nothing asked it to stop"),
            )
        });
    });
    group.bench_function("brute_force", |b| {
        b.iter(|| {
            let mut out = Vec::with_capacity(500);
            for q in queries.chunks(DIM) {
                let mut best = 0u32;
                let mut best_d = i64::MAX;
                for i in 0..n {
                    let d = descriptor_distance_l2_squared(q, &points[i * DIM..(i + 1) * DIM]);
                    if d < best_d {
                        best_d = d;
                        best = i as u32;
                    }
                }
                out.push(best);
            }
            black_box(out)
        });
    });
    group.finish();
}

fn bench_persistent(c: &mut Criterion) {
    let n = 20_000;
    let points = descriptors(n, 21);
    let queries = descriptors(256, 22);
    let forest = KdForestU8::build(
        &points,
        n,
        DIM,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corpus.kdf");
    forest
        .write_kdf(&path, None, &KdfWriteOptions::default(), &Progress::none())
        .unwrap();
    let paths = [("corpus_64k", path)];
    let workers: usize = std::env::var("KDF_BENCH_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    let mut group = c.benchmark_group("kdforest_persistent_query_256");
    for (name, path) in &paths {
        let lazy = LazyKdForestU8::open(
            path,
            KdfOpenOptions {
                cache_bytes: 64 << 20,
                max_in_flight_bytes: 4 << 20,
                max_chunk_bytes: 4 << 20,
                max_compressed_bytes: 4 << 20,
                query_workers: workers,
                ..Default::default()
            },
        )
        .unwrap();
        let expected = pool.install(|| {
            forest
                .search_batch_with_distances(&queries, 256, 2, 128, None, &Progress::none())
                .expect("nothing asked it to stop")
        });
        assert_eq!(
            lazy.search_batch_with_distances(&queries, 256, 2, 128, None, &Progress::none())
                .unwrap(),
            expected
        );
        lazy.reset_io_stats();
        let (_, _, traversal) = lazy
            .search_batch_with_stats(&queries, 256, 2, 128, None, &Progress::none())
            .unwrap();
        eprintln!(
            "{name} workers={workers} traversal={traversal:?} io={:?}",
            lazy.io_stats()
        );
        group.bench_function(*name, |b| {
            b.iter(|| {
                black_box(
                    lazy.search_batch_with_distances(
                        &queries,
                        256,
                        2,
                        128,
                        None,
                        &Progress::none(),
                    )
                    .unwrap(),
                )
            })
        });
    }
    group.bench_function("eager", |b| {
        b.iter(|| {
            pool.install(|| {
                black_box(
                    forest
                        .search_batch_with_distances(&queries, 256, 2, 128, None, &Progress::none())
                        .expect("nothing asked it to stop"),
                )
            })
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_build,
    bench_query,
    bench_vs_bruteforce,
    bench_persistent
);
criterion_main!(benches);
