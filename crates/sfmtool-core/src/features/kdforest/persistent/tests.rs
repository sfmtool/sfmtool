// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::features::kdforest::{KdForestParams, MAX_NEIGHBORS};

fn options() -> KdfOpenOptions {
    KdfOpenOptions {
        cache_bytes: 16 << 10,
        max_in_flight_bytes: 16 << 10,
        max_chunk_bytes: 16 << 10,
        max_metadata_bytes: 1 << 20,
        archive_readers: 2,
        ..Default::default()
    }
}

#[test]
fn eager_reassembly_rejects_cycles_and_missing_features() {
    let cycle = [
        Node::Internal {
            split_dim: 0,
            split_val: 1u8,
            left: 0,
            right: 1,
        },
        Node::Leaf { start: 0, len: 1 },
    ];
    assert!(validate_loaded_tree(&cycle, &[0], 1).is_err());
    assert!(validate_loaded_tree::<u8>(&[Node::Leaf { start: 0, len: 1 }], &[0], 2).is_err());
    assert!(validate_loaded_tree::<u8>(&[Node::Leaf { start: 0, len: 2 }], &[0, 0], 2).is_err());
}

#[test]
fn shared_reads_preserve_ties_and_reject_invalid_schedules() {
    let points = vec![7u8; 32 * 4];
    let forest = KdForest::build(
        &points,
        32,
        4,
        KdForestParams {
            num_trees: 4,
            leaf_size: 8,
            ..KdForestParams::balanced()
        },
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ties.kdf");
    let order: Vec<u32> = (0..32).rev().collect();
    forest
        .write_kdf_ordered(
            &path,
            None,
            &KdfWriteOptions {
                target_descriptor_block_bytes: 16,
                ..Default::default()
            },
            Some(&order),
            &Progress::none(),
        )
        .unwrap();
    let lazy = LazyKdForestU8::open(&path, KdfOpenOptions::default()).unwrap();
    let queries = vec![7u8; 3 * 4];
    let expected = forest
        .search_batch_with_distances(&queries, 3, 5, 128, None, &Progress::none())
        .expect("nothing asked it to stop");
    assert_eq!(
        lazy.search_batch_with_distances(&queries, 3, 5, 128, None, &Progress::none())
            .unwrap(),
        expected
    );
    assert_eq!(
        lazy.search_batch_with_distances_ordered(
            &queries,
            3,
            5,
            128,
            None,
            &[2, 0, 1],
            &Progress::none()
        )
        .unwrap(),
        expected
    );
    // With `k = 0` no row is moved, so a repeat that got past the check fails
    // here rather than sending the in-place reordering round forever.
    for order in [&[0, 0, 2][..], &[0, 1, 3][..]] {
        match lazy.search_batch_with_distances_ordered(
            &queries,
            3,
            0,
            128,
            None,
            order,
            &Progress::none(),
        ) {
            Err(KdfError::InvalidQuery(why)) => {
                assert!(why.starts_with("order must be a permutation"), "{why}")
            }
            other => panic!("{other:?}"),
        }
    }
    // A `k` above the limit is refused by every batch, and a single search
    // answers with the features there are.
    let progress = &Progress::none();
    let (ids, _) = lazy
        .search_batch_with_distances(&queries, 3, MAX_NEIGHBORS, 128, None, progress)
        .unwrap();
    assert_eq!(ids.len(), 3 * MAX_NEIGHBORS);
    let k = MAX_NEIGHBORS + 1;
    for result in [
        lazy.search_batch_with_distances(&queries, 3, k, 128, None, progress),
        lazy.search_batch_with_distances_ordered(&queries, 3, k, 128, None, &[2, 0, 1], progress),
        lazy.self_join_with_distances(k, 128, None, progress),
    ] {
        match result.unwrap_err() {
            KdfError::InvalidQuery(why) => assert_eq!(why, "k must be at most 1024, got 1025"),
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(
        lazy.search(&queries[..4], k, 128, None).unwrap().len(),
        lazy.len()
    );
}

#[test]
fn u8_file_queries_match_eager_results_and_checks() {
    let dim = 7;
    let n = 73;
    let points: Vec<u8> = (0..n * dim)
        .map(|i| ((i * 37 + i / 5) % 251) as u8)
        .collect();
    let forest = KdForest::build(
        &points,
        n,
        dim,
        KdForestParams {
            num_trees: 4,
            leaf_size: 5,
            seed: 77,
            ..KdForestParams::balanced()
        },
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let queries: Vec<u8> = (0..11 * dim).map(|i| ((i * 19 + 3) % 255) as u8).collect();
    {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("forest.kdf");
        forest
            .write_kdf(
                &path,
                None,
                &KdfWriteOptions {
                    target_descriptor_block_bytes: 19,
                    target_chunk_bytes: 240,
                    compression_level: 1,
                    origin_block_rows: 4,
                    ..Default::default()
                },
                &Progress::none(),
            )
            .unwrap();
        let lazy = LazyKdForestU8::open(&path, options()).unwrap();
        for (budget, query) in [0usize, 1, 7, 31, 1000]
            .into_iter()
            .flat_map(|b| queries.chunks(dim).map(move |q| (b, q)))
        {
            let expected = forest.search(query, 4, budget, Some(300.0)).unwrap();
            let (got, lazy_stats) = lazy
                .search_with_stats(query, 4, budget, Some(300.0))
                .unwrap();
            assert_eq!(got, expected, "budget={budget}");
            let mut scratch = crate::features::kdforest::search::SearchScratch::new(n);
            let mut eager_stats = crate::features::kdforest::search::QueryStats::default();
            forest.run_query(
                query,
                4,
                budget,
                Some(300.0),
                &mut scratch,
                &mut eager_stats,
            );
            assert_eq!(lazy_stats.checks, eager_stats.checks, "budget={budget}");
        }
        let expected = forest
            .search_batch_with_distances(&queries, 11, 3, 30, None, &Progress::none())
            .expect("nothing asked it to stop");
        let got = lazy
            .search_batch_with_distances(&queries, 11, 3, 30, None, &Progress::none())
            .unwrap();
        assert_eq!(got, expected);
        let order = [3, 0, 9, 2, 10, 1, 4, 8, 5, 7, 6];
        assert_eq!(
            lazy.search_batch_with_distances_ordered(
                &queries,
                11,
                3,
                30,
                None,
                &order,
                &Progress::none()
            )
            .unwrap(),
            expected
        );
        assert_eq!(
            lazy.search_batch_with_distances(&queries, 11, 0, 30, None, &Progress::none())
                .unwrap(),
            (Vec::new(), Vec::new())
        );
        for k in [0, 3, 80] {
            assert_eq!(
                lazy.self_join_with_distances(k, 30, None, &Progress::none())
                    .unwrap(),
                forest
                    .search_batch_with_distances(&points, n, k, 30, None, &Progress::none())
                    .expect("nothing asked it to stop")
            );
        }
    }
}

/// A forest reloaded from a file answers exactly as the one written did.
///
/// This is what makes the file an index rather than a cache of one: the
/// topology, leaf membership and feature IDs all survive the round trip, so
/// no rebuild is needed and no randomization has to be reproduced. Checked in
/// The descriptor corpus and topology are both restored without rebuilding.
#[test]
fn a_forest_reloaded_from_a_file_answers_identically() {
    let dim = 7;
    let n = 200;
    let points: Vec<u8> = (0..n * dim)
        .map(|i| ((i * 31 + i / 3) % 251) as u8)
        .collect();
    let forest = KdForest::build(
        &points,
        n,
        dim,
        KdForestParams {
            num_trees: 3,
            leaf_size: 8,
            seed: 5,
            ..KdForestParams::balanced()
        },
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let queries: Vec<u8> = (0..9 * dim).map(|i| ((i * 17 + 5) % 255) as u8).collect();

    {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("round.kdf");
        forest
            .write_kdf(
                &path,
                None,
                &KdfWriteOptions {
                    target_descriptor_block_bytes: 21,
                    target_chunk_bytes: 300,
                    compression_level: 1,
                    origin_block_rows: 8,
                    ..Default::default()
                },
                &Progress::none(),
            )
            .unwrap();
        let reloaded =
            KdForest::<u8>::read_kdf(&path, KdfOpenOptions::default(), &Progress::none()).unwrap();

        assert_eq!(reloaded.len(), forest.len());
        assert_eq!(reloaded.dim(), forest.dim());
        assert_eq!(
            reloaded.params().num_trees,
            3,
            "params came from provenance"
        );
        assert_eq!(reloaded.params().leaf_size, 8);
        for (budget, query) in [0usize, 3, 40, 500]
            .into_iter()
            .flat_map(|b| queries.chunks(dim).map(move |q| (b, q)))
        {
            assert_eq!(
                reloaded.search(query, 4, budget, None).unwrap(),
                forest.search(query, 4, budget, None).unwrap(),
                "budget={budget}"
            );
        }
        // The corpus itself must survive, not merely the topology.
        let batch = reloaded
            .search_batch_with_distances(&points, n, 1, 200, None, &Progress::none())
            .expect("nothing asked it to stop");
        let want = forest
            .search_batch_with_distances(&points, n, 1, 200, None, &Progress::none())
            .expect("nothing asked it to stop");
        assert_eq!(batch, want);
    }
}

#[test]
fn f32_signed_zero_and_cutoff_match_eager() {
    let points = vec![-0.0f32, 0.0, 1.0, 1.0, -1.0, -1.0, 2.0, 2.0];
    let forest = KdForest::build(
        &points,
        4,
        2,
        KdForestParams {
            num_trees: 2,
            leaf_size: 1,
            ..KdForestParams::balanced()
        },
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("float.kdf");
        forest
            .write_kdf(
                &path,
                None,
                &KdfWriteOptions {
                    target_descriptor_block_bytes: 8,
                    target_chunk_bytes: 100,
                    compression_level: 1,
                    origin_block_rows: 4,
                    ..Default::default()
                },
                &Progress::none(),
            )
            .unwrap();
        let lazy = LazyKdForestF32::open(&path, options()).unwrap();
        for q in [[0.0, 0.0], [-0.0, 0.0], [0.5, 0.5]] {
            assert_eq!(
                lazy.search(&q, 3, 20, Some(f32::INFINITY)).unwrap(),
                forest.search(&q, 3, 20, Some(f32::INFINITY)).unwrap()
            );
        }
        assert!(lazy.search(&[f32::NAN, 0.0], 1, 1, None).is_err());
        assert!(lazy.search(&[0.0, 0.0], 1, 1, Some(-1.0)).is_err());
        // A NaN is refused in a batch too, also when no neighbour is asked for.
        for k in [0, 1] {
            let queries = [0.0, 0.0, f32::NAN, 0.0];
            assert!(matches!(
                lazy.search_batch_with_distances(&queries, 2, k, 1, None, &Progress::none()),
                Err(KdfError::InvalidQuery(_))
            ));
        }
        // The ordered batch refuses a NaN and a missing value.
        for queries in [&[0.0, 0.0, f32::NAN, 0.0][..], &[0.0; 3]] {
            assert!(matches!(
                lazy.search_batch_with_distances_ordered(
                    queries,
                    2,
                    1,
                    1,
                    None,
                    &[1, 0],
                    &Progress::none()
                ),
                Err(KdfError::InvalidQuery(_))
            ));
        }
    }
}

#[test]
fn concurrent_small_cache_eviction_completes_with_parity() {
    let dim = 16;
    let n = 160;
    let points: Vec<u8> = (0..n * dim)
        .map(|i| ((i * 43 + i / 11) % 256) as u8)
        .collect();
    let forest = KdForest::build(
        &points,
        n,
        dim,
        KdForestParams {
            num_trees: 4,
            leaf_size: 4,
            seed: 8,
            ..KdForestParams::balanced()
        },
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("eviction.kdf");
    forest
        .write_kdf(
            &path,
            None,
            &KdfWriteOptions {
                target_descriptor_block_bytes: 64,
                target_chunk_bytes: 300,
                compression_level: 1,
                origin_block_rows: 4,
                ..Default::default()
            },
            &Progress::none(),
        )
        .unwrap();
    let lazy = std::sync::Arc::new(
        LazyKdForestU8::open(
            &path,
            KdfOpenOptions {
                cache_bytes: 700,
                max_in_flight_bytes: 700,
                max_chunk_bytes: 700,
                max_compressed_bytes: 1 << 20,
                max_metadata_bytes: 1 << 20,
                archive_readers: 2,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    assert_eq!(
        lazy.io_stats().read_calls,
        0,
        "open must not read descriptor blocks"
    );
    let expected = forest.search(&points[32..48], 3, 40, None).unwrap();
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let lazy = lazy.clone();
            let barrier = barrier.clone();
            let q = points[32..48].to_vec();
            std::thread::spawn(move || {
                barrier.wait();
                lazy.search(&q, 3, 40, None).unwrap()
            })
        })
        .collect();
    for thread in threads {
        assert_eq!(thread.join().unwrap(), expected);
    }
    let stats = lazy.io_stats();
    assert!(stats.evictions > 0);
    assert!(stats.peak_resident_bytes <= 700);
    assert_eq!(stats.in_flight_bytes, 0);
}

/// The file-backed forest's three batches and its self-join each count their
/// answered queries up to the whole batch, in increasing order, answer what
/// they answer without a sink, and stop with `KdfError::Cancelled` and no
/// table when asked to.
#[test]
fn the_file_backed_batches_count_their_queries_and_stop_when_asked() {
    use crate::progress::Event;
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    let dim = 8;
    let n = 2_500;
    let points: Vec<u8> = (0..n * dim)
        .map(|i| ((i * 59 + i / 7) % 253) as u8)
        .collect();
    let forest = KdForest::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("progress.kdf");
    forest
        .write_kdf(&path, None, &KdfWriteOptions::default(), &Progress::none())
        .unwrap();
    let lazy = LazyKdForestU8::open(&path, KdfOpenOptions::default()).unwrap();
    let order: Vec<u32> = (0..n as u32).rev().collect();

    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            assert_eq!(unit, "descriptor");
            assert_eq!(total, Some(n as u64));
            counts.lock().unwrap().push(done);
        }
    };
    let reported = Progress::to(&sink);
    let silent = Progress::none();
    let flag = AtomicBool::new(true);
    let stopped = Progress::none().cancelled_by(&flag);

    let batch = |call: usize, progress: &Progress<'_>| match call {
        0 => lazy.search_batch_with_distances(&points, n, 2, 64, None, progress),
        1 => lazy.search_batch_with_distances_ordered(&points, n, 2, 64, None, &order, progress),
        2 => lazy
            .search_batch_with_stats(&points, n, 2, 64, None, progress)
            .map(|(indices, distances, _)| (indices, distances)),
        _ => lazy.self_join_with_distances(2, 64, None, progress),
    };

    let expected = batch(0, &silent).unwrap();
    for call in 0..4 {
        counts.lock().unwrap().clear();
        assert_eq!(batch(call, &reported).unwrap(), expected, "call {call}");
        // Two steps of 1,024 queries, then the whole batch.
        assert_eq!(
            *counts.lock().unwrap(),
            [1024, 2048, n as u64],
            "call {call}"
        );
        assert_eq!(batch(call, &silent).unwrap(), expected, "call {call}");
        assert!(
            matches!(batch(call, &stopped), Err(KdfError::Cancelled(_))),
            "call {call}"
        );
    }
}

/// A batch or a self-join called from a rayon worker runs on that worker alone,
/// though the other threads of its pool are free, so the worker never waits and
/// a parallel loop whose items each search the forest does not run one item
/// inside another. It answers, counts and stops as it does from a thread that is
/// no worker.
///
/// The count is reported from the thread that answered a step's last query. A
/// loop that other threads took a part of would report steps from them.
#[test]
fn a_batch_called_from_a_rayon_worker_runs_on_that_worker_alone() {
    use crate::progress::Event;
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    let dim = 8;
    let steps = 16;
    let n = steps * BATCH_REPORT_EVERY;
    let points: Vec<u8> = (0..n * dim)
        .map(|i| ((i * 59 + i / 7) % 253) as u8)
        .collect();
    let forest = KdForest::build(
        &points,
        n,
        dim,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("worker.kdf");
    forest
        .write_kdf(&path, None, &KdfWriteOptions::default(), &Progress::none())
        .unwrap();
    let lazy = LazyKdForestU8::open(&path, KdfOpenOptions::default()).unwrap();
    let order: Vec<u32> = (0..n as u32).rev().collect();

    type Answer = Result<(Vec<u32>, Vec<f32>, Option<LazyQueryStats>), KdfError>;
    let batch = |call: usize, progress: &Progress<'_>| -> Answer {
        match call {
            0 => lazy
                .search_batch_with_stats(&points, n, 2, 2, None, progress)
                .map(|(i, d, stats)| (i, d, Some(stats))),
            1 => lazy
                .search_batch_with_distances_ordered(&points, n, 2, 2, None, &order, progress)
                .map(|(i, d)| (i, d, None)),
            _ => lazy
                .self_join_with_distances(2, 2, None, progress)
                .map(|(i, d)| (i, d, None)),
        }
    };
    let flag = AtomicBool::new(true);
    let stopped = Progress::none().cancelled_by(&flag);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for call in 0..3 {
        let expected = batch(call, &Progress::none()).unwrap();
        let reports = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Count { done, .. } = event {
                let from = std::thread::current().id();
                reports.lock().unwrap().push((done, from));
            }
        };
        let (answer, caller) = pool.install(|| {
            let answer = batch(call, &Progress::to(&sink)).unwrap();
            (answer, std::thread::current().id())
        });
        assert_eq!(answer, expected, "call {call}");
        let (counts, from): (Vec<u64>, Vec<_>) = reports.into_inner().unwrap().into_iter().unzip();
        let elsewhere = from.iter().filter(|&&id| id != caller).count();
        assert_eq!(elsewhere, 0, "call {call}: of {} reports", from.len());
        let mut wanted: Vec<u64> = (1..=steps as u64)
            .map(|step| step * BATCH_REPORT_EVERY as u64)
            .collect();
        // The end is reported again, for a batch that ends inside a step.
        wanted.push(n as u64);
        assert_eq!(counts, wanted, "call {call}");
        assert!(
            matches!(
                pool.install(|| batch(call, &stopped)),
                Err(KdfError::Cancelled(_))
            ),
            "call {call}"
        );
    }
}

/// Reading a whole `.kdf` counts every tree chunk and descriptor block it
/// decodes, as `block`, up to their sum in increasing order, and a cancel
/// stops it with `KdfError::Cancelled` rather than a forest.
#[test]
fn read_kdf_counts_its_blocks_and_stops_when_asked() {
    use crate::progress::Event;
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    let dim = 4;
    let n = 64;
    let points: Vec<u8> = (0..n * dim).map(|i| ((i * 37 + 11) % 251) as u8).collect();
    let forest = KdForest::build(
        &points,
        n,
        dim,
        KdForestParams {
            num_trees: 2,
            leaf_size: 4,
            ..KdForestParams::balanced()
        },
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("count.kdf");
    forest
        .write_kdf(
            &path,
            None,
            &KdfWriteOptions {
                target_descriptor_block_bytes: 64,
                target_chunk_bytes: 200,
                ..Default::default()
            },
            &Progress::none(),
        )
        .unwrap();
    let file = KdfFile::<u8>::open(&path, KdfOpenOptions::default()).unwrap();
    let chunks: usize = (0..file.tree_count())
        .map(|t| file.chunk_count(t).unwrap())
        .sum();
    let blocks = file.descriptor_block_shape().1;
    assert!(chunks > 2 && blocks > 1, "{chunks} chunks, {blocks} blocks");
    let total = (chunks + blocks) as u64;

    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            assert_eq!(unit, "block");
            counts.lock().unwrap().push((done, total));
        }
    };
    let read =
        KdForest::<u8>::read_kdf(&path, KdfOpenOptions::default(), &Progress::to(&sink)).unwrap();
    assert_eq!(read.len(), n);
    let expected: Vec<_> = (0..=total).map(|done| (done, Some(total))).collect();
    assert_eq!(*counts.lock().unwrap(), expected);

    let flag = AtomicBool::new(true);
    let cancelled = KdForest::<u8>::read_kdf(
        &path,
        KdfOpenOptions::default(),
        &Progress::none().cancelled_by(&flag),
    );
    assert!(
        matches!(cancelled, Err(KdfError::Cancelled(_))),
        "{:?}",
        cancelled.err()
    );

    // A cancel after the first chunk stops the read part way through.
    let late = AtomicBool::new(false);
    let cancel_after_one = |event: Event<'_>| {
        if let Event::Count { done: 1, .. } = event {
            late.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    let cancelled = KdForest::<u8>::read_kdf(
        &path,
        KdfOpenOptions::default(),
        &Progress::to(&cancel_after_one).cancelled_by(&late),
    );
    assert!(
        matches!(cancelled, Err(KdfError::Cancelled(_))),
        "{:?}",
        cancelled.err()
    );
}
