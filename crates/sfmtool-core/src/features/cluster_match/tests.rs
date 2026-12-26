// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the background-floor track-cluster matcher.

use super::*;
use ndarray::ArrayView2;
use rand::rngs::StdRng;
use rand::RngExt;
use rand::SeedableRng;

const DIM: usize = 128;
const N_IMAGES: usize = 4;
const N_POINTS: usize = 6;
const N_BACKGROUND: usize = 20;

/// Synthetic corpus: `N_POINTS` planted 3-D points observed in every one of
/// `N_IMAGES` images (base descriptor + small jitter), plus `N_BACKGROUND`
/// scattered background descriptors per image. Each image's rows start with
/// the planted observations, so a planted row's feature index equals its
/// point id.
fn synthetic_corpus(seed: u64) -> (Vec<u8>, Vec<u32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let bases: Vec<Vec<u8>> = (0..N_POINTS)
        .map(|_| (0..DIM).map(|_| rng.random_range(0..=u8::MAX)).collect())
        .collect();

    let mut corpus = Vec::new();
    let mut image_starts = vec![0u32];
    for _ in 0..N_IMAGES {
        for base in &bases {
            for &v in base {
                let jitter = rng.random_range(-2i16..=2i16);
                corpus.push((v as i16 + jitter).clamp(0, 255) as u8);
            }
        }
        for _ in 0..N_BACKGROUND {
            for _ in 0..DIM {
                corpus.push(rng.random_range(0..=u8::MAX));
            }
        }
        image_starts.push((corpus.len() / DIM) as u32);
    }
    (corpus, image_starts)
}

/// Exact-search params (single leaf spanning the corpus) so the tests exercise
/// the membership rule, not forest recall.
fn exact_params(n: usize) -> BackgroundFloorParams {
    BackgroundFloorParams {
        d: 16,
        forest: KdForestParams {
            num_trees: 1,
            leaf_size: n,
            max_leaf_checks: n,
            ..KdForestParams::balanced()
        },
        ..BackgroundFloorParams::default()
    }
}

fn corpus_view(corpus: &[u8]) -> ArrayView2<'_, u8> {
    ArrayView2::from_shape((corpus.len() / DIM, DIM), corpus).unwrap()
}

#[test]
fn recovers_planted_points_as_clusters() {
    let (corpus, image_starts) = synthetic_corpus(7);
    let n = corpus.len() / DIM;
    let clusters = background_floor_clusters(
        corpus_view(&corpus),
        &image_starts,
        &exact_params(n),
        &Progress::none(),
    )
    .unwrap();

    let starts = clusters.cluster_starts.as_slice().unwrap();
    assert_eq!(starts.len() - 1, N_POINTS, "one cluster per planted point");
    for c in 0..starts.len() - 1 {
        let lo = starts[c] as usize;
        let hi = starts[c + 1] as usize;
        assert_eq!(hi - lo, N_IMAGES, "each point observed in every image");
        // All members of a cluster carry the same planted point id (their
        // feature index), so no cluster mixes two planted points.
        let feats = &clusters.member_features.as_slice().unwrap()[lo..hi];
        assert!(feats.iter().all(|&f| f == feats[0]));
        assert!(
            (feats[0] as usize) < N_POINTS,
            "background row in a cluster"
        );
    }
}

#[test]
fn cluster_invariants_hold() {
    let (corpus, image_starts) = synthetic_corpus(11);
    let n = corpus.len() / DIM;
    let params = exact_params(n);
    let clusters = background_floor_clusters(
        corpus_view(&corpus),
        &image_starts,
        &params,
        &Progress::none(),
    )
    .unwrap();

    let starts = clusters.cluster_starts.as_slice().unwrap();
    let images = clusters.member_images.as_slice().unwrap();
    let features = clusters.member_features.as_slice().unwrap();

    assert_eq!(starts[0], 0);
    assert!(starts.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(*starts.last().unwrap() as usize, images.len());
    assert_eq!(images.len(), features.len());

    let mut seen = std::collections::HashSet::new();
    for c in 0..starts.len() - 1 {
        let lo = starts[c] as usize;
        let hi = starts[c + 1] as usize;
        let members = &images[lo..hi];
        // Sorted by image, at most one feature per image.
        assert!(members.windows(2).all(|w| w[0] < w[1]));
        // Spans at least min_size images.
        assert!(hi - lo >= params.min_size);
        // Disjoint: no (image, feature) appears in two clusters.
        for m in lo..hi {
            assert!(
                seen.insert((images[m], features[m])),
                "feature claimed twice"
            );
        }
    }
}

#[test]
fn conversion_expands_each_cluster_pairwise() {
    let (corpus, image_starts) = synthetic_corpus(13);
    let n = corpus.len() / DIM;
    let view = corpus_view(&corpus);
    let clusters =
        background_floor_clusters(view, &image_starts, &exact_params(n), &Progress::none())
            .unwrap();
    let pairs =
        clusters_to_pair_matches(&clusters, view, &image_starts, &Progress::none()).unwrap();

    // Exactly sum C(m, 2) emitted matches.
    let starts = clusters.cluster_starts.as_slice().unwrap();
    let expected: usize = starts
        .windows(2)
        .map(|w| {
            let m = (w[1] - w[0]) as usize;
            m * (m - 1) / 2
        })
        .sum();
    assert_eq!(pairs.match_feature_indexes.nrows(), expected);
    assert_eq!(pairs.match_descriptor_distances.len(), expected);
    let total: u32 = pairs.match_counts.iter().sum();
    assert_eq!(total as usize, expected);

    // Pairs are sorted ascending with i < j.
    let ip = &pairs.image_index_pairs;
    for p in 0..ip.nrows() {
        assert!(ip[[p, 0]] < ip[[p, 1]]);
        if p > 0 {
            assert!((ip[[p - 1, 0]], ip[[p - 1, 1]]) < (ip[[p, 0]], ip[[p, 1]]));
        }
    }

    // One-to-one per image pair and true (non-squared) L2 distances.
    let mut offset = 0usize;
    for p in 0..ip.nrows() {
        let count = pairs.match_counts[p] as usize;
        let mut lo_seen = std::collections::HashSet::new();
        let mut hi_seen = std::collections::HashSet::new();
        for m in offset..offset + count {
            let feat_lo = pairs.match_feature_indexes[[m, 0]];
            let feat_hi = pairs.match_feature_indexes[[m, 1]];
            assert!(lo_seen.insert(feat_lo), "feat_lo repeats within a pair");
            assert!(hi_seen.insert(feat_hi), "feat_hi repeats within a pair");

            let row_lo = (image_starts[ip[[p, 0]] as usize] + feat_lo) as usize;
            let row_hi = (image_starts[ip[[p, 1]] as usize] + feat_hi) as usize;
            let expected_dist = l2_distance(view.row(row_lo), view.row(row_hi));
            assert_eq!(pairs.match_descriptor_distances[m], expected_dist);
        }
        offset += count;
    }
}

#[test]
fn wide_radius_alpha_keeps_invariants() {
    // `alpha >= 1` widens the radius past the background floor itself, so the
    // candidate buffers must be sized for the full query width `d + 1`, not `d`
    // (with a forest self-miss every column can be a kept candidate). Exercise
    // that path and confirm the cluster invariants still hold.
    let (corpus, image_starts) = synthetic_corpus(23);
    let n = corpus.len() / DIM;
    let params = BackgroundFloorParams {
        alpha: 1.5,
        ..exact_params(n)
    };
    let clusters = background_floor_clusters(
        corpus_view(&corpus),
        &image_starts,
        &params,
        &Progress::none(),
    )
    .unwrap();

    let starts = clusters.cluster_starts.as_slice().unwrap();
    let images = clusters.member_images.as_slice().unwrap();
    let features = clusters.member_features.as_slice().unwrap();
    assert_eq!(starts[0], 0);
    assert_eq!(*starts.last().unwrap() as usize, images.len());
    let mut seen = std::collections::HashSet::new();
    for c in 0..starts.len() - 1 {
        let lo = starts[c] as usize;
        let hi = starts[c + 1] as usize;
        assert!(images[lo..hi].windows(2).all(|w| w[0] < w[1]));
        assert!(hi - lo >= params.min_size);
        for m in lo..hi {
            assert!(
                seen.insert((images[m], features[m])),
                "feature claimed twice"
            );
        }
    }
    // The planted points still cluster across all images.
    assert!(starts.len() > N_POINTS);
}

#[test]
fn min_size_filters_clusters_below_threshold() {
    // Each planted point spans exactly N_IMAGES images; require more and no
    // cluster can qualify, so the matcher records nothing.
    let (corpus, image_starts) = synthetic_corpus(29);
    let n = corpus.len() / DIM;
    let params = BackgroundFloorParams {
        min_size: N_IMAGES + 1,
        ..exact_params(n)
    };
    let clusters = background_floor_clusters(
        corpus_view(&corpus),
        &image_starts,
        &params,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(clusters.cluster_starts.as_slice().unwrap(), &[0]);
    assert!(clusters.member_images.is_empty());
    assert!(clusters.member_features.is_empty());
}

#[test]
fn validation_errors() {
    let params = BackgroundFloorParams::default();

    let empty: Vec<u8> = Vec::new();
    let view = ArrayView2::from_shape((0, DIM), &empty).unwrap();
    assert_eq!(
        background_floor_clusters(view, &[0], &params, &Progress::none()).unwrap_err(),
        ClusterMatchError::EmptyCorpus
    );

    // N <= d: the floor rank does not exist.
    let small = vec![0u8; 10 * DIM];
    let view = ArrayView2::from_shape((10, DIM), &small).unwrap();
    assert_eq!(
        background_floor_clusters(view, &[0, 5, 10], &params, &Progress::none()).unwrap_err(),
        ClusterMatchError::CorpusSmallerThanFloor { n: 10, d: params.d }
    );

    // The k-NN query is one wider than d, so d stops one short of its limit.
    for (d, want) in [
        (1024, ClusterMatchError::FloorRankTooLarge { d: 1024 }),
        (
            1023,
            ClusterMatchError::CorpusSmallerThanFloor { n: 10, d: 1023 },
        ),
    ] {
        let params = BackgroundFloorParams {
            d,
            ..BackgroundFloorParams::default()
        };
        assert_eq!(
            background_floor_clusters(view, &[0, 5, 10], &params, &Progress::none()).unwrap_err(),
            want
        );
    }

    let (corpus, _) = synthetic_corpus(3);
    let n = corpus.len() / DIM;
    let view = corpus_view(&corpus);
    for bad in [
        vec![1u32, n as u32],                 // does not start at 0
        vec![0u32, (n / 2) as u32],           // does not end at N
        vec![0u32, n as u32, (n / 2) as u32], // decreasing
        vec![0u32],                           // no images
    ] {
        assert_eq!(
            background_floor_clusters(view, &bad, &exact_params(n), &Progress::none()).unwrap_err(),
            ClusterMatchError::BadOffsets { n }
        );
    }
}

/// What the forest refuses reaches the matcher's caller as an error.
#[test]
fn input_the_forest_refuses_is_an_error() {
    let corpus = [0u8; 12];
    let match_with = |shape: (usize, usize), num_trees| {
        let mut params = BackgroundFloorParams {
            d: 1,
            ..BackgroundFloorParams::default()
        };
        params.forest.num_trees = num_trees;
        let view = ArrayView2::from_shape(shape, &corpus[..shape.0 * shape.1]).unwrap();
        let starts = [0, 1, shape.0 as u32];
        match background_floor_clusters(view, &starts, &params, &Progress::none()) {
            Err(ClusterMatchError::Forest(KdForestError::InvalidInput { name, .. })) => name,
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(match_with((3, 4), 0), "num_trees");
    assert_eq!(match_with((3, 0), 1), "dim");
}

/// Two images of two rows each, so `image_starts = [0, 2, 4]`.
fn two_image_corpus() -> (Vec<u8>, Vec<u32>) {
    let corpus: Vec<u8> = (0..4 * DIM).map(|i| (i % 251) as u8).collect();
    (corpus, vec![0, 2, 4])
}

fn clusters_of(starts: Vec<u32>, images: Vec<u32>, features: Vec<u32>) -> Clusters {
    Clusters {
        cluster_starts: Array1::from_vec(starts),
        member_images: Array1::from_vec(images),
        member_features: Array1::from_vec(features),
    }
}

#[test]
fn conversion_refuses_inconsistent_clusters() {
    let (corpus, image_starts) = two_image_corpus();
    let view = corpus_view(&corpus);
    let expand = |c: &Clusters| {
        clusters_to_pair_matches(c, view, &image_starts, &Progress::none()).unwrap_err()
    };

    assert_eq!(
        expand(&clusters_of(vec![0, 2], vec![0, 1], vec![0])),
        ClusterMatchError::MemberLengthMismatch {
            images: 2,
            features: 1
        }
    );
    for bad_starts in [
        vec![],        // no offsets
        vec![1, 2],    // does not start at 0
        vec![0, 3],    // ends past M
        vec![0, 1],    // ends before M
        vec![0, 2, 1], // decreasing
    ] {
        assert_eq!(
            expand(&clusters_of(bad_starts, vec![0, 1], vec![0, 0])),
            ClusterMatchError::BadClusterOffsets { members: 2 }
        );
    }
    // An image past `image_starts`.
    assert_eq!(
        expand(&clusters_of(vec![0, 2], vec![0, 2], vec![0, 0])),
        ClusterMatchError::MemberOutOfRange {
            member: 1,
            image: 2,
            feature: 0
        }
    );
    // A feature one past its image's rows, which is a row of the next image.
    assert_eq!(
        expand(&clusters_of(vec![0, 2], vec![0, 1], vec![2, 0])),
        ClusterMatchError::MemberOutOfRange {
            member: 0,
            image: 0,
            feature: 2
        }
    );
    // A feature whose row would overflow `u32` when added to its image's start.
    assert_eq!(
        expand(&clusters_of(vec![0, 2], vec![0, 1], vec![0, u32::MAX])),
        ClusterMatchError::MemberOutOfRange {
            member: 1,
            image: 1,
            feature: u32::MAX
        }
    );
}

#[test]
fn conversion_refuses_offsets_that_disagree_with_the_descriptors() {
    let (corpus, _) = two_image_corpus();
    let view = corpus_view(&corpus);
    let clusters = clusters_of(vec![0, 2], vec![0, 1], vec![0, 0]);
    for bad in [vec![0u32, 2, 5], vec![0u32, 2], vec![0u32], vec![]] {
        assert_eq!(
            clusters_to_pair_matches(&clusters, view, &bad, &Progress::none()).unwrap_err(),
            ClusterMatchError::BadOffsets { n: 4 }
        );
    }
}

#[test]
fn conversion_reads_clusters_of_any_layout() {
    let (corpus, image_starts) = two_image_corpus();
    let view = corpus_view(&corpus);
    let expected = clusters_to_pair_matches(
        &clusters_of(vec![0, 2], vec![0, 1], vec![1, 0]),
        view,
        &image_starts,
        &Progress::none(),
    )
    .unwrap();

    // The same clusters held with negative strides: `cluster_starts` and
    // `member_images` reversed, `member_features` every second entry of a
    // reversed array.
    let mut starts = Array1::from_vec(vec![2u32, 0]);
    starts.invert_axis(ndarray::Axis(0));
    let mut images = Array1::from_vec(vec![1u32, 0]);
    images.invert_axis(ndarray::Axis(0));
    let mut features = Array1::from_vec(vec![0u32, 9, 1, 9]);
    features.invert_axis(ndarray::Axis(0));
    let features_strided = features.slice_move(ndarray::s![1..;2]);
    assert!(starts.as_slice().is_none() && images.as_slice().is_none());
    assert!(features_strided.as_slice().is_none());
    assert_eq!(features_strided.to_vec(), vec![1, 0]);

    let pairs = clusters_to_pair_matches(
        &Clusters {
            cluster_starts: starts,
            member_images: images,
            member_features: features_strided,
        },
        view,
        &image_starts,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(pairs.image_index_pairs, expected.image_index_pairs);
    assert_eq!(pairs.match_counts, expected.match_counts);
    assert_eq!(pairs.match_feature_indexes, expected.match_feature_indexes);
    assert_eq!(
        pairs.match_descriptor_distances,
        expected.match_descriptor_distances
    );
}

#[test]
fn conversion_orders_each_pair_and_skips_members_on_one_image() {
    // Three images of two rows each: image i's feature f is row 2i + f.
    let corpus: Vec<u8> = (0..6 * DIM).map(|i| (i % 251) as u8).collect();
    let image_starts = vec![0u32, 2, 4, 6];
    let view = corpus_view(&corpus);
    // Cluster 0 lists image 2 before image 0 and holds two members of image
    // 2; cluster 1 lists image 1 before image 0.
    let clusters = clusters_of(vec![0, 3, 5], vec![2, 0, 2, 1, 0], vec![0, 1, 1, 1, 0]);
    let pairs =
        clusters_to_pair_matches(&clusters, view, &image_starts, &Progress::none()).unwrap();

    assert_eq!(pairs.image_index_pairs.as_slice().unwrap(), &[0, 1, 0, 2]);
    assert_eq!(pairs.match_counts.as_slice().unwrap(), &[1, 2]);
    assert_eq!(
        pairs.match_feature_indexes.as_slice().unwrap(),
        &[0, 1, 1, 0, 1, 1]
    );
    // Each distance is that of the two rows the match names.
    let row = |r: usize| view.row(r);
    let expected = [
        l2_distance(row(0), row(3)),
        l2_distance(row(1), row(4)),
        l2_distance(row(1), row(5)),
    ];
    assert_eq!(
        pairs.match_descriptor_distances.as_slice().unwrap(),
        &expected
    );
    assert!(expected.iter().all(|&d| d > 0.0));
}

#[test]
fn deterministic_across_runs() {
    let (corpus, image_starts) = synthetic_corpus(17);
    let n = corpus.len() / DIM;
    let view = corpus_view(&corpus);
    let params = exact_params(n);

    let c1 = background_floor_clusters(view, &image_starts, &params, &Progress::none()).unwrap();
    let c2 = background_floor_clusters(view, &image_starts, &params, &Progress::none()).unwrap();
    assert_eq!(c1.cluster_starts, c2.cluster_starts);
    assert_eq!(c1.member_images, c2.member_images);
    assert_eq!(c1.member_features, c2.member_features);

    let p1 = clusters_to_pair_matches(&c1, view, &image_starts, &Progress::none()).unwrap();
    let p2 = clusters_to_pair_matches(&c2, view, &image_starts, &Progress::none()).unwrap();
    assert_eq!(p1.image_index_pairs, p2.image_index_pairs);
    assert_eq!(p1.match_counts, p2.match_counts);
    assert_eq!(p1.match_feature_indexes, p2.match_feature_indexes);
    assert_eq!(p1.match_descriptor_distances, p2.match_descriptor_distances);
}

#[test]
fn external_neighbor_indexes_are_validated() {
    let params = BackgroundFloorParams {
        d: 1,
        ..Default::default()
    };
    let table = NeighborTable {
        indexes: vec![0, 2, 1, 0],
        distances_sq: vec![0.0; 4],
        width: 2,
    };
    assert!(matches!(
        background_floor_clusters_from_neighbors(2, &[0, 1, 2], &params, &table, &Progress::none()),
        Err(ClusterMatchError::BadNeighborIndex { index: 2, n: 2 })
    ));
}

/// The matcher opens its three phases in order and counts the search's
/// queries, and then the clustering's rows, up to the corpus, and a cancel
/// made as the search or the clustering opens stops it with `Cancelled`.
#[test]
fn the_matcher_reports_its_phases_and_stops_in_them_when_asked() {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    let (corpus, image_starts) = synthetic_corpus(13);
    let n = corpus.len() / DIM;
    let params = exact_params(n);

    let phases = Mutex::new(Vec::new());
    // The last count of each phase that counts, with the phase's position.
    let counts = Mutex::new(std::collections::BTreeMap::new());
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, depth } => phases.lock().unwrap().push((phase.to_string(), depth)),
        Event::Count { done, total, unit } => {
            let opened = phases.lock().unwrap().len();
            let last = (done, total, unit.to_string());
            counts.lock().unwrap().insert(opened - 1, last);
        }
        _ => {}
    };
    let reported = background_floor_clusters(
        corpus_view(&corpus),
        &image_starts,
        &params,
        &Progress::to(&sink),
    )
    .unwrap();
    assert_eq!(
        phases.into_inner().unwrap(),
        [
            ("forest build".to_string(), 0),
            ("neighbour search".to_string(), 0),
            ("clustering".to_string(), 0),
        ]
    );
    let full = (n as u64, Some(n as u64), "descriptor".to_string());
    assert_eq!(
        counts.into_inner().unwrap().into_iter().collect::<Vec<_>>(),
        [(1, full.clone()), (2, full)]
    );
    let silent = background_floor_clusters(
        corpus_view(&corpus),
        &image_starts,
        &params,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(reported.cluster_starts, silent.cluster_starts);
    assert_eq!(reported.member_images, silent.member_images);
    assert_eq!(reported.member_features, silent.member_features);

    // Set the flag as a phase opens, so what came before it has finished and
    // what the cancel stops is that phase.
    for stopped_in in ["neighbour search", "clustering"] {
        let flag = AtomicBool::new(false);
        let cancel_in_phase = |event: Event<'_>| {
            if matches!(event, Event::Enter { phase, .. } if phase == stopped_in) {
                flag.store(true, Ordering::Relaxed);
            }
        };
        let stopped = background_floor_clusters(
            corpus_view(&corpus),
            &image_starts,
            &params,
            &Progress::to(&cancel_in_phase).cancelled_by(&flag),
        );
        assert!(flag.load(Ordering::Relaxed), "{stopped_in} never opened");
        assert_eq!(
            stopped.unwrap_err(),
            ClusterMatchError::Cancelled,
            "{stopped_in}"
        );
    }
}

/// Images and rows per image of [`paired_table`]: enough rows, clusters and
/// matches that each pass of the clustering and the pair expansion reports
/// more than once.
const PAIRED_IMAGES: usize = 6;
const PAIRED_ROWS: usize = 25_000;

/// A neighbour table in which row `r` of image `2i` and row `r` of image
/// `2i + 1` are each other's only neighbour, with the image offsets and the
/// parameters under which the pairs are the clusters.
fn paired_table() -> (Vec<u32>, BackgroundFloorParams, NeighborTable) {
    let n = PAIRED_IMAGES * PAIRED_ROWS;
    let partner = |row: usize| {
        let (image, feature) = (row / PAIRED_ROWS, row % PAIRED_ROWS);
        (image ^ 1) * PAIRED_ROWS + feature
    };
    let table = NeighborTable {
        indexes: (0..n)
            .flat_map(|row| [row as u32, partner(row) as u32])
            .collect(),
        distances_sq: [0.0, 4.0].repeat(n),
        width: 2,
    };
    let image_starts = (0..=PAIRED_IMAGES)
        .map(|image| (image * PAIRED_ROWS) as u32)
        .collect();
    let params = BackgroundFloorParams {
        d: 1,
        alpha: 1.0,
        ..Default::default()
    };
    (image_starts, params, table)
}

/// What a call reported: its fractions and its counts, in order, and how many
/// events there were.
#[derive(Default)]
struct Reported {
    fractions: Vec<f32>,
    counts: Vec<(u64, Option<u64>, String)>,
    events: usize,
}

/// Run `call` with a `Progress` whose cancel flag is set at its event number
/// `cancel_at`, or before it starts for `Some(0)`.
fn reported_by<T>(cancel_at: Option<usize>, call: impl Fn(&Progress<'_>) -> T) -> (T, Reported) {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};

    let flag = AtomicBool::new(cancel_at == Some(0));
    let reported = Mutex::new(Reported::default());
    let sink = |event: Event<'_>| {
        let mut reported = reported.lock().unwrap();
        reported.events += 1;
        match event {
            Event::Fraction { of_whole } => reported.fractions.push(of_whole),
            Event::Count { done, total, unit } => {
                reported.counts.push((done, total, unit.to_string()));
            }
            _ => {}
        }
        if Some(reported.events) == cancel_at {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let result = call(&Progress::to(&sink).cancelled_by(&flag));
    (result, reported.into_inner().unwrap())
}

/// Assert that `call` reports a fraction that never decreases and ends at 1,
/// and counts that increase up to `total` of `unit`; that a cancel before it
/// starts leaves it reporting nothing; and that a cancel at its first event,
/// or at any of the twelve before the last `after_last_check`, returns
/// `Cancelled`. Returns the uncancelled call's result.
fn assert_reports_and_cancels<T: std::fmt::Debug>(
    total: u64,
    unit: &str,
    after_last_check: usize,
    call: impl Fn(&Progress<'_>) -> Result<T, ClusterMatchError>,
) -> T {
    let (result, reported) = reported_by(None, &call);
    let fractions = &reported.fractions;
    assert!(fractions.is_sorted(), "{fractions:?}");
    assert!((fractions.last().unwrap() - 1.0).abs() < 1e-6);
    let done: Vec<u64> = reported.counts.iter().map(|count| count.0).collect();
    assert!(done.len() > 1, "{done:?}");
    assert!(done.is_sorted_by(|a, b| a < b), "{done:?}");
    assert_eq!(done.last(), Some(&total));
    for (_, of, counted) in &reported.counts {
        assert_eq!((*of, counted.as_str()), (Some(total), unit));
    }

    let (stopped, before) = reported_by(Some(0), &call);
    assert_eq!(stopped.unwrap_err(), ClusterMatchError::Cancelled);
    assert_eq!(before.events, 0);
    let last = reported.events - after_last_check;
    for at in std::iter::once(1).chain(last.saturating_sub(11).max(2)..=last) {
        let (stopped, _) = reported_by(Some(at), &call);
        assert_eq!(
            stopped.map(|_| ()),
            Err(ClusterMatchError::Cancelled),
            "event {at} of {}",
            reported.events
        );
    }
    result.unwrap()
}

/// The clustering reports its rows, and a cancel in either pass stops it.
#[test]
fn the_clustering_reports_its_rows_and_stops_when_asked() {
    let (image_starts, params, table) = paired_table();
    let n = PAIRED_IMAGES * PAIRED_ROWS;
    // The last seeds' count and its fraction follow the last check.
    let clusters = assert_reports_and_cancels(n as u64, "descriptor", 2, |progress| {
        background_floor_clusters_from_neighbors(n, &image_starts, &params, &table, progress)
    });
    assert_eq!(clusters.cluster_starts.len() - 1, n / 2);
}

/// The pair expansion reports its clusters, and a cancel in the expansion,
/// the sort or the grouping stops it. Its matches are the paired rows, in
/// order.
#[test]
fn the_pair_expansion_reports_its_clusters_and_stops_when_asked() {
    let (image_starts, params, table) = paired_table();
    let n = PAIRED_IMAGES * PAIRED_ROWS;
    let clusters = background_floor_clusters_from_neighbors(
        n,
        &image_starts,
        &params,
        &table,
        &Progress::none(),
    )
    .unwrap();
    let descriptors = Array2::from_shape_fn((n, 1), |(row, _)| (row % 251) as u8);
    // The last group's fraction and the closing one follow the last check.
    let pairs = assert_reports_and_cancels((n / 2) as u64, "clusters", 2, |progress| {
        clusters_to_pair_matches(&clusters, descriptors.view(), &image_starts, progress)
    });
    assert_eq!(
        pairs.image_index_pairs,
        ndarray::arr2(&[[0, 1], [2, 3], [4, 5]])
    );
    assert_eq!(pairs.match_counts.to_vec(), [PAIRED_ROWS as u32; 3]);
    assert!(pairs
        .match_feature_indexes
        .outer_iter()
        .enumerate()
        .all(|(at, m)| m.to_vec() == [(at % PAIRED_ROWS) as u32; 2]));
}

/// Clusters that give no match leave the fraction at 1 too.
#[test]
fn an_expansion_with_no_match_ends_full() {
    let clusters = Clusters {
        cluster_starts: Array1::from_vec(vec![0]),
        member_images: Array1::from_vec(vec![]),
        member_features: Array1::from_vec(vec![]),
    };
    let descriptors = Array2::<u8>::zeros((2, 1));
    let (pairs, reported) = reported_by(None, |progress| {
        clusters_to_pair_matches(&clusters, descriptors.view(), &[0, 1, 2], progress)
    });
    assert_eq!(pairs.unwrap().match_counts.len(), 0);
    assert_eq!(reported.fractions.last(), Some(&1.0));
}

/// The matcher over a `.kdf` reports its two phases and a fraction that ends
/// at 1, gives the in-memory matcher's clusters, and returns `Cancelled` for
/// a cancel made as either phase opens.
#[test]
fn the_lazy_matcher_reports_its_phases_and_stops_in_them_when_asked() {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};

    let (corpus, image_starts) = synthetic_corpus(13);
    let n = corpus.len() / DIM;
    let params = exact_params(n);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corpus.kdf");
    KdForestU8::build(&corpus, n, DIM, params.forest, &Progress::none())
        .unwrap()
        .write_kdf(&path, None, &Default::default(), &Progress::none())
        .unwrap();
    let forest = LazyKdForestU8::open(&path, Default::default()).unwrap();

    for cancel_in in [None, Some("neighbour search"), Some("clustering")] {
        let flag = AtomicBool::new(false);
        let phases = Mutex::new(Vec::new());
        let fractions = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| match event {
            Event::Enter { phase, .. } => {
                phases.lock().unwrap().push(phase.to_string());
                if Some(phase) == cancel_in {
                    flag.store(true, Ordering::Relaxed);
                }
            }
            Event::Fraction { of_whole } => fractions.lock().unwrap().push(of_whole),
            _ => {}
        };
        let result = background_floor_clusters_lazy(
            &forest,
            &image_starts,
            &params,
            &Progress::to(&sink).cancelled_by(&flag),
        );
        let phases = phases.into_inner().unwrap();
        let fractions = fractions.into_inner().unwrap();
        assert!(fractions.is_sorted(), "{fractions:?}");
        if let Some(cancel_in) = cancel_in {
            assert!(matches!(result, Err(LazyClusterError::Cancelled)));
            assert_eq!(phases.last().map(String::as_str), Some(cancel_in));
            continue;
        }
        assert_eq!(phases, ["neighbour search", "clustering"]);
        assert!((fractions.last().unwrap() - 1.0).abs() < 1e-6);
        let lazy = result.unwrap();
        let eager = background_floor_clusters(
            corpus_view(&corpus),
            &image_starts,
            &params,
            &Progress::none(),
        )
        .unwrap();
        assert_eq!(lazy.cluster_starts, eager.cluster_starts);
        assert_eq!(lazy.member_images, eager.member_images);
        assert_eq!(lazy.member_features, eager.member_features);
    }
}

/// The row with the most candidates is seeded first, so it takes a row that
/// an earlier row with fewer candidates would have taken.
#[test]
fn the_densest_row_is_seeded_first() {
    let table = NeighborTable {
        indexes: vec![0, 2, 1, 1, 2, 0, 2, 1, 3, 3, 2, 1],
        distances_sq: [0.0, 1.0, 1.0].repeat(4),
        width: 3,
    };
    let params = BackgroundFloorParams {
        d: 2,
        alpha: 1.0,
        ..Default::default()
    };
    let clusters = background_floor_clusters_from_neighbors(
        4,
        &[0, 2, 3, 4],
        &params,
        &table,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(clusters.cluster_starts.to_vec(), [0, 3]);
    assert_eq!(clusters.member_images.to_vec(), [0, 1, 2]);
    assert_eq!(clusters.member_features.to_vec(), [1, 0, 0]);
}

/// Past `SORT_BLOCKS` images a block of the sort holds several lower images,
/// and every match still comes out once, in order.
#[test]
fn conversion_sorts_more_images_than_blocks() {
    let n_images = 2 * SORT_BLOCKS as u32 + 88;
    let last = n_images - 1;
    // One match of each other image with the last, the highest image first.
    let clusters = clusters_of(
        (0..n_images).map(|cluster| 2 * cluster).collect(),
        (0..last).rev().flat_map(|image| [image, last]).collect(),
        vec![0; 2 * last as usize],
    );
    let image_starts: Vec<u32> = (0..=n_images).collect();
    let descriptors = Array2::<u8>::zeros((n_images as usize, 1));
    let pairs = clusters_to_pair_matches(
        &clusters,
        descriptors.view(),
        &image_starts,
        &Progress::none(),
    )
    .unwrap();
    let expected: Vec<[u32; 2]> = (0..last).map(|image| [image, last]).collect();
    assert_eq!(pairs.image_index_pairs, ndarray::arr2(&expected));
    assert_eq!(pairs.match_counts.to_vec(), vec![1; expected.len()]);
}
