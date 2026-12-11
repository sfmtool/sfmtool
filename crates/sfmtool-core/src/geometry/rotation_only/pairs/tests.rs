// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use super::*;

fn pair(a: u32, b: u32, shared: u32, disp: f64) -> CovisibleImagePair {
    CovisibleImagePair {
        image_a: a,
        image_b: b,
        shared_clusters: shared,
        mean_displacement_px: disp,
    }
}

fn images_of(c: &RotationEdgeCandidates) -> Vec<[u32; 2]> {
    c.image_pairs()
}

// ── The pair table ───────────────────────────────────────────────────────────

/// Three clusters over images 0, 1 and 3: each pair's count is the clusters
/// its two images share, its displacement the mean distance between them, an
/// image seen twice in a cluster keeps its last position, and the pairs come
/// back ascending.
#[test]
fn covisible_image_pairs_count_shared_clusters_and_mean_displacement() {
    let clusters = [0, 0, 0, 1, 1, 1, 2, 2];
    let images = [3, 0, 1, 1, 0, 0, 3, 1];
    let positions = [
        [10.0, 0.0],
        [0.0, 0.0],
        [3.0, 4.0],
        [0.0, 0.0],
        [99.0, 99.0], // image 0's first sighting of cluster 1, replaced
        [0.0, 6.0],
        [0.0, 0.0],
        [0.0, 2.0],
    ];
    let pairs = covisible_image_pairs(&clusters, &images, &positions, &Progress::none()).unwrap();
    assert_eq!(
        pairs,
        vec![
            // cluster 0 (5) and cluster 1 (6)
            pair(0, 1, 2, 5.5),
            // cluster 0 (10)
            pair(0, 3, 1, 10.0),
            // cluster 0 (|(3,4)-(10,0)| = sqrt(65)) and cluster 2 (2)
            pair(1, 3, 2, (65f64.sqrt() + 2.0) / 2.0),
        ]
    );
}

#[test]
fn covisible_image_pairs_report_progress_and_stop_when_cancelled() {
    let n = PAIR_TABLE_PROGRESS_CHUNK + 10;
    let clusters: Vec<u32> = (0..n as u32).map(|k| k / 2).collect();
    let images: Vec<u32> = (0..n as u32).map(|k| k % 2).collect();
    let positions = vec![[0.0, 0.0]; n];
    let counts = Mutex::new(Vec::new());
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Count { done, total, unit } = event {
            assert_eq!(unit, "observation");
            counts.lock().unwrap().push((done, total));
        }
    };
    let pairs = covisible_image_pairs(&clusters, &images, &positions, &Progress::to(&sink));
    assert_eq!(pairs.unwrap(), vec![pair(0, 1, n as u32 / 2, 0.0)]);
    let total = Some(n as u64);
    assert_eq!(
        counts.into_inner().unwrap(),
        vec![
            (0, total),
            (PAIR_TABLE_PROGRESS_CHUNK as u64, total),
            (n as u64, total)
        ]
    );
    let flag = AtomicBool::new(true);
    assert_eq!(
        covisible_image_pairs(
            &clusters,
            &images,
            &positions,
            &Progress::none().cancelled_by(&flag)
        ),
        Err(RotationOnlyError::Cancelled)
    );
}

#[test]
fn covisible_image_pairs_refuse_bad_input() {
    let none = Progress::none();
    assert!(matches!(
        covisible_image_pairs(&[0, 0], &[0], &[[0.0; 2]; 2], &none),
        Err(RotationOnlyError::Length {
            array: "image_indexes",
            ..
        })
    ));
    assert_eq!(
        covisible_image_pairs(&[1, 0], &[0, 1], &[[0.0; 2]; 2], &none),
        Err(RotationOnlyError::ClusterIndexesDecrease { index: 1 })
    );
    assert_eq!(
        covisible_image_pairs(&[0, 0], &[0, 1], &[[0.0; 2], [0.0, f64::NAN]], &none),
        Err(RotationOnlyError::NonFinitePosition { index: 1 })
    );
    assert_eq!(
        covisible_image_pairs(&[0, 0], &[0, u32::MAX], &[[0.0; 2]; 2], &none),
        Err(RotationOnlyError::ImageIndexTooLarge { image: u32::MAX })
    );
    assert_eq!(covisible_image_pairs(&[], &[], &[], &none), Ok(Vec::new()));
}

// ── By displacement ──────────────────────────────────────────────────────────

/// With a diagonal of 1000 the floor is 50 px. Image 0 proposes its two
/// largest qualifying partners (4 at 300, then 1 before 2 at the tie of 200);
/// image 1 proposes 0 again, which is tried once, and 2; the pair 0–3 shares
/// too few clusters and 2–3 moves too little; image 4 proposes 0, already
/// tried.
#[test]
fn by_displacement_takes_each_images_largest_partners_once() {
    let pairs = [
        pair(0, 1, 30, 200.0),
        pair(0, 2, 30, 200.0),
        pair(0, 3, 24, 900.0),
        pair(0, 4, 25, 300.0),
        pair(1, 2, 40, 60.0),
        pair(2, 3, 40, 49.0),
    ];
    let options = RotationEdgeCandidatesByDisplacementOptions {
        partners_per_image: 2,
        ..Default::default()
    };
    let got = rotation_edge_candidates_by_displacement(&pairs, 1000.0, &options).unwrap();
    assert_eq!(images_of(&got), vec![[0, 4], [0, 1], [1, 2], [0, 2]]);
    assert_eq!(got.pairs[0], pairs[3]);
    assert_eq!(got.min_shared_clusters, 25);
    assert_eq!(got.min_mean_displacement_px, 50.0);
    // The default proposes 3 per image, so image 0 adds 0–2 at its turn.
    let three = rotation_edge_candidates_by_displacement(&pairs, 1000.0, &Default::default());
    assert_eq!(
        images_of(&three.unwrap()),
        vec![[0, 4], [0, 1], [0, 2], [1, 2]]
    );
}

/// A pair given with its higher image first comes back with the lower first.
#[test]
fn by_displacement_orders_each_pairs_images() {
    let got = rotation_edge_candidates_by_displacement(
        &[pair(5, 2, 30, 100.0)],
        1000.0,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(got.pairs, vec![pair(2, 5, 30, 100.0)]);
}

// ── By shared clusters ───────────────────────────────────────────────────────

/// Six pairs, a budget of max(2, 1 × 3) = 3: the floor is the count at rank
/// 3, 20, within [8, 30]; the pairs at or above it come back by count, ties by
/// their lower then higher image, at most the budget of them.
#[test]
fn by_shared_clusters_reads_its_floor_at_the_budgets_rank() {
    let pairs = [
        pair(0, 1, 10, 1.0),
        pair(3, 2, 20, 1.0),
        pair(0, 2, 20, 1.0),
        pair(0, 3, 40, 1.0),
        pair(1, 2, 20, 1.0),
        pair(1, 3, 5, 1.0),
    ];
    let options = RotationEdgeCandidatesBySharedClustersOptions {
        min_pairs: 2,
        pairs_per_image: 1,
        ..Default::default()
    };
    let got = rotation_edge_candidates_by_shared_clusters(&pairs, 3, &options).unwrap();
    assert_eq!(got.min_shared_clusters, 20);
    assert_eq!(got.min_mean_displacement_px, 0.0);
    assert_eq!(images_of(&got), vec![[0, 3], [0, 2], [1, 2]]);
    // A budget of 5 reads 10 at rank 5 and keeps 3–2 as given.
    let five = RotationEdgeCandidatesBySharedClustersOptions {
        min_pairs: 5,
        ..options.clone()
    };
    let got = rotation_edge_candidates_by_shared_clusters(&pairs, 3, &five).unwrap();
    assert_eq!(got.min_shared_clusters, 10);
    assert_eq!(
        images_of(&got),
        vec![[0, 3], [0, 2], [1, 2], [3, 2], [0, 1]]
    );
}

/// The floor is clamped: never above the ceiling when the counts are large,
/// and at the floor when there are fewer pairs than the budget.
#[test]
fn by_shared_clusters_clamps_its_floor() {
    let pairs = [
        pair(0, 1, 100, 1.0),
        pair(0, 2, 50, 1.0),
        pair(1, 2, 7, 1.0),
    ];
    let one = RotationEdgeCandidatesBySharedClustersOptions {
        min_pairs: 2,
        pairs_per_image: 0,
        ..Default::default()
    };
    let got = rotation_edge_candidates_by_shared_clusters(&pairs, 3, &one).unwrap();
    assert_eq!(got.min_shared_clusters, 30);
    assert_eq!(images_of(&got), vec![[0, 1], [0, 2]]);
    let default = rotation_edge_candidates_by_shared_clusters(&pairs, 3, &Default::default());
    let default = default.unwrap();
    assert_eq!(default.min_shared_clusters, 8);
    assert_eq!(images_of(&default), vec![[0, 1], [0, 2]]);
}

// ── Refused input ────────────────────────────────────────────────────────────

#[test]
fn the_rules_refuse_bad_pairs_and_settings() {
    let by_disp = |pairs: &[CovisibleImagePair]| {
        rotation_edge_candidates_by_displacement(pairs, 1000.0, &Default::default())
    };
    let by_shared = |pairs: &[CovisibleImagePair]| {
        rotation_edge_candidates_by_shared_clusters(pairs, 3, &Default::default())
    };
    let self_pair = [pair(0, 1, 30, 1.0), pair(2, 2, 30, 1.0)];
    let repeated = [
        pair(0, 1, 30, 1.0),
        pair(1, 2, 30, 1.0),
        pair(1, 0, 30, 1.0),
    ];
    for rule in [&by_disp as &dyn Fn(&[CovisibleImagePair]) -> _, &by_shared] {
        assert_eq!(
            rule(&self_pair),
            Err(RotationOnlyError::SelfPair {
                array: "pairs",
                index: 1
            })
        );
        assert_eq!(
            rule(&repeated),
            Err(RotationOnlyError::RepeatedPair {
                array: "pairs",
                index: 2
            })
        );
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                rule(&[pair(0, 1, 30, bad)]),
                Err(RotationOnlyError::Displacement { index: 0, .. })
            ));
        }
        assert_eq!(
            rule(&[pair(0, u32::MAX, 30, 1.0)]),
            Err(RotationOnlyError::ImageIndexTooLarge { image: u32::MAX })
        );
        assert!(rule(&[]).unwrap().pairs.is_empty());
    }
    for bad in [-1.0, f64::NAN] {
        assert!(matches!(
            rotation_edge_candidates_by_displacement(&[], bad, &Default::default()),
            Err(RotationOnlyError::Setting {
                name: "image_diagonal_px",
                ..
            })
        ));
        let options = RotationEdgeCandidatesByDisplacementOptions {
            min_displacement_fraction: bad,
            ..Default::default()
        };
        assert!(matches!(
            rotation_edge_candidates_by_displacement(&[], 1000.0, &options),
            Err(RotationOnlyError::Setting {
                name: "min_displacement_fraction",
                ..
            })
        ));
    }
}
