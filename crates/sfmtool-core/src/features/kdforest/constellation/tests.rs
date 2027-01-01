// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A planted patch, four images, and the two forests that must agree about it.

use ndarray::{Array2, Array3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use super::*;
use crate::features::kdforest::{
    KdForestParams, KdForestU8, KdfOpenOptions, KdfSiftSources, KdfWorkspaceContents,
    KdfWorkspaceMetadata, KdfWriteOptions, LazyKdForestU8,
};
use crate::progress::Progress;

const DIM: usize = 128;
/// Features in the planted patch, and so the inlier count the fit must reach.
const PLANTED: usize = 40;
/// Features of the query image that are not in the patch.
const BACKGROUND: usize = 20;
/// Features each distractor image holds.
const DISTRACTOR: usize = 60;
/// How many of the patch's features the near-miss image copies: enough to be
/// fitted, too few to be reported.
const NEAR_MISS: usize = 4;
/// Patch features given a near-copy inside the planted image, so that each of
/// them has two hits there. Fewer than `min_inliers`, so the decoys can never
/// be a consensus of their own.
const DECOYS: usize = 6;
/// Every coordinate of a decoy differs from the descriptor it copies by this,
/// which puts it 8192 squared units away: a distant second to the exact twin,
/// and far nearer than any unrelated descriptor in a corpus of random ones.
const DECOY_OFFSET: u8 = 0x08;
/// A wide canvas keeps a wrong correspondence from landing inside the inlier
/// threshold by luck, which is what makes an exact inlier count assertable.
const CANVAS: f32 = 4000.0;

/// A warp planted between the query image and one further corpus image.
type PlantedWarp = fn([f32; 2]) -> [f32; 2];

/// The warp planted between the query image and image 1.
fn planted_affine(p: [f32; 2]) -> [f32; 2] {
    let (x, y) = (p[0] as f64, p[1] as f64);
    [
        (0.9 * x - 0.3 * y + 120.0) as f32,
        (0.3 * x + 0.9 * y - 45.0) as f32,
    ]
}

/// A doubling: a change of viewpoint the guard has to let through.
fn doubled_affine(p: [f32; 2]) -> [f32; 2] {
    [2.0 * p[0] + 70.0, 2.0 * p[1] - 40.0]
}

/// A reflection, scale 0.95: no pair of cameras can mirror one surface.
fn mirrored_affine(p: [f32; 2]) -> [f32; 2] {
    let (x, y) = (p[0] as f64, p[1] as f64);
    [
        (-0.9 * x + 0.3 * y + 3000.0) as f32,
        (0.3 * x + 0.9 * y - 45.0) as f32,
    ]
}

/// A tenfold blow-up, well outside the default scale bound.
fn inflated_affine(p: [f32; 2]) -> [f32; 2] {
    [10.0 * p[0] + 5.0, 10.0 * p[1] + 9.0]
}

/// A deterministic wobble of one planted keypoint, up to `amount` pixels each
/// way: the localisation noise a real detector carries, which is what makes a
/// model through three keypoints measurably worse than a fit to forty.
///
/// Deterministic rather than drawn, so that planting it disturbs neither the
/// descriptors nor the generator and a corpus with `amount` of zero is the
/// same bytes it always was.
fn jitter(row: usize, amount: f32) -> [f32; 2] {
    let wobble = |salt: f32| {
        let value = ((row as f32 + 1.0) * salt).sin() * 43758.547;
        (value - value.floor() - 0.5) * 2.0 * amount
    };
    [wobble(12.9898), wobble(78.233)]
}

struct Corpus {
    descriptors: Vec<u8>,
    count: usize,
    sources: KdfSiftSources,
    /// Positions of the query image's features, in constellation order.
    query_positions: Vec<[f32; 2]>,
    /// Corpus feature IDs of those same features.
    query_ids: Vec<u32>,
}

/// [`corpus_with`] and nothing else planted.
fn corpus() -> Corpus {
    corpus_with(&[], 0, 0.0)
}

/// [`corpus_with`] and `DECOYS` second hits inside the planted image.
fn corpus_with_decoys() -> Corpus {
    corpus_with(&[], DECOYS, 0.0)
}

/// Image 0 is the query image. Image 1 holds every one of its patch features
/// under [`planted_affine`]. Images 2 and 3 are unrelated. Image 4 copies four
/// patch features under a different warp. Then one further image per entry of
/// `extra`, holding the whole patch under that warp, so a test about which
/// warps are refused adds images without disturbing the ones above it: the
/// extras draw nothing from the generator, so with none of them the corpus is
/// the same bytes it always was. `decoys` does the same for image 1, whose
/// first `decoys` patch features gain a near-copy of themselves there, and
/// `jitter_px` moves each of image 1's planted keypoints off the exact warp by
/// up to that many pixels, both deterministically.
fn corpus_with(extra: &[PlantedWarp], decoys: usize, jitter_px: f32) -> Corpus {
    let mut rng = StdRng::seed_from_u64(11);
    let mut descriptors: Vec<u8> = Vec::new();
    let mut origins = Vec::new();
    let mut geometry = Vec::new();
    let mut query_positions = Vec::new();
    let mut query_ids = Vec::new();

    let shape = |scale: f32| [[scale, 0.0], [0.0, scale]];
    let push = |descriptors: &mut Vec<u8>,
                origins: &mut Vec<FeatureOrigin>,
                geometry: &mut Vec<FeatureGeometry>,
                vector: &[u8],
                image: u32,
                row: u32,
                at: [f32; 2],
                scale: f32| {
        descriptors.extend_from_slice(vector);
        origins.push(FeatureOrigin {
            image_index: image,
            image_feature_index: row,
        });
        let s = shape(scale);
        geometry.push([at, s[0], s[1]]);
    };

    // Image 0: the patch, then background features that belong to no other image.
    let mut patch_vectors: Vec<Vec<u8>> = Vec::new();
    let mut patch_positions: Vec<[f32; 2]> = Vec::new();
    for row in 0..PLANTED + BACKGROUND {
        let vector: Vec<u8> = (0..DIM).map(|_| rng.random_range(0..=u8::MAX)).collect();
        let at = [rng.random_range(0.0..CANVAS), rng.random_range(0.0..CANVAS)];
        if row < PLANTED {
            patch_vectors.push(vector.clone());
            patch_positions.push(at);
            query_positions.push(at);
            query_ids.push(descriptors.len() as u32 / DIM as u32);
        }
        push(
            &mut descriptors,
            &mut origins,
            &mut geometry,
            &vector,
            0,
            row as u32,
            at,
            2.0,
        );
    }

    // Image 1: the same patch descriptors, warped and optionally wobbled.
    for (row, vector) in patch_vectors.iter().enumerate() {
        let exact = planted_affine(patch_positions[row]);
        let wobble = jitter(row, jitter_px);
        push(
            &mut descriptors,
            &mut origins,
            &mut geometry,
            vector,
            1,
            row as u32,
            [exact[0] + wobble[0], exact[1] + wobble[1]],
            3.0,
        );
    }

    // Image 1 again: near-copies of its first `decoys` features, far from where
    // the planted warp puts anything, so each of those constellation features
    // has a second hit in this image and that hit is a geometric outlier. The
    // offset is deterministic, so with no decoys the generator is untouched.
    for row in 0..decoys {
        let vector: Vec<u8> = patch_vectors[row]
            .iter()
            .map(|v| v ^ DECOY_OFFSET)
            .collect();
        let at = patch_positions[row];
        push(
            &mut descriptors,
            &mut origins,
            &mut geometry,
            &vector,
            1,
            (patch_vectors.len() + row) as u32,
            [at[0] + 2500.0, at[1] + 2500.0],
            3.0,
        );
    }

    // Images 2 and 3: unrelated features.
    for image in 2..4u32 {
        for row in 0..DISTRACTOR {
            let vector: Vec<u8> = (0..DIM).map(|_| rng.random_range(0..=u8::MAX)).collect();
            let at = [rng.random_range(0.0..CANVAS), rng.random_range(0.0..CANVAS)];
            push(
                &mut descriptors,
                &mut origins,
                &mut geometry,
                &vector,
                image,
                row as u32,
                at,
                1.5,
            );
        }
    }

    // Image 4: a few of the patch's features, enough to fit and not enough to report.
    for row in 0..NEAR_MISS {
        let at = patch_positions[row];
        push(
            &mut descriptors,
            &mut origins,
            &mut geometry,
            &patch_vectors[row],
            4,
            row as u32,
            [at[1] * 0.5 + 30.0, at[0] * 0.5 - 12.0],
            1.0,
        );
    }

    // One image per extra warp, each holding the whole patch under it.
    for (offset, warp) in extra.iter().enumerate() {
        for (row, vector) in patch_vectors.iter().enumerate() {
            push(
                &mut descriptors,
                &mut origins,
                &mut geometry,
                vector,
                5 + offset as u32,
                row as u32,
                warp(patch_positions[row]),
                2.5,
            );
        }
    }

    let images = 5 + extra.len() as u32;
    let count = origins.len();
    let sources = KdfSiftSources {
        workspace: KdfWorkspaceMetadata {
            absolute_path: "/ws".into(),
            relative_path: ".".into(),
            contents: KdfWorkspaceContents {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({}),
                feature_prefix_dir: "features/sift".into(),
            },
        },
        image_names: (0..images).map(|i| format!("img{i}.jpg")).collect(),
        feature_tool_hashes: (0..images).map(|i| [i as u8; 16]).collect(),
        sift_content_hashes: (0..images).map(|i| [100 + i as u8; 16]).collect(),
        origins,
        geometry,
    };
    Corpus {
        descriptors,
        count,
        sources,
        query_positions,
        query_ids,
    }
}

fn forest(corpus: &Corpus) -> KdForestU8 {
    KdForestU8::build(
        &corpus.descriptors,
        corpus.count,
        DIM,
        KdForestParams {
            num_trees: 4,
            leaf_size: 8,
            seed: 3,
            ..KdForestParams::balanced()
        },
        &Progress::none(),
    )
    .expect("nothing asked it to stop")
}

fn resident(corpus: &Corpus) -> ResidentSources {
    ResidentSources::new(
        corpus.sources.origins.clone(),
        corpus.sources.geometry.clone(),
    )
    .unwrap()
}

fn params() -> ConstellationParams {
    ConstellationParams {
        max_leaf_checks: 512,
        iterations: 2000,
        ..ConstellationParams::default()
    }
}

fn query<'a>(corpus: &'a Corpus, ids: &'a [u32]) -> Constellation<'a, u8> {
    Constellation {
        positions: &corpus.query_positions,
        descriptors: ConstellationDescriptors::FeatureIds(ids),
        image_index: Some(0),
        center: Some(corpus.query_positions[0]),
    }
}

#[test]
fn the_planted_image_wins_with_the_planted_warp() {
    let corpus = corpus();
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let found = constellation_query(
        &forest,
        &sources,
        &query(&corpus, &corpus.query_ids),
        &params(),
        &Progress::none(),
    )
    .unwrap();

    assert!(!found.is_empty(), "the planted image was not found");
    let best = &found[0];
    assert_eq!(best.image_index, 1);
    assert_eq!(best.inliers, PLANTED);
    assert_eq!(best.inlier_correspondences.len(), PLANTED);

    // Every inlier is its own feature's twin, and the recovered warp is the
    // planted one to within the floating-point round trip through f32 pixels.
    for correspondence in &best.inlier_correspondences {
        let at = corpus.query_positions[correspondence.query_index as usize];
        let want = planted_affine(at);
        let x =
            best.affine[0][0] * at[0] as f64 + best.affine[0][1] * at[1] as f64 + best.affine[0][2];
        let y =
            best.affine[1][0] * at[0] as f64 + best.affine[1][1] * at[1] as f64 + best.affine[1][2];
        assert!(
            (x - want[0] as f64).abs() < 1e-2,
            "x {x} against {}",
            want[0]
        );
        assert!(
            (y - want[1] as f64).abs() < 1e-2,
            "y {y} against {}",
            want[1]
        );
        assert_eq!(correspondence.position, want);
        assert_eq!(correspondence.affine_shape, [[3.0, 0.0], [0.0, 3.0]]);
    }
}

#[test]
fn the_query_image_and_the_thin_candidate_are_absent() {
    let corpus = corpus();
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let found = constellation_query(
        &forest,
        &sources,
        &query(&corpus, &corpus.query_ids),
        &params(),
        &Progress::none(),
    )
    .unwrap();

    assert!(
        found.iter().all(|m| m.image_index != 0),
        "the query image matched itself"
    );
    // Image 4 holds four of the patch's features: enough correspondences to be
    // fitted, fewer inliers than `min_inliers`.
    assert!(
        found.iter().all(|m| m.image_index != 4),
        "an image under min_inliers was reported"
    );
    assert!(NEAR_MISS < ConstellationParams::default().min_inliers);

    // Without the exclusion the query image is the strongest candidate of all,
    // which is what makes excluding it worth doing.
    let mut including = query(&corpus, &corpus.query_ids);
    including.image_index = None;
    let found =
        constellation_query(&forest, &sources, &including, &params(), &Progress::none()).unwrap();
    assert_eq!(found[0].image_index, 0);
    assert_eq!(found[0].inliers, PLANTED);
}

#[test]
fn a_mirrored_or_an_inflated_candidate_is_refused_and_a_doubled_one_is_not() {
    let corpus = corpus_with(&[doubled_affine, mirrored_affine, inflated_affine], 0, 0.0);
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let found = constellation_query(
        &forest,
        &sources,
        &query(&corpus, &corpus.query_ids),
        &params(),
        &Progress::none(),
    )
    .unwrap();

    // Twice the size is a viewpoint a caller wants back.
    let doubled = found
        .iter()
        .find(|m| m.image_index == 5)
        .expect("the doubled image");
    assert_eq!(doubled.inliers, PLANTED);
    assert!(
        found.iter().all(|m| m.image_index != 6),
        "a mirrored model was reported"
    );
    assert!(
        found.iter().all(|m| m.image_index != 7),
        "a tenfold model was reported"
    );

    // Both images hold every one of the patch's descriptors, so their absence
    // is the guard's doing and not a missing correspondence: lift the scale
    // bound and the tenfold image comes back with every feature as an inlier.
    // The reflection has no bound to lift, which is the point of testing it
    // against the sign rather than against a number.
    let unbounded = ConstellationParams {
        max_scale: f64::INFINITY,
        ..params()
    };
    let found = constellation_query(
        &forest,
        &sources,
        &query(&corpus, &corpus.query_ids),
        &unbounded,
        &Progress::none(),
    )
    .unwrap();
    let inflated = found
        .iter()
        .find(|m| m.image_index == 7)
        .expect("the tenfold image, with the bound lifted");
    assert_eq!(inflated.inliers, PLANTED);
    assert!(
        found.iter().all(|m| m.image_index != 6),
        "a mirrored model survived the sign test"
    );
}

#[test]
fn a_second_hit_of_one_feature_in_one_image_collapses_to_its_nearest() {
    // Image 1 holds the patch under `planted_affine`, and now also a decoy copy
    // of each of the first `DECOYS` patch descriptors, perturbed so the true
    // twin is the nearer of the two, and parked where the planted warp does not
    // put it. Each of those features therefore has two hits in image 1.
    let corpus = corpus_with_decoys();
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let n = corpus.query_positions.len();

    let found = |params: &ConstellationParams| {
        constellation_query(
            &forest,
            &sources,
            &query(&corpus, &corpus.query_ids),
            params,
            &Progress::none(),
        )
        .unwrap()
    };
    let planted = |matches: &[ConstellationMatch]| {
        matches
            .iter()
            .find(|m| m.image_index == 1)
            .expect("the planted image")
            .clone()
    };

    // Untouched -- the collapse is on by default, so it has to be asked for --
    // image 1 is offered more correspondences than the constellation has
    // features, which is only possible if some feature is counted twice.
    let crowded = ConstellationParams {
        one_hit_per_image: false,
        ..params()
    };
    let base = planted(&found(&crowded));
    assert!(
        base.correspondences > n,
        "{} correspondences for {n} features",
        base.correspondences
    );
    assert_eq!(base.inliers, PLANTED);

    // Collapsed, no image can hold more correspondences than the constellation
    // has features, and the decoys are gone: the twins they shadowed are still
    // inliers, so the collapse kept the nearer of each pair.
    let deduped = found(&params());
    for candidate in &deduped {
        assert!(candidate.correspondences <= n, "{candidate:?}");
    }
    let deduped = planted(&deduped);
    assert!(deduped.correspondences <= base.correspondences - DECOYS);
    assert_eq!(deduped.inliers, PLANTED);

    // The ratio test keeps the same twins -- a decoy sits far enough away for
    // the twin, at distance zero, to clear any ratio -- and refuses further
    // cells whose two hits are too alike to choose between.
    let ratio = found(&ConstellationParams {
        same_image_ratio: 0.8,
        ..params()
    });
    for candidate in &ratio {
        assert!(candidate.correspondences <= n, "{candidate:?}");
    }
    let ratio = planted(&ratio);
    assert_eq!(ratio.inliers, PLANTED);
    assert!(ratio.correspondences <= deduped.correspondences);

    // Straight at the collapse, where a cell's two hits can be placed exactly.
    // Slots 0 and 2 are one cell, 1 is a cell of its own: the nearer of the
    // pair survives a ratio of 0.8 at 4 against 100 and fails it at 81, whose
    // square root is nine tenths of the runner-up's, while the lone hit and the
    // plain dedupe keep theirs either way. Distances are squared, so these are
    // Euclidean 2 against 10, and 9 against 10.
    let cells = [(1u32, 0u32), (1, 1), (1, 0)];
    let dedupe_only = ConstellationParams::default();
    let ratio_test = ConstellationParams {
        same_image_ratio: 0.8,
        ..ConstellationParams::default()
    };
    assert_eq!(
        collapse_cells(&cells, &[4.0, 7.0, 100.0], &dedupe_only),
        Some(vec![true, true, false])
    );
    assert_eq!(
        collapse_cells(&cells, &[4.0, 7.0, 100.0], &ratio_test),
        Some(vec![true, true, false])
    );
    assert_eq!(
        collapse_cells(&cells, &[81.0, 7.0, 100.0], &ratio_test),
        Some(vec![false, true, false])
    );
    // Skipped only when both knobs are off: no cell is then collapsed at all.
    assert_eq!(
        collapse_cells(
            &cells,
            &[4.0, 7.0, 100.0],
            &ConstellationParams {
                one_hit_per_image: false,
                ..ConstellationParams::default()
            }
        ),
        None
    );
}

#[test]
fn the_model_solver_refuses_a_reflection_and_a_scale_far_from_unity() {
    let src = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]];
    let default = ConstellationParams::default().max_scale;

    // Swapping the axes mirrors the patch: determinant -1, scale 1.
    let mirrored = [[0.0, 0.0], [0.0, 10.0], [10.0, 0.0]];
    assert!(solve_affine(src, mirrored, default).is_none());
    assert!(solve_affine(src, mirrored, f64::INFINITY).is_none());

    let tenfold = [[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]];
    assert!(solve_affine(src, tenfold, default).is_none());
    assert!(solve_affine(src, tenfold, 20.0).is_some());

    let tenth = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    assert!(solve_affine(src, tenth, default).is_none());
    assert!(solve_affine(src, tenth, 20.0).is_some());

    let doubled = [[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]];
    assert!(solve_affine(src, doubled, default).is_some());
}

/// Where a 2x3 model sends one point.
fn warp(model: &[[f64; 3]; 2], p: [f64; 2]) -> [f64; 2] {
    [
        model[0][0] * p[0] + model[0][1] * p[1] + model[0][2],
        model[1][0] * p[0] + model[1][1] * p[1] + model[1][2],
    ]
}

/// `count` positions filling a disc about `center`, no two on one ray.
///
/// A sunflower spiral rather than a ring, so the fit sees points at every
/// radius the weighting distinguishes and the normal matrix is well
/// conditioned without any of it being random.
fn disc(center: [f64; 2], radius: f64, count: usize) -> Vec<[f64; 2]> {
    (0..count)
        .map(|i| {
            let step = i as f64;
            // The golden angle, in radians.
            let angle = step * 2.399_963_229_728_653;
            let r = radius * ((step + 0.5) / count as f64).sqrt();
            [center[0] + r * angle.cos(), center[1] + r * angle.sin()]
        })
        .collect()
}

/// The constellation radius the refit measures: the farthest position from the
/// centre.
fn spread(positions: &[[f64; 2]], center: [f64; 2]) -> f64 {
    positions
        .iter()
        .map(|p| (p[0] - center[0]).hypot(p[1] - center[1]))
        .fold(0.0f64, f64::max)
}

/// A consensus that is the whole correspondence list.
fn every(n: usize) -> Vec<usize> {
    (0..n).collect()
}

/// `ConstellationParams::DEFAULT` with one refit mode named.
fn fitting(refit: AffineRefit) -> ConstellationParams {
    ConstellationParams {
        refit,
        ..ConstellationParams::DEFAULT
    }
}

#[test]
fn a_jittered_consensus_is_refitted_nearer_the_centre_than_its_three_point_model() {
    // Image 1 holds the whole patch under the planted warp, every keypoint of
    // it wobbled by up to two pixels. A model through three of those carries
    // all three wobbles; a fit to the consensus averages forty of them.
    let corpus = corpus_with(&[], 0, 2.0);
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let center = corpus.query_positions[0];
    let planted = |matches: &[ConstellationMatch]| {
        matches
            .iter()
            .find(|m| m.image_index == 1)
            .expect("the planted image")
            .clone()
    };
    let found = |params: &ConstellationParams| {
        planted(
            &constellation_query(
                &forest,
                &sources,
                &query(&corpus, &corpus.query_ids),
                params,
                &Progress::none(),
            )
            .unwrap(),
        )
    };

    let drawn = found(&fitting(AffineRefit::None));
    let fitted = found(&params());

    // The refit is a second reading of one consensus, not a second search: the
    // inliers are the same features in the same order, and only the warp moved.
    assert_eq!(drawn.inliers, fitted.inliers);
    assert_eq!(drawn.correspondences, fitted.correspondences);
    assert_eq!(drawn.inlier_correspondences, fitted.inlier_correspondences);
    assert_ne!(drawn.affine, fitted.affine);

    let truth = planted_affine(center);
    let truth = [truth[0] as f64, truth[1] as f64];
    let miss = |candidate: &ConstellationMatch| {
        let placed = warp(&candidate.affine, [center[0] as f64, center[1] as f64]);
        (placed[0] - truth[0]).hypot(placed[1] - truth[1])
    };
    assert!(
        miss(&fitted) < miss(&drawn),
        "the refit missed the centre by {} against the three-point model's {}",
        miss(&fitted),
        miss(&drawn)
    );
}

#[test]
fn an_exact_consensus_refits_to_the_exact_affine() {
    let center = [640.0, 480.0];
    let src = disc(center, 60.0, 40);
    let truth = [[0.9, -0.3, 120.0], [0.3, 0.9, -45.0]];
    let dst: Vec<[f64; 2]> = src.iter().map(|&p| warp(&truth, p)).collect();
    let all = every(src.len());
    let radius = spread(&src, center);

    // Correspondences that really are affine leave the weights nothing to
    // choose between, so every mode that fits at all recovers the warp exactly.
    for refit in [
        AffineRefit::LeastSquares,
        AffineRefit::CenterWeighted { sigma: 0.5 },
        AffineRefit::CenterWeighted { sigma: 0.25 },
    ] {
        let fitted = refit_affine(&src, &dst, &all, Some(center), radius, &fitting(refit))
            .unwrap_or_else(|| panic!("{refit:?} refused an exact consensus"));
        for (got, want) in fitted.iter().flatten().zip(truth.iter().flatten()) {
            assert!(
                (got - want).abs() < 1e-8,
                "{got} against {want} for {refit:?}"
            );
        }
    }
    // Off is not a fit that happens to agree: nothing is computed at all, and
    // the three-point model the caller already holds is what stands.
    assert_eq!(
        refit_affine(
            &src,
            &dst,
            &all,
            Some(center),
            radius,
            &fitting(AffineRefit::None)
        ),
        None
    );
}

#[test]
fn the_weighted_refit_is_truer_at_the_centre_than_the_flat_one() {
    // A warp that is not affine: the planted one plus a term growing with the
    // square of the distance from the centre, which is what the homography
    // looks like once the patch is too large for its first-order part. The
    // quadratic vanishes at the centre, so the truth there is the affine's.
    let center = [640.0, 480.0];
    let src = disc(center, 60.0, 40);
    let truth = [[0.9, -0.3, 120.0], [0.3, 0.9, -45.0]];
    let dst: Vec<[f64; 2]> = src
        .iter()
        .map(|&p| {
            let flat = warp(&truth, p);
            let (dx, dy) = (p[0] - center[0], p[1] - center[1]);
            [flat[0] + 0.004 * dx * dx, flat[1] + 0.004 * dy * dy]
        })
        .collect();
    let all = every(src.len());
    let radius = spread(&src, center);
    let want = warp(&truth, center);

    let miss = |refit: AffineRefit| {
        let fitted = refit_affine(&src, &dst, &all, Some(center), radius, &fitting(refit))
            .unwrap_or_else(|| panic!("{refit:?} refused a curved consensus"));
        let placed = warp(&fitted, center);
        (placed[0] - want[0]).hypot(placed[1] - want[1])
    };
    let flat = miss(AffineRefit::LeastSquares);
    let half = miss(AffineRefit::CenterWeighted { sigma: 0.5 });
    let quarter = miss(AffineRefit::CenterWeighted { sigma: 0.25 });
    assert!(half < flat, "weighted {half} against flat {flat}");
    assert!(quarter < half, "at 0.25 {quarter} against at 0.5 {half}");
}

#[test]
fn a_collinear_or_impossible_consensus_reports_the_three_point_model() {
    let center = [100.0, 100.0];

    // Inliers on one line in the query image constrain nothing across it, so
    // the normal matrix is singular and there is no fit to report.
    let line: Vec<[f64; 2]> = (0..10)
        .map(|i| [100.0 + 5.0 * i as f64, 100.0 + 10.0 * i as f64])
        .collect();
    let shifted: Vec<[f64; 2]> = line.iter().map(|p| [p[0] + 3.0, p[1] - 2.0]).collect();
    let along = every(line.len());
    let radius = spread(&line, center);
    for refit in [
        AffineRefit::LeastSquares,
        AffineRefit::CenterWeighted { sigma: 0.5 },
    ] {
        assert_eq!(
            refit_affine(
                &line,
                &shifted,
                &along,
                Some(center),
                radius,
                &fitting(refit)
            ),
            None,
            "{refit:?} fitted a line"
        );
    }

    // A consensus whose least-squares model mirrors the patch, and one whose
    // scale leaves the bound: refused by the tests a three-point model meets,
    // for the same reasons, and the wider bound admits the second of them.
    let src = disc(center, 50.0, 20);
    let all = every(src.len());
    let radius = spread(&src, center);
    let mirrored: Vec<[f64; 2]> = src.iter().map(|p| [-p[0], p[1]]).collect();
    let inflated: Vec<[f64; 2]> = src.iter().map(|p| [10.0 * p[0], 10.0 * p[1]]).collect();
    let weighted = fitting(AffineRefit::CenterWeighted { sigma: 0.5 });
    assert_eq!(
        refit_affine(&src, &mirrored, &all, Some(center), radius, &weighted),
        None
    );
    assert_eq!(
        refit_affine(&src, &inflated, &all, Some(center), radius, &weighted),
        None
    );
    let wider = ConstellationParams {
        max_scale: 20.0,
        ..weighted
    };
    assert!(refit_affine(&src, &inflated, &all, Some(center), radius, &wider).is_some());
    assert_eq!(
        refit_affine(&src, &mirrored, &all, Some(center), radius, &wider),
        None,
        "a reflection has no bound to lift"
    );
}

#[test]
fn a_constellation_with_no_centre_is_refitted_flat() {
    // Nothing to weigh distances from is "no point matters more than another",
    // which is least squares, and it is the same arithmetic rather than an
    // approximation of it.
    let center = [640.0, 480.0];
    let src = disc(center, 60.0, 40);
    let dst: Vec<[f64; 2]> = src
        .iter()
        .enumerate()
        .map(|(row, &p)| {
            let flat = warp(&[[0.9, -0.3, 120.0], [0.3, 0.9, -45.0]], p);
            let wobble = jitter(row, 2.0);
            [flat[0] + wobble[0] as f64, flat[1] + wobble[1] as f64]
        })
        .collect();
    let all = every(src.len());
    assert_eq!(
        refit_affine(
            &src,
            &dst,
            &all,
            None,
            0.0,
            &fitting(AffineRefit::CenterWeighted { sigma: 0.5 })
        ),
        refit_affine(
            &src,
            &dst,
            &all,
            None,
            0.0,
            &fitting(AffineRefit::LeastSquares)
        )
    );

    // And through the query, where a caller assembling its own positions simply
    // leaves the centre out.
    let corpus = corpus_with(&[], 0, 2.0);
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let centreless = |refit: AffineRefit| {
        let mut query = query(&corpus, &corpus.query_ids);
        query.center = None;
        constellation_query(
            &forest,
            &sources,
            &query,
            &ConstellationParams { refit, ..params() },
            &Progress::none(),
        )
        .unwrap()
    };
    let weighted = centreless(AffineRefit::CenterWeighted { sigma: 0.5 });
    assert_eq!(weighted, centreless(AffineRefit::LeastSquares));
    // Flat is still a fit, so it is not the same answer as turning the refit
    // off: the centre is what the weighting needs, not the refit itself.
    assert_ne!(weighted, centreless(AffineRefit::None));
}

#[test]
fn the_radius_rule_holds_the_features_it_promises() {
    // A uniform scattering: the disc of the returned radius covers
    // `target / keypoints` of the frame, so it holds `target` of them.
    let radius = radius_for_feature_count(2160, 3840, 8112, 50);
    let covered = std::f64::consts::PI * (radius as f64) * (radius as f64);
    let expected = 50.0 / 8112.0 * (2160.0 * 3840.0);
    assert!((covered - expected).abs() < 1e-3 * expected);
    // The five measured captures, to the pixel the report quotes.
    assert_eq!(radius.round() as i32, 128);
    assert_eq!(
        radius_for_feature_count(270, 480, 2186, 50).round() as i32,
        31
    );
    // No keypoints, no radius that holds any.
    assert_eq!(radius_for_feature_count(640, 480, 0, 50), 0.0);
}

#[test]
fn the_two_forests_answer_identically() {
    // With the refit the default one, which is what the two paths have to agree
    // about: it is a pure function of a consensus they already agree on, so it
    // adds nothing to the comparison it cannot survive.
    assert_eq!(params().refit, AffineRefit::CenterWeighted { sigma: 0.5 });
    let corpus = corpus();
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("constellation.kdf");
    forest
        .write_kdf(
            &path,
            Some(&corpus.sources),
            &KdfWriteOptions {
                target_descriptor_block_bytes: 256,
                target_chunk_bytes: 512,
                ..Default::default()
            },
            &Progress::none(),
        )
        .unwrap();
    let lazy = LazyKdForestU8::open(&path, KdfOpenOptions::default()).unwrap();

    let eager = constellation_query(
        &forest,
        &sources,
        &query(&corpus, &corpus.query_ids),
        &params(),
        &Progress::none(),
    )
    .unwrap();
    // The file carries its own origins and geometry, so the lazy arm supplies
    // neither: agreement here covers the sources as well as the search.
    let file_backed = constellation_query(
        &lazy,
        &lazy,
        &query(&corpus, &corpus.query_ids),
        &params(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(eager, file_backed);

    // Same again with the descriptors handed over directly rather than read
    // back by ID, which is the other way a caller reaches this function.
    let vectors = forest.resolve_descriptors(&corpus.query_ids).unwrap();
    let direct = constellation_query(
        &lazy,
        &lazy,
        &Constellation {
            positions: &corpus.query_positions,
            descriptors: ConstellationDescriptors::Vectors(&vectors),
            image_index: Some(0),
            center: Some(corpus.query_positions[0]),
        },
        &params(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(eager, direct);
}

#[test]
fn a_pixel_and_a_radius_find_the_patch_through_the_sift_file() {
    let corpus = corpus();
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let dir = tempfile::tempdir().unwrap();
    let sift_path = dir.path().join("img0.jpg.sift");
    write_query_sift(&sift_path, &corpus);

    // A radius around the first patch feature, wide enough to hold a handful of
    // its neighbours and far short of the canvas.
    let center = corpus.query_positions[0];
    let radius = CANVAS / 3.0;
    let expected = expected_rows(&corpus, center, radius);
    // Only the patch features have a twin in image 1; background features
    // inside the radius join the constellation and stay outliers there.
    let planted_inside = expected.iter().filter(|&&r| (r as usize) < PLANTED).count();
    assert!(planted_inside >= ConstellationParams::default().min_inliers);

    let indexed = constellation_at_pixel(
        &forest,
        &sources,
        &QueryImage {
            sift_path: &sift_path,
            keypoints: None,
            image_index: Some(0),
        },
        center,
        radius,
        &params(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(indexed.feature_rows, expected);
    // Image 0's features are the first rows of the corpus, so its `.sift` rows
    // and its corpus feature IDs coincide here.
    assert_eq!(indexed.feature_ids, expected);
    assert_eq!(indexed.matches[0].image_index, 1);
    assert_eq!(indexed.matches[0].inliers, planted_inside);

    // With no image index the descriptors come from the `.sift` file's own rows
    // instead of the corpus, and nothing is excluded, so the query image itself
    // is a candidate. The planted image still matches with the same inliers.
    let unindexed = constellation_at_pixel(
        &forest,
        &sources,
        &QueryImage {
            sift_path: &sift_path,
            keypoints: None,
            image_index: None,
        },
        center,
        radius,
        &params(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(unindexed.feature_rows, expected);
    assert!(unindexed.feature_ids.is_empty());
    let planted = unindexed
        .matches
        .iter()
        .find(|m| m.image_index == 1)
        .expect("the planted image");
    assert_eq!(planted.inliers, planted_inside);
    assert!(unindexed.matches.iter().any(|m| m.image_index == 0));

    // Keypoints already in hand answer the same, without reading them again.
    let keypoints = ImageKeypoints::read(&sift_path).unwrap();
    let reused = constellation_at_pixel(
        &forest,
        &sources,
        &QueryImage {
            sift_path: &sift_path,
            keypoints: Some(&keypoints),
            image_index: Some(0),
        },
        center,
        radius,
        &params(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(reused.matches, indexed.matches);

    // A cancelled `Progress` stops the one read whose cost grows with the
    // file, the unindexed image's descriptors, with a cancel and no answer.
    let flag = std::sync::atomic::AtomicBool::new(true);
    let cancelled = constellation_at_pixel(
        &forest,
        &sources,
        &QueryImage {
            sift_path: &sift_path,
            keypoints: Some(&keypoints),
            image_index: None,
        },
        center,
        radius,
        &params(),
        &Progress::none().cancelled_by(&flag),
    );
    assert!(
        matches!(cancelled, Err(KdfError::Cancelled(_))),
        "{cancelled:?}"
    );
}

/// The query counts its index batch's descriptors and then its candidate images
/// up to all of them, answers what it answers silently, and stops with a cancel
/// set before the batch or one set while it fits.
#[test]
fn the_query_counts_its_fits_and_stops_when_asked() {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    // The doubled image is a second candidate that reaches the fits with a
    // whole patch, so the fits have more than one image to stop between.
    let corpus = corpus_with(&[doubled_affine], 0, 0.0);
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let ask = query(&corpus, &corpus.query_ids);
    let silent = constellation_query(&forest, &sources, &ask, &params(), &Progress::none())
        .expect("nothing asked it to stop");
    assert_eq!(silent[0].inliers, PLANTED);

    let descriptors = Mutex::new(Vec::new());
    let images = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            match unit {
                "descriptor" => descriptors.lock().unwrap().push((done, total)),
                "image" => images.lock().unwrap().push((done, total)),
                other => panic!("an unexpected unit {other}"),
            }
        }
    };
    let reported = constellation_query(&forest, &sources, &ask, &params(), &Progress::to(&sink))
        .expect("nothing asked it to stop");
    assert_eq!(reported, silent);
    let n = corpus.query_positions.len() as u64;
    assert_eq!(
        descriptors.into_inner().unwrap().last(),
        Some(&(n, Some(n)))
    );
    let images = images.into_inner().unwrap();
    let total = images
        .last()
        .and_then(|&(_, total)| total)
        .expect("a total");
    // Images 1, 4 and 5 hold patch features, so at least those three are
    // fitted; the count runs from none of them to all of them, one at a time.
    assert!(total >= 3, "{images:?}");
    let expected: Vec<(u64, Option<u64>)> = (0..=total).map(|done| (done, Some(total))).collect();
    assert_eq!(images, expected);

    // A cancel already set stops the index batch.
    let flag = AtomicBool::new(true);
    let stopped = constellation_query(
        &forest,
        &sources,
        &ask,
        &params(),
        &Progress::none().cancelled_by(&flag),
    );
    assert!(
        matches!(stopped, Err(KdfError::Cancelled(_))),
        "{stopped:?}"
    );

    // A cancel set while the first image is fitted stops the query before the
    // second, with no answer rather than the images fitted so far.
    let flag = AtomicBool::new(false);
    let fitted = Mutex::new(0u64);
    let cancel_at_first_fit = |event: Event<'_>| {
        if let Event::Count { unit: "image", .. } = event {
            *fitted.lock().unwrap() += 1;
            flag.store(true, Ordering::Relaxed);
        }
    };
    let stopped = constellation_query(
        &forest,
        &sources,
        &ask,
        &params(),
        &Progress::to(&cancel_at_first_fit).cancelled_by(&flag),
    );
    assert!(
        matches!(stopped, Err(KdfError::Cancelled(_))),
        "{stopped:?}"
    );
    assert_eq!(fitted.into_inner().unwrap(), 1);
}

/// A cancel set while the last candidate image is being fitted stops that fit,
/// not only the fits after it.
#[test]
fn a_cancel_stops_the_fit_of_one_image() {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};

    let corpus = corpus();
    let forest = forest(&corpus);
    let sources = resident(&corpus);
    let ask = query(&corpus, &corpus.query_ids);
    // Only image 1 holds the whole patch, and three neighbours a feature give
    // no other image as many hits, so it is the one candidate and nothing after
    // its fit reads the flag.
    let one_candidate = ConstellationParams {
        k: 3,
        min_correspondences: PLANTED,
        ..params()
    };
    assert!(one_candidate.iterations >= CANCEL_CHECK_EVERY);
    let flag = AtomicBool::new(false);
    let fits = AtomicBool::new(false);
    let cancel_at_the_fit = |event: Event<'_>| {
        if let Event::Count {
            done: 0,
            total,
            unit: "image",
        } = event
        {
            assert_eq!(total, Some(1));
            fits.store(true, Ordering::Relaxed);
            flag.store(true, Ordering::Relaxed);
        }
    };
    let stopped = constellation_query(
        &forest,
        &sources,
        &ask,
        &one_candidate,
        &Progress::to(&cancel_at_the_fit).cancelled_by(&flag),
    );
    assert!(fits.into_inner(), "the query never reached a fit");
    assert!(
        matches!(stopped, Err(KdfError::Cancelled(_))),
        "{stopped:?}"
    );
}

/// A forest and source tables that fail the test when they are read.
struct Unread;

impl NeighborIndex<u8> for Unread {
    fn dim(&self) -> usize {
        unreachable!("the index was read")
    }

    fn search_batch_with_distances(
        &self,
        _: &[u8],
        _: usize,
        _: usize,
        _: usize,
        _: Option<f32>,
        _: &Progress<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>), KdfError> {
        unreachable!("the index was read")
    }

    fn resolve_descriptors(&self, _: &[u32]) -> Result<Vec<u8>, KdfError> {
        unreachable!("the index was read")
    }
}

impl FeatureSources for Unread {
    fn feature_count(&self) -> usize {
        unreachable!("the sources were read")
    }

    fn resolve_origins(&self, _: &[u32]) -> Result<Vec<FeatureOrigin>, KdfError> {
        unreachable!("the sources were read")
    }

    fn resolve_feature_geometry(&self, _: &[u32]) -> Result<Vec<FeatureGeometry>, KdfError> {
        unreachable!("the sources were read")
    }
}

/// Every entry point refuses an `iterations` above the limit by name before it
/// reads the index, the source tables or the `.sift` file, and the limit itself
/// is accepted.
#[test]
fn too_many_iterations_are_refused_before_anything_is_read() {
    let too_many = |iterations| ConstellationParams {
        iterations,
        ..params()
    };
    let none = &Progress::none();
    for iterations in [ConstellationParams::MAX_ITERATIONS + 1, usize::MAX] {
        let params = too_many(iterations);
        let ask = Constellation {
            positions: &[[0.0, 0.0]],
            descriptors: ConstellationDescriptors::FeatureIds(&[0]),
            image_index: None,
            center: None,
        };
        let keypoints = ImageKeypoints {
            positions: vec![[0.0, 0.0]],
            affine_shapes: vec![[[1.0, 0.0], [0.0, 1.0]]],
        };
        let missing = QueryImage {
            sift_path: Path::new("no such directory/missing.sift"),
            keypoints: None,
            image_index: None,
        };
        let at = [0.0, 0.0];
        let refusals = [
            constellation_query(&Unread, &Unread, &ask, &params, none).unwrap_err(),
            constellation_from_keypoints(&Unread, &Unread, &keypoints, 0, at, 1.0, &params, none)
                .unwrap_err(),
            constellation_at_pixel(&Unread, &Unread, &missing, at, 1.0, &params, none).unwrap_err(),
        ];
        for refusal in refusals {
            match refusal {
                KdfError::InvalidQuery(why) => assert_eq!(
                    why,
                    format!("iterations must be at most 100000, got {iterations}")
                ),
                other => panic!("{other:?}"),
            }
        }
    }

    // No image reaches this many correspondences, so nothing is fitted and the
    // limit costs no trials.
    let corpus = corpus();
    let at_the_limit = ConstellationParams {
        min_correspondences: usize::MAX,
        ..too_many(ConstellationParams::MAX_ITERATIONS)
    };
    let found = constellation_query(
        &forest(&corpus),
        &resident(&corpus),
        &query(&corpus, &corpus.query_ids),
        &at_the_limit,
        none,
    )
    .unwrap();
    assert!(found.is_empty());
}

/// The corpus's own sources followed by `padding` further features of an
/// image no test asks about, so the origin scan has more than one chunk to
/// cross without a forest that large. It counts the scan's chunks.
struct PaddedSources {
    inner: ResidentSources,
    padding: usize,
    origin_reads: std::sync::atomic::AtomicUsize,
}

impl FeatureSources for PaddedSources {
    fn feature_count(&self) -> usize {
        self.inner.feature_count() + self.padding
    }

    fn resolve_origins(&self, feature_ids: &[u32]) -> Result<Vec<FeatureOrigin>, KdfError> {
        self.origin_reads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let real = self.inner.feature_count() as u32;
        feature_ids
            .iter()
            .map(|&id| {
                if id < real {
                    Ok(self.inner.resolve_origins(&[id])?[0])
                } else {
                    Ok(FeatureOrigin {
                        image_index: 999,
                        image_feature_index: id - real,
                    })
                }
            })
            .collect()
    }

    fn resolve_feature_geometry(
        &self,
        feature_ids: &[u32],
    ) -> Result<Vec<FeatureGeometry>, KdfError> {
        self.inner.resolve_feature_geometry(feature_ids)
    }
}

/// The scan of the origin table in front of the query counts the corpus
/// features it has scanned, one chunk at a time and all of them before the
/// query's first count, and a cancel set while it scans stops it before its
/// next chunk, so the query never starts.
#[test]
fn the_origin_scan_counts_its_features_and_stops_when_asked() {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    let corpus = corpus();
    let forest = forest(&corpus);
    let padded = || PaddedSources {
        inner: resident(&corpus),
        padding: 2 * ORIGIN_SCAN_CHUNK,
        origin_reads: Default::default(),
    };
    let total = (corpus.count + 2 * ORIGIN_SCAN_CHUNK) as u64;
    let keypoints = ImageKeypoints {
        positions: (0..PLANTED + BACKGROUND)
            .map(|row| corpus.sources.geometry[row][0])
            .collect(),
        affine_shapes: (0..PLANTED + BACKGROUND)
            .map(|row| {
                [
                    corpus.sources.geometry[row][1],
                    corpus.sources.geometry[row][2],
                ]
            })
            .collect(),
    };
    let center = corpus.query_positions[0];
    let radius = CANVAS / 3.0;
    let call = |sources: &dyn FeatureSources, progress: &Progress| {
        constellation_from_keypoints(
            &forest,
            sources,
            &keypoints,
            0,
            center,
            radius,
            &params(),
            progress,
        )
    };
    let silent = call(&resident(&corpus), &Progress::none()).expect("nothing asked it to stop");
    assert_eq!(silent.matches[0].image_index, 1);

    let events = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            events.lock().unwrap().push((unit.to_string(), done, total));
        }
    };
    let sources = padded();
    let reported = call(&sources, &Progress::to(&sink)).expect("nothing asked it to stop");
    assert_eq!(reported.feature_rows, silent.feature_rows);
    assert_eq!(reported.feature_ids, silent.feature_ids);
    assert_eq!(reported.matches, silent.matches);
    let events = events.into_inner().unwrap();
    let scanned: Vec<(u64, Option<u64>)> = events
        .iter()
        .take_while(|(unit, _, _)| unit == "feature")
        .map(|&(_, done, total)| (done, total))
        .collect();
    let chunk = ORIGIN_SCAN_CHUNK as u64;
    assert_eq!(
        scanned,
        [0, chunk, 2 * chunk, total].map(|done| (done, Some(total)))
    );
    // Then the query, and no further scanning.
    assert_eq!(events[scanned.len()].0, "descriptor", "{events:?}");
    assert!(events[scanned.len()..]
        .iter()
        .all(|(unit, _, _)| unit != "feature"));

    // A cancel set as the first chunk starts stops the scan before the second,
    // with no answer and no count from the query.
    let flag = AtomicBool::new(false);
    let seen = Mutex::new(Vec::new());
    let cancel_in_scan = |event: Event<'_>| {
        if let Event::Count { unit, .. } = event {
            seen.lock().unwrap().push(unit.to_string());
            if unit == "feature" {
                flag.store(true, Ordering::Relaxed);
            }
        }
    };
    let sources = padded();
    let stopped = call(&sources, &Progress::to(&cancel_in_scan).cancelled_by(&flag));
    assert!(
        matches!(stopped, Err(KdfError::Cancelled(_))),
        "{stopped:?}"
    );
    assert_eq!(seen.into_inner().unwrap(), ["feature"]);
    assert_eq!(sources.origin_reads.load(Ordering::Relaxed), 1);
}

/// A forest over a file finds an image's features in the range the file gives
/// for it: the answer is the whole scan's, but after the first search the scan
/// counts the features of that range alone and takes the cache's lock once for
/// each origin block the range is in. Where the images are interleaved, the
/// range is wider than the image, and the answer is still the whole scan's.
#[test]
fn a_file_s_scan_reads_only_the_range_of_its_image() {
    use crate::progress::Event;
    use std::sync::Mutex;

    const BLOCK: usize = 16;
    let in_order = corpus();
    let mut interleaved = corpus();
    (interleaved.sources.origins).sort_by_key(|o| (o.image_feature_index, o.image_index));
    let images = in_order.sources.image_names.len() as u32;
    let dir = tempfile::tempdir().unwrap();
    for (name, corpus) in [("in-order.kdf", in_order), ("interleaved.kdf", interleaved)] {
        let path = dir.path().join(name);
        let options = KdfWriteOptions {
            origin_block_rows: BLOCK,
            ..Default::default()
        };
        forest(&corpus)
            .write_kdf(&path, Some(&corpus.sources), &options, &Progress::none())
            .unwrap();
        let lazy = LazyKdForestU8::open(&path, KdfOpenOptions::default()).unwrap();
        let whole = resident(&corpus);

        let ids = |image| {
            let counts = Mutex::new(Vec::new());
            let sink = |event: Event<'_>| {
                if let Event::Count { done, total, unit } = event {
                    assert_eq!(unit, "feature");
                    counts.lock().unwrap().push((done, total.unwrap()));
                }
            };
            lazy.reset_io_stats();
            let found = lazy.image_feature_ids(image, &Progress::to(&sink)).unwrap();
            let stats = lazy.io_stats();
            let pins = stats.cache_hits + stats.cache_misses;
            (found, counts.into_inner().unwrap(), pins)
        };
        // The first search reads the whole table, once, before its own range.
        let blocks = corpus.count.div_ceil(BLOCK) as u64;
        let (_, counts, pins) = ids(0);
        assert!(counts.contains(&(corpus.count as u64, corpus.count as u64)));
        assert!(pins > blocks && pins <= 2 * blocks, "{pins} pins");

        for image in 0..images {
            let (found, counts, pins) = ids(image);
            let expected = whole.image_feature_ids(image, &Progress::none()).unwrap();
            assert_eq!(found, expected, "{name}, image {image}");
            let first = *expected.values().min().unwrap() as usize;
            let last = *expected.values().max().unwrap() as usize;
            let scanned = (last + 1 - first) as u64;
            assert_eq!(counts, [(0, scanned), (scanned, scanned)]);
            assert_eq!(pins, (last / BLOCK - first / BLOCK + 1) as u64);
            if name == "in-order.kdf" {
                assert_eq!(scanned, expected.len() as u64);
            }
        }
        let (none, _, pins) = ids(images);
        assert!(none.is_empty());
        assert_eq!(pins, 0);
    }
}

/// Rows of image 0 inside the radius, which for this corpus are exactly the
/// patch features (the background ones share no descriptor with any image).
fn expected_rows(corpus: &Corpus, center: [f32; 2], radius: f32) -> Vec<u32> {
    (0..PLANTED + BACKGROUND)
        .filter(|&row| {
            let at = corpus.sources.geometry[row][0];
            let dx = (at[0] - center[0]) as f64;
            let dy = (at[1] - center[1]) as f64;
            dx * dx + dy * dy <= (radius as f64) * (radius as f64)
        })
        .map(|row| row as u32)
        .collect()
}

/// Write image 0's features as a real `.sift` file.
fn write_query_sift(path: &std::path::Path, corpus: &Corpus) {
    let count = PLANTED + BACKGROUND;
    let mut positions = Array2::<f32>::zeros((count, 2));
    let mut affine = Array3::<f32>::zeros((count, 2, 2));
    let mut descriptors = Array2::<u8>::zeros((count, DIM));
    for row in 0..count {
        let geometry = corpus.sources.geometry[row];
        positions[[row, 0]] = geometry[0][0];
        positions[[row, 1]] = geometry[0][1];
        affine[[row, 0, 0]] = geometry[1][0];
        affine[[row, 0, 1]] = geometry[1][1];
        affine[[row, 1, 0]] = geometry[2][0];
        affine[[row, 1, 1]] = geometry[2][1];
        for column in 0..DIM {
            descriptors[[row, column]] = corpus.descriptors[row * DIM + column];
        }
    }
    let data = sfmtool_sift_format::SiftData {
        feature_tool_metadata: sfmtool_sift_format::FeatureToolMetadata {
            feature_tool: "test".into(),
            feature_type: "sift".into(),
            feature_options: serde_json::json!({"image_to_gray": {"formula": "G"}}),
        },
        metadata: sfmtool_sift_format::SiftMetadata {
            version: sfmtool_sift_format::SIFT_FORMAT_VERSION,
            image_name: "img0.jpg".into(),
            image_file_xxh128: "0".repeat(32),
            image_file_size: 1,
            image_width: CANVAS as u32,
            image_height: CANVAS as u32,
            feature_count: count as u32,
            sharpness: 0.0,
            gradient_structure_tensor_xx_yy_xy: [0.0; 3],
        },
        content_hash: sfmtool_sift_format::SiftContentHash::default(),
        positions_xy: positions,
        affine_shapes: affine,
        descriptors,
        thumbnail_y_x_rgb: Array3::<u8>::zeros((128, 128, 3)),
    };
    sfmtool_sift_format::write_sift(path, &data, 3, &crate::progress::Progress::none()).unwrap();
}

/// The error names the file once, and a missing file keeps its I/O kind.
#[test]
fn an_unreadable_sift_is_named_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.jpg.sift");
    let read = || match ImageKeypoints::read(&path) {
        Err(e) => e,
        Ok(_) => panic!("the file must be refused"),
    };
    let missing = read();
    assert!(
        matches!(&missing, KdfError::Io(e) if e.kind() == std::io::ErrorKind::NotFound),
        "{missing:?}"
    );
    std::fs::write(&path, b"not a zip archive").unwrap();
    let damaged = read();
    assert!(matches!(damaged, KdfError::InvalidFormat(_)), "{damaged:?}");
    for message in [missing.to_string(), damaged.to_string()] {
        let count = message.matches(&path.display().to_string()).count();
        assert_eq!(count, 1, "{message}");
    }
}
