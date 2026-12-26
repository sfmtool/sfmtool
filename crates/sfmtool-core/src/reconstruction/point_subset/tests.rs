// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Selecting a point subset: the caps and the floor hold, restricting to the
//! selected images comes before the cap, each order takes what it promises,
//! points at infinity are counted and spread, the options are checked, and the
//! filter builds the value the masks describe.
//!
//! The fixture is the demo's eight cameras on a ring with points and tracks
//! the test chooses; each observation's inline keypoint is the point's exact
//! projection plus an offset the test chooses, so a rescored error is known.

use std::sync::atomic::AtomicBool;

use nalgebra::{Point3, Vector3};
use ndarray::Array2;

use crate::progress::Progress;
use crate::reconstruction::data::{
    ObservationSource, Point3D, SfmrReconstruction, TrackObservation,
};

use super::*;

const IMAGES: usize = 8;

/// One fixture point: `(x, y, z, w)` and the images that observe it, in
/// track order, each with a pixel offset from the exact projection.
type ScenePoint = ([f64; 4], Vec<(u32, f32)>);

/// A finite point at `xyz` seen without offset in `images`.
fn finite(xyz: [f64; 3], images: &[u32]) -> ScenePoint {
    let mut images = images.to_vec();
    images.sort_unstable();
    (
        [xyz[0], xyz[1], xyz[2], 1.0],
        images.iter().map(|&i| (i, 0.0)).collect(),
    )
}

/// A point at infinity in direction `d` (normalised here) seen in `images`.
fn at_infinity(d: [f64; 3], images: &[u32]) -> ScenePoint {
    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    (
        [d[0] / n, d[1] / n, d[2] / n, 0.0],
        images.iter().map(|&i| (i, 0.0)).collect(),
    )
}

fn scene(points: &[ScenePoint]) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(1);
    assert_eq!(recon.image_count(), IMAGES);
    recon.point_set.points = points
        .iter()
        .map(|([x, y, z, w], _)| Point3D {
            position: Point3::new(*x, *y, *z),
            w: *w,
            color: [10, 20, 30],
            rms_reprojection_error: 9.0,
            normal: Vector3::new(0.0, 0.0, 1.0),
        })
        .collect();
    let camera = recon.image_set.cameras[0].clone();
    let mut tracks = Vec::new();
    let mut counts = Vec::new();
    let mut pixels: Vec<[f32; 2]> = Vec::new();
    let mut feature_indexes = Vec::new();
    let mut next_feature = [0u32; IMAGES];
    for (p, (_, rows)) in points.iter().enumerate() {
        for &(image, offset) in rows {
            let pose = &recon.image_set.images[image as usize];
            let point = &recon.point_set.points[p];
            let local = if point.is_at_infinity() {
                pose.quaternion_wxyz * point.position.coords
            } else {
                pose.quaternion_wxyz * point.position.coords + pose.translation_xyz
            };
            let (u, v) = camera.project(local.x / -local.z, local.y / -local.z);
            pixels.push([u as f32 + offset, v as f32]);
            tracks.push(TrackObservation {
                image_index: image,
                point_index: p as u32,
            });
            feature_indexes.push(next_feature[image as usize]);
            next_feature[image as usize] += 1;
        }
        counts.push(rows.len() as u32);
    }
    let mut keypoints_xy = Array2::<f32>::zeros((pixels.len(), 2));
    for (row, uv) in pixels.iter().enumerate() {
        keypoints_xy[[row, 0]] = uv[0];
        keypoints_xy[[row, 1]] = uv[1];
    }
    let set = &mut recon.point_set;
    set.tracks = tracks;
    set.observation_counts = counts;
    set.keypoints_xy = Some(keypoints_xy);
    set.observations = ObservationSource::SiftFiles {
        feature_indexes,
        feature_tool_hashes: vec![[0u8; 16]; IMAGES],
        sift_content_hashes: vec![[0u8; 16]; IMAGES],
    };
    recon.rebuild_derived_fields();
    recon
}

/// `count` finite points near the origin, point `i` seen in images
/// `i % 8` and `(i + 1) % 8`, and in `(i + 2) % 8` when `i` is even.
fn ring(count: usize) -> Vec<ScenePoint> {
    (0..count)
        .map(|i| {
            let t = i as f64 * 0.37;
            let mut images = vec![(i % IMAGES) as u32, ((i + 1) % IMAGES) as u32];
            if i % 2 == 0 {
                images.push(((i + 2) % IMAGES) as u32);
            }
            images.sort_unstable();
            finite(
                [0.3 * t.sin(), 0.3 * t.cos(), 0.1 * (t * 0.5).sin()],
                &images,
            )
        })
        .collect()
}

fn select(
    recon: &SfmrReconstruction,
    order: &PointOrder,
    options: &PointSubsetOptions,
) -> PointSubset {
    recon
        .select_point_subset(order, options, &Progress::none())
        .unwrap()
}

/// Kept observations per image.
fn per_image(recon: &SfmrReconstruction, subset: &PointSubset) -> Vec<usize> {
    let mut counts = vec![0; recon.image_count()];
    for (row, observation) in recon.point_set.tracks.iter().enumerate() {
        if subset.keep_observation[row] {
            counts[observation.image_index as usize] += 1;
        }
    }
    counts
}

/// The masks agree with each other and with the minimum track length.
fn assert_consistent(recon: &SfmrReconstruction, subset: &PointSubset, min_track: usize) {
    let mut rows = vec![0usize; recon.point_count()];
    for (row, observation) in recon.point_set.tracks.iter().enumerate() {
        if subset.keep_observation[row] {
            let p = observation.point_index as usize;
            assert!(subset.keep_point[p], "row {row} kept for dropped point {p}");
            rows[p] += 1;
        }
    }
    for (p, &n) in rows.iter().enumerate() {
        if subset.keep_point[p] {
            assert!(n >= min_track, "point {p} kept with {n} observations");
        }
    }
    assert_eq!(
        subset.keep_point.iter().filter(|&&k| k).count(),
        subset.report.points_kept
    );
    assert_eq!(
        subset.keep_observation.iter().filter(|&&k| k).count(),
        subset.report.observations_kept
    );
}

#[test]
fn the_point_cap_and_the_per_image_cap_hold() {
    let recon = scene(&ring(400));
    let options = PointSubsetOptions {
        max_points: Some(120),
        max_observations_per_image: Some(30),
        min_observations_per_image: 5,
        ..PointSubsetOptions::default()
    };
    let subset = select(&recon, &PointOrder::Random { seed: 3 }, &options);
    assert_consistent(&recon, &subset, 2);
    assert_eq!(subset.report.points_eligible, 400);
    assert!(subset.report.points_kept <= 120);
    assert_eq!(subset.report.points_kept_for_coverage, 0);
    let counts = per_image(&recon, &subset);
    assert!(counts.iter().all(|&c| c <= 30), "{counts:?}");
    // 120 points of two or three observations would need more than eight
    // images of 30, so the per-image cap binds: some images are full, and the
    // points left to take see a full image too often to keep two observations.
    assert!(
        counts.iter().filter(|&&c| c == 30).count() >= 4,
        "{counts:?}"
    );
    assert!(subset.report.points_kept < 120);
}

#[test]
fn a_point_that_cannot_keep_its_minimum_track_is_passed_over() {
    // A cap of one observation per image. Points 1 and 2 rank first and
    // fill images 0, 1, 2 and 3; point 0 sees only images 0 and 1, and point 4
    // has only image 6 left.
    let points = vec![
        finite([0.0, 0.0, 0.0], &[0, 1]),
        finite([0.1, 0.0, 0.0], &[0, 2]),
        finite([0.0, 0.1, 0.0], &[1, 3]),
        finite([0.0, 0.0, 0.1], &[4, 5]),
        finite([0.1, 0.1, 0.0], &[0, 1, 6]),
    ];
    let recon = scene(&points);
    let options = PointSubsetOptions {
        max_observations_per_image: Some(1),
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };
    let rank = PointOrder::Rank(vec![2.0, 0.0, 1.0, 3.0, 4.0]);
    let subset = select(&recon, &rank, &options);
    assert_consistent(&recon, &subset, 2);
    // Point 0 would keep no observation and point 4 one: both are passed
    // over, and point 3 after them is still taken.
    assert_eq!(subset.keep_point, vec![false, true, true, true, false]);
}

#[test]
fn two_observations_in_one_image_need_two_places() {
    let points = vec![
        finite([0.0, 0.0, 0.0], &[0, 0, 1]),
        finite([0.1, 0.0, 0.0], &[0, 2]),
    ];
    let recon = scene(&points);
    let options = PointSubsetOptions {
        max_observations_per_image: Some(1),
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };
    let subset = select(&recon, &PointOrder::Rank(vec![0.0, 1.0]), &options);
    assert_consistent(&recon, &subset, 2);
    // Point 0 keeps one of its two image-0 rows and its image-1 row; point 1
    // then finds image 0 full and is passed over.
    assert_eq!(
        subset.keep_observation,
        vec![true, false, true, false, false]
    );
    assert_eq!(subset.keep_point, vec![true, false]);
}

#[test]
fn restricting_to_the_images_comes_before_the_cap() {
    // Points 0..100 are seen in images 0..4 and rank first; points 100..140
    // are seen only in images 5..8 and rank last.
    let mut points = Vec::new();
    for i in 0..100 {
        let a = (i % 4) as u32;
        points.push(finite([0.01 * i as f64, 0.0, 0.0], &[a, (a + 1) % 4]));
    }
    for i in 0..40 {
        let a = 5 + (i % 3) as u32;
        points.push(finite(
            [0.0, 0.01 * i as f64, 0.0],
            &[a, if a == 7 { 5 } else { a + 1 }],
        ));
    }
    let recon = scene(&points);
    let rank = PointOrder::Rank((0..140).map(|i| i as f64).collect());
    let window: Vec<bool> = (0..IMAGES).map(|i| i >= 5).collect();
    let options = PointSubsetOptions {
        max_points: Some(25),
        min_observations_per_image: 0,
        images: Some(window),
        ..PointSubsetOptions::default()
    };
    let subset = select(&recon, &rank, &options);
    assert_consistent(&recon, &subset, 2);
    assert_eq!(subset.report.points_eligible, 40);
    assert_eq!(subset.report.points_kept, 25);
    // The first 25 of the window's own points, not the first 25 overall.
    let kept: Vec<usize> = (0..140).filter(|&p| subset.keep_point[p]).collect();
    assert_eq!(kept, (100..125).collect::<Vec<_>>());
    for (row, observation) in recon.point_set.tracks.iter().enumerate() {
        if subset.keep_observation[row] {
            assert!(observation.image_index >= 5);
        }
    }
}

#[test]
fn an_observation_outside_the_images_is_dropped_and_does_not_count() {
    // Seen in images 0, 1 and 2; with image 2 outside the selection, two
    // remain, so the point is eligible at a minimum of two and not at three.
    let recon = scene(&[finite([0.0, 0.0, 0.0], &[0, 1, 2])]);
    let window = Some(vec![true, true, false, true, true, true, true, true]);
    let options = PointSubsetOptions {
        min_observations_per_image: 0,
        images: window.clone(),
        ..PointSubsetOptions::default()
    };
    let subset = select(&recon, &PointOrder::Random { seed: 0 }, &options);
    assert_eq!(subset.keep_observation, vec![true, true, false]);
    let options = PointSubsetOptions {
        min_track_length: 3,
        ..options
    };
    let subset = select(&recon, &PointOrder::Random { seed: 0 }, &options);
    assert_eq!(subset.report.points_eligible, 0);
    assert_eq!(subset.keep_point, vec![false]);
}

#[test]
fn the_coverage_pass_tops_up_an_image_the_cap_starved() {
    // 200 points in images 0..6 rank first; image 7's 30 points (shared with
    // image 6) rank last, so a cap of 50 points leaves image 7 with nothing.
    // The first 50 give image 0 nine observations and image 6 eight, so a
    // floor of eight tops up image 7 alone.
    let mut points = Vec::new();
    for i in 0..200 {
        let a = (i % 6) as u32;
        points.push(finite([0.001 * i as f64, 0.0, 0.0], &[a, a + 1]));
    }
    for i in 0..30 {
        points.push(finite([0.0, 0.001 * i as f64, 0.0], &[6, 7]));
    }
    let recon = scene(&points);
    let rank = PointOrder::Rank((0..230).map(|i| i as f64).collect());
    let options = PointSubsetOptions {
        max_points: Some(50),
        min_observations_per_image: 8,
        ..PointSubsetOptions::default()
    };
    let subset = select(&recon, &rank, &options);
    assert_consistent(&recon, &subset, 2);
    let counts = per_image(&recon, &subset);
    assert_eq!(counts[7], 8, "{counts:?}");
    assert_eq!(subset.report.points_kept_for_coverage, 8);
    assert_eq!(subset.report.points_kept, 58);
    // The first eight of image 7's points, in the rank.
    let kept: Vec<usize> = (200..230).filter(|&p| subset.keep_point[p]).collect();
    assert_eq!(kept, (200..208).collect::<Vec<_>>());
    assert!(subset.report.images_below_minimum.is_empty());

    // A floor above what image 7 has is reported, after it takes all 30.
    let options = PointSubsetOptions {
        min_observations_per_image: 40,
        ..options
    };
    let subset = select(&recon, &rank, &options);
    assert_eq!(per_image(&recon, &subset)[7], 30);
    assert!(subset.report.images_below_minimum.contains(&7));
}

#[test]
fn a_rank_takes_the_lowest_first_with_ties_by_index() {
    let recon = scene(&ring(10));
    let rank = PointOrder::Rank(vec![5.0, 1.0, 1.0, 9.0, -2.0, 7.0, 1.0, 8.0, 6.0, 3.0]);
    let options = PointSubsetOptions {
        max_points: Some(3),
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };
    let subset = select(&recon, &rank, &options);
    let kept: Vec<usize> = (0..10).filter(|&p| subset.keep_point[p]).collect();
    // -2 (point 4), then two of the three 1s, in index order (1 and 2, not 6).
    assert_eq!(kept, vec![1, 2, 4]);
}

#[test]
fn a_seed_fixes_the_order() {
    let recon = scene(&ring(300));
    let options = PointSubsetOptions {
        max_points: Some(40),
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };
    let orders: [fn(u64) -> PointOrder; 2] = [
        |seed| PointOrder::Random { seed },
        |seed| PointOrder::Spread { seed },
    ];
    for order in orders {
        let a = select(&recon, &order(11), &options);
        let b = select(&recon, &order(11), &options);
        let c = select(&recon, &order(12), &options);
        assert_eq!(a, b);
        assert_ne!(a.keep_point, c.keep_point);
    }
}

#[test]
fn a_random_order_does_not_favour_low_error_points() {
    // Every point's stored error is its index, so a subset that favoured
    // either end would move the mean; a random one keeps it near the middle.
    let mut recon = scene(&ring(2000));
    for (i, point) in recon.point_set.points.iter_mut().enumerate() {
        point.rms_reprojection_error = i as f32;
    }
    let options = PointSubsetOptions {
        max_points: Some(200),
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };
    let subset = select(&recon, &PointOrder::Random { seed: 5 }, &options);
    let kept: Vec<f64> = (0..2000)
        .filter(|&p| subset.keep_point[p])
        .map(|p| p as f64)
        .collect();
    let mean = kept.iter().sum::<f64>() / kept.len() as f64;
    // The mean of 200 draws from 0..2000 has a standard deviation near 41.
    assert!((mean - 999.5).abs() < 150.0, "mean {mean}");
}

/// Four clusters of 1000, 40, 40 and 40 points, far apart.
fn clusters() -> (Vec<ScenePoint>, Vec<usize>) {
    let centres = [
        [0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [0.0, 5.0, 0.0],
        [0.0, 0.0, 5.0],
    ];
    let sizes = [1000, 40, 40, 40];
    let mut points = Vec::new();
    let mut cluster = Vec::new();
    for (c, (centre, &size)) in centres.iter().zip(&sizes).enumerate() {
        for i in 0..size {
            let t = i as f64 * 0.61;
            let a = (i % IMAGES) as u32;
            let b = ((i + 3) % IMAGES) as u32;
            points.push(finite(
                [
                    centre[0] + 0.2 * t.sin(),
                    centre[1] + 0.2 * t.cos(),
                    centre[2] + 0.2 * (t * 0.3).sin(),
                ],
                &[a.min(b), a.max(b)],
            ));
            cluster.push(c);
        }
    }
    (points, cluster)
}

#[test]
fn a_spread_order_reaches_every_cluster_first() {
    let (points, cluster) = clusters();
    let recon = scene(&points);
    let options = PointSubsetOptions {
        max_points: Some(4),
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };
    let reaches_all = |subset: &PointSubset| {
        let mut seen = [false; 4];
        for (p, &c) in cluster.iter().enumerate() {
            seen[c] |= subset.keep_point[p];
        }
        seen == [true; 4]
    };
    for seed in 0..5 {
        let subset = select(&recon, &PointOrder::Spread { seed }, &options);
        assert!(reaches_all(&subset), "spread, seed {seed}");
    }
    // Four random points reach all four only about once in a thousand: the
    // three small clusters hold 120 of 1120 points.
    for seed in 0..5 {
        let subset = select(&recon, &PointOrder::Random { seed }, &options);
        assert!(!reaches_all(&subset), "random, seed {seed}");
    }
}

#[test]
fn points_at_infinity_are_counted_and_spread_in_proportion() {
    let mut points = ring(30);
    for i in 0..10 {
        let t = i as f64 * 0.9;
        points.push(at_infinity([t.cos(), t.sin(), -1.0], &[0, 1]));
    }
    let recon = scene(&points);
    let options = PointSubsetOptions {
        max_points: Some(8),
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };
    let subset = select(&recon, &PointOrder::Spread { seed: 1 }, &options);
    assert_eq!(subset.report.infinity_points_eligible, 10);
    assert_eq!(subset.report.points_kept, 8);
    // A quarter of the eligible points are at infinity, so 2 of 8.
    assert_eq!(subset.report.infinity_points_kept, 2);
    let counted = (30..40).filter(|&p| subset.keep_point[p]).count();
    assert_eq!(counted, 2);
}

#[test]
fn the_interleave_keeps_both_orders_in_proportion() {
    let a: Vec<u32> = (0..6).collect();
    let b: Vec<u32> = (100..102).collect();
    assert_eq!(interleave(&a, &b), vec![0, 1, 100, 2, 3, 4, 101, 5]);
    assert_eq!(interleave(&a, &[]), a);
    assert_eq!(interleave(&[], &b), b);
}

#[test]
fn the_progressive_order_takes_one_point_per_cell_per_level() {
    // Two points in the low corner cell, one in the high corner, at the
    // finest grid: level 0 takes the lowest key of all three, level 1 the
    // high-corner point, and the remaining low point follows.
    let top = (1u32 << MORTON_BITS) - 1;
    let items = vec![
        (morton([0, 0, 0]), 5, 10),
        (morton([1, 0, 0]), 2, 11),
        (morton([top, top, top]), 9, 12),
    ];
    assert_eq!(progressive_order(items), vec![11, 12, 10]);
}

#[test]
fn bad_options_are_errors() {
    let recon = scene(&ring(5));
    let ok = PointSubsetOptions::default();
    let error = |order: PointOrder, options: PointSubsetOptions| {
        recon
            .select_point_subset(&order, &options, &Progress::none())
            .unwrap_err()
    };
    let random = || PointOrder::Random { seed: 0 };
    assert!(matches!(
        error(PointOrder::Rank(vec![0.0; 4]), ok.clone()),
        PointSubsetError::RankLength {
            expected: 5,
            got: 4
        }
    ));
    assert!(matches!(
        error(
            PointOrder::Rank(vec![0.0, 1.0, f64::NAN, 2.0, 3.0]),
            ok.clone()
        ),
        PointSubsetError::RankNotANumber { point: 2 }
    ));
    assert!(matches!(
        error(
            random(),
            PointSubsetOptions {
                images: Some(vec![true; 3]),
                ..ok.clone()
            }
        ),
        PointSubsetError::ImagesLength {
            expected: 8,
            got: 3
        }
    ));
    assert!(matches!(
        error(
            random(),
            PointSubsetOptions {
                max_points: Some(0),
                ..ok.clone()
            }
        ),
        PointSubsetError::ZeroCap(_)
    ));
    assert!(matches!(
        error(
            random(),
            PointSubsetOptions {
                max_observations_per_image: Some(0),
                min_observations_per_image: 0,
                ..ok.clone()
            }
        ),
        PointSubsetError::ZeroCap(_)
    ));
    assert!(matches!(
        error(
            random(),
            PointSubsetOptions {
                min_track_length: 0,
                ..ok.clone()
            }
        ),
        PointSubsetError::ZeroMinTrackLength
    ));
    assert!(matches!(
        error(
            random(),
            PointSubsetOptions {
                max_observations_per_image: Some(10),
                ..ok.clone()
            }
        ),
        PointSubsetError::MinimumAboveCap { min: 20, max: 10 }
    ));
}

#[test]
fn a_cancelled_selection_returns_cancelled() {
    let recon = scene(&ring(5));
    let flag = AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&flag);
    let error = recon
        .select_point_subset(
            &PointOrder::Spread { seed: 0 },
            &PointSubsetOptions::default(),
            &progress,
        )
        .unwrap_err();
    assert!(matches!(error, PointSubsetError::Cancelled));
}

#[test]
fn the_filter_builds_the_value_the_masks_describe() {
    // Point 0's image-2 observation is 6 px off and the others exact, so its
    // RMS over three is sqrt(12) and over the two exact ones zero.
    let points = vec![
        ([0.0, 0.0, 0.0, 1.0], vec![(0, 0.0), (1, 0.0), (2, 6.0)]),
        finite([0.1, 0.0, 0.0], &[1, 2]),
        finite([0.0, 0.1, 0.0], &[3, 4]),
    ];
    let mut recon = scene(&points);
    recon.recompute_point_errors().unwrap();
    assert!((recon.point_set.points[0].rms_reprojection_error - 12f32.sqrt()).abs() < 1e-3);
    recon.point_set.points[2].rms_reprojection_error = 7.0;
    let keep_point = vec![true, false, true];
    let keep_observation = vec![true, true, false, true, true, true, true];
    let out = recon
        .filter_observations_by_mask(&keep_point, &keep_observation, &Progress::none())
        .unwrap();
    assert_eq!(out.point_count(), 2);
    assert_eq!(out.point_set.tracks.len(), 4);
    assert_eq!(out.point_set.observation_counts, vec![2, 2]);
    let images: Vec<u32> = out.point_set.tracks.iter().map(|o| o.image_index).collect();
    assert_eq!(images, vec![0, 1, 3, 4]);
    // The keypoints travel with their rows.
    let kp = out.point_set.keypoints_xy.as_ref().unwrap();
    let source = recon.point_set.keypoints_xy.as_ref().unwrap();
    for (new, old) in [(0, 0), (1, 1), (2, 5), (3, 6)] {
        assert_eq!(kp.row(new), source.row(old));
    }
    // Point 0 lost its bad observation and is scored again; point 2 kept
    // every observation and keeps its stored error.
    assert!(out.point_set.points[0].rms_reprojection_error < 1e-3);
    assert_eq!(out.point_set.points[1].rms_reprojection_error, 7.0);
    // The depth statistics count the kept observations.
    let observed: u32 = out
        .image_set
        .depth_statistics
        .images
        .iter()
        .map(|s| s.observed.count)
        .sum();
    assert_eq!(observed, 4);
}

#[test]
fn the_filter_refuses_masks_of_the_wrong_length() {
    let recon = scene(&ring(3));
    let rows = recon.point_set.tracks.len();
    let error = recon
        .filter_observations_by_mask(&[true; 2], &vec![true; rows], &Progress::none())
        .err();
    assert!(matches!(
        error,
        Some(PointSubsetError::MaskLength {
            mask: "keep_point",
            ..
        })
    ));
    let error = recon
        .filter_observations_by_mask(&[true; 3], &vec![true; rows + 1], &Progress::none())
        .err();
    assert!(matches!(
        error,
        Some(PointSubsetError::MaskLength {
            mask: "keep_observation",
            ..
        })
    ));
}

#[test]
fn the_filter_refuses_a_kept_point_with_no_observations() {
    let recon = scene(&ring(3));
    let mut keep_observation = vec![true; recon.point_set.tracks.len()];
    for (row, observation) in recon.point_set.tracks.iter().enumerate() {
        if observation.point_index == 1 {
            keep_observation[row] = false;
        }
    }
    let error = recon
        .filter_observations_by_mask(&[true; 3], &keep_observation, &Progress::none())
        .err();
    assert!(matches!(
        error,
        Some(PointSubsetError::PointWithoutObservations { point: 1 })
    ));
    // Dropping the point with its rows is accepted.
    let out = recon
        .filter_observations_by_mask(&[true, false, true], &keep_observation, &Progress::none())
        .ok()
        .unwrap();
    assert_eq!(out.point_count(), 2);
}

#[test]
fn an_empty_selection_saves() {
    // Every image outside the selection: nothing is eligible, and the value
    // the masks describe has no points and still saves and loads.
    let recon = scene(&ring(20));
    let options = PointSubsetOptions {
        images: Some(vec![false; IMAGES]),
        ..PointSubsetOptions::default()
    };
    let subset = select(&recon, &PointOrder::Random { seed: 0 }, &options);
    assert_eq!(subset.report.points_kept, 0);
    assert_eq!(subset.report.images_below_minimum.len(), 0);
    let out = recon
        .filter_observations_by_mask(
            &subset.keep_point,
            &subset.keep_observation,
            &Progress::none(),
        )
        .ok()
        .unwrap();
    assert_eq!(out.point_count(), 0);
    assert_eq!(out.image_set.depth_statistics.images.len(), IMAGES);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty.sfmr");
    out.save(&path, &Progress::none()).ok().unwrap();
    assert!(path.exists());
}

/// A reconstruction's tracks as the arrays [`select_point_subset_of_tracks`]
/// takes, with its positions written as `(w x, w y, w z, w)` for a finite
/// point, the same point under another `w`.
fn track_arrays(recon: &SfmrReconstruction, w: f64) -> (Vec<u32>, Vec<u32>, Vec<[f64; 4]>) {
    let set = &recon.point_set;
    let point_indexes = set.tracks.iter().map(|o| o.point_index).collect();
    let image_indexes = set.tracks.iter().map(|o| o.image_index).collect();
    let positions = set
        .points
        .iter()
        .map(|p| {
            let s = if p.is_at_infinity() { 1.0 } else { w };
            let x = p.position;
            [s * x.x, s * x.y, s * x.z, s * p.w]
        })
        .collect();
    (point_indexes, image_indexes, positions)
}

#[test]
fn the_free_function_on_a_reconstructions_arrays_matches_the_method() {
    let mut points = ring(200);
    for i in 0..20 {
        let t = i as f64 * 0.9;
        points.push(at_infinity([t.cos(), t.sin(), -1.0], &[0, 1, 2]));
    }
    let recon = scene(&points);
    // A finite point's place is (x, y, z) / w, so w = 4 places the points
    // where the reconstruction does, exactly (a power of two).
    let (point_indexes, image_indexes, positions) = track_arrays(&recon, 4.0);
    let tracks = PointSubsetTracks {
        point_indexes: &point_indexes,
        image_indexes: &image_indexes,
        point_count: recon.point_count(),
        image_count: recon.image_count(),
        positions_xyzw: Some(&positions),
    };
    let mut window = vec![true; IMAGES];
    window[5] = false;
    let cases = [
        (
            PointOrder::Spread { seed: 2 },
            PointSubsetOptions {
                max_points: Some(40),
                max_observations_per_image: Some(25),
                min_observations_per_image: 10,
                ..PointSubsetOptions::default()
            },
        ),
        (
            PointOrder::Random { seed: 7 },
            PointSubsetOptions {
                max_points: Some(30),
                images: Some(window),
                ..PointSubsetOptions::default()
            },
        ),
        (
            PointOrder::Rank((0..220).map(|i| ((i * 37) % 220) as f64).collect()),
            PointSubsetOptions {
                max_points: Some(50),
                min_track_length: 3,
                min_observations_per_image: 0,
                ..PointSubsetOptions::default()
            },
        ),
    ];
    for (order, options) in &cases {
        let expected = select(&recon, order, options);
        let got =
            select_point_subset_of_tracks(&tracks, order, options, &Progress::none()).unwrap();
        assert_eq!(got, expected, "{order:?}");
        assert!(expected.report.points_kept > 0);
    }
    // The spread case keeps points at infinity, which the report counts.
    assert!(
        select(&recon, &cases[0].0, &cases[0].1)
            .report
            .infinity_points_kept
            > 0
    );
}

#[test]
fn without_positions_the_masks_are_the_same_and_none_is_counted_at_infinity() {
    let mut points = ring(40);
    for i in 0..10 {
        let t = i as f64 * 0.9;
        points.push(at_infinity([t.cos(), t.sin(), -1.0], &[0, 1]));
    }
    let recon = scene(&points);
    let (point_indexes, image_indexes, _) = track_arrays(&recon, 1.0);
    let tracks = PointSubsetTracks {
        point_indexes: &point_indexes,
        image_indexes: &image_indexes,
        point_count: recon.point_count(),
        image_count: recon.image_count(),
        positions_xyzw: None,
    };
    let order = PointOrder::Random { seed: 5 };
    let options = PointSubsetOptions::default();
    let expected = select(&recon, &order, &options);
    let got = select_point_subset_of_tracks(&tracks, &order, &options, &Progress::none()).unwrap();
    assert_eq!(expected.report.infinity_points_eligible, 10);
    assert_eq!(got.keep_point, expected.keep_point);
    assert_eq!(got.keep_observation, expected.keep_observation);
    assert_eq!(got.report.points_kept, expected.report.points_kept);
    assert_eq!(got.report.infinity_points_eligible, 0);
    assert_eq!(got.report.infinity_points_kept, 0);
}

#[test]
fn a_point_with_no_rows_is_not_eligible() {
    // Point 1 has no rows; points 0 and 2 have two each.
    let tracks = PointSubsetTracks {
        point_indexes: &[0, 0, 2, 2],
        image_indexes: &[0, 1, 0, 1],
        point_count: 3,
        image_count: 2,
        positions_xyzw: None,
    };
    let options = PointSubsetOptions {
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };
    let subset = select_point_subset_of_tracks(
        &tracks,
        &PointOrder::Random { seed: 0 },
        &options,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(subset.keep_point, [true, false, true]);
    assert_eq!(subset.report.points_eligible, 2);
}

#[test]
fn bad_track_arrays_are_errors() {
    let positions = [[0.0, 0.0, 0.0, 1.0]; 3];
    let good = PointSubsetTracks {
        point_indexes: &[0, 0, 1, 1, 2, 2],
        image_indexes: &[0, 1, 1, 2, 0, 2],
        point_count: 3,
        image_count: 3,
        positions_xyzw: Some(&positions),
    };
    let random = PointOrder::Random { seed: 0 };
    let spread = PointOrder::Spread { seed: 0 };
    let options = PointSubsetOptions::default();
    let error = |tracks: PointSubsetTracks<'_>, order: &PointOrder| {
        select_point_subset_of_tracks(&tracks, order, &options, &Progress::none()).unwrap_err()
    };
    assert!(select_point_subset_of_tracks(&good, &spread, &options, &Progress::none()).is_ok());
    assert!(matches!(
        error(
            PointSubsetTracks {
                image_indexes: &[0, 1, 1, 2, 0],
                ..good
            },
            &random
        ),
        PointSubsetError::TrackArrayLengths {
            point_indexes: 6,
            image_indexes: 5
        }
    ));
    assert!(matches!(
        error(
            PointSubsetTracks {
                point_indexes: &[0, 0, 1, 1, 3, 3],
                ..good
            },
            &random
        ),
        PointSubsetError::IndexOutOfRange {
            array: "point_indexes",
            row: 4,
            index: 3,
            count: 3
        }
    ));
    assert!(matches!(
        error(
            PointSubsetTracks {
                image_indexes: &[0, 1, 1, 3, 0, 2],
                ..good
            },
            &random
        ),
        PointSubsetError::IndexOutOfRange {
            array: "image_indexes",
            row: 3,
            index: 3,
            count: 3
        }
    ));
    assert_eq!(
        error(
            PointSubsetTracks {
                image_indexes: &[0, 1, 1, 2, 0],
                ..good
            },
            &random
        )
        .to_string(),
        "point_indexes has 6 rows and image_indexes has 5; they need one entry per row each"
    );
    let unsorted = error(
        PointSubsetTracks {
            point_indexes: &[0, 0, 2, 2, 1, 1],
            ..good
        },
        &random,
    );
    assert_eq!(
        unsorted.to_string(),
        "the rows are not sorted by point index: row 4 names a smaller point than row 3"
    );
    assert!(matches!(
        unsorted,
        PointSubsetError::TracksNotSorted { row: 4 }
    ));
    assert!(matches!(
        error(
            PointSubsetTracks {
                positions_xyzw: Some(&positions[..2]),
                ..good
            },
            &random
        ),
        PointSubsetError::PositionsLength {
            expected: 3,
            got: 2
        }
    ));
    assert!(matches!(
        error(
            PointSubsetTracks {
                positions_xyzw: None,
                ..good
            },
            &spread
        ),
        PointSubsetError::SpreadWithoutPositions
    ));
    assert!(matches!(
        error(
            PointSubsetTracks {
                image_count: u32::MAX as usize + 1,
                ..good
            },
            &random
        ),
        PointSubsetError::CountTooLarge {
            what: "images",
            count: 4_294_967_296
        }
    ));
}

/// The filter reports its three phases, counting the `.sift` files it reads
/// and the points it scores again, with the fraction running once from the
/// start to the end, and a cancel in any phase, between two `.sift` reads
/// included, stops it as its own cancellation.
#[test]
fn the_filter_reports_and_is_cancelled_in_every_phase() {
    use crate::analysis::reprojection_noise::tests::{
        as_sift_only, cancel_at_each_entry, noisy_demo, reported,
    };
    let mut recon = noisy_demo(20, [0.5, 0.5], 33);
    let dir = tempfile::tempdir().unwrap();
    recon.recompute_point_errors().unwrap();
    let sift_only = as_sift_only(&recon, &dir);
    let keep_point = vec![true; 20];
    // The first observation of every even point is dropped.
    let keep_observation: Vec<bool> = (0..40).map(|row| row % 4 != 0).collect();
    let filter =
        |p: &Progress<'_>| sift_only.filter_observations_by_mask(&keep_point, &keep_observation, p);
    let (result, seen) = reported(None, filter);
    let out = result.ok().unwrap();
    let expected = recon
        .filter_observations_by_mask(&keep_point, &keep_observation, &Progress::none())
        .ok()
        .unwrap();
    for (got, want) in out.point_set.points.iter().zip(&expected.point_set.points) {
        assert_eq!(got.rms_reprojection_error, want.rms_reprojection_error);
    }
    // The images the rescored points are seen in, and every image.
    let images = seen.entries.len() - 8;
    let all_images = sift_only.image_count();
    assert!(images > 1);
    let mut entries = vec!["> Take out rows".to_string(), "> Score points again".into()];
    entries.extend((0..=images).map(|k| format!("{k}/{images} images")));
    entries.extend(["0/10 points", "10/10 points", "> Compute depth statistics"].map(String::from));
    entries.extend([
        format!("0/{all_images} images"),
        format!("{all_images}/{all_images} images"),
    ]);
    assert_eq!(seen.entries, entries);
    seen.check_fraction();

    cancel_at_each_entry(
        &format!("{all_images}/{all_images} images"),
        filter,
        |result, at| {
            assert!(
                matches!(result, Err(PointSubsetError::Cancelled)),
                "cancelled at {at}"
            );
        },
    );
    assert_eq!(sift_only.point_count(), 20);
    assert_eq!(sift_only.point_set.tracks.len(), 40);
}
