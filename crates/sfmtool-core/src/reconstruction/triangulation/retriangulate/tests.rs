// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Re-solving the points of a whole reconstruction: what the value that comes
//! back holds, what it leaves alone, and every refusal.
//!
//! The fixture is a synthetic scene whose truth is known -- three images on a
//! short arc looking at a handful of points, every observation the exact
//! projection -- so a retriangulation run from a copy whose points have been
//! nudged has somewhere to converge to. The tests of several cameras use a
//! four-image variant whose images alternate between a pinhole and a fisheye.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use nalgebra::{Point3, UnitQuaternion, Vector3};
use ndarray::Array2;

use crate::camera::{CameraIntrinsics, CameraModel};
use crate::progress::{Event, Progress};
use crate::reconstruction::data::{
    ObservationSource, Point3D, PointConstraintColumns, SfmrImage, SfmrReconstruction,
    TrackObservation,
};
use crate::reconstruction::edited::{EditedReconstruction, PointMap};
use crate::reconstruction::triangulation::{
    retriangulate_points, ConsensusOptions, DisagreeingObservation, GeometryChange, LikelihoodRule,
    PointFit, PointVerdict, RetriangulateError, RetriangulateOptions, RetriangulateOutcome,
    RetriangulateReport, RetriangulateWhich,
};

use sfmtool_sfmr_format::{POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED};

const IMG_W: u32 = 640;
const IMG_H: u32 = 480;
const IMAGES: usize = 3;
/// How far a re-solved point may stand from the truth. The pixels are an
/// `f32` column, so the rays they state are the truth's to about a part in
/// ten million of the frame, and a place read off them cannot be nearer
/// than that.
const TRUTH_TOLERANCE: f64 = 1e-3;
const POINTS: usize = 5;

/// Deterministic pseudo-random in `[-1, 1]` from an index.
fn jitter(i: usize, salt: u64) -> f64 {
    let mut z = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z ^= z >> 27;
    ((z % 20001) as f64 / 10000.0) - 1.0
}

fn pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 500.0,
            principal_point_x: IMG_W as f64 / 2.0,
            principal_point_y: IMG_H as f64 / 2.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

/// Where `world` lands in image `i`, or `None` when it is outside the frame.
fn project(recon: &SfmrReconstruction, i: usize, world: Point3<f64>) -> Option<[f32; 2]> {
    let image = &recon.image_set.images[i];
    let camera = &recon.image_set.cameras[image.camera_index as usize];
    let local = image.quaternion_wxyz * world.coords + image.translation_xyz;
    let (u, v) = camera.ray_to_pixel([local.x, local.y, local.z])?;
    if u < 0.0 || v < 0.0 || u >= camera.width as f64 || v >= camera.height as f64 {
        return None;
    }
    Some([u as f32, v as f32])
}

/// The truth: cameras on an arc at radius 8 around the origin, points in a
/// box inside it, every observation the exact projection, and one square
/// patch frame per point so a rescale is measurable.
fn truth() -> SfmrReconstruction {
    scene(vec![pinhole()], &[0; IMAGES], |_, _| true)
}

/// The truth's construction over any list of cameras: one image per entry of
/// `camera_of`, taken through the camera it names, on the same arc, with point
/// `p` observed in image `i` wherever `sees(p, i)` says so. Every observation a
/// track is meant to carry has to land inside its frame.
fn scene(
    cameras: Vec<CameraIntrinsics>,
    camera_of: &[u32],
    sees: impl Fn(usize, usize) -> bool,
) -> SfmrReconstruction {
    let images = camera_of.len();
    let mut recon = SfmrReconstruction::demo(1);
    recon.image_set.cameras = cameras;
    recon.image_set.images = (0..images)
        .map(|i| {
            let angle = 0.3 * (i as f64 - (images as f64 - 1.0) / 2.0);
            let centre = Vector3::new(8.0 * angle.sin(), 0.0, 8.0 * angle.cos());
            let rotation = UnitQuaternion::face_towards(&centre, &Vector3::y()).inverse();
            SfmrImage {
                name: format!("image_{i:03}.jpg"),
                camera_index: camera_of[i],
                quaternion_wxyz: rotation,
                translation_xyz: -(rotation * centre),
                intrinsic_adjustment: Default::default(),
                readings: None,
            }
        })
        .collect();
    let stats = recon.image_set.depth_statistics.images[0].clone();
    recon.image_set.depth_statistics.images = vec![stats; images];
    recon.image_set.depth_histogram_counts =
        vec![recon.image_set.depth_histogram_counts[0].clone(); images];

    recon.point_set.points = (0..POINTS)
        .map(|p| Point3D {
            position: Point3::new(1.5 * jitter(p, 1), 1.5 * jitter(p, 2), 1.0 * jitter(p, 3)),
            w: 1.0,
            color: [10, 20, 30],
            rms_reprojection_error: 0.25,
            normal: Vector3::new(0.0, 0.0, -1.0),
        })
        .collect();

    let mut tracks = Vec::new();
    let mut counts = Vec::new();
    let mut keypoints: Vec<[f32; 2]> = Vec::new();
    let mut expected = Vec::new();
    for p in 0..POINTS {
        let mut count = 0u32;
        expected.push((0..images).filter(|&i| sees(p, i)).count() as u32);
        for i in (0..images).filter(|&i| sees(p, i)) {
            let Some(pixel) = project(&recon, i, recon.point_set.points[p].position) else {
                continue;
            };
            tracks.push(TrackObservation {
                image_index: i as u32,
                point_index: p as u32,
            });
            keypoints.push(pixel);
            count += 1;
        }
        counts.push(count);
    }
    assert_eq!(counts, expected, "the fixture is degenerate");
    let mut keypoints_xy = Array2::<f32>::zeros((keypoints.len(), 2));
    for (row, uv) in keypoints.iter().enumerate() {
        keypoints_xy[[row, 0]] = uv[0];
        keypoints_xy[[row, 1]] = uv[1];
    }
    let set = &mut recon.point_set;
    set.tracks = tracks;
    set.observation_counts = counts;
    set.keypoints_xy = Some(keypoints_xy);
    set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; images],
    };
    let mut u = Array2::<f32>::zeros((POINTS, 3));
    let mut v = Array2::<f32>::zeros((POINTS, 3));
    for p in 0..POINTS {
        u[[p, 0]] = 0.05;
        v[[p, 1]] = 0.05;
    }
    set.patch_u_halfvec_xyz = Some(u);
    set.patch_v_halfvec_xyz = Some(v);
    set.point_constraints = Some(PointConstraintColumns::all_free(POINTS));
    recon.metadata.feature_source =
        sfmtool_sfmr_format::FEATURE_SOURCE_EMBEDDED_PATCHES.to_string();
    recon.rebuild_derived_fields();
    recon
}

/// The truth with every point nudged off it, its pixels left where the truth
/// put them: what a retriangulation has to find its way back from.
fn nudged() -> SfmrReconstruction {
    nudge(truth())
}

/// `recon` with every point nudged off where it stands.
fn nudge(mut recon: SfmrReconstruction) -> SfmrReconstruction {
    for (p, point) in recon.point_set.points.iter_mut().enumerate() {
        point.position += Vector3::new(
            0.2 * jitter(p, 21),
            0.2 * jitter(p, 22),
            0.2 * jitter(p, 23),
        );
    }
    recon
}

fn edited(recon: SfmrReconstruction) -> EditedReconstruction {
    EditedReconstruction::new(Arc::new(recon))
}

/// How far point `p` of `recon` stands from the truth's.
fn error(recon: &SfmrReconstruction, truth: &SfmrReconstruction, p: usize) -> f64 {
    (recon.point_set.points[p].position - truth.point_set.points[p].position).norm()
}

/// Set point `p`'s constraint triple.
fn constrain(recon: &mut SfmrReconstruction, p: usize, kind: u8, distance: f64, reference: u32) {
    let columns = recon
        .point_set
        .point_constraints
        .as_mut()
        .expect("the fixture carries the columns");
    columns.point_constraints[p] = kind;
    columns.constraint_distances[p] = distance;
    columns.constraint_reference_images[p] = reference;
}

/// Check that a report's statuses, its counts and its census tell one story:
/// the statuses are one per index and ascending, every count is the number of
/// statuses of its kind, and the census's buckets are the statuses' verdicts.
fn assert_statuses_agree(report: &RetriangulateReport) {
    assert!(
        report.points.windows(2).all(|w| w[0].index < w[1].index),
        "the statuses are not one per index, ascending"
    );
    let c = &report.census;
    assert_eq!(report.read() + report.held(), report.points.len());
    assert_eq!(c.seen, report.read());
    assert_eq!(c.few, report.kept());
    for (count, verdict) in [
        (c.finite, PointVerdict::Finite),
        (c.finite_pruned, PointVerdict::FinitePruned),
        (c.marked, PointVerdict::Marked),
        (c.ranged, PointVerdict::Ranged),
        (c.thin, PointVerdict::Thin),
        (c.no_depth, PointVerdict::NoDepth),
        (c.behind, PointVerdict::Behind),
        (c.over_bar, PointVerdict::OverBar),
        (c.few, PointVerdict::Few),
        (c.no_consensus, PointVerdict::NoConsensus),
    ] {
        assert_eq!(count, report.with_verdict(verdict), "{verdict:?}");
    }
    // Every disagreeing observation listed belongs to a point whose status
    // counts it, and the census counts them all.
    assert!(report.disagreeing.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(c.disagreeing_obs, report.disagreeing.len());
    for point in &report.points {
        let listed = report
            .disagreeing
            .iter()
            .filter(|o| o.point == point.index)
            .count();
        assert_eq!(listed, point.disagreeing as usize, "{point:?}");
        if !matches!(point.outcome, RetriangulateOutcome::Solved { .. }) {
            assert_eq!(point.disagreeing, 0, "{point:?}");
        }
    }
    let mut pruned = 0usize;
    for point in &report.points {
        if let RetriangulateOutcome::Solved {
            verdict,
            pruned: dropped,
            ..
        } = point.outcome
        {
            assert_ne!(verdict, PointVerdict::Few, "a kept point reads as solved");
            assert!(
                dropped == 0 || verdict == PointVerdict::FinitePruned,
                "{dropped} observations pruned under {verdict:?}"
            );
            pruned += dropped as usize;
        }
    }
    assert_eq!(c.pruned_obs, pruned);
    let moved = report.points.iter().filter(|p| p.outcome.moved()).count();
    assert_eq!(report.moved(), moved);
    assert!(report.crossed() <= report.moved());
}

/// Check that each status names its point in both values: the map forwards
/// its `index` to its `new_index`, a live point stands there, and a point whose
/// geometry did not change stands there with the geometry it had.
fn assert_statuses_follow_the_map(
    report: &RetriangulateReport,
    map: &PointMap,
    before: &EditedReconstruction,
    after: &EditedReconstruction,
) {
    for status in &report.points {
        assert_eq!(
            map.forward(status.index),
            Some(status.new_index),
            "{status:?}"
        );
        assert_eq!(map.inverse(status.new_index), Some(status.index));
        let was = before.point(status.index).expect("a live index");
        let now = after.point(status.new_index).expect("a live index");
        let was = (was.point().position, was.point().w);
        let now = (now.point().position, now.point().w);
        if status.outcome.moved() {
            assert_ne!(now, was, "{status:?}");
        } else {
            assert_eq!(now, was, "{status:?}");
        }
    }
}

/// The outcome of the one point a report holds at `index`.
fn outcome_of(report: &RetriangulateReport, index: u32) -> RetriangulateOutcome {
    report
        .point(index)
        .expect("the point was asked about")
        .outcome
}

#[test]
fn every_point_lands_back_on_the_truth_its_pixels_state() {
    let truth = truth();
    let start = edited(nudged());
    let before: Vec<f64> = (0..POINTS).map(|p| error(&start.base, &truth, p)).collect();
    assert!(before.iter().all(|&e| e > 0.01), "{before:?}");

    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert_eq!(report.read(), POINTS);
    assert_eq!(report.observations, POINTS * IMAGES);
    assert_eq!(report.moved(), POINTS);
    assert_eq!(report.crossed(), 0);
    assert_eq!(report.kept(), 0);
    assert_eq!(report.held(), 0);
    assert_eq!(report.census.finite, POINTS);
    for p in 0..POINTS {
        assert!(
            error(&next.base, &truth, p) < TRUTH_TOLERANCE,
            "point {p} landed at {:?}",
            next.base.point_set.points[p].position
        );
    }
    // Each moved point stores the RMS of its residuals at its new position,
    // which is near zero on the truth, not the 0.25 px it stored before.
    let mut rescored = (*next.base).clone();
    rescored.recompute_point_errors().unwrap();
    for p in 0..POINTS {
        let stored = next.base.point_set.points[p].rms_reprojection_error;
        assert_eq!(stored, rescored.point_set.points[p].rms_reprojection_error);
        assert!(stored < 0.01, "point {p}: {stored} px");
    }
    // Nothing was deleted and nothing created, so every index still means
    // what it meant.
    for p in 0..POINTS as u32 {
        assert_eq!(map.forward(p), Some(p));
    }
    assert!(report.median_shift() > 0.0, "{}", report.median_shift());

    // One status per point, each a finite position that moved, by as far as
    // the nudge put it off the truth.
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
    assert_eq!(report.points.len(), POINTS);
    for (p, status) in report.points.iter().enumerate() {
        assert_eq!((status.index, status.new_index), (p as u32, p as u32));
        let RetriangulateOutcome::Solved {
            verdict: PointVerdict::Finite,
            pruned: 0,
            change: GeometryChange::Moved { shift: Some(shift) },
        } = status.outcome
        else {
            panic!("point {p}: {:?}", status.outcome);
        };
        assert!((shift - before[p]).abs() < TRUTH_TOLERANCE, "point {p}");
    }
    assert_eq!(
        outcome_of(&report, 0).to_string(),
        "finite",
        "a moved finite point reads as its verdict alone"
    );
}

#[test]
fn the_input_is_left_exactly_as_it_was() {
    let start = edited(nudged());
    let before = start.base.point_set.points.clone();
    let _ = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(start.base.point_set.points, before);
}

#[test]
fn a_held_point_is_never_read_and_never_moves() {
    let mut recon = nudged();
    constrain(&mut recon, 2, POINT_CONSTRAINT_HELD, f64::NAN, u32::MAX);
    let held_at = recon.point_set.points[2].position;
    let start = edited(recon);

    let (next, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert_eq!(report.held(), 1);
    assert_eq!(report.read(), POINTS - 1);
    assert_eq!(report.moved(), POINTS - 1);
    assert_eq!(next.base.point_set.points[2].position, held_at);

    // The held point has a status like every other, and it says it was not
    // read.
    assert_eq!(report.points.len(), POINTS);
    assert_eq!(outcome_of(&report, 2), RetriangulateOutcome::Held);
    assert_eq!(report.point(2).expect("asked about").new_index, 2);
    assert_statuses_agree(&report);
}

#[test]
fn a_held_point_among_others_named_has_its_own_status() {
    let mut recon = nudged();
    constrain(&mut recon, 2, POINT_CONSTRAINT_HELD, f64::NAN, u32::MAX);
    let start = edited(recon);
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[4, 2, 4]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("point 4 is solved");
    // Each index named once, ascending, the held one included.
    let indexes: Vec<u32> = report.points.iter().map(|p| p.index).collect();
    assert_eq!(indexes, [2, 4]);
    assert_eq!(outcome_of(&report, 2), RetriangulateOutcome::Held);
    assert!(outcome_of(&report, 4).moved());
    assert_eq!(report.point(0), None, "point 0 was not asked about");
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}

#[test]
fn a_held_point_on_its_own_leaves_nothing_to_solve() {
    let mut recon = nudged();
    constrain(&mut recon, 1, POINT_CONSTRAINT_HELD, f64::NAN, u32::MAX);
    let start = edited(recon);
    assert_eq!(
        retriangulate_points(
            &start,
            RetriangulateWhich::These(&[1]),
            &RetriangulateOptions::default(),
            &Progress::none(),
        )
        .expect_err("a held point is not solved"),
        RetriangulateError::NothingToSolve
    );
}

#[test]
fn a_ranged_point_keeps_the_distance_the_value_states() {
    let truth = truth();
    let centre = truth.image_set.images[0].camera_center();
    let range = (truth.point_set.points[3].position - centre).norm() + 1.0;
    let mut recon = nudged();
    constrain(&mut recon, 3, POINT_CONSTRAINT_RANGED, range, 0);
    let start = edited(recon);

    let (next, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert_eq!(report.census.ranged, 1);
    // A point solved at its distance keeps its representation, so it keeps
    // its constraint.
    assert_eq!(report.released(), 0);
    assert_eq!(
        next.point(3).expect("live").constraint(),
        Some((POINT_CONSTRAINT_RANGED, range, 0))
    );
    let got = (next.base.point_set.points[3].position - centre).norm();
    assert!((got - range).abs() < 1e-9 * range, "{got} is not {range}");
    // And the free points beside it are unaffected.
    assert!(error(&next.base, &truth, 0) < TRUTH_TOLERANCE);

    assert!(matches!(
        outcome_of(&report, 3),
        RetriangulateOutcome::Solved {
            verdict: PointVerdict::Ranged,
            pruned: 0,
            change: GeometryChange::Moved { shift: Some(_) },
        }
    ));
    assert_statuses_agree(&report);
}

#[test]
fn a_ranged_point_naming_no_reference_is_solved_free() {
    let truth = truth();
    let mut recon = nudged();
    constrain(
        &mut recon,
        3,
        POINT_CONSTRAINT_RANGED,
        2.0,
        sfmtool_sfmr_format::NO_REFERENCE_IMAGE,
    );
    let start = edited(recon);
    let (next, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.census.ranged, 0);
    assert!(error(&next.base, &truth, 3) < TRUTH_TOLERANCE);
}

#[test]
fn a_cancelled_retriangulation_writes_nothing() {
    let start = edited(nudged());
    let flag = AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&flag);
    assert_eq!(
        retriangulate_points(
            &start,
            RetriangulateWhich::All,
            &RetriangulateOptions::default(),
            &progress,
        )
        .expect_err("a cancelled call has no answer"),
        RetriangulateError::Cancelled
    );
}

#[test]
fn a_cancel_that_lands_while_the_arrays_are_gathered_still_stops_it() {
    // The flag is set by the first thing the gather reports, so it is
    // already set when the stage boundary after it reads it.
    let start = edited(nudged());
    let flag = AtomicBool::new(false);
    let sink = |_: Event<'_>| flag.store(true, std::sync::atomic::Ordering::Relaxed);
    let progress = Progress::to(&sink).cancelled_by(&flag);
    assert_eq!(
        retriangulate_points(
            &start,
            RetriangulateWhich::All,
            &RetriangulateOptions::default(),
            &progress,
        )
        .expect_err("a cancelled call has no answer"),
        RetriangulateError::Cancelled
    );
}

#[test]
fn one_point_is_an_overlay_edit_over_the_very_same_base() {
    let truth = truth();
    let start = edited(nudged());
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[1]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert_eq!(report.read(), 1);
    assert_eq!(report.moved(), 1);
    assert_eq!(report.observations, IMAGES);
    assert!(
        Arc::ptr_eq(&next.base, &start.base),
        "the base was rewritten"
    );
    assert_eq!(next.point_count(), POINTS);

    // Delete-and-re-add: the point took a new index, and the map says so.
    let to = map.forward(1).expect("the point survived");
    assert_ne!(to, 1);
    assert!(matches!(map, PointMap::Replaced(_)));
    let moved = next.point(to).expect("the replacement is live");
    assert!(
        (moved.point().position - truth.point_set.points[1].position).norm() < TRUTH_TOLERANCE,
        "{:?}",
        moved.point().position
    );
    // It is scored at its new position; the others keep their stored error.
    assert!(
        moved.point().rms_reprojection_error < 0.01,
        "{}",
        moved.point().rms_reprojection_error
    );
    assert_eq!(
        next.point(0)
            .expect("still live")
            .point()
            .rms_reprojection_error,
        0.25
    );
    // And nothing else moved.
    assert_eq!(map.forward(0), Some(0));
    assert_eq!(
        next.point(0).expect("still live").point().position,
        start.base.point_set.points[0].position
    );

    // The one status names both indexes, and no other point has one.
    assert_eq!(report.points.len(), 1);
    let status = report.point(1).expect("point 1 was asked about");
    assert_eq!(status.new_index, to);
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}

#[test]
fn a_point_that_does_not_move_takes_no_new_index() {
    // The first pass settles the point on what its pixels state; the second
    // reads the same pixels at the same poses, so it has nothing to do and
    // the point keeps the index the first pass gave it.
    let start = edited(truth());
    let (once, first, _) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[1]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let settled = first.forward(1).expect("the point survived");

    let (twice, map, report) = retriangulate_points(
        &once,
        RetriangulateWhich::These(&[settled]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.read(), 1);
    assert_eq!(report.moved(), 0);
    assert_eq!(map.forward(settled), Some(settled));
    assert_eq!(twice.point_count(), POINTS);
    assert_eq!(twice.added.points.len(), once.added.points.len());

    // Solved, and the answer is the geometry it had, so it keeps its index.
    let status = report.point(settled).expect("asked about");
    assert_eq!(status.new_index, settled);
    assert_eq!(
        status.outcome,
        RetriangulateOutcome::Solved {
            verdict: PointVerdict::Finite,
            pruned: 0,
            change: GeometryChange::Unchanged,
        }
    );
    assert_eq!(status.outcome.to_string(), "finite, unchanged");
    assert!(report.median_shift().is_nan());
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &once, &twice);
}

#[test]
fn a_point_too_few_observations_place_keeps_where_it_stood() {
    let mut recon = nudged();
    // Point 4 keeps one sighting, which states a direction and no place.
    let first = recon
        .point_set
        .tracks
        .iter()
        .position(|o| o.point_index == 4)
        .expect("point 4 is seen");
    let rows: Vec<usize> = (0..recon.point_set.tracks.len())
        .filter(|&row| recon.point_set.tracks[row].point_index != 4 || row == first)
        .collect();
    let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    *keypoints_xy = keypoints_xy.select(ndarray::Axis(0), &rows);
    recon.point_set.tracks = rows
        .iter()
        .map(|&row| recon.point_set.tracks[row])
        .collect();
    recon.point_set.observation_counts[4] = 1;
    recon.rebuild_derived_fields();
    let stood_at = recon.point_set.points[4].position;

    let start = edited(recon);
    let (next, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert_eq!(report.kept(), 1);
    assert_eq!(report.census.few, 1);
    assert_eq!(next.base.point_set.points[4].position, stood_at);
    assert_eq!(next.base.point_set.points[4].w, 1.0);

    let kept = report.point(4).expect("asked about");
    assert_eq!(kept.outcome, RetriangulateOutcome::Kept);
    assert_eq!(kept.outcome.verdict(), Some(PointVerdict::Few));
    assert_eq!(kept.new_index, 4);
    assert_eq!(kept.outcome.to_string(), PointVerdict::Few.label());
    assert_statuses_agree(&report);
}

#[test]
fn a_floor_wide_enough_turns_every_point_into_a_direction() {
    let start = edited(nudged());
    let (next, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions {
            // Wider than the arc, so no pair of rays opens past it.
            floor_rad: Some(1.0),
            ..RetriangulateOptions::default()
        },
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert_eq!(report.census.thin, POINTS);
    assert_eq!(report.crossed(), POINTS);
    assert_eq!(report.moved(), POINTS);
    assert!(next
        .base
        .point_set
        .points
        .iter()
        .all(|p| p.is_at_infinity()));
    assert_eq!(next.base.point_set.infinity_point_count, POINTS);
    // A crossing has no distance in the scene, so none is reported.
    assert!(report.median_shift().is_nan());

    for status in &report.points {
        assert_eq!(
            status.outcome,
            RetriangulateOutcome::Solved {
                verdict: PointVerdict::Thin,
                pruned: 0,
                change: GeometryChange::Crossed,
            }
        );
    }
    assert_statuses_agree(&report);
}

#[test]
fn a_direction_is_read_as_one_and_stays_one() {
    let mut recon = nudged();
    recon.point_set.points[0].w = 0.0;
    recon.point_set.points[0].position = Point3::new(0.0, 0.0, -1.0);
    recon.rebuild_derived_fields();
    let start = edited(recon);
    let (next, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.census.marked, 1);
    assert_eq!(report.crossed(), 0);
    assert!(next.base.point_set.points[0].is_at_infinity());

    // The direction turned to the one its rays agree on, which is a move with
    // no distance.
    assert_eq!(
        outcome_of(&report, 0),
        RetriangulateOutcome::Solved {
            verdict: PointVerdict::Marked,
            pruned: 0,
            change: GeometryChange::Moved { shift: None },
        }
    );
    assert_statuses_agree(&report);
}

#[test]
fn the_patch_frame_of_a_moved_point_keeps_its_angular_size() {
    let start = edited(nudged());
    let before = start
        .base
        .point_set
        .patch_u_halfvec_xyz
        .as_ref()
        .expect("the fixture carries frames")[[0, 0]];
    let (next, _, _) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let after = next
        .base
        .point_set
        .patch_u_halfvec_xyz
        .as_ref()
        .expect("the frames survive")[[0, 0]];
    let ratio = f64::from(after / before);
    let was = start
        .base
        .image_set
        .placement_scale(&start.base.point_set.points[0].position);
    let now = next
        .base
        .image_set
        .placement_scale(&next.base.point_set.points[0].position);
    assert!(
        (ratio - now / was).abs() < 1e-5,
        "{ratio} is not {}",
        now / was
    );
}

#[test]
fn an_unposed_image_does_not_stop_a_moved_points_frame_from_rescaling() {
    // The truth with a fourth image that sees nothing and has no pose. Its
    // placeholder centre is not a camera centre, so the placement distance is
    // measured from the three posed ones.
    let mut recon = nudge(scene(vec![pinhole()], &[0; 4], |_, i| i < 3));
    recon.image_set.images[3].translation_xyz = Vector3::new(f64::NAN, f64::NAN, f64::NAN);
    let centroid = Point3::from(
        (0..3)
            .map(|i| recon.image_set.images[i].camera_center().coords)
            .sum::<Vector3<f64>>()
            / 3.0,
    );
    let start = edited(recon);
    let (_, _, u_before, v_before) = written(&start, 0);
    let was = (start.base.point_set.points[0].position - centroid).norm();

    for which in [RetriangulateWhich::All, RetriangulateWhich::These(&[0])] {
        let (next, _, report) = retriangulate_points(
            &start,
            which,
            &RetriangulateOptions::default(),
            &Progress::none(),
        )
        .expect("the fixture retriangulates");
        let status = report.point(0).expect("asked about");
        assert_eq!(status.outcome.verdict(), Some(PointVerdict::Finite));
        let (position, w, u_after, v_after) = written(&next, status.new_index);
        assert_eq!(w, 1.0);
        let expected = (position - centroid).norm() / was;
        assert!(
            (expected - 1.0).abs() > 1e-3,
            "the move changes the placement distance"
        );
        for (after, before) in [(&u_after, &u_before), (&v_after, &v_before)] {
            assert!(after.iter().all(|c| c.is_finite()), "{which:?}: {after:?}");
            for (a, b) in after.iter().zip(before) {
                if *b != 0.0 {
                    let ratio = f64::from(a / b);
                    assert!(
                        (ratio - expected).abs() < 1e-5,
                        "{which:?}: {ratio} is not {expected}"
                    );
                }
            }
        }
    }
}

/// A fisheye camera whose focal and model both differ from [`pinhole`], so a
/// pixel read through the wrong one of the two states a different ray.
fn fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: 300.0,
            principal_point_x: IMG_W as f64 / 2.0 + 7.0,
            principal_point_y: IMG_H as f64 / 2.0 - 5.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

/// Four images on the arc, alternating between [`pinhole`] (camera 0) and
/// [`fisheye`] (camera 1). Points 0 and 1 are seen through the pinhole alone,
/// points 2 and 3 through the fisheye alone, and point 4 through both.
fn two_camera_truth() -> SfmrReconstruction {
    scene(vec![pinhole(), fisheye()], &[0, 1, 0, 1], |p, i| match p {
        0 | 1 => i % 2 == 0,
        2 | 3 => i % 2 == 1,
        _ => true,
    })
}

#[test]
fn each_track_is_solved_through_the_cameras_that_saw_it() {
    let truth = two_camera_truth();
    let start = edited(nudge(two_camera_truth()));
    let before: Vec<f64> = (0..POINTS).map(|p| error(&start.base, &truth, p)).collect();
    assert!(before.iter().all(|&e| e > 0.01), "{before:?}");

    // A bar a fraction of a pixel wide: it reads every observation's residual
    // through that observation's own camera, so it passes only where each
    // one was projected through the lens that took it.
    let options = RetriangulateOptions {
        bar_px: Some(0.01),
        ..RetriangulateOptions::default()
    };
    let (next, _, report) =
        retriangulate_points(&start, RetriangulateWhich::All, &options, &Progress::none())
            .expect("a value taken through two cameras retriangulates");

    assert_eq!(report.read(), POINTS);
    assert_eq!(report.observations, 2 + 2 + 2 + 2 + 4);
    assert_eq!(report.census.finite, POINTS, "{:?}", report.census);
    assert_eq!(report.moved(), POINTS);
    for p in 0..POINTS {
        assert!(
            error(&next.base, &truth, p) < TRUTH_TOLERANCE,
            "point {p} landed at {:?}",
            next.base.point_set.points[p].position
        );
    }
}

#[test]
fn a_track_read_through_the_wrong_camera_does_not_land_on_the_truth() {
    // The control for the test above: the same pixels with the image set saying
    // every image was taken through the pinhole. The fisheye's pixels then
    // state the wrong rays, so the tracks they belong to miss the truth, and
    // the pinhole-only tracks are untouched by the change.
    let truth = two_camera_truth();
    let mut recon = nudge(two_camera_truth());
    recon.image_set.cameras[1] = pinhole();
    let (next, _, _) = retriangulate_points(
        &edited(recon),
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    for p in 0..2 {
        assert!(error(&next.base, &truth, p) < TRUTH_TOLERANCE, "point {p}");
    }
    for p in 2..POINTS {
        assert!(
            !next.base.point_set.points[p].is_at_infinity()
                && error(&next.base, &truth, p) > 100.0 * TRUTH_TOLERANCE,
            "point {p} landed on the truth through the wrong lens"
        );
    }
}

/// [`two_camera_truth`], nudged, with point 3 (seen through the fisheye
/// alone) and point 4 (seen through both cameras) ranged at their true
/// distance from image 1, a fisheye image. Returns the value and that image's
/// centre.
fn two_camera_ranged() -> (SfmrReconstruction, Point3<f64>) {
    let truth = two_camera_truth();
    let centre = truth.image_set.images[1].camera_center();
    let mut recon = nudge(two_camera_truth());
    for p in [3, 4] {
        let range = (truth.point_set.points[p].position - centre).norm();
        constrain(&mut recon, p, POINT_CONSTRAINT_RANGED, range, 1);
    }
    (recon, centre)
}

#[test]
fn a_ranged_point_seen_through_the_second_camera_lands_on_the_truth() {
    let truth = two_camera_truth();
    let (recon, centre) = two_camera_ranged();
    let (next, _, report) = retriangulate_points(
        &edited(recon),
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("a value taken through two cameras retriangulates");

    assert_eq!(report.census.ranged, 2, "{:?}", report.census);
    for p in [3, 4] {
        let range = (truth.point_set.points[p].position - centre).norm();
        let got = (next.base.point_set.points[p].position - centre).norm();
        assert!((got - range).abs() < 1e-9 * range, "{got} is not {range}");
        assert!(
            error(&next.base, &truth, p) < TRUTH_TOLERANCE,
            "point {p} landed at {:?}",
            next.base.point_set.points[p].position
        );
    }
}

#[test]
fn a_ranged_point_read_through_the_wrong_camera_does_not_land_on_the_truth() {
    // The control for the test above: the distance alone does not place the
    // point, so with the image set saying every image was taken through the
    // pinhole, the fisheye's pixels state the wrong rays and the ranged points
    // miss the truth while still keeping their distance.
    let truth = two_camera_truth();
    let (mut recon, centre) = two_camera_ranged();
    recon.image_set.cameras[1] = pinhole();
    let (next, _, report) = retriangulate_points(
        &edited(recon),
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert_eq!(report.census.ranged, 2, "{:?}", report.census);
    for p in [3, 4] {
        let range = (truth.point_set.points[p].position - centre).norm();
        let got = (next.base.point_set.points[p].position - centre).norm();
        assert!((got - range).abs() < 1e-9 * range, "{got} is not {range}");
        assert!(
            error(&next.base, &truth, p) > 100.0 * TRUTH_TOLERANCE,
            "point {p} landed on the truth through the wrong lens"
        );
    }
}

/// `recon` with point `p` moved to `world` and each of its observations
/// re-projected through its own image's camera.
fn move_point(recon: &mut SfmrReconstruction, p: usize, world: Point3<f64>) {
    recon.point_set.points[p].position = world;
    let rows: Vec<(usize, usize)> = recon
        .point_set
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, t)| t.point_index as usize == p)
        .map(|(row, t)| (row, t.image_index as usize))
        .collect();
    let pixels: Vec<[f32; 2]> = rows
        .iter()
        .map(|&(_, i)| project(recon, i, world).expect("the moved point is in every frame"))
        .collect();
    let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() else {
        unreachable!("the fixture embeds its keypoints");
    };
    for (&(row, _), uv) in rows.iter().zip(&pixels) {
        keypoints_xy[[row, 0]] = uv[0];
        keypoints_xy[[row, 1]] = uv[1];
    }
    recon.rebuild_derived_fields();
}

/// [`two_camera_truth`] with point 4, the one seen through both cameras,
/// moved out to `FAR` units in front of the arc, so its four rays cross at an
/// angle far below what a fraction of a pixel of noise can resolve. Returns
/// the value and the direction the far point lies in.
fn two_camera_far() -> (SfmrReconstruction, Vector3<f64>) {
    const FAR: f64 = 1.0e5;
    let mut recon = two_camera_truth();
    let far = Point3::new(30.0, -20.0, -FAR);
    move_point(&mut recon, 4, far);
    (recon, far.coords.normalize())
}

#[test]
fn a_far_track_seen_through_two_cameras_becomes_its_bearing() {
    // The likelihood rule on a value taken through two cameras: the far track,
    // seen through the pinhole and the fisheye, has no depth at a fifth of a
    // pixel and becomes the bearing its rays share, while the near tracks --
    // through the pinhole alone, the fisheye alone, or both -- keep a depth
    // and land on the truth.
    let (recon, direction) = two_camera_far();
    let truth = recon.clone();
    let options = RetriangulateOptions {
        likelihood: Some(LikelihoodRule::at(0.2)),
        ..RetriangulateOptions::default()
    };
    let start = edited(nudge(recon));
    let (next, map, report) =
        retriangulate_points(&start, RetriangulateWhich::All, &options, &Progress::none())
            .expect("a value taken through two cameras retriangulates");

    assert_eq!(report.census.no_depth, 1, "{:?}", report.census);
    assert_eq!(report.census.finite, POINTS - 1, "{:?}", report.census);
    assert_eq!(report.crossed(), 1);
    for p in 0..4 {
        assert!(error(&next.base, &truth, p) < TRUTH_TOLERANCE, "point {p}");
    }
    let far = &next.base.point_set.points[4];
    assert!(far.is_at_infinity());
    let off = far.position.coords.normalize().angle(&direction);
    assert!(off < 1e-5, "the bearing is {off} rad off the far point");

    // The far point's status names the rule that made it a direction, and it
    // crossed from the position it was stored at; the near ones moved as
    // positions.
    assert_eq!(
        outcome_of(&report, 4),
        RetriangulateOutcome::Solved {
            verdict: PointVerdict::NoDepth,
            pruned: 0,
            change: GeometryChange::Crossed,
        }
    );
    assert_eq!(
        outcome_of(&report, 4).to_string(),
        PointVerdict::NoDepth.label()
    );
    for p in 0..4 {
        assert!(
            matches!(
                outcome_of(&report, p),
                RetriangulateOutcome::Solved {
                    verdict: PointVerdict::Finite,
                    pruned: 0,
                    change: GeometryChange::Moved { shift: Some(_) },
                }
            ),
            "point {p}: {:?}",
            outcome_of(&report, p)
        );
    }
    assert_eq!(report.with_verdict(PointVerdict::NoDepth), 1);
    assert_eq!(report.with_verdict(PointVerdict::Finite), POINTS - 1);
    assert_eq!(report.moved(), POINTS);
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}

#[test]
fn a_far_point_named_alone_is_rewritten_as_its_bearing_and_says_why() {
    // The likelihood rule under `These`: the far point is the one asked about,
    // it becomes its bearing, takes a new index, and its status says the
    // likelihood rule decided it.
    let (recon, direction) = two_camera_far();
    let options = RetriangulateOptions {
        likelihood: Some(LikelihoodRule::at(0.2)),
        ..RetriangulateOptions::default()
    };
    let start = edited(recon);
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[4]),
        &options,
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.points.len(), 1);
    let status = *report.point(4).expect("point 4 was asked about");
    assert_eq!(
        status.outcome,
        RetriangulateOutcome::Solved {
            verdict: PointVerdict::NoDepth,
            pruned: 0,
            change: GeometryChange::Crossed,
        }
    );
    assert_ne!(status.new_index, 4, "a rewritten point takes a new index");
    let far = next.point(status.new_index).expect("live").point().clone();
    assert!(far.is_at_infinity());
    assert!(far.position.coords.normalize().angle(&direction) < 1e-5);
    assert_eq!(report.census.no_depth, 1);
    assert_eq!(report.crossed(), 1);
    assert!(report.median_shift().is_nan(), "a crossing has no distance");
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}

#[test]
fn a_far_track_read_through_the_wrong_camera_misses_its_bearing() {
    // The control for the test above: with the image set saying every image was
    // taken through the pinhole, the far track's fisheye pixels state rays
    // that point elsewhere, and whatever the rule makes of the track, it is
    // not the direction the far point lies in.
    let (mut recon, direction) = two_camera_far();
    recon.image_set.cameras[1] = pinhole();
    let options = RetriangulateOptions {
        likelihood: Some(LikelihoodRule::at(0.2)),
        ..RetriangulateOptions::default()
    };
    let (next, _, _) = retriangulate_points(
        &edited(recon),
        RetriangulateWhich::All,
        &options,
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let far = &next.base.point_set.points[4];
    let off = far.position.coords.normalize().angle(&direction);
    assert!(
        !far.is_at_infinity() || off > 1e-3,
        "the far point found its bearing through the wrong lens ({off} rad off)"
    );
}

/// Whether point 2 of [`two_camera_truth`], moved 1000 units out and so seen
/// through the fisheye alone at a parallax near what the noise resolves, comes
/// back as a direction under the likelihood rule at `sigma_px`.
fn fisheye_track_is_a_direction_at(sigma_px: f64) -> bool {
    let mut recon = two_camera_truth();
    move_point(&mut recon, 2, Point3::new(2.0, 1.0, -1000.0));
    let options = RetriangulateOptions {
        likelihood: Some(LikelihoodRule::at(sigma_px)),
        ..RetriangulateOptions::default()
    };
    let (next, _, _) = retriangulate_points(
        &edited(recon),
        RetriangulateWhich::All,
        &options,
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    next.base.point_set.points[2].is_at_infinity()
}

#[test]
fn the_likelihood_rule_weighs_each_ray_through_its_own_camera() {
    // A ray's noise weight is the pixel noise carried through its own lens's
    // derivative. The fisheye resolves 300 px per radian at its centre and the
    // pinhole 500, so a fisheye ray weighted as if the pinhole took it would
    // claim (500 / 300)^2, about 2.8 times, the depth evidence it carries.
    // This track's verdict changes between sigma 0.15 and 0.25 px, a factor of
    // 2.8 in the score, so at 0.25 px it is a direction only when each ray is
    // weighted through the camera that took it.
    assert!(!fisheye_track_is_a_direction_at(0.15));
    assert!(fisheye_track_is_a_direction_at(0.25));
}

#[test]
fn a_camera_no_image_names_changes_nothing() {
    let (one, _, one_report) = retriangulate_points(
        &edited(nudged()),
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let mut recon = nudged();
    recon.image_set.cameras.push(fisheye());
    let (two, _, two_report) = retriangulate_points(
        &edited(recon),
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(one.base.point_set.points, two.base.point_set.points);
    assert_eq!(one_report, two_report);
}

#[test]
fn a_value_with_no_pose_is_refused() {
    let mut recon = nudged();
    for image in recon.image_set.images.iter_mut() {
        image.translation_xyz = Vector3::new(f64::NAN, f64::NAN, f64::NAN);
    }
    let start = edited(recon);
    assert_eq!(
        retriangulate_points(
            &start,
            RetriangulateWhich::All,
            &RetriangulateOptions::default(),
            &Progress::none(),
        )
        .expect_err("an unposed value is refused"),
        RetriangulateError::NoPosedImages
    );
}

#[test]
fn an_index_that_names_no_live_point_is_refused() {
    let start = edited(nudged());
    assert_eq!(
        retriangulate_points(
            &start,
            RetriangulateWhich::These(&[99]),
            &RetriangulateOptions::default(),
            &Progress::none(),
        )
        .expect_err("index 99 names nothing"),
        RetriangulateError::NoSuchPoint(99)
    );
}

#[test]
fn an_overlay_edit_is_folded_in_before_every_point_is_re_solved() {
    let mut start = edited(nudged());
    start.delete_point(0).expect("point 0 is live");
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.read(), POINTS - 1);
    assert_eq!(next.base.point_count(), POINTS - 1);
    assert!(next.deleted_points.is_empty());
    // The deleted index resolves to nothing, and the rest shift down.
    assert_eq!(map.forward(0), None);
    assert_eq!(map.forward(1), Some(0));

    // The statuses are in the caller's indexing and name the new base's rows.
    let pairs: Vec<(u32, u32)> = report
        .points
        .iter()
        .map(|p| (p.index, p.new_index))
        .collect();
    assert_eq!(pairs, [(1, 0), (2, 1), (3, 2), (4, 3)]);
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}

#[test]
fn the_census_of_one_point_names_its_one_verdict() {
    let start = edited(nudged());
    let (_, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[2]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.census.sole_verdict(), Some(PointVerdict::Finite));

    let (_, _, whole) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(whole.census.sole_verdict(), None);
}

#[test]
fn a_free_constraint_column_leaves_every_point_free() {
    let mut recon = nudged();
    for p in 0..POINTS {
        constrain(&mut recon, p, POINT_CONSTRAINT_FREE, f64::NAN, u32::MAX);
    }
    let start = edited(recon);
    let (_, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.held(), 0);
    assert_eq!(report.census.ranged, 0);
    assert_eq!(report.census.finite, POINTS);
}

#[test]
fn the_stages_are_named_for_a_reader_watching() {
    let seen = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Leave { phase, .. } = event {
            seen.lock().unwrap().push(phase.to_string());
        }
    };
    let start = edited(nudged());
    let _ = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::to(&sink),
    )
    .expect("the fixture retriangulates");
    let seen = seen.lock().unwrap();
    assert_eq!(
        *seen,
        ["gather observations", "retriangulate", "write back"],
        "{seen:?}"
    );
}

// ── Per-point statuses ──────────────────────────────────────────────────

/// Four images: three on the arc that see every point, and a fourth that
/// stands beyond the points looking away from them and sees point `p` alone.
/// Its pixel states the ray whose backward extension passes through `p`'s
/// truth, so every line of `p`'s track meets there and the truth lies behind
/// the fourth camera. Returns the truth and that truth nudged.
fn backward_sighting(p: usize) -> (SfmrReconstruction, SfmrReconstruction) {
    let mut truth = scene(vec![pinhole()], &[0; 4], |q, i| i < 3 || q == p);
    let centre = Vector3::new(0.0, 0.0, -8.0);
    let rotation = UnitQuaternion::face_towards(&(-centre), &Vector3::y()).inverse();
    truth.image_set.images[3].quaternion_wxyz = rotation;
    truth.image_set.images[3].translation_xyz = -(rotation * centre);
    let along = (centre - truth.point_set.points[p].position.coords).normalize();
    let local = rotation * along;
    let (u, v) = pinhole()
        .ray_to_pixel([local.x, local.y, local.z])
        .expect("the ray is in front of the fourth camera");
    let row = truth
        .point_set
        .tracks
        .iter()
        .position(|o| o.point_index == p as u32 && o.image_index == 3)
        .expect("the fourth image sees the point");
    let Some(keypoints_xy) = truth.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    keypoints_xy[[row, 0]] = u as f32;
    keypoints_xy[[row, 1]] = v as f32;
    let nudged = nudge(truth.clone());
    (truth, nudged)
}

#[test]
fn a_point_solved_on_the_observations_that_agree_names_how_many_were_left_out() {
    let (truth, recon) = backward_sighting(2);
    let start = edited(recon);
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert!(
        matches!(
            outcome_of(&report, 2),
            RetriangulateOutcome::Solved {
                verdict: PointVerdict::FinitePruned,
                pruned: 1,
                change: GeometryChange::Moved { shift: Some(_) },
            }
        ),
        "{:?}",
        outcome_of(&report, 2)
    );
    assert!(error(&next.base, &truth, 2) < TRUTH_TOLERANCE);
    assert_eq!(report.census.pruned_obs, 1);
    assert_eq!(
        outcome_of(&report, 2).to_string(),
        "finite, on the observations that agree \
         (1 observation that sees it behind was left out)"
    );
    // The rest were not touched by the prune.
    for p in [0, 1, 3, 4] {
        assert!(matches!(
            outcome_of(&report, p),
            RetriangulateOutcome::Solved {
                verdict: PointVerdict::Finite,
                pruned: 0,
                ..
            }
        ));
    }
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}

#[test]
fn a_point_behind_a_camera_that_sees_it_becomes_a_direction_and_says_why() {
    let (_, recon) = backward_sighting(2);
    let start = edited(recon);
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions {
            prune_behind: false,
            ..RetriangulateOptions::default()
        },
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert_eq!(
        outcome_of(&report, 2),
        RetriangulateOutcome::Solved {
            verdict: PointVerdict::Behind,
            pruned: 0,
            change: GeometryChange::Crossed,
        }
    );
    assert!(next.base.point_set.points[2].is_at_infinity());
    assert_eq!(report.crossed(), 1);
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}

#[test]
fn a_point_past_the_reprojection_bar_becomes_a_direction_and_says_why() {
    let mut recon = nudged();
    // One of point 3's pixels moved well off the truth, so no place reprojects
    // within half a pixel of all three.
    let row = recon
        .point_set
        .tracks
        .iter()
        .position(|o| o.point_index == 3)
        .expect("point 3 is seen");
    let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    keypoints_xy[[row, 0]] += 8.0;
    let start = edited(recon);
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions {
            bar_px: Some(0.5),
            ..RetriangulateOptions::default()
        },
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert_eq!(
        outcome_of(&report, 3),
        RetriangulateOutcome::Solved {
            verdict: PointVerdict::OverBar,
            pruned: 0,
            change: GeometryChange::Crossed,
        }
    );
    assert_eq!(report.with_verdict(PointVerdict::Finite), POINTS - 1);
    assert!(next.base.point_set.points[3].is_at_infinity());
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}

#[test]
fn statuses_name_each_point_through_an_overlay_that_reassigns_indexes() {
    let truth = truth();
    let start = edited(nudged());
    // An overlay in which point 1 has been rewritten already, so it lives at
    // an index past the base and stands on its truth.
    let (layered, first, _) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[1]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let one = first.forward(1).expect("the point survived");
    assert!(one >= POINTS as u32, "{one}");

    // Points 0 and 3 are still nudged, so they move and take new indexes;
    // point `one` is already settled, so it keeps the index it has.
    let (next, map, report) = retriangulate_points(
        &layered,
        RetriangulateWhich::These(&[one, 3, 0]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let indexes: Vec<u32> = report.points.iter().map(|p| p.index).collect();
    assert_eq!(indexes, [0, 3, one]);
    for (index, truth_index) in [(0, 0), (3, 3), (one, 1)] {
        let status = report.point(index).expect("asked about");
        let landed = next.point(status.new_index).expect("live").point().position;
        assert!(
            (landed - truth.point_set.points[truth_index].position).norm() < TRUTH_TOLERANCE,
            "point {index} at {} landed at {landed:?}",
            status.new_index
        );
    }
    for index in [0, 3] {
        let status = report.point(index).expect("asked about");
        assert_ne!(
            status.new_index, index,
            "a rewritten point takes a new index"
        );
        assert!(status.outcome.moved());
    }
    let settled = report.point(one).expect("asked about");
    assert_eq!(settled.new_index, one);
    assert!(!settled.outcome.moved());
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &layered, &next);
}

#[test]
fn statuses_of_every_point_are_read_back_through_the_fold() {
    let truth = truth();
    let mut recon = nudged();
    constrain(&mut recon, 3, POINT_CONSTRAINT_HELD, f64::NAN, u32::MAX);
    let start = edited(recon);
    // Point 1 rewritten into the overlay, and point 2 deleted from it: the
    // fold puts the rewrite back in its base row and closes up the deletion,
    // so the caller's indexes and the new base's rows differ.
    let (mut layered, first, _) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[1]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let one = first.forward(1).expect("the point survived");
    layered.delete_point(2).expect("point 2 is live");

    let (next, map, report) = retriangulate_points(
        &layered,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let pairs: Vec<(u32, u32)> = report
        .points
        .iter()
        .map(|p| (p.index, p.new_index))
        .collect();
    assert_eq!(pairs, [(0, 0), (3, 2), (4, 3), (one, 1)]);
    assert_eq!(outcome_of(&report, 3), RetriangulateOutcome::Held);
    assert_eq!(report.held(), 1);
    assert_eq!(report.read(), 3);
    for (index, truth_index) in [(0, 0), (4, 4), (one, 1)] {
        let status = report.point(index).expect("asked about");
        let landed = next.point(status.new_index).expect("live").point().position;
        assert!(
            (landed - truth.point_set.points[truth_index].position).norm() < TRUTH_TOLERANCE,
            "point {index} landed at {landed:?}"
        );
    }
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &layered, &next);
}

/// A reference only the display render picked stays display-only through a
/// retriangulation, whether the point is rewritten on its own (through a whole
/// record) or with every other point (in place), so both save it as `-1`.
#[test]
fn a_display_pick_stays_display_only_whether_one_point_or_all_are_retriangulated() {
    let mut recon = nudged();
    let mut refs = vec![sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION; POINTS];
    refs[1] = 0;
    recon.point_set.reference_observations = Some(refs);
    let mut marks = vec![false; POINTS];
    marks[1] = true;
    recon.point_set.display_only_references = Some(marks);
    let start = edited(recon);

    let saved = |next: &EditedReconstruction, map: &PointMap| -> (i32, Option<i32>) {
        let to = map.forward(1).expect("the point survived");
        let view = next.point(to).expect("live");
        assert!(view.display_only_reference(), "the mark was lost");
        let (value, rows) = next.materialize();
        let row = rows
            .forward(to)
            .expect("the point is in the materialised value") as usize;
        let written = value
            .point_set
            .saved_reference_observations()
            .expect("the column")[row];
        (written, view.reference_observation())
    };

    let mut results = Vec::new();
    for which in [RetriangulateWhich::These(&[1]), RetriangulateWhich::All] {
        let (next, map, report) = retriangulate_points(
            &start,
            which,
            &RetriangulateOptions::default(),
            &Progress::none(),
        )
        .expect("the fixture retriangulates");
        assert!(report.moved() >= 1);
        results.push(saved(&next, &map));
    }
    assert_eq!(results[0], (-1, Some(0)));
    assert_eq!(results[0], results[1]);
}

/// The geometry and patch frame point `index` of `value` holds: what two
/// retriangulations that agree about it write bit for bit.
fn written(value: &EditedReconstruction, index: u32) -> (Point3<f64>, f64, Vec<f32>, Vec<f32>) {
    let view = value.point(index).expect("a live index");
    let record = view.to_record();
    (
        record.point.position,
        record.point.w,
        record
            .patch_u_halfvec
            .expect("the fixture carries frames")
            .to_vec(),
        record
            .patch_v_halfvec
            .expect("the fixture carries frames")
            .to_vec(),
    )
}

#[test]
fn the_bulk_path_writes_the_answers_the_per_point_path_and_all_write() {
    let mut recon = nudged();
    constrain(&mut recon, 2, POINT_CONSTRAINT_HELD, f64::NAN, u32::MAX);
    let start = edited(recon);
    let named = [4, 2, 1, 4];
    let options = RetriangulateOptions::default();

    let (bulk, bulk_map, bulk_report) = retriangulate_points(
        &start,
        RetriangulateWhich::TheseInBulk(&named),
        &options,
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let (each, _, each_report) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&named),
        &options,
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let (all, _, all_report) =
        retriangulate_points(&start, RetriangulateWhich::All, &options, &Progress::none())
            .expect("the fixture retriangulates");

    // A new base with nothing over it, every point at its own row.
    assert!(!Arc::ptr_eq(&bulk.base, &start.base));
    assert!(bulk.deleted_points.is_empty() && bulk.added.points.is_empty());
    assert_eq!(bulk.point_count(), POINTS);

    // One status per index named, once, the held one included.
    let indexes: Vec<u32> = bulk_report.points.iter().map(|p| p.index).collect();
    assert_eq!(indexes, [1, 2, 4]);
    assert_eq!(bulk_report.held(), 1);
    assert_eq!(bulk_report.read(), 2);
    for status in &bulk_report.points {
        assert_eq!(status.new_index, status.index, "{status:?}");
        // The same outcome the per-point path and `All` reach for the point.
        assert_eq!(
            Some(status.outcome),
            each_report.point(status.index).map(|p| p.outcome)
        );
        assert_eq!(
            Some(status.outcome),
            all_report.point(status.index).map(|p| p.outcome)
        );
        // And the same geometry and frame, bit for bit.
        let each_index = each_report.point(status.index).expect("named").new_index;
        assert_eq!(written(&bulk, status.index), written(&each, each_index));
        assert_eq!(written(&bulk, status.index), written(&all, status.index));
    }
    // A point not named is carried over as it stands.
    for index in [0, 3] {
        assert_eq!(written(&bulk, index), written(&start, index));
        assert_eq!(bulk_report.point(index), None);
    }
    // The census is over the points read, as the per-point path's is.
    assert_eq!(bulk_report.census, each_report.census);
    assert_eq!(bulk_report.observations, each_report.observations);
    assert_statuses_agree(&bulk_report);
    assert_statuses_follow_the_map(&bulk_report, &bulk_map, &start, &bulk);
}

#[test]
fn the_bulk_path_folds_the_overlay_in_and_reads_statuses_back_through_it() {
    let truth = truth();
    let mut recon = nudged();
    constrain(&mut recon, 3, POINT_CONSTRAINT_HELD, f64::NAN, u32::MAX);
    let start = edited(recon);
    // Point 1 rewritten into the overlay, and point 2 deleted from it, as in
    // the fold test of `All`.
    let (mut layered, first, _) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[1]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let one = first.forward(1).expect("the point survived");
    layered.delete_point(2).expect("point 2 is live");

    // The deleted index is refused in the caller's own indexing.
    assert_eq!(
        retriangulate_points(
            &layered,
            RetriangulateWhich::TheseInBulk(&[0, 2]),
            &RetriangulateOptions::default(),
            &Progress::none(),
        )
        .expect_err("point 2 is deleted"),
        RetriangulateError::NoSuchPoint(2)
    );

    let (next, map, report) = retriangulate_points(
        &layered,
        RetriangulateWhich::TheseInBulk(&[one, 4, 3]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let (all, _, all_report) = retriangulate_points(
        &layered,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    assert!(next.deleted_points.is_empty() && next.added.points.is_empty());
    assert_eq!(next.point_count(), POINTS - 1);
    // In the caller's indexing, each naming the row the fold put it in.
    let pairs: Vec<(u32, u32)> = report
        .points
        .iter()
        .map(|p| (p.index, p.new_index))
        .collect();
    assert_eq!(pairs, [(3, 2), (4, 3), (one, 1)]);
    assert_eq!(outcome_of(&report, 3), RetriangulateOutcome::Held);
    for status in &report.points {
        let in_all = all_report.point(status.index).expect("every point");
        assert_eq!(status.new_index, in_all.new_index);
        assert_eq!(status.outcome, in_all.outcome);
        assert_eq!(
            written(&next, status.new_index),
            written(&all, in_all.new_index)
        );
    }
    // Point 4 was still nudged and lands on its truth; point 0 was not named
    // and stays where it was, nudged.
    let four = report.point(4).expect("named").new_index;
    assert!(
        (next.point(four).expect("live").point().position - truth.point_set.points[4].position)
            .norm()
            < TRUTH_TOLERANCE
    );
    assert_eq!(map.forward(0), Some(0));
    assert_eq!(written(&next, 0), written(&layered, 0));
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &layered, &next);
}

/// The truth with a fourth image that sees nothing and has no pose, and point 2
/// ranged at a finite distance from it, nudged: a ranged point the operation
/// has no origin to measure from, so it is solved free.
fn ranged_from_an_unposed_image() -> SfmrReconstruction {
    let mut recon = nudge(scene(vec![pinhole()], &[0; 4], |_, i| i < 3));
    recon.image_set.images[3].translation_xyz = Vector3::new(f64::NAN, f64::NAN, f64::NAN);
    constrain(&mut recon, 2, POINT_CONSTRAINT_RANGED, 5.0, 3);
    recon
}

/// The options that turn every point solved free into a direction: a floor
/// wider than the arc, as in `a_floor_wide_enough_turns_every_point_into_a_direction`.
fn every_free_point_a_direction() -> RetriangulateOptions {
    RetriangulateOptions {
        floor_rad: Some(1.0),
        ..RetriangulateOptions::default()
    }
}

/// Check the format's rule on every live point of `value`: a ranged point is a
/// direction exactly when its distance is infinite.
fn assert_ranged_rows_agree_with_w(value: &EditedReconstruction) {
    for index in value.live_indexes() {
        let view = value.point(index).expect("a live index");
        if let Some((kind, distance, _)) = view.constraint() {
            if kind == POINT_CONSTRAINT_RANGED {
                assert_eq!(
                    view.point().is_at_infinity(),
                    distance.is_infinite(),
                    "point {index} has w = {} and distance {distance}",
                    view.point().w
                );
            }
        }
    }
}

#[test]
fn a_ranged_point_that_becomes_a_direction_in_place_is_released() {
    let start = edited(ranged_from_an_unposed_image());
    for which in [
        RetriangulateWhich::All,
        RetriangulateWhich::TheseInBulk(&[2, 4]),
    ] {
        let (next, map, report) = retriangulate_points(
            &start,
            which,
            &every_free_point_a_direction(),
            &Progress::none(),
        )
        .expect("the fixture retriangulates");

        assert_eq!(
            outcome_of(&report, 2),
            RetriangulateOutcome::Solved {
                verdict: PointVerdict::Thin,
                pruned: 0,
                change: GeometryChange::Crossed,
            },
            "{which:?}"
        );
        let point = next.point(2).expect("the point keeps its row");
        assert!(point.point().is_at_infinity(), "{which:?}");
        assert_eq!(
            point.constraint().map(|(k, d, r)| (k, d.is_nan(), r)),
            Some((
                POINT_CONSTRAINT_FREE,
                true,
                sfmtool_sfmr_format::NO_REFERENCE_IMAGE
            )),
            "{which:?}"
        );
        assert_ranged_rows_agree_with_w(&next);
        // Point 2 is the one released; point 4 crossed too, but was free.
        assert!(report.point(2).expect("named").released, "{which:?}");
        assert!(!report.point(4).expect("named").released, "{which:?}");
        assert_eq!(report.released(), 1, "{which:?}");
        assert_statuses_agree(&report);
        assert_statuses_follow_the_map(&report, &map, &start, &next);
    }
}

#[test]
fn a_ranged_point_that_becomes_a_direction_in_the_overlay_is_released() {
    let start = edited(ranged_from_an_unposed_image());
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[2]),
        &every_free_point_a_direction(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    let status = report.point(2).expect("named");
    assert_eq!(
        status.outcome,
        RetriangulateOutcome::Solved {
            verdict: PointVerdict::Thin,
            pruned: 0,
            change: GeometryChange::Crossed,
        }
    );
    let point = next.point(status.new_index).expect("a live index");
    assert!(point.point().is_at_infinity());
    assert_eq!(
        point.constraint().map(|(k, d, r)| (k, d.is_nan(), r)),
        Some((
            POINT_CONSTRAINT_FREE,
            true,
            sfmtool_sfmr_format::NO_REFERENCE_IMAGE
        ))
    );
    assert_ranged_rows_agree_with_w(&next);
    assert!(status.released);
    assert_eq!(report.released(), 1);
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}

#[test]
fn a_ranged_point_that_stays_a_position_keeps_its_constraint() {
    // Solved free, because its reference has no pose, but still a position:
    // its representation did not change, so its constraint is not released.
    let start = edited(ranged_from_an_unposed_image());
    for which in [RetriangulateWhich::All, RetriangulateWhich::These(&[2])] {
        let (next, _, report) = retriangulate_points(
            &start,
            which,
            &RetriangulateOptions::default(),
            &Progress::none(),
        )
        .expect("the fixture retriangulates");
        let status = report.point(2).expect("asked about");
        assert_eq!(status.outcome.verdict(), Some(PointVerdict::Finite));
        assert!(!status.released);
        assert_eq!(report.released(), 0);
        let point = next.point(status.new_index).expect("a live index");
        assert_eq!(
            point.constraint(),
            Some((POINT_CONSTRAINT_RANGED, 5.0, 3)),
            "{which:?}"
        );
    }
}

#[test]
fn rays_are_cast_through_each_images_intrinsics() {
    // Every image carries its own intrinsic adjustment, and its keypoints are
    // the truth's projections through it. Rays cast through the image's
    // intrinsics meet at the truth, and the stored error is measured through
    // them too; rays cast through the shared camera would land each point off
    // it by the adjustment's pixels.
    use crate::reconstruction::data::adjusted_fixture::{adjust_and_reproject, varied_adjustment};
    let mut truth = truth();
    adjust_and_reproject(&mut truth, varied_adjustment);
    let start = edited(nudge(truth.clone()));
    let (next, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.moved(), POINTS);
    for p in 0..POINTS {
        assert!(
            error(&next.base, &truth, p) < TRUTH_TOLERANCE,
            "point {p} landed at {:?}",
            next.base.point_set.points[p].position
        );
        let stored = next.base.point_set.points[p].rms_reprojection_error;
        assert!(stored < 0.01, "point {p}: {stored} px");
    }
    // The adjustments ride along unchanged.
    for (a, b) in next
        .base
        .image_set
        .images
        .iter()
        .zip(&truth.image_set.images)
    {
        assert_eq!(a.intrinsic_adjustment, b.intrinsic_adjustment);
    }
}

/// A whole-value retriangulation that moves a point farther than its patch's
/// size leaves its patch unmeasured, since none of the old surface lies under
/// the new square, and keeps the rows of a point it holds.
#[test]
fn a_point_moved_off_its_patch_becomes_unmeasured_and_a_held_one_keeps_it() {
    use crate::reconstruction::data::test_support::{
        assert_carried_in_place, assert_terms_kept_in_place, with_test_patch_surface,
        with_test_view_direction_terms,
    };
    let mut start = nudged();
    constrain(&mut start, 0, POINT_CONSTRAINT_HELD, f64::NAN, u32::MAX);
    with_test_patch_surface(&mut start, 4);
    let start = edited(with_test_view_direction_terms(&start));
    let (next, _, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let counts = assert_carried_in_place(
        &start.base.point_set,
        &next.base.point_set,
        crate::reconstruction::PatchFrameEdit::Compared,
    );
    // The fixture nudged every point by up to 0.2 units, four times its
    // patch's half-extent, so a moved point's new square lies off the old
    // surface and nothing of it is left to resample. The last point was
    // unmeasured already.
    assert_eq!(
        counts.made_unmeasured + counts.stayed_unmeasured,
        report.moved(),
        "{counts:?}"
    );
    assert!(
        counts.unchanged > 0 && counts.made_unmeasured > 0,
        "{counts:?}"
    );
    // The patches kept their angular size and so changed in size; each
    // view-direction term stays with its point.
    assert_ne!(
        start.base.point_set.patch_u_halfvec_xyz,
        next.base.point_set.patch_u_halfvec_xyz
    );
    assert_terms_kept_in_place(&start.base, &next.base);
}

/// The overlay form rewrites each point it moves from the record it read,
/// and does not store that record's rows against the new position: the rule
/// decides the moved point's rows, here unmeasured since it moved off its
/// patch, and a point it was not asked about keeps its rows.
#[test]
fn the_overlay_form_leaves_a_moved_point_unmeasured_and_keeps_the_others() {
    use crate::reconstruction::data::test_support::{
        assert_terms_kept_in_place, default_rows, surface_rows, surface_status,
        with_test_patch_surface, with_test_view_direction_terms,
    };
    let mut start = nudged();
    with_test_patch_surface(&mut start, 4);
    let start = edited(with_test_view_direction_terms(&start));
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::These(&[1]),
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.moved(), 1);
    let (mat, rows) = next.materialize();
    let at = PointMap::Chain(vec![map, PointMap::Rows(rows)])
        .forward(1)
        .unwrap() as usize;
    assert_eq!(at, 1);
    mat.point_set.validate_patch_surface().unwrap();
    assert_ne!(
        start.base.point_set.stored_patch_frame(1).unwrap().u,
        mat.point_set.stored_patch_frame(1).unwrap().u
    );
    assert_terms_kept_in_place(&start.base, &mat);
    assert_eq!(
        surface_rows(&mat.point_set, 1),
        default_rows(&mat.point_set, 1)
    );
    assert_eq!(
        surface_status(&start.base.point_set, 1),
        sfmtool_sfmr_format::PatchSurfaceStatus::Measured
    );
    assert_eq!(
        surface_status(&mat.point_set, 1),
        sfmtool_sfmr_format::PatchSurfaceStatus::Unmeasured
    );
    for p in [0, 3, 4] {
        assert_eq!(
            surface_rows(&mat.point_set, p),
            surface_rows(&start.base.point_set, p),
            "point {p}"
        );
        assert_eq!(
            surface_status(&mat.point_set, p),
            surface_status(&start.base.point_set, p),
            "point {p}"
        );
    }
}

// ── The consensus fit ─────────────────────────────────────────────────────

/// Images the consensus scene is seen from: eight, so a point can lose two
/// observations and keep a majority, or lose four and keep none.
const CONSENSUS_IMAGES: usize = 8;

/// The observations the consensus scene moves 40 px off their projections,
/// as `(point, image)`: two of point 1's, half of point 3's, and one of point
/// 4's, which the scene holds.
const MISMATCHED: [(usize, usize); 7] = [(1, 2), (1, 5), (3, 0), (3, 1), (3, 2), (3, 3), (4, 6)];

fn consensus_options() -> RetriangulateOptions {
    RetriangulateOptions {
        fit: PointFit::Consensus(ConsensusOptions::new(2.0).expect("a usable bound")),
        ..Default::default()
    }
}

/// The truth seen from eight images, and the value to retriangulate: the
/// truth with [`MISMATCHED`] moved off, every point nudged, and point 4 held.
fn mismatched() -> (SfmrReconstruction, SfmrReconstruction) {
    let truth = scene(vec![pinhole()], &[0; CONSENSUS_IMAGES], |_, _| true);
    let mut recon = truth.clone();
    let keypoints = recon
        .point_set
        .keypoints_xy
        .as_mut()
        .expect("the scene carries keypoints");
    for (p, i) in MISMATCHED {
        // Every point is seen in every image, in image order, so the row of
        // point `p` in image `i` is `p * 8 + i`.
        keypoints[[p * CONSENSUS_IMAGES + i, 0]] += 40.0;
    }
    let mut recon = nudge(recon);
    constrain(&mut recon, 4, POINT_CONSTRAINT_HELD, f64::NAN, u32::MAX);
    (truth, recon)
}

/// Point 1's two mismatched observations, named in the caller's indexing.
fn point_1_disagreeing(point: u32) -> Vec<DisagreeingObservation> {
    [2, 5]
        .map(|i| DisagreeingObservation {
            point,
            observation: i,
            image_index: i,
        })
        .to_vec()
}

#[test]
fn the_consensus_fit_solves_on_the_observations_that_agree_and_names_the_others() {
    let (truth, recon) = mismatched();
    let start = edited(recon);
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &consensus_options(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");

    for p in [0, 1, 2] {
        assert!(
            matches!(
                outcome_of(&report, p),
                RetriangulateOutcome::Solved {
                    verdict: PointVerdict::Finite,
                    pruned: 0,
                    change: GeometryChange::Moved { shift: Some(_) },
                }
            ),
            "point {p}: {:?}",
            outcome_of(&report, p)
        );
        assert!(
            error(&next.base, &truth, p as usize) < TRUTH_TOLERANCE,
            "point {p}"
        );
    }
    assert_eq!(report.disagreeing, point_1_disagreeing(1));
    assert_eq!(report.point(1).expect("asked").disagreeing, 2);
    assert_eq!(report.census.disagreeing_obs, 2);

    // Half of point 3's observations are moved, so no majority agrees and it
    // stays where it stood.
    assert_eq!(outcome_of(&report, 3), RetriangulateOutcome::NoConsensus);
    assert_eq!(
        outcome_of(&report, 3).to_string(),
        "no place most of its observations agree on, so left where it was"
    );
    assert_eq!(written(&next, 3), written(&start, 3));
    assert_eq!(report.census.no_consensus, 1);
    assert_eq!(report.with_verdict(PointVerdict::NoConsensus), 1);

    // A held point is never read, so its moved observation is not named.
    assert_eq!(outcome_of(&report, 4), RetriangulateOutcome::Held);
    assert_eq!(written(&next, 4), written(&start, 4));
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);

    // The fit over every observation names nothing, places point 1 off the
    // truth, and moves point 3.
    let (every, _, every_report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &RetriangulateOptions::default(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert!(every_report.disagreeing.is_empty());
    assert_eq!(every_report.census.disagreeing_obs, 0);
    assert!(error(&every.base, &truth, 1) > 100.0 * TRUTH_TOLERANCE);
    assert!(outcome_of(&every_report, 3).moved());
    assert_statuses_agree(&every_report);
}

#[test]
fn one_point_and_the_bulk_path_name_what_every_point_names() {
    let (_, recon) = mismatched();
    let start = edited(recon);
    let options = consensus_options();
    let (all, _, all_report) =
        retriangulate_points(&start, RetriangulateWhich::All, &options, &Progress::none())
            .expect("the fixture retriangulates");
    for which in [
        RetriangulateWhich::These(&[1, 3]),
        RetriangulateWhich::TheseInBulk(&[3, 1]),
    ] {
        let (next, map, report) = retriangulate_points(&start, which, &options, &Progress::none())
            .expect("the fixture retriangulates");
        assert_eq!(report.disagreeing, point_1_disagreeing(1), "{which:?}");
        assert_eq!(outcome_of(&report, 3), RetriangulateOutcome::NoConsensus);
        let new_index = report.point(1).expect("named").new_index;
        assert_eq!(written(&next, new_index), written(&all, 1), "{which:?}");
        assert_eq!(
            report.point(1).map(|p| p.outcome),
            all_report.point(1).map(|p| p.outcome)
        );
        assert_statuses_agree(&report);
        assert_statuses_follow_the_map(&report, &map, &start, &next);
    }
}

#[test]
fn disagreeing_observations_are_named_in_the_callers_indexing_through_a_fold() {
    let (truth, recon) = mismatched();
    let mut start = edited(recon);
    // With point 0 deleted, point 1 is the materialisation's row 0.
    start.delete_point(0).expect("point 0 is live");
    let (next, map, report) = retriangulate_points(
        &start,
        RetriangulateWhich::All,
        &consensus_options(),
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert_eq!(report.disagreeing, point_1_disagreeing(1));
    assert_eq!(map.forward(1), Some(0));
    let p = &next.base.point_set.points[0];
    assert!((p.position - truth.point_set.points[1].position).norm() < TRUTH_TOLERANCE);
    assert_statuses_agree(&report);
    assert_statuses_follow_the_map(&report, &map, &start, &next);
}
