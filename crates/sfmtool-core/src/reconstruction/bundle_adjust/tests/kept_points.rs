// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The points an adjustment does not fit: every one is kept with its track,
//! listed, and stood in the frame of the adjusted cameras with an error that
//! shows it does not fit.

use super::*;
use sfmtool_sfmr_format::{POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED};

/// `point` in the frame of image `i`, a position or a rotated direction.
fn in_camera(recon: &SfmrReconstruction, i: usize, point: usize) -> Vector3<f64> {
    let image = &recon.image_set.images[i];
    let p = &recon.point_set.points[point];
    let rotated = image.quaternion_wxyz * p.position.coords;
    if p.is_at_infinity() {
        rotated
    } else {
        rotated + image.translation_xyz
    }
}

/// The image of the first sighting of `point`.
fn first_image(recon: &SfmrReconstruction, point: u32) -> usize {
    let track = recon.point_set.tracks.iter();
    let first = track.clone().find(|o| o.point_index == point);
    first.expect("the point has a track").image_index as usize
}

/// Nothing was removed: `out` holds `source`'s points and tracks, row for row.
fn assert_nothing_removed(source: &SfmrReconstruction, out: &SfmrReconstruction) {
    assert_eq!(out.point_set.points.len(), source.point_set.points.len());
    assert_eq!(out.point_set.tracks, source.point_set.tracks);
    assert_eq!(
        out.point_set.keypoints_xy.as_ref().expect("inline"),
        source.point_set.keypoints_xy.as_ref().expect("inline")
    );
    for (p, point) in out.point_set.points.iter().enumerate() {
        assert!(
            point.position.coords.iter().all(|c| c.is_finite()),
            "point {p} has no finite coordinate"
        );
    }
}

/// The RMS residual of `point`'s sightings in `recon`, projected here.
fn rms(recon: &SfmrReconstruction, point: usize) -> f64 {
    let keypoints = recon.point_set.keypoints_xy.as_ref().expect("inline");
    let mut squares = Vec::new();
    for (row, o) in recon.point_set.tracks.iter().enumerate() {
        if o.point_index as usize != point {
            continue;
        }
        let i = o.image_index as usize;
        let camera = &recon.image_set.cameras[recon.image_set.images[i].camera_index as usize];
        let (u, v) = camera
            .ray_to_pixel(in_camera(recon, i, point).into())
            .expect("the sighting projects");
        squares.push(
            (u - f64::from(keypoints[[row, 0]])).powi(2)
                + (v - f64::from(keypoints[[row, 1]])).powi(2),
        );
    }
    (squares.iter().sum::<f64>() / squares.len() as f64).sqrt()
}

#[test]
fn a_point_with_one_sighting_keeps_its_place_in_its_camera() {
    // Point 5 keeps one sighting, below the track test's `min_track`, so the
    // passes set it aside and nothing can triangulate it: it moves with the
    // camera that sees it.
    let source = with_one_sighting(perturbed(), 5);
    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");

    assert_eq!(report.passes.points_set_aside, [5]);
    assert_nothing_removed(&source, &out);
    let i = first_image(&source, 5);
    assert_ne!(
        out.image_set.images[i].translation_xyz, source.image_set.images[i].translation_xyz,
        "the camera moved"
    );
    let (before, after) = (in_camera(&source, i, 5), in_camera(&out, i, 5));
    assert!((before - after).norm() < 1e-9, "{before} against {after}");
    let error = f64::from(out.point_set.points[5].rms_reprojection_error);
    assert!(
        error > 0.0 && (error - rms(&source, 5)).abs() < 1e-4,
        "{error}"
    );
}

#[test]
fn a_bearing_with_one_sighting_keeps_its_direction_in_its_camera() {
    let mut source = with_one_sighting(perturbed(), 5);
    let i = first_image(&source, 5);
    let toward = source.point_set.points[5].position.coords
        - source.image_set.images[i].camera_center().coords;
    source.point_set.points[5].position = Point3::from(toward.normalize());
    source.point_set.points[5].w = 0.0;
    source.rebuild_derived_fields();
    source.metadata.infinity_point_count = 1;
    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");

    assert_eq!(report.passes.points_set_aside, [5]);
    assert_nothing_removed(&source, &out);
    assert_eq!(out.point_set.points[5].w, 0.0);
    assert_eq!(out.metadata.infinity_point_count, 1);
    let (before, after) = (in_camera(&source, i, 5), in_camera(&out, i, 5));
    assert!((before - after).norm() < 1e-9, "{before} against {after}");
}

#[test]
fn a_point_whose_every_sighting_is_scattered_is_kept_no_worse_than_where_it_was() {
    // Every sighting of point 7 scattered far from where any one place would
    // put it: the track test sets the point aside and no re-triangulation
    // brings it back.
    let mut source = perturbed();
    let rows: Vec<usize> = (0..source.point_set.tracks.len())
        .filter(|&r| source.point_set.tracks[r].point_index == 7)
        .collect();
    let Some(keypoints_xy) = source.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    for (k, &row) in rows.iter().enumerate() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        keypoints_xy[[row, 0]] += sign * (40.0 + 25.0 * k as f32);
        keypoints_xy[[row, 1]] -= sign * (30.0 + 35.0 * k as f32);
    }
    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");
    assert_eq!(report.passes.points_set_aside, [7], "{:?}", report.passes);
    assert_nothing_removed(&source, &out);
    // The error stored is the one its sightings have at the place stored, and
    // it is large.
    let error = f64::from(out.point_set.points[7].rms_reprojection_error);
    assert!((error - rms(&out, 7)).abs() < 1e-3, "{error}");
    assert!(error > 40.0, "{error}");
    // No worse than its input coordinate moved with the cameras: the cameras
    // move by hundredths of a unit here, so the input's own error stands for
    // it to within a pixel. With the crossing off, the re-triangulation gives
    // the place its rays come closest whatever its error is, which is worse
    // here, so the point keeps the moved coordinate.
    assert!(error < rms(&source, 7) + 1.0, "{error}");
    let options = BundleAdjustOptions {
        free_points: FreePointPolicy::NO_CROSS,
        ..BundleAdjustOptions::default()
    };
    let (no_cross, report) =
        bundle_adjust(&source, &options, &Progress::none()).expect("well posed");
    assert_eq!(report.passes.points_set_aside, [7], "{:?}", report.passes);
    let error = rms(&no_cross, 7);
    assert!(error < rms(&source, 7) + 1.0, "{error}");
    // The rest of the answer is the one the point was never in.
    let without = {
        let keep: Vec<bool> = (0..POINTS).map(|p| p != 7).collect();
        let (set, _) = bundle_adjust(
            &source.filter_points_by_mask(&keep),
            &BundleAdjustOptions::default(),
            &Progress::none(),
        )
        .expect("well posed");
        set
    };
    for i in 1..IMAGES {
        let turn = |set: &SfmrReconstruction| {
            set.image_set.images[i].quaternion_wxyz
                * set.image_set.images[0].quaternion_wxyz.inverse()
        };
        assert!(turn(&out).angle_to(&turn(&without)) < 1e-5, "image {i}");
    }
}

#[test]
fn a_set_aside_bearing_is_kept_a_bearing_with_the_crossing_off() {
    // As a bearing the point fits none of its observations, whose rays have a
    // depth, and with the crossing off it may not take one.
    let source = with_a_bearing_that_has_a_depth();
    let options = BundleAdjustOptions {
        free_points: FreePointPolicy::NO_CROSS,
        ..BundleAdjustOptions::default()
    };
    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");
    assert_eq!(report.passes.points_set_aside, [0], "{:?}", report.passes);
    assert_nothing_removed(&source, &out);
    let point = &out.point_set.points[0];
    assert_eq!(point.w, 0.0);
    assert!((point.position.coords.norm() - 1.0).abs() < 1e-9);
    assert!(point.rms_reprojection_error > 10.0);
    assert_eq!(out.point_set.infinity_point_count, 1);
    assert_eq!(out.metadata.infinity_point_count, 1);
}

#[test]
fn a_point_with_no_finite_coordinate_and_one_sighting_becomes_its_ray() {
    let mut source = with_one_sighting(perturbed(), 5);
    source.point_set.points[5].position = Point3::new(f64::NAN, 0.0, 1.0);
    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");
    assert_eq!(report.passes.points_set_aside, [5]);
    assert_nothing_removed(&source, &out);
    let point = &out.point_set.points[5];
    assert_eq!(point.w, 0.0);
    assert!((point.position.coords.norm() - 1.0).abs() < 1e-9);
    assert!(rms(&out, 5) < 1e-3, "{}", rms(&out, 5));
}

#[test]
fn a_ranged_point_with_no_finite_coordinate_stands_on_its_ray_at_its_distance() {
    let mut source = with_one_sighting(perturbed(), 5);
    let i = first_image(&source, 5);
    let mut columns = PointConstraintColumns::all_free(POINTS);
    columns.point_constraints[5] = POINT_CONSTRAINT_RANGED;
    columns.constraint_distances[5] = 3.0;
    columns.constraint_reference_images[5] = i as u32;
    source.point_set.point_constraints = Some(columns);
    source.point_set.points[5].position = Point3::new(f64::NAN, 0.0, 1.0);
    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");
    assert_eq!(report.passes.points_set_aside, [5]);
    assert_nothing_removed(&source, &out);
    assert_eq!(out.point_set.points[5].w, 1.0);
    let distance = in_camera(&out, i, 5).norm();
    assert!((distance - 3.0).abs() < 1e-9, "{distance}");
    assert!(rms(&out, 5) < 1e-3, "{}", rms(&out, 5));
}

#[test]
fn a_held_point_no_sighting_sees_is_listed_and_stays_where_it_is() {
    // Point 3 held far behind every camera: none of its observations has a
    // valid residual. The point's place is the caller's, so it is not moved.
    let mut source = perturbed();
    let mut columns = PointConstraintColumns::all_free(POINTS);
    columns.point_constraints[3] = POINT_CONSTRAINT_HELD;
    source.point_set.point_constraints = Some(columns);
    let held = Point3::new(0.0, 0.0, 100.0);
    source.point_set.points[3].position = held;
    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");
    assert_eq!(report.passes.points_set_aside, [3], "{:?}", report.passes);
    assert_nothing_removed(&source, &out);
    assert_eq!(out.point_set.points[3].position, held);
    // The value the format states for a point with no valid residual.
    assert_eq!(out.point_set.points[3].rms_reprojection_error, 0.0);
}

// ── Two groups of cameras, one misplaced ────────────────────────────────────

/// Images in each group.
const GROUP: usize = 5;
/// Points each group alone observes.
const OWN: usize = 40;
/// Established points both groups observe, near one line, the hinge.
const HINGE: usize = 8;
/// New points both groups observe, in front of the hinge.
const BRIDGES: usize = 12;
/// Images of each group that see each new point.
const BRIDGE_VIEWS: usize = 3;
/// How far the second group is turned about the hinge, in degrees.
const MISPLACED_DEG: f64 = 8.0;

/// Two groups of cameras joined only by a few established points close to one
/// vertical line, and the same with the second group misplaced: its cameras
/// and its own points turned about that line. The second group's sightings of
/// the established points are wrong by a few pixels at most, where the turned
/// cameras see them, so the misplaced reconstruction fits everything it was made from
/// at the noise of the keypoints. A few new points in front of the line, seen
/// by some images of each group and placed between where each group says they are, are the
/// evidence that the second group is misplaced, each group's sightings of them
/// off to one side.
///
/// Returns the truth and the misplaced reconstruction; points
/// `2·OWN + HINGE ..` are the bridges.
fn two_groups() -> (SfmrReconstruction, SfmrReconstruction) {
    let mut truth = truth();
    let images = 2 * GROUP;
    let template = truth.image_set.images[0].clone();
    truth.image_set.images = (0..images)
        .map(|i| {
            let side = if i < GROUP { -1.0 } else { 1.0 };
            let angle = side * (0.15 + 0.12 * (i % GROUP) as f64);
            let centre = Vector3::new(8.0 * angle.sin(), 0.8 * jitter(i, 11), 8.0 * angle.cos());
            let rotation = UnitQuaternion::face_towards(&centre, &Vector3::y()).inverse();
            SfmrImage {
                name: format!("image_{i:03}.jpg"),
                quaternion_wxyz: rotation,
                translation_xyz: -(rotation * centre),
                ..template.clone()
            }
        })
        .collect();
    let stats = truth.image_set.depth_statistics.images[0].clone();
    truth.image_set.depth_statistics.images = vec![stats; images];
    truth.image_set.depth_histogram_counts =
        vec![truth.image_set.depth_histogram_counts[0].clone(); images];

    let count = 2 * OWN + HINGE + BRIDGES;
    let bridge = |p: usize| p >= 2 * OWN + HINGE;
    let point = truth.point_set.points[0].clone();
    truth.point_set.points = (0..count)
        .map(|p| {
            let position = if p < 2 * OWN {
                Point3::new(2.0 * jitter(p, 1), 2.0 * jitter(p, 2), 1.5 * jitter(p, 3))
            } else if !bridge(p) {
                let along = (p - 2 * OWN) as f64 / (HINGE - 1) as f64;
                Point3::new(0.5 * jitter(p, 1), 4.0 * along - 2.0, 0.5 * jitter(p, 3))
            } else {
                // In front of the line, so the turn moves each to the side.
                Point3::new(
                    0.8 * jitter(p, 1),
                    1.5 * jitter(p, 2),
                    2.0 + 0.4 * jitter(p, 3),
                )
            };
            Point3D { position, ..point }
        })
        .collect();

    let turn = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), MISPLACED_DEG.to_radians());
    let mut tracks = Vec::new();
    let mut counts = Vec::with_capacity(count);
    let mut keypoints = Vec::new();
    for p in 0..count {
        let seen_by = if p < OWN {
            0..GROUP
        } else if p < 2 * OWN {
            GROUP..images
        } else if !bridge(p) {
            0..images
        } else {
            GROUP - BRIDGE_VIEWS..GROUP + BRIDGE_VIEWS
        };
        counts.push(seen_by.len() as u32);
        for i in seen_by {
            // An established point is seen by the second group where its
            // turned cameras see it, which is where these see it turned back.
            let position = truth.point_set.points[p].position;
            let turned = i >= GROUP && (2 * OWN..2 * OWN + HINGE).contains(&p);
            let seen = if turned {
                turn.inverse() * position
            } else {
                position
            };
            let [u, v] = project(&truth, i, seen).expect("the scene is in every frame");
            // Keypoints with 0.3 px of noise per axis at most.
            keypoints.push([
                u + 0.3 * jitter(tracks.len(), 31) as f32,
                v + 0.3 * jitter(tracks.len(), 32) as f32,
            ]);
            tracks.push(TrackObservation {
                image_index: i as u32,
                point_index: p as u32,
            });
        }
    }
    let set = &mut truth.point_set;
    set.keypoints_xy = Some(Array2::from(keypoints));
    set.tracks = tracks;
    set.observation_counts = counts;
    set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; images],
    };
    let frame = |axis: usize| {
        Array2::from_shape_fn((count, 3), |(_, c)| [0.0, 0.05][usize::from(c == axis)])
    };
    set.patch_u_halfvec_xyz = Some(frame(0));
    set.patch_v_halfvec_xyz = Some(frame(1));
    truth.rebuild_derived_fields();

    let mut misplaced = truth.clone();
    for image in &mut misplaced.image_set.images[GROUP..] {
        // The centre turns about the hinge, through the origin: `t = −R·c`
        // is unchanged.
        image.quaternion_wxyz *= turn.inverse();
    }
    for (p, point) in misplaced.point_set.points.iter_mut().enumerate() {
        if (OWN..2 * OWN).contains(&p) {
            point.position = turn * point.position;
        } else if bridge(p) {
            point.position = nalgebra::center(&point.position, &(turn * point.position));
        }
    }
    (truth, misplaced)
}

/// How far the second group is turned against the first from the truth's, in
/// degrees: the median over every pair of images across the groups.
fn group_turn_deg(recon: &SfmrReconstruction, truth: &SfmrReconstruction) -> f64 {
    let between = |set: &SfmrReconstruction, a: usize, b: usize| {
        let images = &set.image_set.images;
        images[b].quaternion_wxyz * images[a].quaternion_wxyz.inverse()
    };
    let mut off: Vec<f64> = (0..GROUP)
        .flat_map(|a| (GROUP..2 * GROUP).map(move |b| (a, b)))
        .map(|(a, b)| {
            between(recon, a, b)
                .angle_to(&between(truth, a, b))
                .to_degrees()
        })
        .collect();
    median_in_place(&mut off)
}

/// The settings of one plain solve over every observation, whose decision
/// steps decide nothing, as the viewer runs with its checkbox cleared.
fn every_observation() -> BundleAdjustOptions {
    let mut options = BundleAdjustOptions::default();
    let passes = &mut options.passes;
    passes.loss_scale_sigmas = vec![8000.0];
    passes.guard_sigmas = f64::INFINITY;
    passes.classes.inlier_sigmas = f64::INFINITY;
    passes.classes.stuck_fraction = 0.0;
    passes.classes.min_observations = 1;
    passes.mismatch.set_aside_sigmas = f64::INFINITY;
    passes.tracks.inlier_sigmas = f64::INFINITY;
    passes.max_passes = 1;
    options
}

#[test]
fn new_points_that_bridge_a_misplaced_group_are_never_lost_and_can_pull_it_back() {
    let (truth, source) = two_groups();
    let bridges: Vec<usize> = (2 * OWN + HINGE..2 * OWN + HINGE + BRIDGES).collect();
    let median_error = |set: &SfmrReconstruction, points: &[usize]| {
        let mut errors: Vec<f64> = points.iter().map(|&p| rms(set, p)).collect();
        median_in_place(&mut errors)
    };
    // The start: the second group is misplaced, every established point fits,
    // and the bridges are pixels off.
    assert!((group_turn_deg(&source, &truth) - MISPLACED_DEG).abs() < 1e-6);
    let established: Vec<usize> = (0..2 * OWN + HINGE).collect();
    assert!(median_error(&source, &established) < 0.3);
    assert!(median_error(&source, &bridges) > 3.0);

    // With the decision steps on, the bridges disagree with everything
    // established and are set aside. They are the evidence, so the group stays
    // misplaced; every one of them is still there.
    let (with_steps, report) =
        bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
            .expect("well posed");
    assert_nothing_removed(&source, &with_steps);
    let passes = &report.passes;
    assert!(
        passes.points_set_aside.len() >= BRIDGES / 2
            && passes.points_set_aside.iter().all(|p| bridges.contains(p)),
        "{:?}",
        passes.points_set_aside
    );
    let left = group_turn_deg(&with_steps, &truth);
    assert!(
        (left - MISPLACED_DEG).abs() < 0.5 * MISPLACED_DEG,
        "{left}°"
    );
    for &p in &passes.points_set_aside {
        let error = with_steps.point_set.points[p].rms_reprojection_error;
        assert!(error > 1.0, "point {p} stores {error}");
        // Re-triangulated from its own sightings at the cameras' final poses,
        // which fits them better than its input place, between the two groups'.
        assert!(
            f64::from(error) < 0.5 * rms(&source, p),
            "point {p} stores {error}, from {}",
            rms(&source, p)
        );
    }

    // One solve over every observation pulls the group back.
    let (every, report) =
        bundle_adjust(&source, &every_observation(), &Progress::none()).expect("well posed");
    assert_nothing_removed(&source, &every);
    assert!(report.passes.points_set_aside.is_empty());
    let left = group_turn_deg(&every, &truth);
    assert!(left < 0.25 * MISPLACED_DEG, "{left}°");
    assert!(median_error(&every, &bridges) < 0.5);
}
