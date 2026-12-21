// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bundle-adjusting a whole reconstruction: what the value that comes back
//! holds, what it no longer holds, and every refusal.
//!
//! The fixture is a synthetic scene whose truth is known -- cameras on a
//! shallow arc looking at a cloud of points, every observation the exact
//! projection -- so an adjustment run from a perturbed copy of it has somewhere
//! to converge to. It needs no pixels, because the adjustment reads none.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use nalgebra::{Point3, UnitQuaternion, Vector3};
use ndarray::Array2;

use crate::camera::{CameraIntrinsics, CameraModel};
use crate::progress::{Event, Level};
use crate::reconstruction::data::{
    ObservationSource, Point3D, PointConstraintColumns, SfmrImage, SfmrReconstruction,
    TrackObservation,
};

use super::*;
use crate::geometry::rotation_only::test_scenes::similarity_residuals;
use crate::geometry::DEFAULT_SCHEDULE;

mod corrections;

const IMG_W: u32 = 640;
const IMG_H: u32 = 480;
const FOCAL: f64 = 500.0;
const IMAGES: usize = 6;
const POINTS: usize = 40;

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
            focal_length: FOCAL,
            principal_point_x: IMG_W as f64 / 2.0,
            principal_point_y: IMG_H as f64 / 2.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

/// A second lens for the two-camera fixture: another `SIMPLE_PINHOLE`, at a
/// different focal and principal point, so an observation read through the
/// wrong one lands pixels away.
fn second_pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 620.0,
            principal_point_x: IMG_W as f64 / 2.0 + 7.0,
            principal_point_y: IMG_H as f64 / 2.0 - 5.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

/// The truth: cameras on an arc at radius 8 looking at the origin, points in a
/// box around it, and every observation at the exact projection.
///
/// Patch frames are a fronto-parallel square per point, in world units at the
/// depth the point stands at, so a frame's rescale is measurable.
fn truth() -> SfmrReconstruction {
    truth_through(vec![pinhole()], |_| 0)
}

/// [`truth`] with the images taken through `cameras`, image `i` through camera
/// `camera_of(i)`, and every observation projected through its own image's
/// camera.
fn truth_through(
    cameras: Vec<CameraIntrinsics>,
    camera_of: impl Fn(usize) -> u32,
) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(1);
    recon.image_set.cameras = cameras;
    recon.image_set.images = (0..IMAGES)
        .map(|i| {
            let angle = 0.25 * (i as f64 - (IMAGES as f64 - 1.0) / 2.0);
            let centre = Vector3::new(8.0 * angle.sin(), 0.5 * jitter(i, 11), 8.0 * angle.cos());
            // Canonical look-at: the camera looks along -Z, so its local +Z
            // points away from the origin, along the centre.
            let rotation = UnitQuaternion::face_towards(&centre, &Vector3::y()).inverse();
            SfmrImage {
                name: format!("image_{i:03}.jpg"),
                camera_index: camera_of(i),
                quaternion_wxyz: rotation,
                translation_xyz: -(rotation * centre),
                intrinsic_adjustment: Default::default(),
                readings: None,
            }
        })
        .collect();
    let stats = recon.image_set.depth_statistics.images[0].clone();
    recon.image_set.depth_statistics.images = vec![stats; IMAGES];
    recon.image_set.depth_histogram_counts =
        vec![recon.image_set.depth_histogram_counts[0].clone(); IMAGES];

    recon.point_set.points = (0..POINTS)
        .map(|p| Point3D {
            position: Point3::new(2.0 * jitter(p, 1), 2.0 * jitter(p, 2), 1.5 * jitter(p, 3)),
            w: 1.0,
            color: [10, 20, 30],
            rms_reprojection_error: 0.25,
            normal: Vector3::new(0.0, 0.0, -1.0),
        })
        .collect();

    let mut tracks = Vec::new();
    let mut counts = Vec::new();
    let mut keypoints: Vec<[f32; 2]> = Vec::new();
    for p in 0..POINTS {
        let mut count = 0u32;
        for i in 0..IMAGES {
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
    assert!(
        counts.iter().all(|&c| c >= 3),
        "the fixture is degenerate: {counts:?}"
    );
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
        image_file_hashes: vec![[0u8; 16]; IMAGES],
    };
    let mut u = Array2::<f32>::zeros((POINTS, 3));
    let mut v = Array2::<f32>::zeros((POINTS, 3));
    for p in 0..POINTS {
        u[[p, 0]] = 0.05;
        v[[p, 1]] = 0.05;
    }
    set.patch_u_halfvec_xyz = Some(u);
    set.patch_v_halfvec_xyz = Some(v);
    recon.metadata.feature_source =
        sfmtool_sfmr_format::FEATURE_SOURCE_EMBEDDED_PATCHES.to_string();
    recon.rebuild_derived_fields();
    recon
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

/// The truth with every pose and point nudged off it: what an adjustment has to
/// find its way back from.
fn perturbed() -> SfmrReconstruction {
    perturb(truth())
}

/// `recon` with every pose but the first and every point nudged off it.
fn perturb(mut recon: SfmrReconstruction) -> SfmrReconstruction {
    for (i, image) in recon.image_set.images.iter_mut().enumerate().skip(1) {
        let spin = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.01 * jitter(i, 5));
        image.quaternion_wxyz = spin * image.quaternion_wxyz;
        image.translation_xyz += Vector3::new(
            0.03 * jitter(i, 6),
            0.03 * jitter(i, 7),
            0.03 * jitter(i, 8),
        );
    }
    for (p, point) in recon.point_set.points.iter_mut().enumerate() {
        point.position += Vector3::new(
            0.02 * jitter(p, 21),
            0.02 * jitter(p, 22),
            0.02 * jitter(p, 23),
        );
    }
    recon
}

/// `recon` with every sighting of `point` but its first taken out of the track.
fn with_one_sighting(mut recon: SfmrReconstruction, point: u32) -> SfmrReconstruction {
    let mut seen = false;
    let keep: Vec<bool> = recon
        .point_set
        .tracks
        .iter()
        .map(|o| {
            if o.point_index != point {
                return true;
            }
            let first = !seen;
            seen = true;
            first
        })
        .collect();
    let rows: Vec<usize> = keep
        .iter()
        .enumerate()
        .filter(|(_, &k)| k)
        .map(|(row, _)| row)
        .collect();
    let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    *keypoints_xy = keypoints_xy.select(ndarray::Axis(0), &rows);
    recon.point_set.tracks = rows
        .iter()
        .map(|&row| recon.point_set.tracks[row])
        .collect();
    recon.point_set.observation_counts[point as usize] = 1;
    recon.rebuild_derived_fields();
    recon
}

/// How far image `i`'s camera centre stands from the truth's.
fn centre_error(recon: &SfmrReconstruction, truth: &SfmrReconstruction, i: usize) -> f64 {
    (recon.image_set.images[i].camera_center() - truth.image_set.images[i].camera_center()).norm()
}

/// The largest distance any point stands from the truth's.
fn worst_point_error(recon: &SfmrReconstruction, truth: &SfmrReconstruction) -> f64 {
    recon
        .point_set
        .points
        .iter()
        .zip(&truth.point_set.points)
        .map(|(a, b)| (a.position - b.position).norm())
        .fold(0.0, f64::max)
}

// ── The solve ───────────────────────────────────────────────────────────────

#[test]
fn the_poses_and_the_points_converge_on_the_truth() {
    let truth = truth();
    // The adjustment's gauge is free, so a solution that fits the pixels
    // perfectly may still sit anywhere in the seven-parameter family of
    // similarities. Three points held at the truth pin it, which is what lets
    // the assertions below name the truth at all.
    let mut source = perturbed();
    let mut columns = PointConstraintColumns::all_free(POINTS);
    for p in 0..3 {
        source.point_set.points[p].position = truth.point_set.points[p].position;
        columns.point_constraints[p] = sfmtool_sfmr_format::POINT_CONSTRAINT_HELD;
    }
    source.point_set.point_constraints = Some(columns);
    let source = source;
    let before_worst = worst_point_error(&source, &truth);

    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("the fixture is well posed");

    assert_eq!(report.images, IMAGES);
    assert_eq!(report.points, POINTS);
    assert_eq!(report.observations, source.point_set.tracks.len());
    assert_eq!(report.points_deleted, 0);
    assert!(
        report.median_residual_after < report.median_residual_before,
        "{report:?}"
    );
    assert!(report.median_residual_after < 0.05, "{report:?}");
    assert_eq!(report.cameras.len(), 1);
    assert!(!report.cameras[0].focal_released);
    assert_eq!(
        report.cameras[0].focal_before,
        report.cameras[0].focal_after
    );
    // The rounds are the last pass's solve's: one round with no per-image
    // release, whose costs are the ones that pass reports.
    let last_pass = report
        .passes
        .as_ref()
        .and_then(|passes| passes.passes.last())
        .expect("the default runs the passes");
    assert_eq!(report.rounds.len(), 1);
    let round = report.rounds[0];
    assert_eq!(Some(round.start_cost), last_pass.start_cost);
    assert_eq!(Some(round.cost), last_pass.cost);
    assert_eq!(round.kept_observations, last_pass.solved_over);
    assert!(round.cost <= round.start_cost, "{round:?}");
    assert_eq!(round.sigma_px, None);

    for i in 0..IMAGES {
        assert!(
            centre_error(&out, &truth, i) < 0.01,
            "camera {i} is {} from the truth, having started {}",
            centre_error(&out, &truth, i),
            centre_error(&source, &truth, i)
        );
    }
    assert!(
        worst_point_error(&out, &truth) < 0.2 * before_worst,
        "{} against {before_worst}",
        worst_point_error(&out, &truth)
    );
}

#[test]
fn the_input_is_untouched() {
    let source = perturbed();
    let poses: Vec<Vector3<f64>> = source
        .image_set
        .images
        .iter()
        .map(|i| i.translation_xyz)
        .collect();
    let positions: Vec<Point3<f64>> = source.point_set.points.iter().map(|p| p.position).collect();

    bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none()).expect("well posed");

    for (image, translation) in source.image_set.images.iter().zip(&poses) {
        assert_eq!(image.translation_xyz, *translation);
    }
    for (point, position) in source.point_set.points.iter().zip(&positions) {
        assert_eq!(point.position, *position);
    }
}

#[test]
fn a_released_focal_is_found_and_reported() {
    let truth = truth();
    let mut source = perturbed();
    // A lens 6 % off. Everything else is the perturbed fixture, so the focal is
    // the parameter that has to move for the residuals to come down.
    source.image_set.cameras[0] = source.image_set.cameras[0].with_focal(FOCAL * 1.06);

    let options = BundleAdjustOptions::uniform(1, CameraRelease::FOCAL);
    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");

    let camera = &report.cameras[0];
    assert!(camera.focal_released);
    assert_eq!(camera.focal_before, FOCAL * 1.06);
    assert!(
        (camera.focal_after - FOCAL).abs() < 0.02 * FOCAL,
        "{report:?}"
    );
    assert_eq!(
        out.image_set.cameras[0].focal_lengths().0,
        camera.focal_after
    );
    assert_eq!(
        truth.image_set.cameras[0].width,
        out.image_set.cameras[0].width
    );
}

/// The fixture with point 0 stored as a bearing, though its rays, like every
/// other point's, have plenty of parallax.
fn with_a_bearing_that_has_a_depth() -> SfmrReconstruction {
    let mut source = perturbed();
    source.point_set.points[0].w = 0.0;
    source.point_set.points[0].position =
        Point3::from(source.point_set.points[0].position.coords.normalize());
    source.point_set.points[0].normal = Vector3::zeros();
    source.rebuild_derived_fields();
    source.metadata.infinity_point_count = 1;
    source
}

#[test]
fn a_point_at_infinity_comes_back_a_direction_with_the_crossing_off() {
    // A bearing among the finite points: with the crossing off the adjustment
    // honours the representation it was handed, so this one must not be given
    // a depth. Its rays have a depth, so as a bearing it fits none of its
    // observations, and the passes' mismatch and track tests would set it
    // aside and delete it; they are off, so that the point stays in the solve
    // and what is tested is its representation.
    let source = with_a_bearing_that_has_a_depth();
    let mut options = BundleAdjustOptions {
        free_points: FreePointPolicy::NO_CROSS,
        ..BundleAdjustOptions::default()
    };
    options.passes.mismatch.set_aside_sigmas = f64::INFINITY;
    options.passes.tracks.min_track = 0;
    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");
    assert!(report.free_point_decision.is_none());

    assert_eq!(report.points_deleted, 0);
    let point = &out.point_set.points[0];
    assert_eq!(point.w, 0.0, "the bearing was given a depth");
    assert!(
        (point.position.coords.norm() - 1.0).abs() < 1e-9,
        "the direction came back unnormalised: {}",
        point.position.coords.norm()
    );
    assert_eq!(out.point_set.infinity_point_count, 1);
    assert_eq!(out.metadata.infinity_point_count, 1);

    // With the passes' tests at their defaults the bearing, which fits none
    // of its observations, is set aside and deleted rather than kept as a
    // direction no observation supports.
    let options = BundleAdjustOptions {
        free_points: FreePointPolicy::NO_CROSS,
        ..BundleAdjustOptions::default()
    };
    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");
    let passes = report.passes.as_ref().expect("the default runs the passes");
    assert_eq!(passes.points_set_aside, [0], "{passes:?}");
    assert_eq!(report.points_deleted, 1);
    assert_eq!(out.point_set.infinity_point_count, 0);
    assert_eq!(out.metadata.infinity_point_count, 0);
}

#[test]
fn a_bearing_whose_rays_have_a_depth_crosses_to_finite() {
    // By default the storage decision reads the bearing's rays at the end of
    // the solve, finds the depth they have, and stores the point there.
    let truth = truth();
    let source = with_a_bearing_that_has_a_depth();
    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");

    // The first pass's solve crosses it, and the counts are the whole
    // adjustment's, not only the last solve's.
    let decision = report.free_point_decision.expect("the default crosses");
    assert!(decision.decided && decision.converged, "{decision:?}");
    assert_eq!((decision.to_finite, decision.to_direction), (1, 0));
    let passes = report.passes.as_ref().expect("the default runs the passes");
    assert!(passes.points_set_aside.is_empty(), "{passes:?}");
    assert_eq!(report.points_deleted, 0);
    assert_eq!(out.point_set.infinity_point_count, 0);
    assert_eq!(out.metadata.infinity_point_count, 0);
    let point = &out.point_set.points[0];
    assert_eq!(point.w, 1.0, "the bearing was not given its depth");
    // The fixture's poses are perturbed and the gauge is free, so the point is
    // compared with the others it was solved with: it lands where its truth
    // sits among them, to within the solve's own spread.
    let spread = |set: &SfmrReconstruction| {
        let p = &set.point_set.points;
        (p[0].position - p[1].position).norm() / (p[2].position - p[1].position).norm()
    };
    assert!(
        (spread(&out) - spread(&truth)).abs() < 0.02 * spread(&truth),
        "point 0 sits at {} of the 1-2 distance from point 1, against {}",
        spread(&out),
        spread(&truth)
    );
    assert!(
        point.rms_reprojection_error.is_finite() && point.rms_reprojection_error < 0.1,
        "{}",
        point.rms_reprojection_error
    );
}

#[test]
fn a_bundle_adjustment_keeps_the_colour_model_bit_for_bit() {
    use crate::reconstruction::colour_model::{
        assert_colour_model_carried, with_test_colour_model,
    };
    let source = with_test_colour_model(&perturbed());
    let (out, _) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");
    assert_ne!(
        out.image_set.images[1].translation_xyz,
        source.image_set.images[1].translation_xyz
    );
    assert_colour_model_carried(&source, &out);
}

#[test]
fn a_held_point_comes_back_exactly() {
    let mut source = perturbed();
    let mut columns = PointConstraintColumns::all_free(source.point_set.points.len());
    columns.point_constraints[3] = sfmtool_sfmr_format::POINT_CONSTRAINT_HELD;
    source.point_set.point_constraints = Some(columns);
    let held = source.point_set.points[3].position;

    let (out, _) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");

    assert_eq!(out.point_set.points[3].position, held);
    // And the constraint travels with it.
    let columns = out
        .point_set
        .point_constraints
        .as_ref()
        .expect("the columns survived");
    assert_eq!(
        columns.point_constraints[3],
        sfmtool_sfmr_format::POINT_CONSTRAINT_HELD
    );
}

#[test]
fn a_held_point_off_its_rays_is_kept_and_not_set_aside() {
    // Point 3 held 3 and 2 units off the place its rays meet: none of its
    // observations fits it. The point is the caller's, so the track test does
    // not set it aside and the adjustment does not delete it; it comes back
    // exactly as it went in, and only its observations are set aside.
    let mut source = perturbed();
    let mut columns = PointConstraintColumns::all_free(source.point_set.points.len());
    columns.point_constraints[3] = sfmtool_sfmr_format::POINT_CONSTRAINT_HELD;
    source.point_set.point_constraints = Some(columns);
    source.point_set.points[3].position.x += 3.0;
    source.point_set.points[3].position.y += 2.0;
    let held = source.point_set.points[3].position;

    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");
    let passes = report.passes.as_ref().expect("the default runs the passes");
    assert!(passes.points_set_aside.is_empty(), "{passes:?}");
    assert_eq!(report.points_deleted, 0);
    assert_eq!(out.point_set.points.len(), source.point_set.points.len());
    assert_eq!(out.point_set.points[3].position, held);
    let rows: Vec<usize> = (0..source.point_set.tracks.len())
        .filter(|&r| source.point_set.tracks[r].point_index == 3)
        .collect();
    assert!(
        rows.iter().all(|row| passes.set_aside.contains(row)),
        "{passes:?}"
    );
}

#[test]
fn a_ranged_point_whose_track_does_not_fit_is_kept_and_not_set_aside() {
    // Point 4 ranged at its distance from image 0's camera, and its sightings
    // in the other images scattered far from where any one place would put
    // them, as in the deleted point's test above: a free point would be set
    // aside and deleted. A ranged point is the caller's, so it is neither set
    // aside nor deleted, comes back at its distance, and its scattered
    // sightings are set aside one by one.
    let mut source = perturbed();
    let centre = |set: &SfmrReconstruction| {
        let image = &set.image_set.images[0];
        -(image.quaternion_wxyz.inverse() * image.translation_xyz)
    };
    let distance = (source.point_set.points[4].position.coords - centre(&source)).norm();
    let rows: Vec<usize> = (0..source.point_set.tracks.len())
        .filter(|&r| {
            source.point_set.tracks[r].point_index == 4
                && source.point_set.tracks[r].image_index != 0
        })
        .collect();
    let Some(keypoints_xy) = source.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    for (k, &row) in rows.iter().enumerate() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        keypoints_xy[[row, 0]] += sign * (40.0 + 25.0 * k as f32);
        keypoints_xy[[row, 1]] -= sign * (30.0 + 35.0 * k as f32);
    }
    let mut columns = PointConstraintColumns::all_free(source.point_set.points.len());
    columns.point_constraints[4] = sfmtool_sfmr_format::POINT_CONSTRAINT_RANGED;
    columns.constraint_distances[4] = distance;
    columns.constraint_reference_images[4] = 0;
    source.point_set.point_constraints = Some(columns);

    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");
    let passes = report.passes.as_ref().expect("the default runs the passes");
    assert!(passes.points_set_aside.is_empty(), "{passes:?}");
    assert_eq!(report.points_deleted, 0);
    assert_eq!(out.point_set.points.len(), source.point_set.points.len());
    let now = (out.point_set.points[4].position.coords - centre(&out)).norm();
    assert!(
        (now - distance).abs() < 1e-9 * distance,
        "{now} against {distance}"
    );
    assert!(
        rows.iter()
            .filter(|row| passes.set_aside.contains(row))
            .count()
            >= rows.len() - 1,
        "{passes:?}"
    );
    assert_eq!(
        out.point_set
            .point_constraints
            .as_ref()
            .expect("kept")
            .point_constraints[4],
        sfmtool_sfmr_format::POINT_CONSTRAINT_RANGED
    );
}

#[test]
fn a_ranged_point_whose_every_sighting_is_set_aside_comes_back_at_its_distance() {
    // Every sighting of ranged point 4 scattered, image 0's included: the
    // mismatch test sets all of them aside, so the final solve does not hold
    // the point while its reference camera moves. It is rebuilt from the
    // final poses at its distance, and kept.
    let mut source = perturbed();
    let centre = |set: &SfmrReconstruction| {
        let image = &set.image_set.images[0];
        -(image.quaternion_wxyz.inverse() * image.translation_xyz)
    };
    let distance = (source.point_set.points[4].position.coords - centre(&source)).norm();
    let rows: Vec<usize> = (0..source.point_set.tracks.len())
        .filter(|&r| source.point_set.tracks[r].point_index == 4)
        .collect();
    let Some(keypoints_xy) = source.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    for (k, &row) in rows.iter().enumerate() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        keypoints_xy[[row, 0]] += sign * (40.0 + 25.0 * k as f32);
        keypoints_xy[[row, 1]] -= sign * (30.0 + 35.0 * k as f32);
    }
    let mut columns = PointConstraintColumns::all_free(source.point_set.points.len());
    columns.point_constraints[4] = sfmtool_sfmr_format::POINT_CONSTRAINT_RANGED;
    columns.constraint_distances[4] = distance;
    columns.constraint_reference_images[4] = 0;
    source.point_set.point_constraints = Some(columns);

    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");
    let passes = report.passes.as_ref().expect("the default runs the passes");
    assert!(
        rows.iter().all(|row| passes.set_aside.contains(row)),
        "{passes:?}"
    );
    assert_eq!(report.points_deleted, 0);
    assert_ne!(centre(&out), centre(&source), "the reference camera moved");
    let now = (out.point_set.points[4].position.coords - centre(&out)).norm();
    assert!(
        (now - distance).abs() < 1e-9 * distance,
        "{now} against {distance}"
    );
}

#[test]
fn a_point_the_trim_wears_out_is_deleted_and_the_scan_says_so() {
    // Point 5 keeps one sighting, which is below `min_track`: the round's trim
    // drops it, the re-estimation has fewer than two rays to rebuild it from,
    // and it comes back non-finite.
    let source = with_one_sighting(perturbed(), 5);

    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");

    assert_eq!(report.points_deleted, 1);
    assert_eq!(
        out.point_set.points.len(),
        source.point_set.points.len() - 1
    );

    let map = crate::RowMap::by_scan(&source, &out, None).expect("the tables match");
    assert_eq!(map.forward(5), None, "the deleted point still maps forward");
    assert_eq!(map.forward(6), Some(5), "the survivors did not close up");
}

#[test]
fn a_patch_frame_follows_its_point_in_depth() {
    assert_frame_follows_point_in_depth(perturbed());
}

#[test]
fn a_patch_frame_follows_its_point_in_depth_beside_an_unposed_image() {
    // The unposed image sits the solve out, and its placeholder centre is not
    // part of the camera cloud the placement distance is measured from.
    let mut source = perturbed();
    source.image_set.images[5].translation_xyz = Vector3::new(f64::NAN, 0.0, 0.0);
    assert_frame_follows_point_in_depth(source);
}

/// Push point 7 of `source` away from the camera cloud, adjust, and check its
/// frame scaled by the ratio of its placement distances.
fn assert_frame_follows_point_in_depth(source: SfmrReconstruction) {
    // A point pushed twice as far from the camera cloud as it stands, with its
    // observations left where they were: the adjustment pulls it back, and the
    // frame has to come back with it.
    let mut moved = source.clone();
    let centroid_distance = source
        .image_set
        .placement_scale(&source.point_set.points[7].position);
    let direction = source.point_set.points[7].position.coords.normalize();
    moved.point_set.points[7].position += direction * centroid_distance;
    let stretched = moved
        .image_set
        .placement_scale(&moved.point_set.points[7].position);

    let (out, _) = bundle_adjust(&moved, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");

    let settled = out
        .image_set
        .placement_scale(&out.point_set.points[7].position);
    let before = moved
        .point_set
        .patch_u_halfvec_xyz
        .as_ref()
        .expect("the fixture carries frames")[[7, 0]] as f64;
    let after = out
        .point_set
        .patch_u_halfvec_xyz
        .as_ref()
        .expect("the fixture carries frames")[[7, 0]] as f64;
    assert!(
        (after / before - settled / stretched).abs() < 1e-3,
        "the frame scaled by {} and the depth by {}",
        after / before,
        settled / stretched
    );
    // And the point really did move, or the assertion above is vacuous.
    assert!((settled / stretched - 1.0).abs() > 0.1);
}

// ── The refusals ────────────────────────────────────────────────────────────

#[test]
fn a_value_with_no_keypoints_is_refused() {
    let mut source = perturbed();
    let observations = source.point_set.tracks.len();
    source.point_set.keypoints_xy = None;
    source.point_set.observations = ObservationSource::SiftFiles {
        feature_indexes: (0..observations as u32).collect(),
        feature_tool_hashes: vec![[0u8; 16]; IMAGES],
        sift_content_hashes: vec![[0u8; 16]; IMAGES],
    };
    source.metadata.feature_source = sfmtool_sfmr_format::FEATURE_SOURCE_SIFT_FILES.to_string();

    assert_eq!(
        bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none()).err(),
        Some(BundleAdjustError::NoKeypoints)
    );
}

/// The two-camera truth: images 1, 3 and 5 through [`second_pinhole`].
fn two_camera_truth() -> SfmrReconstruction {
    truth_through(vec![pinhole(), second_pinhole()], |i| (i % 2) as u32)
}

#[test]
fn two_cameras_are_adjusted_each_through_its_own_lens() {
    let truth = two_camera_truth();
    let mut source = perturb(truth.clone());
    // The gauge held as in the one-camera convergence test.
    let mut columns = PointConstraintColumns::all_free(POINTS);
    for p in 0..3 {
        source.point_set.points[p].position = truth.point_set.points[p].position;
        columns.point_constraints[p] = sfmtool_sfmr_format::POINT_CONSTRAINT_HELD;
    }
    source.point_set.point_constraints = Some(columns);

    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("two cameras are adjusted, not refused");

    assert!(report.median_residual_after < 0.05, "{report:?}");
    for i in 0..IMAGES {
        assert!(
            centre_error(&out, &truth, i) < 0.01,
            "camera {i} is {} from the truth",
            centre_error(&out, &truth, i)
        );
    }
    assert_eq!(
        report.cameras,
        vec![
            CameraAdjustment {
                camera: 0,
                images: 3,
                focal_before: FOCAL,
                focal_after: FOCAL,
                focal_released: false,
                distortion_released: false,
                principal_point_released: false,
                image_focal_released: false,
                image_principal_point_released: false,
                image_radial_bspline_released: false,
                image_rolling_shutter_released: false,
                rolling_shutter_scanlines: None,
                scanlines_race: None,
                principal_point_before: [320.0, 240.0],
                principal_point_after: [320.0, 240.0],
                outermost_observed: report.cameras[0].outermost_observed,
                image_adjustments: None,
            },
            CameraAdjustment {
                camera: 1,
                images: 3,
                focal_before: 620.0,
                focal_after: 620.0,
                focal_released: false,
                distortion_released: false,
                principal_point_released: false,
                image_focal_released: false,
                image_principal_point_released: false,
                image_radial_bspline_released: false,
                image_rolling_shutter_released: false,
                rolling_shutter_scanlines: None,
                scanlines_race: None,
                principal_point_before: [327.0, 235.0],
                principal_point_after: [327.0, 235.0],
                outermost_observed: report.cameras[1].outermost_observed,
                image_adjustments: None,
            },
        ]
    );
    // Each camera's outermost observation is one of its own images', measured
    // under its own lens.
    for (c, camera) in report.cameras.iter().enumerate() {
        let reach = camera.outermost_observed.expect("observed");
        assert_eq!(out.image_set.images[reach.image].camera_index as usize, c);
        let (cx, cy) = out.image_set.cameras[c].principal_point();
        assert!((reach.radius_px - (reach.xy[0] - cx).hypot(reach.xy[1] - cy)).abs() < 1e-9);
    }
    assert_eq!(out.image_set.cameras, truth.image_set.cameras);
}

#[test]
fn a_released_focal_is_found_for_each_camera() {
    let truth = two_camera_truth();
    let mut source = perturb(truth.clone());
    source.image_set.cameras[0] = source.image_set.cameras[0].with_focal(FOCAL * 1.05);
    source.image_set.cameras[1] = source.image_set.cameras[1].with_focal(620.0 * 0.95);
    let options = BundleAdjustOptions::uniform(2, CameraRelease::FOCAL);

    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");

    for (j, planted) in [(0, FOCAL), (1, 620.0)] {
        let camera = &report.cameras[j];
        assert_eq!(camera.camera, j);
        assert!(camera.focal_released);
        assert!(
            (camera.focal_after - planted).abs() < 0.02 * planted,
            "camera {j}: {report:?}"
        );
        assert_eq!(
            out.image_set.cameras[j].focal_lengths().0,
            camera.focal_after
        );
        // Nothing but the focal moved.
        assert_eq!(
            out.image_set.cameras[j],
            source.image_set.cameras[j].with_focal(camera.focal_after)
        );
    }
}

#[test]
fn a_focal_release_names_the_camera_that_cannot_take_one() {
    let mut source = perturb(two_camera_truth());
    source.image_set.cameras[1] = CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 620.0,
            focal_length_y: 620.0,
            principal_point_x: IMG_W as f64 / 2.0 + 7.0,
            principal_point_y: IMG_H as f64 / 2.0 - 5.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    };
    let options = BundleAdjustOptions::uniform(2, CameraRelease::FOCAL);

    let err = bundle_adjust(&source, &options, &Progress::none()).err();
    assert_eq!(
        err,
        Some(BundleAdjustError::FocalNotReleasable {
            camera: 1,
            camera_model: "PINHOLE",
        })
    );
    assert!(err.unwrap().to_string().contains("camera 1, a PINHOLE"));
    // Without the release it runs.
    assert!(bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none()).is_ok());
}

#[test]
fn a_camera_no_posed_image_uses_comes_back_untouched() {
    let mut source = perturbed();
    // A camera the image set carries but no image uses, and one only an unposed
    // image uses. Neither is in the solve, and the release is not refused on
    // their models.
    let unused = CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 700.0,
            focal_length_y: 710.0,
            principal_point_x: 300.0,
            principal_point_y: 200.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    };
    source.image_set.cameras.push(unused.clone());
    source.image_set.cameras.push(second_pinhole());
    source.image_set.images[5].camera_index = 2;
    source.image_set.images[5].translation_xyz = Vector3::new(f64::NAN, 0.0, 0.0);
    let options = BundleAdjustOptions::uniform(3, CameraRelease::FOCAL);

    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");

    assert_eq!(report.images, IMAGES - 1);
    assert_eq!(report.cameras.len(), 1);
    assert_eq!(report.cameras[0].camera, 0);
    assert_eq!(out.image_set.cameras[1], unused);
    assert_eq!(out.image_set.cameras[2], second_pinhole());
}

#[test]
fn a_focal_release_on_a_model_that_cannot_take_one_is_refused() {
    let mut source = perturbed();
    source.image_set.cameras[0] = CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: IMG_W as f64 / 2.0,
            principal_point_y: IMG_H as f64 / 2.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    };
    let options = BundleAdjustOptions::uniform(1, CameraRelease::FOCAL);

    assert_eq!(
        bundle_adjust(&source, &options, &Progress::none()).err(),
        Some(BundleAdjustError::FocalNotReleasable {
            camera: 0,
            camera_model: "PINHOLE",
        })
    );
    // Without the release it runs: the model is only a problem for the focal.
    assert!(bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none()).is_ok());
}

#[test]
fn an_unposed_table_and_an_empty_schedule_are_refused() {
    let mut source = perturbed();
    for image in source.image_set.images.iter_mut() {
        image.translation_xyz = Vector3::new(f64::NAN, 0.0, 0.0);
    }
    assert_eq!(
        bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none()).err(),
        Some(BundleAdjustError::NoPosedImages)
    );

    let options = BundleAdjustOptions {
        schedule: Some(Vec::new()),
        ..BundleAdjustOptions::default()
    };
    assert_eq!(
        bundle_adjust(&perturbed(), &options, &Progress::none()).err(),
        Some(BundleAdjustError::EmptySchedule)
    );
}

#[test]
fn a_round_with_a_trim_or_a_loss_scale_out_of_range_is_refused() {
    let round = |trim_px: f64, loss_scale: f64| BaSchedule {
        trim_px,
        loss_scale,
    };
    assert_eq!(check_schedule(&DEFAULT_SCHEDULE), Ok(()));
    assert_eq!(check_schedule(&[round(f64::INFINITY, 1000.0)]), Ok(()));
    for trim_px in [0.0, -4.0, f64::NEG_INFINITY] {
        assert_eq!(
            check_schedule(&[round(50.0, 5.0), round(trim_px, 1.0)]),
            Err(BundleAdjustError::ScheduleTrim { round: 2, trim_px })
        );
    }
    assert!(matches!(
        check_schedule(&[round(f64::NAN, 1.0)]),
        Err(BundleAdjustError::ScheduleTrim { round: 1, .. })
    ));
    for loss_scale in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(
            check_schedule(&[round(4.0, loss_scale)]),
            Err(BundleAdjustError::ScheduleLossScale {
                round: 1,
                loss_scale
            })
        );
    }
    assert!(matches!(
        check_schedule(&[round(4.0, f64::NAN)]),
        Err(BundleAdjustError::ScheduleLossScale { round: 1, .. })
    ));

    // The adjustment asks the same question before anything else.
    let options = BundleAdjustOptions {
        schedule: Some(vec![round(4.0, 0.0)]),
        ..BundleAdjustOptions::default()
    };
    assert_eq!(
        bundle_adjust(&perturbed(), &options, &Progress::none()).err(),
        Some(BundleAdjustError::ScheduleLossScale {
            round: 1,
            loss_scale: 0.0
        })
    );
}

#[test]
fn an_unbounded_trim_keeps_an_observation_the_default_trims() {
    // One sighting of point 7 pushed 30 px off: the default schedule's final
    // 4 px trim drops it and the point settles on the rest of its track, while
    // `(inf, 1000)` keeps it, a near least-squares solve that the sighting
    // pulls the point towards.
    let truth = truth();
    let mut source = perturbed();
    let row = source
        .point_set
        .tracks
        .iter()
        .position(|o| o.point_index == 7)
        .expect("point 7 has a track");
    let Some(keypoints_xy) = source.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    keypoints_xy[[row, 0]] += 30.0;

    let error = |options: &BundleAdjustOptions| {
        let (out, report) = bundle_adjust(&source, options, &Progress::none()).expect("well posed");
        let error = (out.point_set.points[7].position - truth.point_set.points[7].position).norm();
        (error, report)
    };
    let (trimmed, trimmed_report) = error(&BundleAdjustOptions {
        schedule: Some(DEFAULT_SCHEDULE.to_vec()),
        ..BundleAdjustOptions::default()
    });
    let (kept, kept_report) = error(&BundleAdjustOptions {
        schedule: Some(vec![BaSchedule {
            trim_px: f64::INFINITY,
            loss_scale: 1000.0,
        }]),
        ..BundleAdjustOptions::default()
    });
    // The report holds one record per round of the schedule: the unbounded
    // trim kept every observation and the default schedule's last round
    // trimmed the sighting, each round lowered its cost, and no round weighed a
    // per-image prior.
    let observations = source.point_set.tracks.len();
    assert_eq!(trimmed_report.rounds.len(), DEFAULT_SCHEDULE.len());
    assert_eq!(kept_report.rounds.len(), 1);
    assert_eq!(kept_report.rounds[0].kept_observations, observations);
    let last = trimmed_report.rounds.last().unwrap();
    assert!(last.kept_observations < observations, "{last:?}");
    for round in trimmed_report.rounds.iter().chain(&kept_report.rounds) {
        assert!(
            round.cost.is_finite() && round.cost < round.start_cost,
            "{round:?}"
        );
        assert_eq!(round.sigma_px, None);
    }
    assert!(
        kept > 3.0 * trimmed,
        "point 7 is {kept} from the truth with the sighting kept and {trimmed} with it trimmed"
    );
}

#[test]
fn the_passes_set_aside_a_mismatched_sighting_and_list_it() {
    // The sighting of point 7 pushed 30 px off, as above: the passes set it
    // aside as a mismatch, list its track row, keep it in its track, and the
    // point settles on the rest of its track as under the schedule's trim.
    let truth = truth();
    let mut source = perturbed();
    let row = source
        .point_set
        .tracks
        .iter()
        .position(|o| o.point_index == 7)
        .expect("point 7 has a track");
    let Some(keypoints_xy) = source.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    keypoints_xy[[row, 0]] += 30.0;

    let (out, report) = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .expect("well posed");
    let passes = report.passes.as_ref().expect("the default runs the passes");
    assert_eq!(passes.set_aside, [row], "{passes:?}");
    assert!(passes.points_set_aside.is_empty());
    assert!(passes.stuck.is_empty() && passes.unconstrained.is_empty());
    assert!(matches!(
        passes.end,
        PassesEnd::Settled | PassesEnd::PassLimit
    ));
    assert!(
        passes.sigma_px.is_some_and(|s| s > 0.0 && s < 1.0),
        "{passes:?}"
    );
    // The inclusion is over the solve's arrays, which hold every observation
    // here, and its maps name the reconstruction's rows and images.
    assert_eq!(
        passes.observations,
        (0..source.point_set.tracks.len()).collect::<Vec<_>>()
    );
    assert_eq!(passes.images, (0..IMAGES).collect::<Vec<_>>());
    assert_eq!(
        passes.inclusion.observations[row],
        ObservationInclusion::Mismatch
    );
    // The consensus start's and each pass's lists are in the reconstruction's
    // indexes too: the start sets the sighting aside before the first solve.
    let start = passes.consensus_start.as_ref().expect("on by default");
    assert_eq!(start.set_aside, [row]);
    assert!(passes.passes.iter().all(|pass| pass.set_aside.is_empty()));
    // The set-aside sighting stays in the point's track.
    assert_eq!(out.point_set.tracks.len(), source.point_set.tracks.len());
    let trimmed = BundleAdjustOptions {
        schedule: Some(DEFAULT_SCHEDULE.to_vec()),
        ..BundleAdjustOptions::default()
    };
    let (by_schedule, _) = bundle_adjust(&source, &trimmed, &Progress::none()).expect("well posed");
    // Point 7's distance from the truth after a similarity fitted to every
    // point: the fixture's pixels carry no noise, so any two answers that
    // fit them differ only in the gauge, which a start the consensus start
    // places again moves.
    let error = |set: &SfmrReconstruction| {
        let coords = |s: &SfmrReconstruction| -> Vec<Vector3<f64>> {
            s.point_set
                .points
                .iter()
                .map(|p| p.position.coords)
                .collect()
        };
        similarity_residuals(&coords(set), &coords(&truth)).0[7]
    };
    assert!(
        error(&out) < 2.0 * error(&by_schedule) + 1e-6,
        "point 7 is {} from the truth under the passes and {} under the schedule",
        error(&out),
        error(&by_schedule)
    );
}

#[test]
fn a_point_the_passes_leave_set_aside_is_deleted_and_listed() {
    // Every sighting of point 7 scattered far from where any one place would
    // put it: the track test sets the point aside, re-triangulation finds no
    // place that fits two of its sightings, and the point is deleted and
    // listed.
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
    let passes = report.passes.as_ref().expect("the default runs the passes");
    assert_eq!(passes.points_set_aside, [7], "{passes:?}");
    assert_eq!(report.points_deleted, 1);
    assert_eq!(out.point_set.points.len(), POINTS - 1);
}

#[test]
fn a_recorded_run_in_passes_names_its_passes() {
    let source = perturbed();
    let collector = Collector::recording();
    let sink = |event: Event<'_>| collector.push(event);
    let (_, report) = bundle_adjust(
        &source,
        &BundleAdjustOptions::default(),
        &Progress::to(&sink),
    )
    .expect("well posed");
    let passes = report.passes.expect("the default runs the passes");
    // One "pass" phase per pass under the solve, each with its round.
    let entered = collector.entered();
    assert_eq!(
        entered.iter().filter(|(name, _)| name == "pass").count(),
        passes.passes.len()
    );
    assert!(entered
        .iter()
        .filter(|(name, _)| name == "pass")
        .all(|(_, depth)| *depth == 1));
    assert!(entered.contains(&("round".to_string(), 2)), "{entered:?}");
    // How they ended, said once at the top beside the size of the problem.
    let said = collector.messages();
    assert!(
        said.iter().any(|(_, depth, text)| *depth == 0
            && text.starts_with(&format!(
                "the passes ended settled after {} passes at a noise level of ",
                passes.passes.len()
            ))
            && text.ends_with(
                "; 0 observations and 0 points set aside, 0 images stuck, 0 unconstrained"
            )),
        "{said:?}"
    );
    assert_eq!(passes.end, PassesEnd::Settled);
}

#[test]
fn a_setting_of_the_passes_out_of_range_is_refused_before_anything_runs() {
    let mut options = BundleAdjustOptions::default();
    options.passes.max_passes = 0;
    let error = bundle_adjust(&perturbed(), &options, &Progress::none())
        .err()
        .expect("refused");
    assert!(matches!(error, BundleAdjustError::Passes(_)), "{error:?}");
    assert_eq!(
        error.to_string(),
        "the passes' settings: max_passes is 0; it must be at least 1"
    );
}

#[test]
fn a_solve_that_exits_degenerate_is_refused_rather_than_emptying_the_value() {
    let mut source = perturbed();
    // Nothing agrees with anything: every observation is trimmed, the round
    // exits under `min_obs`, and the state passes through with every residual
    // infinite.
    let Some(keypoints_xy) = source.point_set.keypoints_xy.as_mut() else {
        panic!("the fixture is embedded_patches");
    };
    for row in 0..keypoints_xy.nrows() {
        keypoints_xy[[row, 0]] = (row % 600) as f32;
        keypoints_xy[[row, 1]] = ((row * 7) % 440) as f32;
    }

    let schedule = BundleAdjustOptions {
        schedule: Some(DEFAULT_SCHEDULE.to_vec()),
        ..BundleAdjustOptions::default()
    };
    let error = bundle_adjust(&source, &schedule, &Progress::none())
        .err()
        .expect("nothing survives the trim");
    assert!(
        matches!(error, BundleAdjustError::Degenerate { .. }),
        "{error:?}"
    );

    // Under the passes, a first solve given fewer observations than its floor
    // exits degenerate the same way, and is refused the same way.
    let source = perturbed();
    let mut options = BundleAdjustOptions::default();
    options.passes.min_obs = source.point_set.tracks.len() + 1;
    let error = bundle_adjust(&source, &options, &Progress::none())
        .err()
        .expect("the first solve has too few observations");
    assert_eq!(
        error,
        BundleAdjustError::Degenerate {
            observations: source.point_set.tracks.len(),
            min_obs: source.point_set.tracks.len() + 1,
        }
    );
}

#[test]
fn a_constraint_the_adjustment_cannot_honour_is_refused() {
    let mut source = perturbed();
    let mut columns = PointConstraintColumns::all_free(source.point_set.points.len());
    // Ranged at a finite distance from nowhere: the gauge is free, so a distance
    // from the world frame constrains nothing.
    columns.point_constraints[2] = sfmtool_sfmr_format::POINT_CONSTRAINT_RANGED;
    columns.constraint_distances[2] = 4.0;
    source.point_set.point_constraints = Some(columns);

    let error = bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
        .err()
        .expect("that constraint names no reference");
    assert!(
        matches!(error, BundleAdjustError::Constraints(_)),
        "{error:?}"
    );
}

// -- What the call reports ---------------------------------------------------

/// An owned mirror of [`Event`], because an `Event<'a>` borrows its text only
/// for the duration of the sink call.
#[derive(Debug, Clone, PartialEq)]
enum Owned {
    Enter(String, u8),
    Leave(String, u8, Option<String>),
    Message(Level, u8, String),
    Count(u64, Option<u64>, String),
    Fraction(f32),
    Value(String, f64),
}

/// Somewhere for the events to land, with the cancel flag beside them so that
/// the sink can set it as it reads. That is how an operation is really
/// cancelled (something watching what it says decides it has seen enough), and
/// it stops a test mid-run with no timer in it.
#[derive(Default)]
struct Collector {
    events: Mutex<Vec<Owned>>,
    cancel: AtomicBool,
    /// Set the flag the first time a round is counted.
    stop_after_a_round: bool,
}

impl Collector {
    fn recording() -> Self {
        Self::default()
    }

    fn cancelling() -> Self {
        Self {
            stop_after_a_round: true,
            ..Self::default()
        }
    }

    fn push(&self, event: Event<'_>) {
        let owned = match event {
            Event::Enter { phase, depth } => Owned::Enter(phase.to_string(), depth),
            Event::Leave {
                phase, depth, note, ..
            } => Owned::Leave(phase.to_string(), depth, note.map(str::to_string)),
            Event::Message { level, depth, text } => Owned::Message(level, depth, text.to_string()),
            Event::Count { done, total, unit } => {
                if self.stop_after_a_round && unit == "round" {
                    self.cancel.store(true, Ordering::Relaxed);
                }
                Owned::Count(done, total, unit.to_string())
            }
            Event::Fraction { of_whole } => Owned::Fraction(of_whole),
            Event::Value { name, value } => Owned::Value(name.to_string(), value),
            // The adjustment sets no status, and a status is live state a
            // finished entry would not keep anyway.
            Event::Status { .. } => return,
        };
        self.events.lock().unwrap().push(owned);
    }

    fn events(&self) -> Vec<Owned> {
        self.events.lock().unwrap().clone()
    }

    /// `(name, depth)` of every phase opened.
    fn entered(&self) -> Vec<(String, u8)> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Owned::Enter(name, depth) => Some((name, depth)),
                _ => None,
            })
            .collect()
    }

    /// `(name, depth, note)` of every phase closed.
    fn left(&self) -> Vec<(String, u8, Option<String>)> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Owned::Leave(name, depth, note) => Some((name, depth, note)),
                _ => None,
            })
            .collect()
    }

    /// Every phase boundary at `depth`, `Enter` and `Leave` told apart by the
    /// leading character.
    fn boundaries_at(&self, depth: u8) -> Vec<String> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Owned::Enter(name, d) if d == depth => Some(format!(">{name}")),
                Owned::Leave(name, d, _) if d == depth => Some(format!("<{name}")),
                _ => None,
            })
            .collect()
    }

    fn messages(&self) -> Vec<(Level, u8, String)> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Owned::Message(level, depth, text) => Some((level, depth, text)),
                _ => None,
            })
            .collect()
    }

    fn fractions(&self) -> Vec<f32> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Owned::Fraction(f) => Some(f),
                _ => None,
            })
            .collect()
    }

    fn counts(&self, unit: &str) -> Vec<(u64, Option<u64>)> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Owned::Count(done, total, u) if u == unit => Some((done, total)),
                _ => None,
            })
            .collect()
    }
}

/// Every number the adjustment writes into the value, as bit patterns: the
/// poses, the camera, the points and the patch frames. Bits rather than a
/// tolerance, because the question is whether reporting moved anything at all.
fn value_bits(recon: &SfmrReconstruction) -> Vec<u64> {
    let mut bits = Vec::new();
    for image in &recon.image_set.images {
        bits.extend(image.quaternion_wxyz.coords.iter().map(|c| c.to_bits()));
        bits.extend(image.translation_xyz.iter().map(|c| c.to_bits()));
    }
    for camera in &recon.image_set.cameras {
        let (fx, fy) = camera.focal_lengths();
        bits.push(fx.to_bits());
        bits.push(fy.to_bits());
    }
    for point in &recon.point_set.points {
        bits.extend(point.position.coords.iter().map(|c| c.to_bits()));
        bits.push(point.w.to_bits());
        bits.push(u64::from(point.rms_reprojection_error.to_bits()));
    }
    for column in [
        &recon.point_set.patch_u_halfvec_xyz,
        &recon.point_set.patch_v_halfvec_xyz,
    ] {
        if let Some(array) = column.as_ref() {
            bits.extend(array.iter().map(|v| u64::from(v.to_bits())));
        }
    }
    bits
}

/// The same for the report.
fn report_bits(report: &BundleAdjustReport) -> Vec<u64> {
    let mut bits = vec![
        report.images as u64,
        report.points as u64,
        report.observations as u64,
        report.points_deleted as u64,
        report.median_residual_before.to_bits(),
        report.median_residual_after.to_bits(),
    ];
    for camera in &report.cameras {
        bits.extend([
            camera.camera as u64,
            camera.images as u64,
            camera.focal_before.to_bits(),
            camera.focal_after.to_bits(),
            u64::from(camera.focal_released),
            u64::from(camera.principal_point_released),
            camera.principal_point_after[0].to_bits(),
            camera.principal_point_after[1].to_bits(),
        ]);
    }
    bits
}

fn same_bits(a: &[u64], b: &[u64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: different lengths");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x, y, "{what} {i}: {x:016x} against {y:016x}");
    }
}

/// The defaults with the focal released, so the shared camera is part of the
/// answer the parity test compares.
fn released() -> BundleAdjustOptions {
    BundleAdjustOptions::uniform(1, CameraRelease::FOCAL)
}

#[test]
fn reporting_moves_not_one_bit_of_the_answer() {
    let source = perturbed();
    let (quiet, quiet_report) =
        bundle_adjust(&source, &released(), &Progress::none()).expect("well posed");

    let collector = Collector::recording();
    let sink = |event: Event<'_>| collector.push(event);
    // Detail on as well, so every phase this call can open is open while the
    // arithmetic runs.
    let progress = Progress::to(&sink).detailed(true);
    let (loud, loud_report) = bundle_adjust(&source, &released(), &progress).expect("well posed");

    assert!(
        !collector.events().is_empty(),
        "the recorded run reported nothing, so it proves nothing"
    );
    same_bits(&value_bits(&quiet), &value_bits(&loud), "value");
    same_bits(
        &report_bits(&quiet_report),
        &report_bits(&loud_report),
        "report",
    );
}

#[test]
fn a_recorded_run_names_its_stages() {
    // Under the default schedule, whose rounds and trims the solve names.
    let source = perturbed();
    let collector = Collector::recording();
    let sink = |event: Event<'_>| collector.push(event);

    bundle_adjust(
        &source,
        &BundleAdjustOptions {
            schedule: Some(DEFAULT_SCHEDULE.to_vec()),
            ..BundleAdjustOptions::default()
        },
        &Progress::to(&sink),
    )
    .expect("well posed");

    // The four stages of the call, opened and closed in order at the top.
    assert_eq!(
        collector.boundaries_at(0),
        [
            ">gather arrays",
            "<gather arrays",
            ">residuals before",
            "<residuals before",
            ">solve",
            "<solve",
            ">write back",
            "<write back",
        ]
    );

    // The kernel's rounds sit under the solve, one per schedule round.
    let rounds: Vec<_> = collector
        .left()
        .into_iter()
        .filter(|(name, ..)| *name == "round")
        .collect();
    assert_eq!(rounds.len(), DEFAULT_SCHEDULE.len());
    assert!(rounds.iter().all(|(_, depth, _)| *depth == 1), "{rounds:?}");

    // The schedule is the solve's, not any one round's: the rounds fold into a
    // single row for a reader, and a trim true only of whichever ran last would
    // be worse than no trim at all.
    let trims = format!(
        "{} rounds, trim {} px",
        DEFAULT_SCHEDULE.len(),
        DEFAULT_SCHEDULE
            .iter()
            .map(|stage| format!("{}", stage.trim_px))
            .collect::<Vec<_>>()
            .join("/")
    );

    // Detail is off, so the stages inside an LM iteration are not recorded.
    assert!(
        collector
            .entered()
            .iter()
            .all(|(name, _)| *name != "linearise"),
        "detail was off"
    );

    // The size of the problem is stated once, beside the stages rather than
    // inside one of them; the schedule under the solve that runs it and not
    // under the empty-schedule call that runs no round; and a median under
    // each of the two stages that measured one, so the pair reads as a before
    // and an after over the same population. The solve also says what its
    // storage decision did, after its rounds and before the after median.
    let obs = source.point_set.tracks.len();
    let said = collector.messages();
    assert_eq!(
        said.iter().map(|(_, depth, _)| *depth).collect::<Vec<_>>(),
        [0, 1, 1, 1, 1],
        "{said:?}"
    );
    assert_eq!(
        said[0].2,
        format!("{IMAGES} images, {POINTS} points, {obs} observations")
    );
    assert_eq!(said[2].2, trims);
    assert!(
        said[3].2.starts_with("free points decided at noise ")
            && said[3].2.ends_with(": 0 to finite, 0 to directions"),
        "{said:?}"
    );
    let median = |said: &str| {
        said.strip_prefix("median ")
            .and_then(|rest| rest.strip_suffix(&format!(" px over {obs} observations")))
            .unwrap_or_else(|| panic!("not a median line: {said:?}"))
            .parse::<f64>()
            .expect("a median in px")
    };
    let (before, after) = (median(&said[1].2), median(&said[4].2));
    assert!(
        before > after,
        "the adjustment reported no improvement: {before} then {after}"
    );
}

#[test]
fn detail_adds_the_stages_inside_an_iteration() {
    let source = perturbed();
    let collector = Collector::recording();
    let sink = |event: Event<'_>| collector.push(event);

    bundle_adjust(
        &source,
        &BundleAdjustOptions::default(),
        &Progress::to(&sink).detailed(true),
    )
    .expect("well posed");

    // Under a round, which is under a pass, which is under the solve.
    for name in ["linearise", "normal equations", "damping ladder"] {
        assert!(
            collector.entered().contains(&(name.to_string(), 3)),
            "no {name} at depth 3"
        );
    }
    // Every iteration is counted against the budget it was given.
    let iterations = collector.counts("iteration");
    assert!(!iterations.is_empty());
    assert!(iterations
        .iter()
        .all(|&(done, total)| total == Some(DEFAULT_MAX_ITERS as u64)
            && done < DEFAULT_MAX_ITERS as u64));
}

#[test]
fn the_fraction_only_ever_moves_forward() {
    let source = perturbed();
    let collector = Collector::recording();
    let sink = |event: Event<'_>| collector.push(event);

    bundle_adjust(
        &source,
        &BundleAdjustOptions::default(),
        &Progress::to(&sink),
    )
    .expect("well posed");

    let fractions = collector.fractions();
    assert!(!fractions.is_empty(), "nothing moved the bar");
    for pair in fractions.windows(2) {
        assert!(pair[1] >= pair[0], "{} then {}", pair[0], pair[1]);
    }
    assert!(
        fractions.iter().all(|f| (0.0..=1.0).contains(f)),
        "{fractions:?}"
    );
    // The solve owns the middle of the range, so the last thing reported is
    // its last round ending: inside the range rather than at the end of it.
    let last = *fractions.last().expect("not empty");
    assert!((0.9..=1.0).contains(&last), "{last}");
}

#[test]
fn a_cancelled_adjustment_refuses_and_writes_nothing() {
    let source = perturbed();
    let poses: Vec<Vector3<f64>> = source
        .image_set
        .images
        .iter()
        .map(|i| i.translation_xyz)
        .collect();
    let positions: Vec<Point3<f64>> = source.point_set.points.iter().map(|p| p.position).collect();

    let collector = Collector::cancelling();
    let sink = |event: Event<'_>| collector.push(event);
    let progress = Progress::to(&sink).cancelled_by(&collector.cancel);

    let error = bundle_adjust(&source, &BundleAdjustOptions::default(), &progress)
        .err()
        .expect("the sink stopped it");
    assert_eq!(error, BundleAdjustError::Cancelled);

    // It stopped where it was told to: the first round finished, the second
    // never opened, and nothing was written back.
    let rounds = collector
        .entered()
        .iter()
        .filter(|(name, _)| *name == "round")
        .count();
    assert_eq!(rounds, 1);
    assert!(
        collector
            .entered()
            .iter()
            .all(|(name, _)| *name != "write back"),
        "a cancelled adjustment wrote something back"
    );

    for (image, translation) in source.image_set.images.iter().zip(&poses) {
        assert_eq!(image.translation_xyz, *translation);
    }
    for (point, position) in source.point_set.points.iter().zip(&positions) {
        assert_eq!(point.position, *position);
    }
}

#[test]
fn a_silent_run_reaches_no_sink_it_was_not_handed() {
    let source = perturbed();
    let collector = Collector::recording();
    let sink = |event: Event<'_>| collector.push(event);
    // Built, and deliberately not passed: `Progress::none()` carries no sink,
    // and nothing in the call reaches one by any other route.
    let _elsewhere = Progress::to(&sink);

    bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none()).expect("well posed");

    assert!(collector.events().is_empty(), "{:?}", collector.events());
}

/// A fisheye lens with a live spline over the fixture's narrow field: at the
/// cloud's edge, about 14° off the axis, the spline moves a ray by a few
/// pixels.
fn spline_fisheye(bspline: Vec<f64>) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SfmtoolFisheye {
            focal_length: FOCAL,
            principal_point_x: IMG_W as f64 / 2.0,
            principal_point_y: IMG_H as f64 / 2.0,
            bspline_theta_max: 0.3,
            bspline,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

/// A `SIMPLE_RADIAL_FISHEYE` lens: at the cloud's edge `k1 = 0.2` moves a ray
/// by about two pixels.
fn radial_fisheye(k1: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadialFisheye {
            focal_length: FOCAL,
            principal_point_x: IMG_W as f64 / 2.0,
            principal_point_y: IMG_H as f64 / 2.0,
            radial_distortion_k1: k1,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

fn k1_of(camera: &CameraIntrinsics) -> f64 {
    match camera.model {
        CameraModel::SimpleRadialFisheye {
            radial_distortion_k1,
            ..
        } => radial_distortion_k1,
        _ => panic!("not a SIMPLE_RADIAL_FISHEYE: {camera:?}"),
    }
}

/// The focal and the distortion released together, on the one camera.
fn distortion_released() -> BundleAdjustOptions {
    BundleAdjustOptions::uniform(1, CameraRelease::FOCAL_AND_DISTORTION)
}

/// The options releasing `releases`, one per camera.
fn releasing(releases: &[CameraRelease]) -> BundleAdjustOptions {
    BundleAdjustOptions {
        releases: releases.to_vec(),
        ..BundleAdjustOptions::default()
    }
}

#[test]
fn a_released_spline_moves_toward_the_lens() {
    let planted = vec![-0.002, -0.006, -0.012, -0.02];
    let truth = truth_through(vec![spline_fisheye(planted.clone())], |_| 0);
    let mut source = perturb(truth.clone());
    // The same lens with its spline flattened: the focal and the spline have to
    // move together for the residuals to come down.
    source.image_set.cameras[0] = spline_fisheye(vec![0.0; planted.len()]);

    let (out, report) =
        bundle_adjust(&source, &distortion_released(), &Progress::none()).expect("well posed");

    let camera = &report.cameras[0];
    assert!(camera.focal_released && camera.distortion_released);
    assert!(
        report.median_residual_after < 0.1 * report.median_residual_before,
        "{report:?}"
    );
    let Some((solved, _, _)) = out.image_set.cameras[0].model.radial_spline() else {
        panic!("the camera is still a spline model");
    };
    // The coefficient the observations reach most moved most of the way to the
    // planted one.
    assert!(solved[1] < -0.003, "{solved:?}");
}

#[test]
fn a_released_k1_moves_toward_the_lens() {
    let truth = truth_through(vec![radial_fisheye(0.2)], |_| 0);
    let mut source = perturb(truth);
    source.image_set.cameras[0] = radial_fisheye(0.0);

    let (out, report) =
        bundle_adjust(&source, &distortion_released(), &Progress::none()).expect("well posed");

    let camera = &report.cameras[0];
    assert!(camera.focal_released && camera.distortion_released);
    assert!(
        report.median_residual_after < 0.1 * report.median_residual_before,
        "{report:?}"
    );
    let k1 = k1_of(&out.image_set.cameras[0]);
    assert!(k1 > 0.1, "k1 {k1}");
}

#[test]
fn a_mixed_solve_releases_each_camera_its_own_distortion() {
    // A spline camera, a k1 camera and a pinhole in one solve: the spline is
    // freed on the first and k1 on the second, and the third, whose model has
    // no distortion to release, releases its focal alone.
    let planted = vec![-0.002, -0.006, -0.012, -0.02];
    let truth = truth_through(
        vec![
            spline_fisheye(planted.clone()),
            radial_fisheye(0.2),
            pinhole(),
        ],
        |i| (i % 3) as u32,
    );
    let mut source = perturb(truth);
    source.image_set.cameras[0] = spline_fisheye(vec![0.0; planted.len()]);
    source.image_set.cameras[1] = radial_fisheye(0.0);
    let options = releasing(&[
        CameraRelease::FOCAL_AND_DISTORTION,
        CameraRelease::FOCAL_AND_DISTORTION,
        CameraRelease::FOCAL,
    ]);

    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");

    let released: Vec<bool> = report
        .cameras
        .iter()
        .map(|c| c.distortion_released)
        .collect();
    assert_eq!(released, vec![true, true, false]);
    assert!(
        report.median_residual_after < 0.2 * report.median_residual_before,
        "{report:?}"
    );
    let Some((solved, _, _)) = out.image_set.cameras[0].model.radial_spline() else {
        panic!("camera 0 is still a spline model");
    };
    assert!(solved.iter().any(|&c| c != 0.0), "{solved:?}");
    assert!(k1_of(&out.image_set.cameras[1]) > 0.05);
    assert!(matches!(
        out.image_set.cameras[2].model,
        CameraModel::SimplePinhole { .. }
    ));
}

#[test]
fn a_distortion_release_without_the_focal_is_refused() {
    for camera in [spline_fisheye(vec![0.0; 4]), radial_fisheye(0.0)] {
        let truth = truth_through(vec![pinhole(), camera], |i| (i % 2) as u32);
        let options = releasing(&[
            CameraRelease::FOCAL,
            CameraRelease {
                distortion: true,
                ..CameraRelease::HELD
            },
        ]);
        let error = bundle_adjust(&truth, &options, &Progress::none()).err();
        assert_eq!(
            error,
            Some(BundleAdjustError::DistortionWithoutFocal { camera: 1 })
        );
        let sentence = error.unwrap().to_string();
        assert!(sentence.contains("camera 1"), "{sentence}");
        assert!(!sentence.contains('\n'), "{sentence:?}");
    }
}

#[test]
fn a_distortion_release_with_nothing_to_release_is_refused() {
    let error = bundle_adjust(&truth(), &distortion_released(), &Progress::none()).err();
    assert_eq!(
        error,
        Some(BundleAdjustError::DistortionNotReleasable {
            camera: 0,
            camera_model: "SIMPLE_PINHOLE",
        })
    );
    let sentence = error.unwrap().to_string();
    assert!(
        sentence.contains("camera 0, a SIMPLE_PINHOLE"),
        "{sentence}"
    );
    for model in [
        "SIMPLE_RADIAL_FISHEYE",
        "SFMTOOL_FISHEYE",
        "SFMTOOL_PINHOLE",
    ] {
        assert!(sentence.contains(model), "{sentence}");
    }
    assert!(!sentence.contains('\n'), "{sentence:?}");
    // An empty spline evaluates as the identity and has nothing to release.
    assert!(!distortion_is_releasable(&spline_fisheye(Vec::new())));
    assert!(distortion_is_releasable(&spline_fisheye(vec![0.0; 2])));
    assert!(distortion_is_releasable(&radial_fisheye(0.0)));
    assert!(!distortion_is_releasable(&pinhole()));
}

#[test]
fn a_camera_without_distortion_keeps_its_lens_beside_one_that_releases() {
    let truth = truth_through(vec![spline_fisheye(vec![0.0; 4]), pinhole()], |i| {
        (i % 2) as u32
    });
    let source = perturb(truth);
    let options = releasing(&[CameraRelease::FOCAL_AND_DISTORTION, CameraRelease::HELD]);
    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");
    assert!(report.cameras[0].focal_released && report.cameras[0].distortion_released);
    assert!(!report.cameras[1].focal_released && !report.cameras[1].distortion_released);
    assert_eq!(out.image_set.cameras[1], pinhole());
}

/// An `OPENCV_FISHEYE` lens, whose four coefficients act on a normalized
/// coordinate: the adjustment can release neither its focal nor its
/// distortion. Mild enough to be invertible over the fixture's field.
fn opencv_fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::OpenCVFisheye {
            focal_length_x: 610.0,
            focal_length_y: 612.0,
            principal_point_x: IMG_W as f64 / 2.0 + 3.0,
            principal_point_y: IMG_H as f64 / 2.0 - 2.0,
            radial_distortion_k1: 0.01,
            radial_distortion_k2: -0.002,
            radial_distortion_k3: 0.0,
            radial_distortion_k4: 0.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

#[test]
fn a_rig_releases_its_spline_camera_and_holds_its_opencv_fisheye() {
    let planted = vec![-0.002, -0.006, -0.012, -0.02];
    let truth = truth_through(
        vec![opencv_fisheye(), spline_fisheye(planted.clone())],
        |i| (i % 2) as u32,
    );
    let mut source = perturb(truth);
    source.image_set.cameras[1] = spline_fisheye(vec![0.0; planted.len()]);
    let options = releasing(&[CameraRelease::HELD, CameraRelease::FOCAL_AND_DISTORTION]);

    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");

    assert_eq!(out.image_set.cameras[0], opencv_fisheye());
    let held = &report.cameras[0];
    assert_eq!(
        (held.camera, held.focal_released, held.distortion_released),
        (0, false, false)
    );
    assert_eq!(held.focal_before, held.focal_after);
    let released = &report.cameras[1];
    assert_eq!(
        (
            released.camera,
            released.focal_released,
            released.distortion_released
        ),
        (1, true, true)
    );
    let Some((solved, _, _)) = out.image_set.cameras[1].model.radial_spline() else {
        panic!("camera 1 is still a spline model");
    };
    assert!(solved.iter().any(|&c| c != 0.0), "{solved:?}");
    assert!(
        report.median_residual_after < 0.2 * report.median_residual_before,
        "{report:?}"
    );

    // Releasing the OPENCV_FISHEYE too is refused, naming it.
    for (release, expected) in [
        (
            CameraRelease::FOCAL,
            BundleAdjustError::FocalNotReleasable {
                camera: 0,
                camera_model: "OPENCV_FISHEYE",
            },
        ),
        (
            CameraRelease::FOCAL_AND_DISTORTION,
            BundleAdjustError::FocalNotReleasable {
                camera: 0,
                camera_model: "OPENCV_FISHEYE",
            },
        ),
    ] {
        let options = releasing(&[release, CameraRelease::FOCAL_AND_DISTORTION]);
        let error = bundle_adjust(&source, &options, &Progress::none()).err();
        assert_eq!(error, Some(expected));
        assert!(error
            .unwrap()
            .to_string()
            .contains("camera 0, a OPENCV_FISHEYE"));
    }
}

#[test]
fn a_distortion_release_on_a_camera_without_any_names_the_camera() {
    // The spline camera is released; the pinhole beside it has a focal to
    // release and no distortion.
    let truth = truth_through(vec![spline_fisheye(vec![0.0; 4]), pinhole()], |i| {
        (i % 2) as u32
    });
    let options = releasing(&[
        CameraRelease::FOCAL_AND_DISTORTION,
        CameraRelease::FOCAL_AND_DISTORTION,
    ]);
    let error = bundle_adjust(&truth, &options, &Progress::none()).err();
    assert_eq!(
        error,
        Some(BundleAdjustError::DistortionNotReleasable {
            camera: 1,
            camera_model: "SIMPLE_PINHOLE",
        })
    );
    assert!(error
        .unwrap()
        .to_string()
        .starts_with("camera 1, a SIMPLE_PINHOLE"));
}

#[test]
fn every_camera_held_still_refines_the_poses_and_the_points() {
    let truth = two_camera_truth();
    let source = perturb(truth.clone());
    let (by_default, default_report) =
        bundle_adjust(&source, &BundleAdjustOptions::default(), &Progress::none())
            .expect("well posed");
    let (held, held_report) = bundle_adjust(
        &source,
        &BundleAdjustOptions::uniform(2, CameraRelease::HELD),
        &Progress::none(),
    )
    .expect("well posed");

    // An empty list and an explicit all-held list are the same solve.
    same_bits(
        &value_bits(&by_default),
        &value_bits(&held),
        "empty against held",
    );
    assert_eq!(default_report, held_report);
    assert!(held_report.median_residual_after < 0.2 * held_report.median_residual_before);
    for camera in &held_report.cameras {
        assert!(!camera.focal_released && !camera.distortion_released);
        assert_eq!(camera.focal_before, camera.focal_after);
    }
    assert_eq!(held.image_set.cameras, source.image_set.cameras);
}

#[test]
fn a_release_list_of_the_wrong_length_is_refused() {
    let source = perturb(two_camera_truth());
    for n in [1, 3] {
        let options = BundleAdjustOptions::uniform(n, CameraRelease::HELD);
        let error = bundle_adjust(&source, &options, &Progress::none()).err();
        assert_eq!(
            error,
            Some(BundleAdjustError::ReleaseCount {
                releases: n,
                cameras: 2,
            })
        );
    }
}

// ── The principal-point release ─────────────────────────────────────────────

/// How far a camera's principal point stands from `target`, in pixels.
fn pp_error(camera: &CameraIntrinsics, target: (f64, f64)) -> f64 {
    let (cx, cy) = camera.principal_point();
    (cx - target.0).hypot(cy - target.1)
}

/// The principal point alone.
const PRINCIPAL_POINT: CameraRelease = CameraRelease {
    principal_point: true,
    ..CameraRelease::HELD
};

#[test]
fn a_released_principal_point_is_written_back_and_reported() {
    let truth = truth();
    let mut source = perturbed();
    // A principal point 8 px right of and 4 px above the one the observations
    // were made through.
    let planted = (IMG_W as f64 / 2.0, IMG_H as f64 / 2.0);
    source.image_set.cameras[0] =
        source.image_set.cameras[0].with_principal_point(planted.0 + 8.0, planted.1 - 4.0);
    let start_error = pp_error(&source.image_set.cameras[0], planted);

    let options = BundleAdjustOptions::uniform(1, PRINCIPAL_POINT);
    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");

    let camera = &report.cameras[0];
    assert!(camera.principal_point_released);
    assert!(!camera.focal_released);
    assert_eq!(
        camera.principal_point_before,
        [planted.0 + 8.0, planted.1 - 4.0]
    );
    // Written back: the value's camera is the reported one.
    let (cx, cy) = out.image_set.cameras[0].principal_point();
    assert_eq!([cx, cy], camera.principal_point_after);
    // Moved toward the truth. The fixture's field is about 28 degrees across, in
    // which a shift of the principal point and a turn of every camera differ
    // only toward the edges, so it is not recovered exactly.
    let end_error = pp_error(&out.image_set.cameras[0], planted);
    assert!(
        end_error < 0.5 * start_error,
        "{start_error} px off before, {end_error} px after: {report:?}"
    );
    // Nothing else about the lens moved.
    assert_eq!(
        out.image_set.cameras[0],
        source.image_set.cameras[0].with_principal_point(cx, cy)
    );
    assert_eq!(
        truth.image_set.cameras[0].focal_lengths(),
        out.image_set.cameras[0].focal_lengths()
    );
}

#[test]
fn a_held_principal_point_comes_back_exactly() {
    let mut source = perturbed();
    source.image_set.cameras[0] = source.image_set.cameras[0].with_principal_point(328.0, 236.0);
    let options = BundleAdjustOptions::uniform(1, CameraRelease::FOCAL);
    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");
    let camera = &report.cameras[0];
    assert!(!camera.principal_point_released);
    assert_eq!(camera.principal_point_before, [328.0, 236.0]);
    assert_eq!(camera.principal_point_after, [328.0, 236.0]);
    assert_eq!(out.image_set.cameras[0].principal_point(), (328.0, 236.0));
}

#[test]
fn two_cameras_release_each_its_own_principal_point() {
    let truth = two_camera_truth();
    let mut source = perturb(truth.clone());
    let planted: Vec<(f64, f64)> = truth
        .image_set
        .cameras
        .iter()
        .map(CameraIntrinsics::principal_point)
        .collect();
    source.image_set.cameras[0] =
        source.image_set.cameras[0].with_principal_point(planted[0].0 + 6.0, planted[0].1);
    source.image_set.cameras[1] =
        source.image_set.cameras[1].with_principal_point(planted[1].0, planted[1].1 - 6.0);
    // Camera 0 releases its principal point alone, camera 1 with its focal.
    let options = releasing(&[
        PRINCIPAL_POINT,
        CameraRelease {
            focal: true,
            ..PRINCIPAL_POINT
        },
    ]);

    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");

    for (j, &target) in planted.iter().enumerate() {
        let camera = &report.cameras[j];
        assert!(camera.principal_point_released, "camera {j}");
        assert_eq!(
            out.image_set.cameras[j].principal_point(),
            (
                camera.principal_point_after[0],
                camera.principal_point_after[1]
            ),
            "camera {j}"
        );
        let end_error = pp_error(&out.image_set.cameras[j], target);
        assert!(
            end_error < 3.0,
            "camera {j}: {end_error} px off, {report:?}"
        );
    }
    // Each moved along its own planted axis.
    let [x0, _] = report.cameras[0].principal_point_after;
    let [_, y1] = report.cameras[1].principal_point_after;
    assert!(x0 < planted[0].0 + 6.0, "camera 0's cx did not move back");
    assert!(y1 > planted[1].1 - 6.0, "camera 1's cy did not move back");
    // Camera 0's focal is held.
    assert_eq!(
        out.image_set.cameras[0].focal_lengths(),
        source.image_set.cameras[0].focal_lengths()
    );
}

#[test]
fn held_image_adjustments_are_honoured_and_kept() {
    // Every image carries its own intrinsic adjustment and its keypoints are
    // the truth's projections through it. The solve releases the shared focal
    // from 6 % off and holds the adjustments: it reads every observation
    // through its image's intrinsics, so it comes back to the truth with no
    // residual left, and every adjustment comes back as it went in. With the
    // adjustments dropped from the same pixels, the solve cannot fit them.
    use crate::reconstruction::data::adjusted_fixture::{adjust_and_reproject, varied_adjustment};
    let mut source = truth();
    adjust_and_reproject(&mut source, varied_adjustment);
    let mut source = perturb(source);
    source.image_set.cameras[0] = source.image_set.cameras[0].with_focal(FOCAL * 1.06);
    let options = BundleAdjustOptions::uniform(1, CameraRelease::FOCAL);

    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");
    assert!(
        report.median_residual_after < 1e-3,
        "median {} px",
        report.median_residual_after
    );
    let camera = &report.cameras[0];
    assert!(
        (camera.focal_after - FOCAL).abs() < 0.02 * FOCAL,
        "{report:?}"
    );
    for (a, b) in out.image_set.images.iter().zip(&source.image_set.images) {
        assert_eq!(a.intrinsic_adjustment, b.intrinsic_adjustment);
    }

    let mut dropped = source.clone();
    for image in &mut dropped.image_set.images {
        image.intrinsic_adjustment = Default::default();
    }
    let (_, report) = bundle_adjust(&dropped, &options, &Progress::none()).expect("well posed");
    assert!(
        report.median_residual_after > 0.05,
        "median {} px with the adjustments dropped",
        report.median_residual_after
    );
}

// ── The per-image release ───────────────────────────────────────────────────

/// Each image's focal scale and principal point released.
const PER_IMAGE: CameraRelease = CameraRelease {
    image_focal: true,
    image_principal_point: true,
    ..CameraRelease::HELD
};

/// The truth with every image's keypoints made through its own adjustment,
/// handed to the solve with every adjustment zero and every pose and point
/// perturbed, and image 5 unposed with an adjustment of its own.
fn per_image_source() -> SfmrReconstruction {
    use crate::reconstruction::data::adjusted_fixture::{adjust_and_reproject, varied_adjustment};
    let mut source = truth();
    adjust_and_reproject(&mut source, varied_adjustment);
    let mut source = perturb(source);
    for image in &mut source.image_set.images {
        image.intrinsic_adjustment = Default::default();
    }
    source.image_set.images[5].translation_xyz = Vector3::new(f64::NAN, 0.0, 0.0);
    source.image_set.images[5].intrinsic_adjustment = IntrinsicAdjustment {
        focal: 0.02,
        principal_point: [-0.01, 0.005],
        radial_bspline: [0.0; 2],
        rolling_shutter: [0.0; 3],
    };
    source
}

#[test]
fn a_per_image_release_writes_each_image_back_and_reports_the_spread() {
    let source = per_image_source();
    let options = BundleAdjustOptions::uniform(1, PER_IMAGE);
    let (out, report) = bundle_adjust(&source, &options, &Progress::none()).expect("well posed");

    // The camera records both parameters as varying per image.
    assert_eq!(
        out.image_set.camera_per_image_adjustments(0),
        PerImageAdjustments {
            focal: true,
            principal_point: true,
            radial_bspline: false,
            rolling_shutter: false,
            rolling_shutter_scanlines: None,
        }
    );
    // Each posed image took a solved adjustment, and they average zero: the
    // focal as its log focal scale `ln(1 + s)`.
    let posed = &out.image_set.images[..5];
    assert!(posed.iter().all(|i| !i.intrinsic_adjustment.is_zero()));
    let mean = |k: usize| {
        posed
            .iter()
            .map(|i| match k {
                0 => i.intrinsic_adjustment.focal.ln_1p(),
                _ => i.intrinsic_adjustment.principal_point[k - 1],
            })
            .sum::<f64>()
            / 5.0
    };
    for k in 0..3 {
        assert!(mean(k).abs() < 1e-14, "mean adjustment {k}: {}", mean(k));
    }
    // The unposed image kept the intrinsics it had, while its camera moved.
    let before = source.image_set.image_intrinsics(5).into_owned();
    let after = out.image_set.image_intrinsics(5).into_owned();
    assert_ne!(out.image_set.cameras[0], source.image_set.cameras[0]);
    let (fb, fa) = (before.focal_lengths().0, after.focal_lengths().0);
    assert!((fa / fb - 1.0).abs() < 1e-12, "focal {fb} → {fa}");
    let (pb, pa) = (before.principal_point(), after.principal_point());
    assert!((pa.0 - pb.0).abs() < 1e-9 && (pa.1 - pb.1).abs() < 1e-9);
    // The solve fits the pixels the images' own intrinsics made.
    assert!(
        report.median_residual_after < 0.5 * report.median_residual_before,
        "{report:?}"
    );

    let camera = &report.cameras[0];
    assert!(camera.image_focal_released && camera.image_principal_point_released);
    assert!(camera.focal_released && camera.principal_point_released);
    assert!(!camera.distortion_released);
    assert_eq!(
        [
            out.image_set.cameras[0].principal_point().0,
            out.image_set.cameras[0].principal_point().1
        ],
        camera.principal_point_after
    );
    assert_eq!(
        out.image_set.cameras[0].focal_lengths().0,
        camera.focal_after
    );
    let spread = camera
        .image_adjustments
        .as_ref()
        .expect("a per-image release");
    assert_eq!(spread.images, 5);
    assert!(spread.focal_mean.abs() < 1e-14);
    assert!(spread.principal_point_mean.iter().all(|m| m.abs() < 1e-9));
    assert!(spread.focal_std > 0.0);
    assert!(spread.principal_point_std.iter().all(|&s| s > 0.0));
    assert!(spread.prior_derived);
    assert!(spread.prior.focal.is_finite() && spread.prior.principal_point.is_finite());
    // The standard deviation is in pixels: the offsets' own in the short side.
    let xs: Vec<f64> = posed
        .iter()
        .map(|i| i.intrinsic_adjustment.principal_point[0])
        .collect();
    let sd = (xs.iter().map(|x| x * x).sum::<f64>() / 5.0).sqrt() * f64::from(IMG_H);
    assert!((spread.principal_point_std[0] - sd).abs() < 1e-9);
    // The focal's is of the log focal scale `ln(1 + s)`, the prior's units.
    let ts: Vec<f64> = posed
        .iter()
        .map(|i| i.intrinsic_adjustment.focal.ln_1p())
        .collect();
    let sd_t = (ts.iter().map(|t| t * t).sum::<f64>() / 5.0).sqrt();
    assert!((spread.focal_std - sd_t).abs() < 1e-12);
}

#[test]
fn the_report_names_the_images_beyond_two_prior_widths() {
    // Under fixed widths a fifth of the adjustments the pixels were made
    // through, the images are reported beyond two widths, each at its own
    // distance from the mean; under wide ones none is.
    let source = per_image_source();
    let narrow = BundleAdjustOptions {
        image_prior: ImagePriorOptions {
            fixed: Some(ImagePriorWidths {
                focal: 0.002,
                principal_point: 0.002,
                radial_bspline: 0.002,
                rolling_shutter: 0.002,
            }),
            ..ImagePriorOptions::default()
        },
        ..BundleAdjustOptions::uniform(1, PER_IMAGE)
    };
    let wide = BundleAdjustOptions {
        image_prior: ImagePriorOptions {
            fixed: Some(ImagePriorWidths {
                focal: 1.0,
                principal_point: 1.0,
                radial_bspline: 1.0,
                rolling_shutter: 1.0,
            }),
            ..ImagePriorOptions::default()
        },
        ..BundleAdjustOptions::uniform(1, PER_IMAGE)
    };
    let (out, report) = bundle_adjust(&source, &narrow, &Progress::none()).expect("well posed");
    let spread = report.cameras[0].image_adjustments.clone().unwrap();
    assert!(!spread.prior_derived);
    assert_eq!(spread.prior.focal, 0.002);
    for near in &spread.near_prior {
        assert!(near.widths > 2.0);
        assert!(near.image < 5, "the unposed image is not reported");
        let a = out.image_set.images[near.image].intrinsic_adjustment;
        let want = match near.parameter {
            ImageAdjustmentParameter::Focal => a.focal.ln_1p().abs() / 0.002,
            ImageAdjustmentParameter::PrincipalPoint => {
                a.principal_point[0].hypot(a.principal_point[1]) / 0.002
            }
            other => panic!("{other:?} was not released"),
        };
        assert!((near.widths / want - 1.0).abs() < 1e-6);
    }
    assert!(!spread.near_prior.is_empty());
    let (_, report) = bundle_adjust(&source, &wide, &Progress::none()).expect("well posed");
    assert!(report.cameras[0]
        .image_adjustments
        .as_ref()
        .unwrap()
        .near_prior
        .is_empty());
}

#[test]
fn a_per_image_principal_point_alone_keeps_the_focal_and_its_flags() {
    let source = per_image_source();
    let release = CameraRelease {
        image_principal_point: true,
        ..CameraRelease::HELD
    };
    let (out, report) = bundle_adjust(
        &source,
        &BundleAdjustOptions::uniform(1, release),
        &Progress::none(),
    )
    .expect("well posed");
    assert_eq!(
        out.image_set.camera_per_image_adjustments(0),
        PerImageAdjustments {
            focal: false,
            principal_point: true,
            radial_bspline: false,
            rolling_shutter: false,
            rolling_shutter_scanlines: None,
        }
    );
    assert_eq!(
        out.image_set.cameras[0].focal_lengths(),
        source.image_set.cameras[0].focal_lengths()
    );
    for (a, b) in out.image_set.images.iter().zip(&source.image_set.images) {
        assert_eq!(a.intrinsic_adjustment.focal, b.intrinsic_adjustment.focal);
    }
    let camera = &report.cameras[0];
    assert!(!camera.focal_released && camera.principal_point_released);
    let spread = camera.image_adjustments.as_ref().unwrap();
    assert!(spread.prior.focal.is_nan() && spread.spread.focal.is_nan());
}

#[test]
fn an_image_focal_release_on_a_model_that_cannot_take_one_is_refused() {
    let truth = truth_through(vec![pinhole(), opencv_fisheye()], |i| (i % 2) as u32);
    let options = releasing(&[
        CameraRelease::HELD,
        CameraRelease {
            image_focal: true,
            ..CameraRelease::HELD
        },
    ]);
    let error = bundle_adjust(&truth, &options, &Progress::none()).err();
    assert_eq!(
        error,
        Some(BundleAdjustError::ImageFocalNotReleasable {
            camera: 1,
            camera_model: "OPENCV_FISHEYE",
        })
    );
    let message = error.unwrap().to_string();
    assert!(
        message.contains("camera 1") && message.contains("per image"),
        "{message}"
    );
}

#[test]
fn a_distortion_release_beside_a_per_image_focal_is_accepted() {
    let source = perturb(truth_through(vec![spline_fisheye(vec![0.0; 4])], |_| 0));
    let release = CameraRelease {
        distortion: true,
        image_focal: true,
        ..CameraRelease::HELD
    };
    let (_, report) = bundle_adjust(
        &source,
        &BundleAdjustOptions::uniform(1, release),
        &Progress::none(),
    )
    .expect("a per-image focal stands for the focal");
    assert!(report.cameras[0].distortion_released);
    assert!(report.cameras[0].focal_released);
}

#[test]
fn a_solve_with_no_per_image_release_reports_no_spread() {
    let (out, report) = bundle_adjust(
        &perturbed(),
        &BundleAdjustOptions::uniform(1, CameraRelease::FOCAL),
        &Progress::none(),
    )
    .expect("well posed");
    assert!(report.cameras[0].image_adjustments.is_none());
    assert!(out.image_set.per_image_adjustments.is_empty());
}

/// A point the adjustment moved a long way has its patch resampled into its
/// new frame; a point it moved only slightly keeps its rows, as does a point
/// it leaves out of the solve, and every row keeps its place. A point the
/// solve holds still has its frame rescaled to the new camera cloud, so the
/// one left alone is a point seen only by an image with no pose.
#[test]
fn a_moved_point_has_its_patch_surface_resampled_and_a_still_one_keeps_it() {
    use crate::reconstruction::data::test_support::{
        assert_carried_in_place, default_rows, surface_rows, with_test_patch_surface,
    };
    use crate::reconstruction::PatchFrameEdit;
    let mut source = perturbed();
    source.image_set.images[5].translation_xyz = Vector3::new(f64::NAN, 0.0, 0.0);
    let keep_row: Vec<bool> = source
        .point_set
        .tracks
        .iter()
        .map(|t| t.point_index != 0 || t.image_index == 5)
        .collect();
    let (mut source, _) = source.select_rows(&keep_row, &[true; POINTS]);
    with_test_patch_surface(&mut source, 4);
    let options = BundleAdjustOptions::default();
    let (out, report) =
        bundle_adjust(&source, &options, &Progress::none()).expect("the fixture is well posed");
    assert_eq!(report.points_deleted, 0);
    // The fixture moved every point by up to 0.02 units, about a texel of
    // its patch, so every point the solve moves back is resampled.
    let counts =
        assert_carried_in_place(&source.point_set, &out.point_set, PatchFrameEdit::Compared);
    assert!(counts.unchanged == 1 && counts.resampled > 0, "{counts:?}");
    assert_eq!(counts.kept + counts.made_unmeasured, 0, "{counts:?}");

    // From the adjusted value with one point pushed off by about half a
    // texel, a second adjustment moves the rest only slightly.
    let mut again = out.clone();
    again.point_set.points[3].position += Vector3::new(0.01, -0.01, 0.005);
    let (next, _) =
        bundle_adjust(&again, &options, &Progress::none()).expect("the fixture is well posed");
    let counts =
        assert_carried_in_place(&again.point_set, &next.point_set, PatchFrameEdit::Compared);
    assert!(counts.unchanged == 1 && counts.kept > 0, "{counts:?}");
    assert_eq!(
        (counts.resampled, counts.made_unmeasured),
        (1, 0),
        "{counts:?}"
    );
    let rows = surface_rows(&next.point_set, 3);
    assert_ne!(
        rows,
        surface_rows(&again.point_set, 3),
        "point 3 was resampled"
    );
    assert_ne!(rows, default_rows(&next.point_set, 3), "and not unmeasured");
}
