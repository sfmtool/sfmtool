// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use nalgebra::Point3;

use super::*;
use crate::camera::CameraModel;
use crate::geometry::absolute_pose::{estimate_absolute_pose, AbsolutePoseOptions};
use crate::geometry::refine_absolute_pose;

fn camera() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// Deterministic pseudo-random in [-1, 1] from an index.
fn jitter(i: usize, salt: u64) -> f64 {
    let mut z = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z ^= z >> 27;
    ((z % 20001) as f64 / 10000.0) - 1.0
}

struct Scene {
    cam: CameraIntrinsics,
    rotation: UnitQuaternion<f64>,
    translation: Vector3<f64>,
    points: Vec<[f64; 3]>,
    uv: Vec<[f64; 2]>,
    /// Rows whose pixel is the exact projection; every fourth row is moved at
    /// least 60 px off it.
    inliers: Vec<usize>,
}

fn scene() -> Scene {
    let cam = camera();
    let rotation = UnitQuaternion::from_scaled_axis(Vector3::new(0.15, -0.1, 0.05));
    let translation = Vector3::new(0.3, -0.2, 0.4);
    let mut points = Vec::new();
    let mut uv = Vec::new();
    let mut inliers = Vec::new();
    for i in 0..80 {
        let x = [
            2.0 * jitter(i, 1),
            2.0 * jitter(i, 2),
            -5.0 + 2.0 * jitter(i, 3),
        ];
        let c = rotation * Vector3::from(x) + translation;
        let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z]).unwrap();
        let row = points.len();
        if row % 4 == 0 {
            uv.push([u + 60.0 + 30.0 * jitter(i, 7), v - 60.0]);
        } else {
            uv.push([u, v]);
            inliers.push(row);
        }
        points.push(x);
    }
    Scene {
        cam,
        rotation,
        translation,
        points,
        uv,
        inliers,
    }
}

/// The composition the function replaces, from the public estimator and
/// refiner: RANSAC at 4 px, then the trimmed refinement on `refine_rows`.
fn by_hand(
    s: &Scene,
    seed: u64,
    refine_on_consensus: bool,
) -> (UnitQuaternion<f64>, Vector3<f64>, f64, Vec<usize>) {
    let bearings: Vec<Vector3<f64>> = s
        .cam
        .pixel_to_ray_batch(&s.uv)
        .into_iter()
        .map(Vector3::from)
        .collect();
    let points: Vec<Point3<f64>> = s.points.iter().map(|x| Point3::from(*x)).collect();
    let (fx, fy) = s.cam.focal_lengths();
    let options = AbsolutePoseOptions {
        max_angular_error: (4.0 / (0.5 * (fx + fy))).atan(),
        seed,
        ..Default::default()
    };
    let est = estimate_absolute_pose(&bearings, &points, &options).unwrap();
    let rows: Vec<usize> = (0..s.uv.len()).filter(|&k| est.inliers[k]).collect();
    let refine_rows: Vec<usize> = if refine_on_consensus {
        rows.clone()
    } else {
        (0..s.uv.len()).collect()
    };
    let uv_c: Vec<[f64; 2]> = refine_rows.iter().map(|&k| s.uv[k]).collect();
    let world_c: Vec<[f64; 3]> = refine_rows.iter().map(|&k| s.points[k]).collect();
    let refined = refine_absolute_pose(
        &s.cam,
        &uv_c,
        &world_c,
        &est.rotation,
        &est.translation,
        5,
        0.6,
        3.0,
    );
    let n_in =
        s.uv.iter()
            .zip(&s.points)
            .filter(|(o, x)| {
                let c = refined.rotation * Vector3::from(**x) + refined.translation;
                s.cam
                    .ray_to_pixel([c.x, c.y, c.z])
                    .is_some_and(|(u, v)| (u - o[0]).hypot(v - o[1]) < 3.0)
            })
            .count();
    (
        refined.rotation,
        refined.translation,
        n_in as f64 / s.uv.len() as f64,
        rows,
    )
}

#[test]
fn recovers_the_pose_and_the_consensus_among_outliers() {
    let s = scene();
    let out = estimate_and_refine_absolute_pose(
        &s.cam,
        &s.uv,
        &s.points,
        &[],
        &EstimateAndRefineOptions::default(),
    )
    .unwrap()
    .unwrap();
    assert!(out.rotation.angle_to(&s.rotation) < 1e-6);
    assert!((out.translation - s.translation).norm() < 1e-6);
    assert_eq!(out.consensus.as_deref(), Some(&s.inliers[..]));
    assert_eq!(
        out.inlier_fraction,
        s.inliers.len() as f64 / s.uv.len() as f64
    );
}

#[test]
fn equals_the_estimator_and_refiner_composed_by_hand() {
    let s = scene();
    let mut poses = Vec::new();
    for refine_on_consensus in [true, false] {
        let seed = 7;
        let out = estimate_and_refine_absolute_pose(
            &s.cam,
            &s.uv,
            &s.points,
            &[],
            &EstimateAndRefineOptions {
                seed,
                refine_on_consensus,
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
        let (rotation, translation, inlier_fraction, rows) = by_hand(&s, seed, refine_on_consensus);
        assert_eq!(out.rotation, rotation);
        assert_eq!(out.translation, translation);
        assert_eq!(out.inlier_fraction, inlier_fraction);
        assert_eq!(out.consensus, Some(rows));
        poses.push(out.translation);
    }
    // The two settings refine on different rows, so they are two results.
    assert_ne!(poses[0], poses[1]);
}

#[test]
fn a_short_consensus_gives_no_pose_or_the_refined_initial_pose() {
    let s = scene();
    let options = EstimateAndRefineOptions {
        min_consensus: s.inliers.len() + 1,
        ..Default::default()
    };
    let none = estimate_and_refine_absolute_pose(&s.cam, &s.uv, &s.points, &[], &options).unwrap();
    assert!(none.is_none());
    // The same consensus is enough one lower.
    let at_floor = EstimateAndRefineOptions {
        min_consensus: s.inliers.len(),
        ..Default::default()
    };
    assert!(
        estimate_and_refine_absolute_pose(&s.cam, &s.uv, &s.points, &[], &at_floor)
            .unwrap()
            .is_some()
    );

    let init = (
        UnitQuaternion::from_scaled_axis(Vector3::new(0.2, -0.14, 0.08)),
        s.translation + Vector3::new(0.1, -0.08, 0.12),
    );
    let out = estimate_and_refine_absolute_pose(&s.cam, &s.uv, &s.points, &[init], &options)
        .unwrap()
        .unwrap();
    let refined = refine_absolute_pose(&s.cam, &s.uv, &s.points, &init.0, &init.1, 5, 0.6, 3.0);
    assert_eq!(out.consensus, None);
    assert_eq!(out.rotation, refined.rotation);
    assert_eq!(out.translation, refined.translation);
    assert_eq!(out.inlier_fraction, refined.inlier_fraction);
    assert!(out.rotation.angle_to(&s.rotation) < 1e-6);
}

#[test]
fn fewer_than_three_correspondences_give_no_pose() {
    let s = scene();
    let rows = &s.inliers[..2];
    let uv: Vec<[f64; 2]> = rows.iter().map(|&k| s.uv[k]).collect();
    let points: Vec<[f64; 3]> = rows.iter().map(|&k| s.points[k]).collect();
    let out = estimate_and_refine_absolute_pose(
        &s.cam,
        &uv,
        &points,
        &[],
        &EstimateAndRefineOptions::default(),
    )
    .unwrap();
    assert!(out.is_none());
    let empty = estimate_and_refine_absolute_pose(
        &s.cam,
        &[],
        &[],
        &[],
        &EstimateAndRefineOptions::default(),
    )
    .unwrap();
    assert!(empty.is_none());
}

#[test]
fn bad_input_is_an_error() {
    let s = scene();
    let options = EstimateAndRefineOptions::default();
    let run = |uv: &[[f64; 2]], points: &[[f64; 3]], inits: &[_]| {
        estimate_and_refine_absolute_pose(&s.cam, uv, points, inits, &options).map(|_| ())
    };
    let n = s.uv.len();
    assert_eq!(
        run(&s.uv[..n - 1], &s.points, &[]),
        Err(EstimateAndRefineError::Length {
            uv: n - 1,
            points: n
        })
    );
    let mut uv = s.uv.clone();
    uv[5][1] = f64::NAN;
    assert_eq!(
        run(&uv, &s.points, &[]),
        Err(EstimateAndRefineError::NonFiniteObservation { index: 5 })
    );
    let mut points = s.points.clone();
    points[9][2] = f64::INFINITY;
    assert_eq!(
        run(&s.uv, &points, &[]),
        Err(EstimateAndRefineError::NonFinitePoint { index: 9 })
    );
    let good = (s.rotation, s.translation);
    let bad = (s.rotation, Vector3::new(0.0, f64::NAN, 0.0));
    assert_eq!(
        run(&s.uv, &s.points, &[good, bad]),
        Err(EstimateAndRefineError::NonFiniteInitPose { index: 1 })
    );
    assert_eq!(
        EstimateAndRefineError::NonFinitePoint { index: 9 }.to_string(),
        "points[9] is not finite"
    );
    assert_eq!(run(&s.uv, &s.points, &[good]), Ok(()));
}
