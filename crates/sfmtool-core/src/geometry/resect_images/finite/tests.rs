// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The least-squares refit over pairs: the same pose in every scene unit, and
//! over bearings alone, whose translation block is all zeros.

use super::*;
use crate::camera::CameraModel;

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

/// The pair of `world` seen at the camera-frame place `local`.
fn pair(camera: &CameraIntrinsics, local: Vector3<f64>, world: World) -> Pair {
    let (u, v) = camera
        .ray_to_pixel([local.x, local.y, local.z])
        .expect("in front");
    let source = match world {
        World::Point(_) => Source::Track,
        World::Direction(_) => Source::Bearing,
    };
    Pair::new(source, [u, v], world, camera).expect("a pixel with a ray")
}

/// Camera-frame places over the image, 4 to 6 units in front.
fn locals() -> Vec<Vector3<f64>> {
    (0..12)
        .map(|i| {
            let (x, y) = ((i % 4) as f64 - 1.5, (i / 4) as f64 - 1.0);
            Vector3::new(0.9 * x, 1.1 * y, -4.0 - 0.5 * ((i * 5) % 4) as f64)
        })
        .collect()
}

fn truth() -> Pose {
    (
        UnitQuaternion::from_scaled_axis(Vector3::new(0.15, -0.1, 0.05)),
        Vector3::new(0.3, -0.2, 0.4),
    )
}

fn start(truth: &Pose) -> Pose {
    (
        UnitQuaternion::from_scaled_axis(Vector3::new(0.03, -0.02, 0.04)) * truth.0,
        truth.1 + Vector3::new(0.1, -0.08, 0.12),
    )
}

#[test]
fn a_refit_gives_the_same_pose_in_every_scene_unit() {
    let camera = camera();
    let truth = truth();
    let idx: Vec<usize> = (0..locals().len()).collect();
    let refit_at = |unit: f64| {
        let pairs: Vec<Pair> = locals()
            .into_iter()
            .map(|local| {
                let x = truth.0.inverse() * (local - truth.1) * unit;
                pair(&camera, local, World::Point(x.into()))
            })
            .collect();
        let (rotation, translation) = start(&truth);
        let (r, t) = refit(&camera, 500.0, &pairs, &idx, (rotation, translation * unit));
        (r, t / unit)
    };
    let one = refit_at(1.0);
    assert!(one.0.angle_to(&truth.0) < 1e-6 && (one.1 - truth.1).norm() < 1e-6);
    // Powers of two, so that restating a length changes no rounding.
    for power in [1, 10, -10, -20, 40] {
        assert_eq!(refit_at(2f64.powi(power)), one, "at a unit of 2^{power}");
    }
}

#[test]
fn a_refit_over_bearings_alone_leaves_the_translation() {
    let camera = camera();
    let truth = truth();
    let pairs: Vec<Pair> = locals()
        .into_iter()
        .map(|local| {
            let d = truth.0.inverse() * local.normalize();
            pair(&camera, local, World::Direction(d))
        })
        .collect();
    let idx: Vec<usize> = (0..pairs.len()).collect();
    let from = start(&truth);
    let (rotation, translation) = refit(&camera, 500.0, &pairs, &idx, from);
    assert!(from.0.angle_to(&truth.0) > 0.05);
    assert!(rotation.angle_to(&truth.0) < 1e-6);
    assert_eq!(translation, from.1);
}
