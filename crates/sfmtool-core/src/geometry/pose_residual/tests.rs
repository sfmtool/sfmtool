// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::camera::CameraModel;

/// An equidistant fisheye, `θ = r/f`, whose image circle reaches past 90°.
/// Its projection maps both the axis and its antipode to the principal point.
fn fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::EquidistantFisheye {
            focal_length: 138.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

fn pinhole() -> CameraIntrinsics {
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

#[test]
fn a_fisheye_refuses_the_point_on_the_far_side_of_the_observed_ray() {
    let cam = fisheye();
    let uv = [240.0, 240.0];
    let behind = Vector3::new(0.0, 0.0, 5.0);
    // The projection alone scores the antipode as a perfect fit.
    assert_eq!(
        cam.ray_to_pixel([behind.x, behind.y, behind.z]),
        Some((240.0, 240.0))
    );
    assert!(!in_front(&cam, &uv, None, &behind));
    assert_eq!(residual_norm(&cam, &uv, None, &behind), None);
    let ahead = Vector3::new(0.0, 0.0, -5.0);
    assert_eq!(residual_norm(&cam, &uv, None, &ahead), Some(0.0));
}

#[test]
fn a_fisheye_sees_a_point_past_ninety_degrees_off_axis() {
    // In front by its range along the observed ray, though `z > 0`.
    let cam = fisheye();
    let c = Vector3::new(3.0, 1.0, 1.5);
    let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z]).unwrap();
    let r = residual_norm(&cam, &[u, v], None, &c).expect("seen");
    assert!(r < 1e-9, "residual {r}");
}

#[test]
fn a_supplied_ray_decides_as_the_ray_from_the_pixel_does() {
    let cam = fisheye();
    let uv = [300.0, 200.0];
    let ray = Vector3::from(cam.pixel_to_ray(uv[0], uv[1]));
    for c in [ray * 4.0, -ray * 4.0, Vector3::new(1.0, -2.0, 0.5)] {
        assert_eq!(
            in_front(&cam, &uv, Some(&(ray * 3.0)), &c),
            in_front(&cam, &uv, None, &c)
        );
        assert_eq!(
            residual_norm(&cam, &uv, Some(&ray), &c),
            residual_norm(&cam, &uv, None, &c)
        );
    }
    assert!(in_front(&cam, &uv, None, &(ray * 4.0)));
    assert!(!in_front(&cam, &uv, None, &(-ray * 4.0)));
}

#[test]
fn a_perspective_camera_sees_the_half_space_in_front_only() {
    let cam = pinhole();
    let uv = [320.0, 240.0];
    assert_eq!(
        residual_norm(&cam, &uv, None, &Vector3::new(0.0, 0.0, -2.0)),
        Some(0.0)
    );
    assert_eq!(
        residual_norm(&cam, &uv, None, &Vector3::new(0.0, 0.0, 2.0)),
        None
    );
    assert_eq!(
        residual_norm(&cam, &uv, None, &Vector3::new(1.0, 0.0, 0.0)),
        None
    );
}

#[test]
fn a_point_that_is_not_finite_has_no_residual() {
    for cam in [pinhole(), fisheye()] {
        let uv = [240.0, 240.0];
        for c in [
            Vector3::new(f64::NAN, 0.0, -1.0),
            Vector3::new(0.0, f64::INFINITY, -1.0),
            Vector3::new(0.0, 0.0, f64::NEG_INFINITY),
        ] {
            assert_eq!(residual_norm(&cam, &uv, None, &c), None);
        }
    }
}

#[test]
fn a_direction_is_read_through_the_rotation_alone() {
    let cam = fisheye();
    let r = UnitQuaternion::from_scaled_axis(Vector3::new(0.2, -0.1, 0.3));
    let far = Vector3::new(50.0, -20.0, 30.0);
    // A unit world direction that the rotation turns onto the camera axis.
    let d = r.inverse() * Vector3::new(0.0, 0.0, -1.0);
    let x = [d.x, d.y, d.z];
    let uv = [240.0, 240.0];
    let at_infinity = pose_residual_norm(&cam, &r, &far, &x, true, &uv).expect("seen");
    assert!(at_infinity < 1e-9, "residual {at_infinity}");
    // The same row read as a position is moved by the translation.
    let as_position = pose_residual_norm(&cam, &r, &far, &x, false, &uv);
    assert!(as_position.is_none_or(|e| e > 1.0), "{as_position:?}");
    // The opposite direction is on the far side of the observed ray, and the
    // projection alone would put it on the principal point as well.
    let away = [-d.x, -d.y, -d.z];
    assert_eq!(pose_residual_norm(&cam, &r, &far, &away, true, &uv), None);
}
