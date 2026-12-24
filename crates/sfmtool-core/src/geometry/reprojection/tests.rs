// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::camera::CameraModel;

fn simple_pinhole() -> CameraIntrinsics {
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

/// Project canonical camera-frame points to pixels via the camera's own
/// forward model (the ground-truth the residual must reproduce).
fn project(cam: &CameraIntrinsics, pts: &[[f64; 3]]) -> Vec<f64> {
    let mut uv = Vec::with_capacity(pts.len() * 2);
    for p in pts {
        let (u, v) = cam.ray_to_pixel(*p).expect("point in front");
        uv.push(u);
        uv.push(v);
    }
    uv
}

#[test]
fn identity_pose_zero_residual() {
    let cam = simple_pinhole();
    // Canonical frame: camera looks along −Z, in-front points have z < 0.
    let pts = [[0.0, 0.0, -5.0], [1.0, 0.5, -4.0], [-2.0, 1.5, -6.0]];
    let uv = project(&cam, &pts);
    let points: Vec<f64> = pts.iter().flatten().copied().collect();

    let quats = [1.0, 0.0, 0.0, 0.0]; // identity, one image
    let t = [0.0, 0.0, 0.0];
    let obs_img = [0u32, 0, 0];
    let obs_pt = [0u32, 1, 2];

    let res =
        reprojection_residuals(&cam, &quats, &t, &points, &uv, &obs_img, &obs_pt, 1e6).unwrap();
    assert_eq!(res.len(), 6);
    for r in &res {
        assert!(r.abs() < 1e-9, "residual should be ~0, got {r}");
    }
    assert_eq!(inlier_fraction(&res, 1.0), 1.0);
}

#[test]
fn translated_pose_zero_residual() {
    let cam = simple_pinhole();
    // World points; a nonzero world-to-camera translation. Camera-frame point
    // is R·X + t; here R = I so cam_pt = X + t. Choose X so cam_pt is in front.
    let t = [0.3, -0.2, 2.0];
    let world = [[0.1, 0.0, -7.0], [-1.0, 0.8, -5.0]];
    // camera-frame points to derive the observed uv
    let cam_pts: Vec<[f64; 3]> = world
        .iter()
        .map(|p| [p[0] + t[0], p[1] + t[1], p[2] + t[2]])
        .collect();
    let uv = project(&cam, &cam_pts);
    let points: Vec<f64> = world.iter().flatten().copied().collect();

    let quats = [1.0, 0.0, 0.0, 0.0];
    let obs_img = [0u32, 0];
    let obs_pt = [0u32, 1];
    let res =
        reprojection_residuals(&cam, &quats, &t, &points, &uv, &obs_img, &obs_pt, 1e6).unwrap();
    for r in &res {
        assert!(r.abs() < 1e-9, "residual should be ~0, got {r}");
    }
}

#[test]
fn behind_camera_is_invalid() {
    let cam = simple_pinhole();
    // z > 0 in canonical frame is behind the camera → ray_to_pixel None.
    let points = [0.0, 0.0, 5.0];
    let uv = [320.0, 240.0];
    let quats = [1.0, 0.0, 0.0, 0.0];
    let t = [0.0, 0.0, 0.0];
    let res = reprojection_residuals(&cam, &quats, &t, &points, &uv, &[0], &[0], 1e6).unwrap();
    assert_eq!(res[0], 1e6);
    assert_eq!(res[1], 0.0);
    assert_eq!(inlier_fraction(&res, 3.0), 0.0);
}

#[test]
fn non_finite_point_is_invalid() {
    let cam = simple_pinhole();
    let points = [f64::NAN, 0.0, -5.0];
    let uv = [0.0, 0.0];
    let res = reprojection_residuals(
        &cam,
        &[1.0, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        &points,
        &uv,
        &[0],
        &[0],
        f64::INFINITY,
    )
    .unwrap();
    assert!(res[0].is_infinite());
    assert_eq!(inlier_fraction(&res, 3.0), 0.0);
}

#[test]
fn known_offset_residual() {
    // Shift the observation by a known pixel amount; residual must equal it.
    let cam = simple_pinhole();
    let pts = [[0.5, -0.3, -4.0]];
    let uv_true = project(&cam, &pts);
    let uv = [uv_true[0] - 2.0, uv_true[1] + 1.5]; // observed is offset
    let points: Vec<f64> = pts.iter().flatten().copied().collect();
    let res = reprojection_residuals(
        &cam,
        &[1.0, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        &points,
        &uv,
        &[0],
        &[0],
        1e6,
    )
    .unwrap();
    assert!((res[0] - 2.0).abs() < 1e-9);
    assert!((res[1] + 1.5).abs() < 1e-9);
}

#[test]
fn multi_image_indexing() {
    let cam = simple_pinhole();
    // Two images with distinct translations, two shared points.
    let t = [0.0, 0.0, 0.0, 0.5, 0.0, 1.0];
    let world = [[0.2, 0.1, -6.0], [-0.4, 0.3, -5.0]];
    let points: Vec<f64> = world.iter().flatten().copied().collect();
    let quats = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    // observations: (img0,pt0), (img0,pt1), (img1,pt0), (img1,pt1)
    let mut uv = Vec::new();
    for (im, tt) in [[0.0, 0.0, 0.0], [0.5, 0.0, 1.0]].iter().enumerate() {
        let _ = im;
        for p in &world {
            let cp = [p[0] + tt[0], p[1] + tt[1], p[2] + tt[2]];
            let (u, v) = cam.ray_to_pixel(cp).unwrap();
            uv.push(u);
            uv.push(v);
        }
    }
    let obs_img = [0u32, 0, 1, 1];
    let obs_pt = [0u32, 1, 0, 1];
    let res =
        reprojection_residuals(&cam, &quats, &t, &points, &uv, &obs_img, &obs_pt, 1e6).unwrap();
    for r in &res {
        assert!(r.abs() < 1e-9, "residual should be ~0, got {r}");
    }
}

// ── Model-genericity: equidistant fisheye, including θ > 90° ───────────────

/// The Phase-1 fisheye-seed camera: equidistant `θ = r/f`, `k1 = 0`.
fn equidistant_seed() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadialFisheye {
            focal_length: 130.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

#[test]
fn fisheye_residuals_are_zero_past_ninety_degrees() {
    let cam = equidistant_seed();
    // Camera-frame points at θ = 30°, 90°, 100° and 140° — the last three
    // have canonical `z ≥ 0`, i.e. behind the image plane but inside a
    // >180° lens' field.
    let mut pts = Vec::new();
    for deg in [30.0f64, 90.0, 100.0, 140.0] {
        let th = deg.to_radians();
        pts.push([3.0 * th.sin(), 0.0, -3.0 * th.cos()]);
        pts.push([0.0, 4.0 * th.sin(), -4.0 * th.cos()]);
    }
    assert!(pts.iter().filter(|p| p[2] > 0.0).count() >= 4);
    let uv = project(&cam, &pts);
    let points: Vec<f64> = pts.iter().flatten().copied().collect();
    let quats = [1.0, 0.0, 0.0, 0.0];
    let t = [0.0, 0.0, 0.0];
    let obs_img = vec![0u32; pts.len()];
    let obs_pt: Vec<u32> = (0..pts.len() as u32).collect();

    let res =
        reprojection_residuals(&cam, &quats, &t, &points, &uv, &obs_img, &obs_pt, 1e6).unwrap();
    for (k, chunk) in res.chunks(2).enumerate() {
        assert!(
            chunk[0].hypot(chunk[1]) < 1e-9,
            "observation {k} (θ past 90°) residual {chunk:?}"
        );
    }
    assert_eq!(inlier_fraction(&res, 1e-6), 1.0);
}

#[test]
fn fisheye_refuses_the_point_on_the_far_side_of_the_observed_ray() {
    let cam = CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: 138.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    // The axis and its antipode both project onto the principal point, where
    // both observations sit; only the point ahead lies along the observed
    // ray.
    let points = [0.0, 0.0, -5.0, 0.0, 0.0, 5.0];
    assert_eq!(cam.ray_to_pixel([0.0, 0.0, 5.0]), Some((240.0, 240.0)));
    let uv = [240.0, 240.0, 240.0, 240.0];
    let res = reprojection_residuals(
        &cam,
        &[1.0, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        &points,
        &uv,
        &[0, 0],
        &[0, 1],
        1e6,
    )
    .unwrap();
    assert_eq!(res, [0.0, 0.0, 1e6, 0.0]);
}

#[test]
fn arrays_that_do_not_fit_are_refused() {
    use ReprojectionInputError as E;
    let cam = simple_pinhole();
    // Two images, two points and two observations, all consistent.
    let q = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let t = [0.0, 0.0, 0.0, 0.1, 0.0, 0.0];
    let p = [0.0, 0.0, -5.0, 1.0, 0.0, -5.0];
    let uv = [320.0, 240.0, 330.0, 240.0];
    let (oi, op) = ([0u32, 1], [0u32, 1]);
    let call = |q: &[f64], t: &[f64], p: &[f64], uv: &[f64], oi: &[u32], op: &[u32]| {
        reprojection_residuals(&cam, q, t, p, uv, oi, op, 1e6)
    };
    assert!(call(&q, &t, &p, &uv, &oi, &op).is_ok());
    assert_eq!(
        call(&q[..7], &t, &p, &uv, &oi, &op),
        Err(E::QuaternionsLength { len: 7 })
    );
    assert_eq!(
        call(&q, &t[..3], &p, &uv, &oi, &op),
        Err(E::TranslationsLength { len: 3, images: 2 })
    );
    assert_eq!(
        call(&q, &t, &p[..5], &uv, &oi, &op),
        Err(E::PointsLength { len: 5 })
    );
    assert_eq!(
        call(&q, &t, &p, &uv, &oi, &op[..1]),
        Err(E::ObsPointLength {
            len: 1,
            observations: 2
        })
    );
    assert_eq!(
        call(&q, &t, &p, &uv[..3], &oi, &op),
        Err(E::UvLength {
            len: 3,
            observations: 2
        })
    );
    assert_eq!(
        call(&q, &t, &p, &uv, &[0, 2], &op),
        Err(E::ImageIndex {
            observation: 1,
            index: 2,
            images: 2
        })
    );
    assert_eq!(
        call(&q, &t, &p, &uv, &oi, &[5, 0]),
        Err(E::PointIndex {
            observation: 0,
            index: 5,
            points: 2
        })
    );
    assert_eq!(
        E::PointIndex {
            observation: 0,
            index: 5,
            points: 2
        }
        .to_string(),
        "obs_point[0] = 5 is out of range for 2 points"
    );
}

/// A point behind a panorama whose keypoint is on the other edge of the image
/// is a pixel or two off, not the image width, in the residual and in the
/// per-observation error a reconstruction reports.
#[test]
fn residuals_wrap_across_a_panorama_s_seam() {
    let cam = CameraIntrinsics {
        model: CameraModel::Equirectangular,
        width: 2000,
        height: 1000,
        rolling_shutter: None,
    };
    // One pixel left of the right edge.
    let ray = cam.pixel_to_ray(1999.0, 480.0).unwrap();
    let point = ray.map(|c| c * 4.0);
    let residuals = reprojection_residuals(
        &cam,
        &[1.0, 0.0, 0.0, 0.0],
        &[0.0; 3],
        &point,
        &[1.0, 480.0],
        &[0],
        &[0],
        1e6,
    )
    .unwrap();
    assert!((residuals[0] + 2.0).abs() < 1e-9, "{residuals:?}");
    assert!(residuals[1].abs() < 1e-9, "{residuals:?}");
}
