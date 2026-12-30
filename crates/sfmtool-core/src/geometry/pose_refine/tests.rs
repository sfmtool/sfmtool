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

/// Deterministic pseudo-random in [-1, 1] from an index (no rand dependency).
fn jitter(i: usize, salt: u64) -> f64 {
    let mut z = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z ^= z >> 27;
    ((z % 20001) as f64 / 10000.0) - 1.0
}

/// A synthetic scene: camera, ground-truth pose `(R, t)`, world points, and
/// their observed pixels.
type Scene = (
    CameraIntrinsics,
    UnitQuaternion<f64>,
    Vector3<f64>,
    Vec<[f64; 3]>,
    Vec<[f64; 2]>,
);

fn make_scene() -> Scene {
    let cam = simple_pinhole();
    let r_true = UnitQuaternion::from_scaled_axis(Vector3::new(0.15, -0.1, 0.05));
    let t_true = Vector3::new(0.3, -0.2, 0.4);
    let mut points = Vec::new();
    let mut uv = Vec::new();
    for i in 0..40 {
        // World points spread in front of the camera after the pose.
        let x = [
            2.0 * jitter(i, 1),
            2.0 * jitter(i, 2),
            -5.0 + 2.0 * jitter(i, 3),
        ];
        let c = r_true * Vector3::new(x[0], x[1], x[2]) + t_true;
        if c.z >= -0.5 {
            continue; // keep well in front
        }
        let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z]).unwrap();
        points.push(x);
        uv.push([u, v]);
    }
    (cam, r_true, t_true, points, uv)
}

#[test]
fn recovers_pose_from_clean_correspondences() {
    let (cam, r_true, t_true, points, uv) = make_scene();
    // Perturbed init.
    let r0 = UnitQuaternion::from_scaled_axis(Vector3::new(0.15 + 0.08, -0.1 - 0.06, 0.05 + 0.04));
    let t0 = t_true + Vector3::new(0.1, -0.08, 0.12);
    let out = refine_absolute_pose(&cam, &uv, &points, &r0, &t0, 5, 0.6, 3.0);
    assert!(out.inlier_fraction > 0.95, "inl {}", out.inlier_fraction);
    let ang = out.rotation.angle_to(&r_true);
    assert!(ang < 1e-3, "rotation error {ang} rad");
    assert!((out.translation - t_true).norm() < 1e-3, "t err");
}

#[test]
fn trims_outliers() {
    let (cam, r_true, t_true, mut points, mut uv) = make_scene();
    // Corrupt ~25% of the observations with large pixel offsets.
    for i in (0..points.len()).step_by(4) {
        uv[i][0] += 60.0 + 30.0 * jitter(i, 7);
        uv[i][1] -= 50.0 + 20.0 * jitter(i, 9);
    }
    // Also inject a couple of behind-camera junk points.
    points.push([0.0, 0.0, 10.0]);
    uv.push([10.0, 10.0]);

    let r0 = UnitQuaternion::from_scaled_axis(Vector3::new(0.15 + 0.05, -0.1 - 0.05, 0.05 + 0.03));
    let t0 = t_true + Vector3::new(0.08, -0.05, 0.09);
    let out = refine_absolute_pose(&cam, &uv, &points, &r0, &t0, 5, 0.6, 3.0);
    // The clean majority should be recovered despite the contamination.
    let ang = out.rotation.angle_to(&r_true);
    assert!(ang < 5e-2, "rotation error {ang} rad under outliers");
    assert!(out.inlier_fraction > 0.6, "inl {}", out.inlier_fraction);
}

#[test]
fn identity_stays_put_when_already_optimal() {
    let (cam, r_true, t_true, points, uv) = make_scene();
    let out = refine_absolute_pose(&cam, &uv, &points, &r_true, &t_true, 5, 0.6, 3.0);
    assert!(out.inlier_fraction > 0.99);
    assert!(out.rotation.angle_to(&r_true) < 1e-6);
}

// ── Model-genericity: equidistant fisheye, including θ > 90° ───────────────
//
// The kernel takes the camera object and never touches `z` itself: its domain
// test is whatever `ray_to_pixel` says, and its Jacobian falls back to a
// central difference for models with no analytic one (`RadialFisheye` below
// stands in for those). These pin both under the Phase-1 seed model
// `SimpleRadialFisheye { k1 = 0 }` with observations deliberately past 90°
// off-axis (canonical `z_cam > 0`).

/// The fisheye-seed camera: equidistant `θ = r/f`, centred principal point.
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

/// The same `θ = r/f` map as a `RadialFisheye` with both coefficients zero —
/// identical projections, but no analytic pixel Jacobian, so `lm_fit`
/// central-differences `ray_to_pixel`. This is the fallback path the
/// multi-coefficient fisheye family takes.
fn equidistant_legacy() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::RadialFisheye {
            focal_length: 130.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
            radial_distortion_k2: 0.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

/// The same map as a native `SimpleFisheye` — closed form, and (with
/// `SimpleRadialFisheye`) one of the two ray-path models with an analytic
/// pixel Jacobian.
fn equidistant_native() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: 130.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

/// Wide-FOV scene: points spread over θ ∈ [5°, 130°] around the true pose,
/// so a large share of the observations are behind the image plane. Returns
/// the scene plus the count of `z_cam > 0` observations.
fn make_fisheye_scene() -> (Scene, usize) {
    make_fisheye_scene_for(equidistant_seed())
}

/// [`make_fisheye_scene`] under an arbitrary equidistant camera.
fn make_fisheye_scene_for(cam: CameraIntrinsics) -> (Scene, usize) {
    let r_true = UnitQuaternion::from_scaled_axis(Vector3::new(0.15, -0.1, 0.05));
    let t_true = Vector3::new(0.3, -0.2, 0.4);
    let r_inv = r_true.inverse();
    let mut points = Vec::new();
    let mut uv = Vec::new();
    let mut n_behind = 0usize;
    for i in 0..60 {
        let theta = (5.0 + 125.0 * i as f64 / 59.0).to_radians();
        let phi = 2.399_963 * i as f64; // golden-angle azimuth spread
        let range = 4.0 + 2.0 * jitter(i, 5);
        let c = Vector3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            -theta.cos(),
        ) * range;
        if c.z > 0.0 {
            n_behind += 1;
        }
        let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z]).expect("in domain");
        let w = r_inv * (c - t_true);
        points.push([w.x, w.y, w.z]);
        uv.push([u, v]);
    }
    ((cam, r_true, t_true, points, uv), n_behind)
}

#[test]
fn refines_a_wide_fov_fisheye_pose() {
    let ((cam, r_true, t_true, points, uv), n_behind) = make_fisheye_scene();
    assert!(
        n_behind >= 18,
        "scene not wide enough ({n_behind} past 90°)"
    );
    let r0 = UnitQuaternion::from_scaled_axis(Vector3::new(0.15 + 0.05, -0.1 - 0.04, 0.05 + 0.03));
    let t0 = t_true + Vector3::new(0.08, -0.06, 0.09);
    let out = refine_absolute_pose(&cam, &uv, &points, &r0, &t0, 5, 0.6, 3.0);
    assert!(
        out.inlier_fraction > 0.99,
        "inlier fraction {} — backward observations are being dropped",
        out.inlier_fraction
    );
    let ang = out.rotation.angle_to(&r_true);
    assert!(ang < 1e-6, "rotation error {ang} rad");
    assert!(
        (out.translation - t_true).norm() < 1e-6,
        "translation error {}",
        (out.translation - t_true).norm()
    );
}

#[test]
fn a_fisheye_point_on_the_far_side_of_its_ray_is_not_an_inlier() {
    // Both equidistant forms map the axis and its antipode to the principal
    // point, so a point behind the camera on the axis reprojects with no error
    // onto an observation there; the in-front rule is what refuses it, in the
    // trim, the inlier count and the fit alike.
    for cam in [equidistant_native(), equidistant_legacy()] {
        let ((cam, r_true, t_true, mut points, mut uv), _) = make_fisheye_scene_for(cam);
        let behind = Vector3::new(0.0, 0.0, 3.0);
        assert_eq!(
            cam.ray_to_pixel([behind.x, behind.y, behind.z]),
            Some((240.0, 240.0))
        );
        let x = r_true.inverse() * (behind - t_true);
        points.push([x.x, x.y, x.z]);
        uv.push([240.0, 240.0]);
        let n = uv.len();
        let out = refine_absolute_pose(&cam, &uv, &points, &r_true, &t_true, 5, 0.6, 3.0);
        assert_eq!(out.inlier_fraction, (n - 1) as f64 / n as f64);
        assert!(out.rotation.angle_to(&r_true) < 1e-9);
        assert!((out.translation - t_true).norm() < 1e-9);
        let axis = r_true.scaled_axis();
        let p: Params = [axis.x, axis.y, axis.z, t_true.x, t_true.y, t_true.z];
        let rays = observed_rays(&cam, &uv);
        assert_eq!(
            residual_norms(&cam, &uv, &points, &rays, &p)[n - 1],
            INVALID_RESIDUAL
        );
        let last = [n - 1];
        assert_eq!(
            cost(&cam, &uv, &points, &rays, &last, &r_true, &t_true),
            INVALID_RESIDUAL * INVALID_RESIDUAL
        );
    }
}

#[test]
fn a_fisheye_observation_past_the_lens_reach_is_not_an_inlier() {
    // An `SFMTOOL_FISHEYE` lens whose reach, the radius it maps `θ = π` to,
    // is a little over 314 px, so a pixel of the 480 px frame lies past it and has no
    // ray. A point near the antipode lands within a few pixels of such a
    // pixel; the camera sees nothing there, in the trim, the inlier count
    // and the fit alike.
    let cam = CameraIntrinsics {
        model: CameraModel::SfmtoolFisheye {
            focal_length: 100.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            bspline_theta_max: 2.0,
            bspline: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.01],
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    let ((cam, r_true, t_true, mut points, mut uv), _) = make_fisheye_scene_for(cam);
    // The reach: where the ray a hair off the antipode lands, toward +u.
    let (rim_u, _) = cam.ray_to_pixel([1e-9, 0.0, 1.0]).expect("in the domain");
    let past = [rim_u + 1.0, 240.0];
    assert_eq!(cam.pixel_to_ray(past[0], past[1]), None);
    let c = Vector3::new(0.005, 0.0, 1.0) * 4.0;
    let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z]).expect("in the domain");
    assert!((u - past[0]).hypot(v - past[1]) < 3.0);
    let x = r_true.inverse() * (c - t_true);
    points.push([x.x, x.y, x.z]);
    uv.push(past);
    let n = uv.len();
    let out = refine_absolute_pose(&cam, &uv, &points, &r_true, &t_true, 5, 0.6, 3.0);
    assert_eq!(out.inlier_fraction, (n - 1) as f64 / n as f64);
    assert!(out.rotation.angle_to(&r_true) < 1e-9);
    assert!((out.translation - t_true).norm() < 1e-9);
    let axis = r_true.scaled_axis();
    let p: Params = [axis.x, axis.y, axis.z, t_true.x, t_true.y, t_true.z];
    let rays = observed_rays(&cam, &uv);
    assert_eq!(rays[n - 1], None);
    assert_eq!(
        residual_norms(&cam, &uv, &points, &rays, &p)[n - 1],
        INVALID_RESIDUAL
    );
    let last = [n - 1];
    assert_eq!(
        cost(&cam, &uv, &points, &rays, &last, &r_true, &t_true),
        INVALID_RESIDUAL * INVALID_RESIDUAL
    );
}

#[test]
fn fisheye_residuals_are_finite_past_ninety_degrees() {
    // The failure mode this guards: a `z > 0` domain rejection turning every
    // backward observation into INVALID_RESIDUAL, which the trim then removes.
    let ((cam, r_true, t_true, points, uv), _) = make_fisheye_scene();
    let axis = r_true.scaled_axis();
    let p: Params = [axis.x, axis.y, axis.z, t_true.x, t_true.y, t_true.z];
    let rn = residual_norms(&cam, &uv, &points, &observed_rays(&cam, &uv), &p);
    assert_eq!(rn.len(), uv.len());
    for (i, r) in rn.iter().enumerate() {
        assert!(*r < 1e-9, "observation {i} residual {r} at the true pose");
    }
}

// ── Analytic vs central-difference Jacobian: same answer, fewer projections ──

/// The two representations of `θ = r/f` — `RadialFisheye { k1 = k2 = 0 }`
/// (no analytic Jacobian, so `lm_fit` central-differences `ray_to_pixel`)
/// and `SimpleFisheye` (analytic) — must converge to the same pose from
/// the same perturbed start.
///
/// The projections themselves are identical, so the only difference between
/// the two runs is how each LM step is linearized. The converged poses agree
/// far below the residual floor of the scene: `1e-10` rad of rotation and
/// `1e-10` of translation are two orders tighter than the `1e-6` accuracy
/// each arm is separately asserted to reach against the planted truth.
#[test]
fn analytic_and_central_difference_jacobians_converge_together() {
    let (legacy, n_behind) = make_fisheye_scene_for(equidistant_legacy());
    let (native, _) = make_fisheye_scene_for(equidistant_native());
    assert!(
        n_behind >= 18,
        "scene not wide enough ({n_behind} past 90°)"
    );
    // The arms really do take different paths through `project_with_jac`.
    assert!(!legacy.0.model.supports_pixel_jacobian());
    assert!(native.0.model.supports_pixel_jacobian());
    // Same observations to begin with.
    for (a, b) in legacy.4.iter().zip(native.4.iter()) {
        assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    }

    let r0 = UnitQuaternion::from_scaled_axis(Vector3::new(0.15 + 0.05, -0.1 - 0.04, 0.05 + 0.03));
    let t0 = legacy.2 + Vector3::new(0.08, -0.06, 0.09);
    let a = refine_absolute_pose(&legacy.0, &legacy.4, &legacy.3, &r0, &t0, 5, 0.6, 3.0);
    let b = refine_absolute_pose(&native.0, &native.4, &native.3, &r0, &t0, 5, 0.6, 3.0);

    assert!(
        a.rotation.angle_to(&b.rotation) < 1e-10,
        "rotation disagreement {} rad between the two Jacobian paths",
        a.rotation.angle_to(&b.rotation)
    );
    assert!(
        (a.translation - b.translation).norm() < 1e-10,
        "translation disagreement {}",
        (a.translation - b.translation).norm()
    );
    assert!((a.inlier_fraction - b.inlier_fraction).abs() < 1e-12);
    // Both are also correct against the planted truth.
    assert!(b.rotation.angle_to(&legacy.1) < 1e-6);
    assert!((b.translation - legacy.2).norm() < 1e-6);
}

/// The central-difference fallback is as accurate at every world scale: at a
/// point scaled by `k` its Jacobian is the unscaled one divided by `k`, and at
/// each scale it agrees with the analytic Jacobian of the same map. A point on
/// the camera centre has no derivative and comes back `None`.
#[test]
fn the_central_difference_step_scales_with_the_point() {
    let legacy = equidistant_legacy();
    let native = equidistant_native();
    let p = Vector3::new(0.7, -0.4, -1.3);
    for k in [1e-4, 1.0, 1e4] {
        let (uv_d, jd) = project_with_jac(&legacy, p * k, false).expect("in the domain");
        let (uv_a, ja) = project_with_jac(&native, p * k, true).expect("in the domain");
        assert!((uv_d.0 - uv_a.0).abs() < 1e-9 && (uv_d.1 - uv_a.1).abs() < 1e-9);
        for r in 0..2 {
            for c in 0..3 {
                let scale = ja[r][c].abs().max(1.0 / k);
                assert!(
                    (jd[r][c] - ja[r][c]).abs() <= 1e-6 * scale,
                    "x{k}: [{r}][{c}] {} against {}",
                    jd[r][c],
                    ja[r][c]
                );
            }
        }
    }
    assert!(project_with_jac(&legacy, Vector3::zeros(), false).is_none());
}

/// A panorama's pose is refined from points all round it, some of them on the
/// seam with keypoints a little on the other side of it.
#[test]
fn a_panorama_s_pose_is_refined_across_its_seam() {
    let cam = CameraIntrinsics {
        model: CameraModel::Equirectangular,
        width: 2000,
        height: 1000,
        rolling_shutter: None,
    };
    let rotation = UnitQuaternion::from_euler_angles(0.02, -0.03, 0.01);
    let translation = Vector3::new(0.05, -0.04, 0.03);
    let mut points = Vec::new();
    let mut uv = Vec::new();
    for i in 0..60 {
        let lon = if i % 3 == 0 {
            std::f64::consts::PI + 1e-3 * (f64::from(i) - 30.0) / 30.0
        } else {
            f64::from(i) * 0.7
        };
        let lat = 0.9 * (f64::from(i) * 1.3).sin();
        let r = 3.0 + f64::from(i % 5);
        let c = Vector3::new(
            r * lat.cos() * lon.sin(),
            r * lat.sin(),
            -r * lat.cos() * lon.cos(),
        );
        let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z]).unwrap();
        // Half a pixel of alternating error, which puts seam keypoints on the
        // side their point is not on.
        let e = if i % 2 == 0 { 0.5 } else { -0.5 };
        uv.push([(u + e).rem_euclid(2000.0), v]);
        points.push((rotation.inverse() * (c - translation)).into());
    }
    let out = refine_absolute_pose(
        &cam,
        &uv,
        &points,
        &UnitQuaternion::identity(),
        &Vector3::zeros(),
        2,
        0.9,
        2.0,
    );
    let angle = out.rotation.angle_to(&rotation).to_degrees();
    let shift = (out.translation - translation).norm();
    assert!(angle < 0.05 && shift < 0.01, "{angle}° {shift}");
    assert_eq!(out.inlier_fraction, 1.0);
}

// ── The scene's unit ───────────────────────────────────────────────────────

/// The units are powers of two, so that restating a length changes no
/// rounding; at the largest, every translation entry of the normal equations
/// is under `1e-12`.
#[test]
fn a_refinement_gives_the_same_pose_in_every_scene_unit() {
    let (cam, r_true, t_true, points, uv) = make_scene();
    let r0 = UnitQuaternion::from_scaled_axis(Vector3::new(0.08, -0.06, 0.04)) * r_true;
    let t0 = t_true + Vector3::new(0.1, -0.08, 0.12);
    let refine_at = |unit: f64| {
        let points: Vec<[f64; 3]> = points.iter().map(|x| x.map(|c| c * unit)).collect();
        let out = refine_absolute_pose(&cam, &uv, &points, &r0, &(t0 * unit), 5, 0.6, 3.0);
        (out.rotation, out.translation / unit, out.inlier_fraction)
    };
    let one = refine_at(1.0);
    assert!(one.0.angle_to(&r_true) < 1e-6 && (one.1 - t_true).norm() < 1e-6);
    for power in [1, 10, -10, -20, 40] {
        assert_eq!(refine_at(2f64.powi(power)), one, "at a unit of 2^{power}");
    }
}

// ── The scene's origin ─────────────────────────────────────────────────────

/// An offset of 10⁶ units, whole so that adding it to a coordinate and taking
/// it off again leaves the coordinate as the addition rounded it.
const FAR_ORIGIN: [f64; 3] = [480_000.0, -600_000.0, 640_000.0];

/// A hundred times the relative rounding of an `f64` at that distance, in
/// units and, over scenes a few units across, in radians. A camera-frame place
/// `R·X + t` there carries a few such roundings.
const FAR_ROUNDING: f64 = 100.0 * 1e6 * f64::EPSILON;

#[test]
fn a_refinement_gives_the_same_camera_far_from_the_scene_origin() {
    let (cam, r_true, t_true, points, uv) = make_scene();
    let centre = |r: &UnitQuaternion<f64>, t: &Vector3<f64>| -(r.inverse() * t);
    let r0 = UnitQuaternion::from_scaled_axis(Vector3::new(0.08, -0.06, 0.04)) * r_true;
    let c0 = centre(&r_true, &t_true) + Vector3::new(0.1, -0.08, 0.12);
    let offset = Vector3::from(FAR_ORIGIN);
    let points: Vec<[f64; 3]> = points
        .iter()
        .map(|x| (Vector3::from(*x) + offset).into())
        .collect();
    let out = refine_absolute_pose(&cam, &uv, &points, &r0, &-(r0 * (c0 + offset)), 5, 0.6, 3.0);
    let turn = out.rotation.angle_to(&r_true);
    let shift =
        (centre(&out.rotation, &out.translation) - offset - centre(&r_true, &t_true)).norm();
    assert!(
        turn < FAR_ROUNDING && shift < FAR_ROUNDING,
        "{turn:e} rad and {shift:e} units off"
    );
    assert_eq!(out.inlier_fraction, 1.0);
}
