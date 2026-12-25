// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::camera::CameraModel;

/// Helper: build a simple pinhole camera.
fn pinhole(width: u32, height: u32, focal: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: focal,
            focal_length_y: focal,
            principal_point_x: width as f64 / 2.0,
            principal_point_y: height as f64 / 2.0,
        },
        width,
        height,
        rolling_shutter: None,
    }
}

/// Helper: build a simple radial camera with distortion.
fn simple_radial(width: u32, height: u32, focal: f64, k1: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadial {
            focal_length: focal,
            principal_point_x: width as f64 / 2.0,
            principal_point_y: height as f64 / 2.0,
            radial_distortion_k1: k1,
        },
        width,
        height,
        rolling_shutter: None,
    }
}

/// Helper: build a simple radial fisheye camera.
fn simple_radial_fisheye(width: u32, height: u32, focal: f64, k1: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadialFisheye {
            focal_length: focal,
            principal_point_x: width as f64 / 2.0,
            principal_point_y: height as f64 / 2.0,
            radial_distortion_k1: k1,
        },
        width,
        height,
        rolling_shutter: None,
    }
}

/// Helper: build an equirectangular camera (full sphere).
fn equirectangular(width: u32, height: u32) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Equirectangular,
        width,
        height,
        rolling_shutter: None,
    }
}

// -----------------------------------------------------------------------
// Identity map
// -----------------------------------------------------------------------

#[test]
fn identity_map_produces_pixel_centers() {
    let cam = pinhole(64, 48, 100.0);
    let warp = WarpMap::from_cameras(&cam, &cam).unwrap();

    assert_eq!(warp.width(), 64);
    assert_eq!(warp.height(), 48);

    for row in 0..warp.height() {
        for col in 0..warp.width() {
            assert!(
                warp.is_valid(col, row),
                "pixel ({col}, {row}) should be valid"
            );
            let (x, y) = warp.get(col, row).unwrap();
            let expected_x = col as f32 + 0.5;
            let expected_y = row as f32 + 0.5;
            assert!(
                (x - expected_x).abs() < 1e-3,
                "col={col} row={row}: x={x} expected {expected_x}"
            );
            assert!(
                (y - expected_y).abs() < 1e-3,
                "col={col} row={row}: y={y} expected {expected_y}"
            );
        }
    }
}

// -----------------------------------------------------------------------
// Round-trip: undistort then redistort recovers original
// -----------------------------------------------------------------------

#[test]
fn round_trip_undistort_redistort() {
    let distorted = simple_radial(64, 48, 100.0, 0.1);
    let undistorted = pinhole(64, 48, 100.0);

    // Forward: distorted → undistorted (undistort map)
    let undistort_map = WarpMap::from_cameras(&distorted, &undistorted).unwrap();
    // Reverse: undistorted → distorted (redistort map)
    let redistort_map = WarpMap::from_cameras(&undistorted, &distorted).unwrap();

    // For pixels near the center (avoid boundary issues), composing the
    // two maps should recover roughly the pixel center.
    let margin = 8;
    for row in margin..(undistorted.height - margin) {
        for col in margin..(undistorted.width - margin) {
            if !undistort_map.is_valid(col, row) {
                continue;
            }
            let (sx, sy) = undistort_map.get(col, row).unwrap();
            // Look up the redistort map at the (fractional) source pixel.
            // Use nearest-neighbour for simplicity.
            let sc = (sx - 0.5).round() as u32;
            let sr = (sy - 0.5).round() as u32;
            if sc >= redistort_map.width() || sr >= redistort_map.height() {
                continue;
            }
            if !redistort_map.is_valid(sc, sr) {
                continue;
            }
            let (rx, ry) = redistort_map.get(sc, sr).unwrap();
            let expected_x = col as f32 + 0.5;
            let expected_y = row as f32 + 0.5;
            // Tolerance is generous because of nearest-neighbour sampling.
            assert!(
                (rx - expected_x).abs() < 2.0,
                "col={col} row={row}: rx={rx} expected ~{expected_x}"
            );
            assert!(
                (ry - expected_y).abs() < 2.0,
                "col={col} row={row}: ry={ry} expected ~{expected_y}"
            );
        }
    }
}

// -----------------------------------------------------------------------
// Equirectangular target — centre should have valid pixels
// -----------------------------------------------------------------------

#[test]
fn equirectangular_target_center_valid() {
    let fisheye = simple_radial_fisheye(200, 200, 100.0, 0.0);
    let equirect = equirectangular(400, 200);

    let warp = WarpMap::from_cameras(&fisheye, &equirect).unwrap();

    // The centre of the equirectangular image corresponds to the forward
    // direction, which should definitely map into the fisheye image.
    let cx = warp.width() / 2;
    let cy = warp.height() / 2;
    assert!(
        warp.is_valid(cx, cy),
        "centre of equirectangular target should be valid"
    );

    // Check a small region around centre.
    let margin = 10;
    let mut valid_count = 0u32;
    let total = (2 * margin + 1) * (2 * margin + 1);
    for dr in 0..=(2 * margin) {
        for dc in 0..=(2 * margin) {
            let c = cx - margin + dc;
            let r = cy - margin + dr;
            if warp.is_valid(c, r) {
                valid_count += 1;
            }
        }
    }
    assert!(
        valid_count == total,
        "expected all {total} centre pixels valid, got {valid_count}"
    );
}

// -----------------------------------------------------------------------
// SVD computation
// -----------------------------------------------------------------------

#[test]
fn compute_svd_runs_without_panic() {
    let cam = pinhole(32, 24, 50.0);
    let mut warp = WarpMap::from_cameras(&cam, &cam).unwrap();
    assert!(!warp.has_svd());

    warp.compute_svd();
    assert!(warp.has_svd());

    let svd = warp.svd().unwrap();
    let n = 32 * 24;
    assert_eq!(svd.sigma_major.len(), n);
    assert_eq!(svd.sigma_minor.len(), n);
    assert_eq!(svd.source_major_dir.len(), 2 * n);
}

#[test]
fn identity_svd_values_near_one() {
    let cam = pinhole(32, 24, 50.0);
    let mut warp = WarpMap::from_cameras(&cam, &cam).unwrap();
    warp.compute_svd();
    let svd = warp.svd().unwrap();

    // Interior pixels (away from boundary) should have singular values
    // very close to 1.0 for an identity map.
    for row in 2..22 {
        for col in 2..30 {
            let idx = row * 32 + col;
            assert!(
                (svd.sigma_major[idx] - 1.0).abs() < 0.01,
                "sigma_major at ({col},{row}) = {} expected ~1",
                svd.sigma_major[idx]
            );
            assert!(
                (svd.sigma_minor[idx] - 1.0).abs() < 0.01,
                "sigma_minor at ({col},{row}) = {} expected ~1",
                svd.sigma_minor[idx]
            );
        }
    }
}

// -----------------------------------------------------------------------
// is_valid
// -----------------------------------------------------------------------

#[test]
fn is_valid_returns_correct_values() {
    // Build a map where some pixels are intentionally out of bounds.
    // Use a small source image and a large destination with the same
    // intrinsics so that edge pixels in dst land outside src.
    let src = pinhole(32, 24, 50.0);
    let dst = pinhole(64, 48, 50.0);

    let warp = WarpMap::from_cameras(&src, &dst).unwrap();

    // Centre of dst should map to centre of src and be valid.
    assert!(warp.is_valid(32, 24));

    // Far corners of dst should map outside the small src and be invalid.
    // The dst is 64x48 with cx=32, cy=24 and src is 32x24 with cx=16, cy=12.
    // dst pixel (0, 0) → unproject → project → will be at src pixel
    // (0 + 0.5 - 32) * 50/50 + 16 = -15.5 which is < 0 → invalid.
    assert!(
        !warp.is_valid(0, 0),
        "corner pixel (0,0) should be out of source bounds"
    );
    assert!(
        !warp.is_valid(63, 47),
        "corner pixel (63,47) should be out of source bounds"
    );
}

// -----------------------------------------------------------------------
// SVD of scaled map
// -----------------------------------------------------------------------

#[test]
fn svd_of_scaled_map() {
    // A 2x zoom should produce singular values near 2.0.
    // Use a large source so that dst pixels don't go out of bounds.
    let src = pinhole(128, 96, 100.0);
    let dst = pinhole(64, 48, 50.0); // half the focal length → 2x zoom out

    let mut warp = WarpMap::from_cameras(&src, &dst).unwrap();
    warp.compute_svd();
    let svd = warp.svd().unwrap();

    // Check interior (skip boundary pixels where central differences
    // fall back to identity).
    for row in 2..46 {
        for col in 2..62 {
            let idx = row * 64 + col;
            assert!(
                (svd.sigma_major[idx] - 2.0).abs() < 0.1,
                "sigma_major at ({col},{row}) = {} expected ~2",
                svd.sigma_major[idx]
            );
            assert!(
                (svd.sigma_minor[idx] - 2.0).abs() < 0.1,
                "sigma_minor at ({col},{row}) = {} expected ~2",
                svd.sigma_minor[idx]
            );
        }
    }
}

// -----------------------------------------------------------------------
// 2x2 SVD helper
// -----------------------------------------------------------------------

#[test]
fn svd_2x2_identity() {
    let (s1, s2, dx, dy) = svd_2x2(1.0, 0.0, 0.0, 1.0);
    assert!((s1 - 1.0).abs() < 1e-6);
    assert!((s2 - 1.0).abs() < 1e-6);
    // Direction can be either (1,0) or (0,1) since both singular values
    // are equal — just check it's unit length.
    assert!((dx * dx + dy * dy - 1.0).abs() < 1e-6);
}

#[test]
fn svd_2x2_diagonal() {
    let (s1, s2, _dx, _dy) = svd_2x2(3.0, 0.0, 0.0, 2.0);
    assert!((s1 - 3.0).abs() < 1e-5, "s1 = {s1}");
    assert!((s2 - 2.0).abs() < 1e-5, "s2 = {s2}");
}

#[test]
fn svd_2x2_rotation() {
    // Pure rotation should have both singular values = 1.
    let angle = 0.7_f32;
    let (s1, s2, _, _) = svd_2x2(angle.cos(), -angle.sin(), angle.sin(), angle.cos());
    assert!((s1 - 1.0).abs() < 1e-5, "s1 = {s1}");
    assert!((s2 - 1.0).abs() < 1e-5, "s2 = {s2}");
}

/// `rot(θ) · diag(major, minor) · rot(φ)ᵀ` as `[a, b, c, d]`, in `f64`.
fn turned_2x2(major: f64, minor: f64, theta: f64, phi: f64) -> [f64; 4] {
    let (st, ct) = theta.sin_cos();
    let (sp, cp) = phi.sin_cos();
    [
        ct * major * cp + st * minor * sp,
        ct * major * sp - st * minor * cp,
        st * major * cp - ct * minor * sp,
        st * major * sp + ct * minor * cp,
    ]
}

/// The direction `svd_2x2` returns is the left singular vector, the image
/// direction `rot(θ)·(1, 0)` the matrix stretches most, and not the right
/// one, `rot(φ)·(1, 0)`. The cases include perpendicular columns (`φ = 0`),
/// perpendicular rows (`θ = 0`), both, and a stretch along each image axis.
#[test]
fn svd_2x2_direction_is_the_left_singular_vector() {
    use std::f64::consts::FRAC_PI_2;
    for (major, minor, theta, phi) in [
        (4.0, 1.2, 0.3, 0.4),
        (6.0, 1.0, 1.0, 0.0),
        (6.0, 1.0, 0.0, 1.0),
        (5.0, 1.5, FRAC_PI_2, 0.0),
        (5.0, 1.5, 0.0, 0.0),
        (3.0, 2.9, -2.5, 0.7),
        (40.0, 2.0, 0.7, -1.3),
        (1.0001, 1.0, 0.9, -0.4),
    ] {
        let m = turned_2x2(major, minor, theta, phi);
        let (s1, s2, ux, uy) = svd_2x2(m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32);
        assert!(
            (s1 as f64 - major).abs() < 1e-4 * major,
            "{major} {minor}: {s1}"
        );
        assert!(
            (s2 as f64 - minor).abs() < 1e-4 * major,
            "{major} {minor}: {s2}"
        );
        // Up to sign, (ux, uy) is (cos θ, sin θ).
        let along = (ux as f64 * theta.cos() + uy as f64 * theta.sin()).abs();
        let tolerance = if major / minor < 1.01 { 1e-2 } else { 1e-6 };
        assert!(
            1.0 - along < tolerance,
            "({major}, {minor}, θ {theta}, φ {phi}): ({ux}, {uy}), |cos| {along}"
        );
        // And M·Mᵀ·u = σ_major²·u, the defining property.
        let (ux, uy) = (ux as f64, uy as f64);
        let mmt = [
            m[0] * m[0] + m[1] * m[1],
            m[0] * m[2] + m[1] * m[3],
            m[2] * m[2] + m[3] * m[3],
        ];
        let l = major * major;
        let rx = mmt[0] * ux + mmt[1] * uy - l * ux;
        let ry = mmt[1] * ux + mmt[2] * uy - l * uy;
        assert!(
            rx.hypot(ry) < 1e-3 * l,
            "({major}, {minor}): residual {rx}, {ry}"
        );
    }
}

/// Where the singular values are equal every direction is a major direction,
/// and `svd_2x2` returns `(1, 0)` rather than one read from rounding.
#[test]
fn svd_2x2_direction_of_a_round_footprint_is_x() {
    for m in [[2.0f32, 0.0, 0.0, 2.0], [0.0, 3.0, -3.0, 0.0], [0.0; 4]] {
        let (_, _, ux, uy) = svd_2x2(m[0], m[1], m[2], m[3]);
        assert_eq!((ux, uy), (1.0, 0.0), "{m:?}");
    }
}

// -----------------------------------------------------------------------
// Pose-aware constructors
// -----------------------------------------------------------------------

/// Compare two warp maps pixel-by-pixel with a per-pixel tolerance.
///
/// Both maps are required to agree on which pixels are valid (NaN vs not).
fn assert_maps_equal(a: &WarpMap, b: &WarpMap, tol: f32) {
    assert_eq!(a.width(), b.width());
    assert_eq!(a.height(), b.height());
    for row in 0..a.height() {
        for col in 0..a.width() {
            let va = a.is_valid(col, row);
            let vb = b.is_valid(col, row);
            assert_eq!(va, vb, "validity mismatch at ({col}, {row})");
            if !va {
                continue;
            }
            let (ax, ay) = a.get(col, row).unwrap();
            let (bx, by) = b.get(col, row).unwrap();
            let err = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt();
            assert!(
                err < tol,
                "mismatch at ({col},{row}): ({ax},{ay}) vs ({bx},{by}), err={err}"
            );
        }
    }
}

#[test]
fn from_cameras_with_rotation_identity_matches_from_cameras() {
    // rotation-aware with identity rotation must equal the baseline.
    let src = pinhole(64, 48, 100.0);
    let dst = pinhole(64, 48, 100.0);

    let baseline = WarpMap::from_cameras(&src, &dst).unwrap();
    let rotated =
        WarpMap::from_cameras_with_rotation(&src, &dst, &RotQuaternion::identity()).unwrap();

    assert_maps_equal(&baseline, &rotated, 1e-4);
}

#[test]
fn from_cameras_with_rotation_identity_matches_from_cameras_equirect() {
    // Same invariance must hold for equirectangular / fisheye, which go
    // through the ray-based path.
    let src = simple_radial_fisheye(200, 200, 100.0, 0.0);
    let dst = equirectangular(400, 200);

    let baseline = WarpMap::from_cameras(&src, &dst).unwrap();
    let rotated =
        WarpMap::from_cameras_with_rotation(&src, &dst, &RotQuaternion::identity()).unwrap();

    assert_maps_equal(&baseline, &rotated, 1e-3);
}

#[test]
fn from_cameras_with_pose_infinity_matches_rotation_only() {
    // With depth = +INF the translation drops out of the formulation.
    let src = pinhole(64, 48, 100.0);
    let dst = pinhole(64, 48, 100.0);

    let rot = RotQuaternion::from_axis_angle(Vector3::new(0.0, 1.0, 0.0), 0.2).unwrap();
    let src_from_world = RigidTransform::new(rot.clone(), Vector3::new(0.5, -0.2, 3.0));
    let dst_from_world =
        RigidTransform::new(RotQuaternion::identity(), Vector3::new(-0.1, 0.3, 2.5));
    // Relative rotation from dst-frame to src-frame: R_sw * R_dw^T.
    let r_sd_mat =
        src_from_world.to_rotation_matrix() * dst_from_world.to_rotation_matrix().transpose();
    let r_sd = RotQuaternion::from_rotation_matrix(r_sd_mat);

    let pose_inf = WarpMap::from_cameras_with_pose(
        &src,
        &dst,
        &src_from_world,
        &dst_from_world,
        f64::INFINITY,
    )
    .unwrap();
    let rot_only = WarpMap::from_cameras_with_rotation(&src, &dst, &r_sd).unwrap();
    assert_maps_equal(&pose_inf, &rot_only, 1e-3);
}

#[test]
fn from_cameras_with_pose_coincident_pose_matches_from_cameras() {
    // If src and dst cameras sit at the same world pose, the pose
    // construction must agree with from_cameras (scene points on the
    // radius-r sphere around dst land in the same place in src).
    let src = pinhole(64, 48, 100.0);
    let dst = pinhole(64, 48, 100.0);

    let pose = RigidTransform::new(
        RotQuaternion::from_axis_angle(Vector3::new(1.0, 0.5, 0.2), 0.4).unwrap(),
        Vector3::new(2.0, -1.0, 0.5),
    );

    let baseline = WarpMap::from_cameras(&src, &dst).unwrap();
    let posed = WarpMap::from_cameras_with_pose(&src, &dst, &pose, &pose, 5.0).unwrap();
    assert_maps_equal(&baseline, &posed, 1e-2);
}

#[test]
fn from_cameras_with_pose_known_depth_synthetic_sphere() {
    // Synthetic "scene" = a sphere of radius R centered at dst camera.
    // Every dst pixel center traces a ray hitting a point on that sphere.
    // When we transform that point into src coordinates and project, we
    // should get a pixel which is in-bounds and matches the warp exactly.
    let src = pinhole(160, 120, 200.0);
    let dst = pinhole(160, 120, 200.0);

    let src_from_world = RigidTransform::new(
        RotQuaternion::from_axis_angle(Vector3::new(0.1, 1.0, 0.05), 0.15).unwrap(),
        Vector3::new(0.5, 0.0, 0.0),
    );
    let dst_from_world = RigidTransform::new(
        RotQuaternion::from_axis_angle(Vector3::new(0.0, 1.0, 0.1), -0.05).unwrap(),
        Vector3::new(0.0, 0.0, 0.0),
    );
    let radius = 10.0_f64;

    let warp =
        WarpMap::from_cameras_with_pose(&src, &dst, &src_from_world, &dst_from_world, radius)
            .unwrap();

    // Precompute R_sd and T_sd just like the implementation does.
    let r_sw = src_from_world.to_rotation_matrix();
    let r_dw = dst_from_world.to_rotation_matrix();
    let r_sd = r_sw * r_dw.transpose();
    let t_sd = src_from_world.translation - r_sd * dst_from_world.translation;

    // Spot-check the middle 80% of pixels — edges may miss src bounds.
    let w = warp.width();
    let h = warp.height();
    let mut checked = 0usize;
    for row in (h / 10)..(9 * h / 10) {
        for col in (w / 10)..(9 * w / 10) {
            if !warp.is_valid(col, row) {
                continue;
            }
            let u = col as f64 + 0.5;
            let v = row as f64 + 0.5;
            let d_dst = dst.pixel_to_ray(u, v).unwrap();
            let d_dst_vec = Vector3::new(d_dst[0], d_dst[1], d_dst[2]);
            let p_dst = radius * d_dst_vec;
            let p_src = r_sd * p_dst + t_sd;
            let (exp_x, exp_y) = src.ray_to_pixel([p_src.x, p_src.y, p_src.z]).unwrap();

            let (gx, gy) = warp.get(col, row).unwrap();
            assert!(
                (gx as f64 - exp_x).abs() < 1e-3,
                "x mismatch at ({col},{row}): got {gx}, expected {exp_x}"
            );
            assert!(
                (gy as f64 - exp_y).abs() < 1e-3,
                "y mismatch at ({col},{row}): got {gy}, expected {exp_y}"
            );
            checked += 1;
        }
    }
    assert!(checked > 100, "too few pixels in-bounds: {checked}");
}

#[test]
fn from_cameras_with_pose_baseline_comparable_to_depth() {
    // Spec: at r ≈ B_max, a small-angle approximation (rotation-only,
    // ignoring translation) errs by noticeable amounts. The exact ray
    // formula must still be pixel-accurate. We construct a synthetic
    // scene on a sphere and verify the two formulations disagree.

    let cam = pinhole(320, 240, 300.0);
    // Baseline = 0.3, depth = 1.0: comparable scale, but mild enough that
    // most pixels still project inside the image. The small-angle approx
    // (rotation-only) disagrees with the exact formulation by many
    // pixels under these conditions.
    let src_from_world =
        RigidTransform::new(RotQuaternion::identity(), Vector3::new(0.3, 0.0, 0.0));
    let dst_from_world =
        RigidTransform::new(RotQuaternion::identity(), Vector3::new(0.0, 0.0, 0.0));
    let radius = 1.0_f64;

    let exact =
        WarpMap::from_cameras_with_pose(&cam, &cam, &src_from_world, &dst_from_world, radius)
            .unwrap();
    // The rotation-only (infinite-depth) approximation ignores the
    // translation entirely — it should be obviously wrong here.
    let approx =
        WarpMap::from_cameras_with_rotation(&cam, &cam, &RotQuaternion::identity()).unwrap();

    // Find the maximum error between the two maps across valid pixels.
    let mut max_err_sq = 0.0_f32;
    let mut counted = 0usize;
    for row in (cam.height / 4)..(3 * cam.height / 4) {
        for col in (cam.width / 4)..(3 * cam.width / 4) {
            if !exact.is_valid(col, row) || !approx.is_valid(col, row) {
                continue;
            }
            let (ax, ay) = exact.get(col, row).unwrap();
            let (bx, by) = approx.get(col, row).unwrap();
            let err_sq = (ax - bx).powi(2) + (ay - by).powi(2);
            if err_sq > max_err_sq {
                max_err_sq = err_sq;
            }
            counted += 1;
        }
    }
    assert!(counted > 100);
    let max_err = max_err_sq.sqrt();
    // Sanity: the approximation should be off by many pixels. If the two
    // agreed to <0.1 px we'd know one of the two was silently ignoring
    // its inputs.
    assert!(
        max_err > 5.0,
        "rotation-only approximation should disagree with exact; got max_err={max_err} px",
    );

    // Cross-check the exact map against a hand-computed reprojection at
    // the centre pixel. src_from_world.translation = (0.3, 0, 0) means
    // src camera sits at world (-0.3, 0, 0). Ray from dst centre is
    // (0, 0, 1); at depth 1 it lands at world point (0, 0, 1). In src
    // frame: p_src = R_sw * p_w + t_sw = (0, 0, 1) + (0.3, 0, 0)
    // = (0.3, 0, 1), which projects to pixel (cx + 0.3*f, cy) =
    // (160 + 90, 120) = (250, 120).
    let cx = cam.width / 2;
    let cy = cam.height / 2;
    assert!(exact.is_valid(cx, cy));
    let (gx, gy) = exact.get(cx, cy).unwrap();
    // Allow ±1 px since (cx, cy) is the integer pixel index and the
    // ray traces from the pixel centre at (cx + 0.5, cy + 0.5).
    assert!(
        (gx - 250.5).abs() < 1.0,
        "centre sx = {gx}, expected ~250.5"
    );
    assert!(
        (gy - 120.5).abs() < 1.0,
        "centre sy = {gy}, expected ~120.5"
    );

    // The rotation-only approximation at the same pixel is the identity
    // map: pixel centre (160.5, 120.5).
    let (ax, ay) = approx.get(cx, cy).unwrap();
    assert!((ax - 160.5).abs() < 0.5);
    assert!((ay - 120.5).abs() < 0.5);
    let center_err = ((gx - ax).powi(2) + (gy - ay).powi(2)).sqrt();
    assert!(
        center_err > 50.0,
        "rotation-only vs exact must disagree by many pixels; got {center_err}"
    );
}

#[test]
fn from_cameras_with_pose_svd_still_works() {
    // compute_svd must work identically on a pose-built map.
    let src = pinhole(64, 48, 100.0);
    let dst = pinhole(64, 48, 100.0);
    let src_from_world = RigidTransform::new(
        RotQuaternion::from_axis_angle(Vector3::new(0.0, 1.0, 0.0), 0.05).unwrap(),
        Vector3::new(0.02, 0.0, 0.0),
    );
    let dst_from_world = RigidTransform::identity();
    let mut warp =
        WarpMap::from_cameras_with_pose(&src, &dst, &src_from_world, &dst_from_world, 100.0)
            .unwrap();
    assert!(!warp.has_svd());
    warp.compute_svd();
    assert!(warp.has_svd());

    // Singular values must be finite and positive somewhere away from
    // the boundary.
    let svd = warp.svd().unwrap();
    let idx = (24 * 64 + 32) as usize;
    assert!(svd.sigma_major[idx].is_finite() && svd.sigma_major[idx] > 0.0);
    assert!(svd.sigma_minor[idx].is_finite() && svd.sigma_minor[idx] > 0.0);
}

#[test]
fn from_cameras_with_pose_equirect_dst() {
    // Equirectangular dst: every ray is valid and all pixels with a
    // proper src projection should be in-bounds.
    let src = pinhole(200, 200, 100.0);
    let dst = equirectangular(400, 200);
    let pose = RigidTransform::identity();

    let warp = WarpMap::from_cameras_with_pose(&src, &dst, &pose, &pose, 1e6).unwrap();

    // Centre of equirect (forward) must be valid in src.
    let cx = warp.width() / 2;
    let cy = warp.height() / 2;
    assert!(warp.is_valid(cx, cy));
}

// -----------------------------------------------------------------------
// get_jacobian / compute_jacobians (Phase 3B analytic Jacobian)
// -----------------------------------------------------------------------

/// Central-difference reference computation of the per-pixel 2x2 Jacobian for
/// an arbitrary warp map, mirroring the implementation in `jacobian_at`.
fn ref_jacobian_at(map: &WarpMap, col: u32, row: u32) -> [[f32; 2]; 2] {
    let w = map.width() as i32;
    let h = map.height() as i32;
    let c = col as i32;
    let r = row as i32;
    if c == 0 || c >= w - 1 || r == 0 || r >= h - 1 {
        return [[1.0, 0.0], [0.0, 1.0]];
    }
    let (xl, yl) = map.get((c - 1) as u32, r as u32).unwrap();
    let (xr, yr) = map.get((c + 1) as u32, r as u32).unwrap();
    let (xt, yt) = map.get(c as u32, (r - 1) as u32).unwrap();
    let (xb, yb) = map.get(c as u32, (r + 1) as u32).unwrap();
    if [xl, yl, xr, yr, xt, yt, xb, yb].iter().any(|v| v.is_nan()) {
        return [[1.0, 0.0], [0.0, 1.0]];
    }
    [
        [(xr - xl) * 0.5, (xb - xt) * 0.5],
        [(yr - yl) * 0.5, (yb - yt) * 0.5],
    ]
}

#[test]
fn get_jacobian_matches_central_difference_on_pose_warp() {
    // A pose-built warp gives a smoothly varying Jacobian that's not the
    // identity, exercising the non-trivial central-difference path.
    let src = pinhole(200, 150, 200.0);
    let dst = pinhole(200, 150, 220.0);
    let mut warp = WarpMap::from_cameras(&src, &dst).unwrap();
    warp.compute_jacobians();

    for row in [10, 50, 100u32] {
        for col in [10, 50, 100, 150u32] {
            let got = warp.get_jacobian(col, row).unwrap();
            let want = ref_jacobian_at(&warp, col, row);
            for i in 0..2 {
                for j in 0..2 {
                    let d = (got[i][j] - want[i][j]).abs();
                    assert!(
                        d < 1e-6,
                        "J[{i}][{j}] mismatch at ({col},{row}): got={} want={}",
                        got[i][j],
                        want[i][j]
                    );
                }
            }
        }
    }
}

#[test]
fn compute_svd_populates_jacobians_matching_compute_jacobians() {
    // compute_svd() must populate the raw Jacobian as a free by-product, and
    // must match what compute_jacobians() would produce — on a non-trivial pose
    // warp where J is not identity, so a future refactor that splits the two
    // paths can't silently drift. (The previous version of this test only
    // checked an identity warp, which trivially passes for any reasonable code.)
    let src = pinhole(200, 150, 200.0);
    let dst = pinhole(200, 150, 220.0);

    let mut warp_svd = WarpMap::from_cameras(&src, &dst).unwrap();
    assert!(!warp_svd.has_jacobians());
    warp_svd.compute_svd();
    assert!(warp_svd.has_jacobians());

    let mut warp_jac = WarpMap::from_cameras(&src, &dst).unwrap();
    warp_jac.compute_jacobians();

    for row in [10, 50, 100u32] {
        for col in [10, 50, 100, 150u32] {
            let j_svd = warp_svd.get_jacobian(col, row).unwrap();
            let j_jac = warp_jac.get_jacobian(col, row).unwrap();
            assert_eq!(j_svd, j_jac, "({col},{row}): SVD path vs jacobian path");
        }
    }
}

#[test]
fn compute_jacobians_and_compute_svd_are_idempotent() {
    let cam = pinhole(64, 48, 100.0);
    let mut warp = WarpMap::from_cameras(&cam, &cam).unwrap();
    warp.compute_jacobians();
    let j_before = warp.get_jacobian(30, 20).unwrap();
    warp.compute_jacobians(); // second call is a no-op (jacobians already set)
    assert_eq!(warp.get_jacobian(30, 20).unwrap(), j_before);

    // compute_svd() is symmetrically idempotent (was a regression risk: the
    // previous compute_svd had no early-exit guard while compute_jacobians did).
    let mut warp_svd = WarpMap::from_cameras(&cam, &cam).unwrap();
    warp_svd.compute_svd();
    let (smaj, smin, dx, dy) = warp_svd.get_svd(30, 20).unwrap();
    warp_svd.compute_svd(); // no-op
    let (smaj2, smin2, dx2, dy2) = warp_svd.get_svd(30, 20).unwrap();
    assert_eq!((smaj, smin, dx, dy), (smaj2, smin2, dx2, dy2));
}

#[test]
fn get_jacobian_boundary_uses_one_sided_differences() {
    // Boundary pixels of a non-trivial warp use a **one-sided** difference —
    // not the previous identity fallback that silently injected the wrong scale
    // for ~20% of patch support pixels (the boundary ring on a default 24×24
    // patch with GaussianDisk{sigma:0.6} weights). Verify by comparing to a
    // hand-rolled one-sided central reference at the four image corners.
    let src = pinhole(200, 150, 200.0);
    let dst = pinhole(200, 150, 220.0);
    let mut warp = WarpMap::from_cameras(&src, &dst).unwrap();
    warp.compute_jacobians();

    let w = warp.width();
    let h = warp.height();
    for (col, row) in [
        (0u32, 0u32),
        (w - 1, 0),
        (0, h - 1),
        (w - 1, h - 1),
        (0, 75),
        (199, 75),
        (100, 0),
        (100, 149),
    ] {
        let got = warp.get_jacobian(col, row).unwrap();
        let want = ref_one_sided_jacobian_at(&warp, col, row);
        for i in 0..2 {
            for j in 0..2 {
                let d = (got[i][j] - want[i][j]).abs();
                assert!(
                    d < 1e-6,
                    "boundary J[{i}][{j}] mismatch at ({col},{row}): \
                     got={} want={} (not identity {})",
                    got[i][j],
                    want[i][j],
                    if i == j { 1.0 } else { 0.0 },
                );
            }
        }
        // And: the value is NOT the old identity fallback — the test would be
        // hollow if the one-sided FD happened to be identity at the corners too.
        // For these pinhole-pose warps the off-diagonal is tiny but the diagonal
        // is meaningfully non-1 (focals differ).
        assert!(
            (got[0][0] - 1.0).abs() > 1e-4 || (got[1][1] - 1.0).abs() > 1e-4,
            "boundary J at ({col},{row}) collapsed to identity — test fixture is too benign"
        );
    }

    // Identity warp's boundary one-sided FD is still identity (1.0 on diagonals,
    // 0 off), so a benign caller doesn't regress.
    let cam = pinhole(16, 16, 100.0);
    let mut idw = WarpMap::from_cameras(&cam, &cam).unwrap();
    idw.compute_jacobians();
    assert_eq!(idw.get_jacobian(0, 0).unwrap(), [[1.0, 0.0], [0.0, 1.0]]);
    assert_eq!(idw.get_jacobian(15, 15).unwrap(), [[1.0, 0.0], [0.0, 1.0]]);
}

/// One-sided / central-difference reference on the warp coords, matching
/// `WarpMap::jacobian_at`'s convention. Used to validate the boundary handling.
fn ref_one_sided_jacobian_at(warp: &WarpMap, col: u32, row: u32) -> [[f32; 2]; 2] {
    let w = warp.width();
    let h = warp.height();
    let (xl, xr, col_den) = if col == 0 {
        (col, col + 1, 1.0)
    } else if col == w - 1 {
        (col - 1, col, 1.0)
    } else {
        (col - 1, col + 1, 2.0)
    };
    let (yt, yb, row_den) = if row == 0 {
        (row, row + 1, 1.0)
    } else if row == h - 1 {
        (row - 1, row, 1.0)
    } else {
        (row - 1, row + 1, 2.0)
    };
    let (sx_l, sy_l) = warp.get(xl, row).unwrap();
    let (sx_r, sy_r) = warp.get(xr, row).unwrap();
    let (sx_t, sy_t) = warp.get(col, yt).unwrap();
    let (sx_b, sy_b) = warp.get(col, yb).unwrap();
    [
        [(sx_r - sx_l) / col_den, (sx_b - sx_t) / row_den],
        [(sy_r - sy_l) / col_den, (sy_b - sy_t) / row_den],
    ]
}

// ---------------------------------------------------------------------------
// Serial / parallel row-loop selection (`parallelize_rows`)
// ---------------------------------------------------------------------------

/// Run `f` on a rayon worker thread (the nested-caller situation every patch
/// kernel is in) and return its result. The outer range is wide enough that
/// rayon actually splits the job onto the pool — a one-element `par_iter` can
/// be run inline on the (non-worker) calling thread.
fn on_rayon_worker<T: Send>(f: impl Fn() -> T + Sync + Send) -> T {
    use rayon::prelude::*;
    let mut out: Vec<T> = (0..64usize)
        .into_par_iter()
        .map(|_| {
            assert!(
                rayon::current_thread_index().is_some(),
                "test helper must run inside the rayon pool"
            );
            f()
        })
        .collect();
    out.pop().expect("one result")
}

#[test]
fn parallelize_rows_needs_both_size_and_idle_parallelism() {
    for min in [REMAP_PAR_MIN_PIXELS, SVD_PAR_MIN_PIXELS, MAP_PAR_MIN_PIXELS] {
        // Small destination: never worth the pool, in or out of it.
        assert!(!parallelize_rows(min, min));
        assert!(!on_rayon_worker(|| parallelize_rows(min, min)));
        // Large destination: parallel from a plain caller, serial from a
        // rayon worker (the pool is already saturated by the outer loop).
        assert!(parallelize_rows(min + 1, min));
        assert!(!on_rayon_worker(|| parallelize_rows(min + 1, min)));
    }
    // The localizer's context tile at the bench's widened search, 50x50 =
    // 2500 px, from a plain caller: its remap goes to the pool, its SVD and
    // its coordinate rows do not.
    assert!(parallelize_rows(50 * 50, REMAP_PAR_MIN_PIXELS));
    assert!(!parallelize_rows(50 * 50, SVD_PAR_MIN_PIXELS));
    assert!(!parallelize_rows(50 * 50, MAP_PAR_MIN_PIXELS));
}

#[test]
fn serial_and_parallel_paths_are_bit_identical() {
    // A destination over every pass's threshold so the plain-caller path
    // really does go parallel, with a non-trivial (distorted) warp so the
    // Jacobians and SVD are not the identity everywhere.
    let src = simple_radial(320, 240, 260.0, -0.2);
    let dst = pinhole(320, 240, 260.0);
    for min in [REMAP_PAR_MIN_PIXELS, SVD_PAR_MIN_PIXELS, MAP_PAR_MIN_PIXELS] {
        assert!(
            parallelize_rows(320 * 240, min),
            "test needs the parallel path"
        );
    }

    let build = || {
        let mut m = WarpMap::from_cameras(&src, &dst).unwrap();
        m.compute_svd();
        let mut j = WarpMap::from_cameras(&src, &dst).unwrap();
        j.compute_jacobians();
        let svd = m.svd().expect("computed");
        (
            m.data.clone(),
            svd.sigma_major.clone(),
            svd.sigma_minor.clone(),
            svd.source_major_dir.clone(),
            m.jacobians.clone().expect("svd populates jacobians"),
            j.jacobians.clone().expect("computed"),
        )
    };

    let par = build();
    let ser = on_rayon_worker(build);
    // Bit-identical: the parallel paths are row-ordered map/reduces, so
    // switching execution strategy cannot change a single float.
    assert_eq!(par.0, ser.0, "warp coords");
    assert_eq!(par.1, ser.1, "sigma_major");
    assert_eq!(par.2, ser.2, "sigma_minor");
    assert_eq!(par.3, ser.3, "source_major_dir");
    assert_eq!(par.4, ser.4, "jacobians (via compute_svd)");
    assert_eq!(par.5, ser.5, "jacobians (via compute_jacobians)");
}

/// A patch facing a pinhole camera square on: one grid px of a 24-px core of
/// a 1-unit patch at depth 4 under a 500 px focal length is 125 / 24 image px
/// along each axis. On a slanted patch the Jacobian agrees with the finite
/// difference across the four middle texels of the warp map the tile is
/// rendered through.
#[test]
fn the_grid_jacobian_is_the_warps_at_the_tile_centre() {
    use nalgebra::Point3;
    let camera = CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 500.0,
            focal_length_y: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    let pose = RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let square = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, -4.0),
        Vector3::z(),
        Vector3::y(),
        [0.5, 0.5],
    );
    let j = patch_grid_jacobian(&square, &camera, &pose, 24).expect("in front of the camera");
    let s = 125.0 / 24.0;
    assert!(
        (j[0][0] - s).abs() < 1e-9 && (j[1][1] - s).abs() < 1e-9,
        "{j:?}"
    );
    assert!(j[0][1].abs() < 1e-9 && j[1][0].abs() < 1e-9, "{j:?}");

    let slanted = OrientedPatch::from_center_normal(
        Point3::new(0.2, -0.1, -4.0),
        Vector3::new(0.3, 0.0, 1.0),
        Vector3::y(),
        [0.5, 0.5],
    );
    let j = patch_grid_jacobian(&slanted, &camera, &pose, 24).expect("in front of the camera");
    let map = WarpMap::from_patch(&slanted, &camera, &pose, 24);
    let at = |col: u32, row: u32| {
        let (x, y) = map.get(col, row).unwrap();
        [f64::from(x), f64::from(y)]
    };
    let (p00, p10, p01, p11) = (at(11, 11), at(12, 11), at(11, 12), at(12, 12));
    for k in 0..2 {
        let by_col = ((p10[k] - p00[k]) + (p11[k] - p01[k])) / 2.0;
        let by_row = ((p01[k] - p00[k]) + (p11[k] - p10[k])) / 2.0;
        assert!((j[k][0] - by_col).abs() < 1e-3, "{j:?}");
        assert!((j[k][1] - by_row).abs() < 1e-3, "{j:?}");
    }

    // Behind the camera, nothing projects.
    let behind = OrientedPatch {
        center: Point3::new(0.0, 0.0, 4.0),
        ..square
    };
    assert_eq!(patch_grid_jacobian(&behind, &camera, &pose, 24), None);
}

/// An equirectangular camera's `x` wraps at the longitude `±π`. A patch
/// directly behind a 2000 × 1000 panorama straddles that seam: its left middle
/// texels land near `x = 2000` and its right ones near `x = 0`. Each `x`
/// difference is brought into `±π·fx`, so its Jacobian is the one the same
/// patch has turned to face the camera from in front, about 3.3 image px per
/// grid px, not the width of the panorama.
#[test]
fn the_grid_jacobian_wraps_across_the_equirectangular_seam() {
    use nalgebra::Point3;
    let camera = CameraIntrinsics {
        model: CameraModel::Equirectangular,
        width: 2000,
        height: 1000,
        rolling_shutter: None,
    };
    let pose = RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let front = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, -4.0),
        Vector3::z(),
        Vector3::y(),
        [0.5, 0.5],
    );
    let behind = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, 4.0),
        -Vector3::z(),
        Vector3::y(),
        [0.5, 0.5],
    );
    // The seam does run between the middle texels.
    let (left, w) = behind.corner_homogeneous(-1.0 / 24.0, 0.0);
    let (right, _) = behind.corner_homogeneous(1.0 / 24.0, 0.0);
    let [xl, _] = camera.project_homogeneous(&pose, left, w).unwrap();
    let [xr, _] = camera.project_homogeneous(&pose, right, w).unwrap();
    assert!((xl - xr).abs() > 1000.0, "{xl} {xr}");

    let j_front = patch_grid_jacobian(&front, &camera, &pose, 24).expect("projects");
    let j_behind = patch_grid_jacobian(&behind, &camera, &pose, 24).expect("projects");
    let expected = camera.focal_lengths().0 / 24.0 / 4.0;
    assert!(
        (j_front[0][0].abs() - expected).abs() < 1e-3 * expected,
        "{j_front:?}"
    );
    for k in 0..2 {
        for l in 0..2 {
            assert!(
                (j_behind[k][l] - j_front[k][l]).abs() < 1e-9,
                "{j_behind:?} {j_front:?}"
            );
        }
    }
}

/// A front-facing and a seam-straddling square at depth 4 before a
/// 2000 × 1000 panorama, and the camera's pose: the same square seen ahead of
/// the camera and directly behind it, where its middle texels land either side
/// of the `±180°` seam.
fn seam_fixture() -> (
    CameraIntrinsics,
    RigidTransform,
    OrientedPatch,
    OrientedPatch,
) {
    use nalgebra::Point3;
    let camera = equirectangular(2000, 1000);
    let pose = RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let front = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, -4.0),
        Vector3::z(),
        Vector3::y(),
        [0.5, 0.5],
    );
    let behind = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, 4.0),
        -Vector3::z(),
        Vector3::y(),
        [0.5, 0.5],
    );
    (camera, pose, front, behind)
}

/// A `from_patch` map whose texels straddle an equirectangular camera's seam
/// takes each `x` difference the short way round, so the texels either side
/// of the seam have the same Jacobian and SVD as their neighbours, about
/// `fx / 24 / 4 ≈ 3.3` image px per grid px, and the same as the square has
/// ahead of the camera.
#[test]
fn from_patch_svd_wraps_across_the_equirectangular_seam() {
    let (camera, pose, front, behind) = seam_fixture();
    let mut map = WarpMap::from_patch(&behind, &camera, &pose, 24);
    // The seam does run between the middle columns.
    let (xl, _) = map.get(11, 12).unwrap();
    let (xr, _) = map.get(12, 12).unwrap();
    assert!((xl - xr).abs() > 1000.0, "{xl} {xr}");

    map.compute_svd();
    let mut ahead = WarpMap::from_patch(&front, &camera, &pose, 24);
    ahead.compute_svd();
    let expected = (camera.focal_lengths().0 / 24.0 / 4.0) as f32;
    for row in 1..23 {
        for col in 10..14 {
            let j = map.get_jacobian(col, row).unwrap();
            let neighbour = map.get_jacobian(7, row).unwrap();
            let j_ahead = ahead.get_jacobian(col, row).unwrap();
            for k in 0..2 {
                for l in 0..2 {
                    assert!(
                        (j[k][l] - neighbour[k][l]).abs() < 0.05 * expected,
                        "({col}, {row}) {j:?} vs {neighbour:?}"
                    );
                    assert!(
                        (j[k][l] - j_ahead[k][l]).abs() < 0.05 * expected,
                        "({col}, {row}) {j:?} vs ahead {j_ahead:?}"
                    );
                }
            }
            let (s_major, s_minor, _, _) = map.get_svd(col, row).unwrap();
            let (n_major, n_minor, _, _) = map.get_svd(7, row).unwrap();
            assert!(
                (s_major - n_major).abs() < 0.05 * expected
                    && (s_minor - n_minor).abs() < 0.05 * expected,
                "({col}, {row}) {s_major} {s_minor} vs {n_major} {n_minor}"
            );
            assert!((s_major - expected).abs() < 0.1 * expected, "{s_major}");
        }
    }

    // `compute_jacobians` goes through the same per-pixel difference.
    let mut jac_only = WarpMap::from_patch(&behind, &camera, &pose, 24);
    jac_only.compute_jacobians();
    assert_eq!(
        jac_only.get_jacobian(11, 12).unwrap(),
        map.get_jacobian(11, 12).unwrap()
    );
}

/// A tile mip-sampled at about one image px per texel reads pyramid level 0
/// throughout, whether it straddles the equirectangular seam or not: the
/// texels beside the seam do not read the coarsest level.
#[test]
fn a_tile_straddling_the_seam_picks_the_same_mip_level_as_one_ahead() {
    use crate::camera::remap::mip_level_for_sigma;
    let (camera, pose, front, behind) = seam_fixture();
    // fx / 96 / 4 ≈ 0.83 image px per texel: level 0.
    let num_levels = 11;
    for patch in [&front, &behind] {
        let mut map = WarpMap::from_patch(patch, &camera, &pose, 96);
        map.compute_svd();
        for row in 0..96 {
            for col in 0..96 {
                let (s_major, _, _, _) = map.get_svd(col, row).unwrap();
                assert_eq!(
                    mip_level_for_sigma(s_major, num_levels),
                    0,
                    "({col}, {row}) sigma {s_major}"
                );
            }
        }
    }
}

/// Only an equirectangular source wraps; a map built from raw data, or with a
/// perspective source, keeps the plain difference, so a jump of a panorama's
/// width between texels still reads as one.
#[test]
fn only_an_equirectangular_source_wraps_x_differences() {
    let mut raw = WarpMap::new(2, 2, vec![1999.0, 0.0, 1.0, 0.0, 1999.0, 1.0, 1.0, 1.0]).unwrap();
    raw.compute_jacobians();
    assert_eq!(raw.get_jacobian(0, 0).unwrap()[0][0], -1998.0);

    let (camera, pose, _, behind) = seam_fixture();
    let map = WarpMap::from_patch(&behind, &camera, &pose, 24);
    assert!(map.x_period.is_some());
    let map = WarpMap::from_cameras(&camera, &pinhole(64, 48, 50.0)).unwrap();
    assert!(map.x_period.is_some());
    let map = WarpMap::from_cameras(&pinhole(64, 48, 50.0), &camera).unwrap();
    assert!(map.x_period.is_none());
}

/// The singular values of a 2×2 matrix: a rotation keeps both at 1, a scaling
/// gives its two factors larger first, and a matrix of rank 1 has a smallest
/// of 0.
#[test]
fn singular_values_of_a_2x2_matrix() {
    let close = |got: [f64; 2], want: [f64; 2]| {
        assert!(
            (got[0] - want[0]).abs() < 1e-12 && (got[1] - want[1]).abs() < 1e-12,
            "{got:?}"
        );
    };
    let (s, c) = 0.3f64.sin_cos();
    close(singular_values_2x2([[c, -s], [s, c]]), [1.0, 1.0]);
    close(singular_values_2x2([[2.0, 0.0], [0.0, -5.0]]), [5.0, 2.0]);
    close(singular_values_2x2([[3.0, 4.0], [0.0, 0.0]]), [5.0, 0.0]);
}

#[test]
fn new_refuses_data_of_another_length() {
    assert_eq!(
        WarpMap::new(3, 2, vec![0.0; 11]).err(),
        Some(WarpMapError::DataLength {
            width: 3,
            height: 2,
            len: 11,
        })
    );
    // A dimension product past `usize` is refused, not wrapped round.
    assert!(WarpMap::new(u32::MAX, u32::MAX, Vec::new()).is_err());
    let map = WarpMap::new(3, 2, vec![0.5; 12]).expect("the length fits");
    assert_eq!((map.width(), map.height()), (3, 2));
}

#[test]
fn accessors_answer_none_past_the_map_or_without_their_data() {
    // 3 x 2: pixel (col, row) maps to (10 * col, 100 * row), so a column past
    // the width would read the next row's pair if the bounds went unchecked.
    let data: Vec<f32> = (0..2u32)
        .flat_map(|row| (0..3u32).flat_map(move |col| [10.0 * col as f32, 100.0 * row as f32]))
        .collect();
    let mut map = WarpMap::new(3, 2, data).unwrap();
    assert_eq!(map.get(2, 1), Some((20.0, 100.0)));
    assert_eq!(map.get(3, 0), None);
    assert_eq!(map.get(0, 2), None);
    assert!(map.is_valid(2, 1));
    assert!(!map.is_valid(3, 0));
    assert!(!map.is_valid(0, 2));

    assert_eq!(map.get_svd(0, 0), None);
    assert_eq!(map.get_jacobian(0, 0), None);
    map.compute_jacobians();
    assert_eq!(map.get_svd(0, 0), None);
    assert_eq!(map.get_jacobian(1, 1), Some([[10.0, 0.0], [0.0, 100.0]]));
    assert_eq!(map.get_jacobian(3, 0), None);
    map.compute_svd();
    let (sigma_major, sigma_minor, _, _) = map.get_svd(1, 1).unwrap();
    assert!((sigma_major - 100.0).abs() < 1e-3 && (sigma_minor - 10.0).abs() < 1e-3);
    assert_eq!(map.get_svd(0, 2), None);
}

#[test]
fn no_map_has_a_side_of_0_or_past_the_largest() {
    use crate::camera::image::{ImageSizeError, MAX_IMAGE_SIDE};
    let camera = |width, height| CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 4.0,
            focal_length_y: 4.0,
            principal_point_x: 2.0,
            principal_point_y: 2.0,
        },
        width,
        height,
        rolling_shutter: None,
    };
    let source = camera(4, 4);
    let still = RotQuaternion::identity();
    let pose = RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], [0.0; 3]);
    let refused = |width, height, size: ImageSizeError| {
        let dst = camera(width, height);
        for (constructor, map) in [
            ("new", WarpMap::new(width, height, Vec::new())),
            ("from_cameras", WarpMap::from_cameras(&source, &dst)),
            (
                "from_cameras_with_rotation",
                WarpMap::from_cameras_with_rotation(&source, &dst, &still),
            ),
            (
                "from_cameras_with_pose",
                WarpMap::from_cameras_with_pose(&source, &dst, &pose, &pose, 1.0),
            ),
        ] {
            assert_eq!(
                map.err(),
                Some(WarpMapError::Size(size)),
                "{constructor} {width} x {height}"
            );
        }
    };
    for (width, height) in [(0, 4), (4, 0), (0, 0)] {
        refused(width, height, ImageSizeError::Empty { width, height });
    }
    // Refused before the map's data is allocated.
    let side = MAX_IMAGE_SIDE + 1;
    for (width, height) in [(side, 1), (1, side), (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE)] {
        let too_large = ImageSizeError::TooLarge {
            width: width.into(),
            height: height.into(),
        };
        refused(width, height, too_large);
    }
    // A source camera with no pixels has nothing to sample.
    let map = WarpMap::from_cameras(&camera(0, 4), &source).unwrap();
    assert!((0..4).all(|i| !map.is_valid(i, i)));
}
