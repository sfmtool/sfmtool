// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use crate::*;
use ndarray::Array2;
use std::collections::BTreeMap;

/// What `err`, an error of reading the file at `path`, says is wrong with it,
/// checking that it names the file.
fn problem_in(err: CamRigError, path: &std::path::Path) -> CamRigError {
    match err {
        CamRigError::InFile {
            path: named,
            source,
        } if named == path => *source,
        other => panic!("{other:?} does not name {}", path.display()),
    }
}

// ── Construction helpers ────────────────────────────────────────────

fn pinhole(width: u32, height: u32, fx: f64, fy: f64, cx: f64, cy: f64) -> CamRigCamera {
    let mut parameters = BTreeMap::new();
    parameters.insert("focal_length_x".into(), fx);
    parameters.insert("focal_length_y".into(), fy);
    parameters.insert("principal_point_x".into(), cx);
    parameters.insert("principal_point_y".into(), cy);
    CamRigCamera {
        model: "PINHOLE".into(),
        width,
        height,
        parameters,
    }
}

fn opencv_fisheye(width: u32, height: u32) -> CamRigCamera {
    let mut parameters = BTreeMap::new();
    // kerry_park calibration values.
    parameters.insert("focal_length_x".into(), 129.1499937015594);
    parameters.insert("focal_length_y".into(), 129.2573627423474);
    parameters.insert("principal_point_x".into(), 240.0);
    parameters.insert("principal_point_y".into(), 240.0);
    parameters.insert("radial_distortion_k1".into(), 0.038113353966529886);
    parameters.insert("radial_distortion_k2".into(), -0.00800851799065643);
    parameters.insert("radial_distortion_k3".into(), 0.008329720504707577);
    parameters.insert("radial_distortion_k4".into(), -0.0026901578801066814);
    CamRigCamera {
        model: "OPENCV_FISHEYE".into(),
        width,
        height,
        parameters,
    }
}

/// Quaternion `[w, x, y, z]` for a rotation of `angle` radians about a
/// unit axis.
fn quat_axis_angle(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let h = angle / 2.0;
    let s = h.sin();
    [h.cos(), axis[0] * s, axis[1] * s, axis[2] * s]
}

/// Shortest-arc quaternion rotating `−Z` — the canonical sensor's forward
/// axis — onto the unit vector `d`.
fn shortest_arc_from_neg_z(d: [f64; 3]) -> [f64; 4] {
    let dot = -d[2]; // (−Z) · d
    if dot > 0.999_999 {
        return [1.0, 0.0, 0.0, 0.0]; // already looking along d
    }
    if dot < -0.999_999 {
        return [0.0, 1.0, 0.0, 0.0]; // d = +Z: 180° about X
    }
    // Half-way quaternion: q = normalize([1 + dot, cross(−Z, d)]).
    let q = [1.0 + dot, d[1], -d[0], 0.0];
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

/// `n` near-uniform unit directions via the Fibonacci sphere.
fn fibonacci_sphere(n: usize) -> Vec<[f64; 3]> {
    let golden = std::f64::consts::PI * (1.0 + 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f64;
            [r * theta.cos(), y, r * theta.sin()]
        })
        .collect()
}

/// Assemble columnar sensor pose arrays from a list of `(w,x,y,z)`
/// quaternions and `(x,y,z)` translations.
fn pose_arrays(quats: &[[f64; 4]], trans: &[[f64; 3]]) -> (Array2<f64>, Array2<f64>) {
    let s = quats.len();
    let q: Vec<f64> = quats.iter().flatten().copied().collect();
    let t: Vec<f64> = trans.iter().flatten().copied().collect();
    (
        Array2::from_shape_vec((s, 4), q).unwrap(),
        Array2::from_shape_vec((s, 3), t).unwrap(),
    )
}

fn metadata(
    name: &str,
    sensor_count: usize,
    camera_count: usize,
    rig_type: &str,
    rig_attributes: serde_json::Value,
) -> CamRigMetadata {
    CamRigMetadata {
        version: CAMRIG_FORMAT_VERSION,
        name: name.into(),
        sensor_count: sensor_count as u32,
        camera_count: camera_count as u32,
        rig_type: rig_type.into(),
        rig_attributes,
    }
}

// ── Rig builders for the three target rig families ──────────────────

/// A single free-floating camera (1 sensor).
fn single_camera_rig() -> CamRigData {
    let cameras = vec![pinhole(640, 480, 500.0, 500.0, 320.0, 240.0)];
    let (quaternions_wxyz, translations_xyz) =
        pose_arrays(&[[1.0, 0.0, 0.0, 0.0]], &[[0.0, 0.0, 0.0]]);
    CamRigData {
        metadata: metadata("single", 1, 1, "generic", serde_json::json!({})),
        content_hash: CamRigContentHash::default(),
        cameras,
        sensor_image_patterns: vec!["image_%04d.jpg".into()],
        camera_indexes: vec![0],
        quaternions_wxyz,
        translations_xyz,
    }
}

/// A stereo pair: two side-by-side pinhole sensors with parallel optical
/// axes, offset along X by the baseline. Both share one intrinsic.
fn stereo_pair_rig() -> CamRigData {
    let cameras = vec![pinhole(1280, 960, 900.0, 900.0, 640.0, 480.0)];
    let baseline_m = 0.12;
    // Parallel axes ⇒ both sensors keep identity rotation. The right
    // sensor's optical centre sits at +baseline in X, so its
    // sensor_from_rig translation is -baseline in X.
    let quats = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
    let trans = [[0.0, 0.0, 0.0], [-baseline_m, 0.0, 0.0]];
    let (quaternions_wxyz, translations_xyz) = pose_arrays(&quats, &trans);
    CamRigData {
        metadata: metadata(
            "stereo",
            2,
            1,
            "stereo_pair",
            serde_json::json!({ "baseline_m": baseline_m }),
        ),
        content_hash: CamRigContentHash::default(),
        cameras,
        sensor_image_patterns: vec!["left/image_%04d.jpg".into(), "right/image_%04d.jpg".into()],
        camera_indexes: vec![0, 0],
        quaternions_wxyz,
        translations_xyz,
    }
}

/// A back-to-back fisheye pair, as `sfm insv2rig` extracts: the right
/// sensor faces opposite the left, offset by a small baseline. Canonical
/// convention: sensors look down −Z, so the rear lens sits along **+Z** of
/// the reference sensor (the 180°-about-Y rotation is S-invariant; only the
/// baseline's sign flipped relative to the COLMAP-convention rig).
fn insv2_rig() -> CamRigData {
    // Both sensors share one fisheye intrinsic (camera pool size 1).
    let cameras = vec![opencv_fisheye(480, 480)];
    let baseline_m = 0.0307;
    let quats = [
        [1.0, 0.0, 0.0, 0.0], // left: reference, identity
        [0.0, 0.0, 1.0, 0.0], // right: 180° about Y (S-invariant)
    ];
    let trans = [[0.0, 0.0, 0.0], [0.0, 0.0, baseline_m]];
    let (quaternions_wxyz, translations_xyz) = pose_arrays(&quats, &trans);
    CamRigData {
        metadata: metadata(
            "insv2_x5",
            2,
            1,
            "fisheye_360",
            serde_json::json!({ "baseline_m": baseline_m }),
        ),
        content_hash: CamRigContentHash::default(),
        cameras,
        sensor_image_patterns: vec![
            "fisheye_left/image_%04d.jpg".into(),
            "fisheye_right/image_%04d.jpg".into(),
        ],
        camera_indexes: vec![0, 0],
        quaternions_wxyz,
        translations_xyz,
    }
}

/// A six-face cubemap, as `sfm pano2rig` produces: six co-centric
/// pinhole faces (front/right/back/left/top/bottom). Canonical convention:
/// the reference face looks down rig −Z; relative to the COLMAP-convention
/// rig the Y-rotation signs are S-conjugated (`S·Ry(θ)·S = Ry(−θ)`) while
/// the X-rotations are S-invariant (`S·Rx(θ)·S = Rx(θ)`).
fn cubemap_rig(face_size: u32) -> CamRigData {
    // 90° FOV per face ⇒ fx = fy = face_size / 2.
    let f = face_size as f64 / 2.0;
    let c = face_size as f64 / 2.0;
    let cameras = vec![pinhole(face_size, face_size, f, f, c, c)];
    let q = std::f64::consts::FRAC_PI_2;
    let quats = [
        [1.0, 0.0, 0.0, 0.0],                 // front (reference)
        quat_axis_angle([0.0, 1.0, 0.0], -q), // right: -90° about Y
        [0.0, 0.0, 1.0, 0.0],                 // back: 180° about Y
        quat_axis_angle([0.0, 1.0, 0.0], q),  // left: +90° about Y
        quat_axis_angle([1.0, 0.0, 0.0], -q), // top: -90° about X
        quat_axis_angle([1.0, 0.0, 0.0], q),  // bottom: +90° about X
    ];
    let trans = [[0.0; 3]; 6];
    let (quaternions_wxyz, translations_xyz) = pose_arrays(&quats, &trans);
    let names = ["front", "right", "back", "left", "top", "bottom"]
        .iter()
        .map(|s| format!("{s}/frame_%04d.jpg"))
        .collect();
    CamRigData {
        metadata: metadata("cubemap", 6, 1, "cubemap", serde_json::json!({})),
        content_hash: CamRigContentHash::default(),
        cameras,
        sensor_image_patterns: names,
        camera_indexes: vec![0; 6],
        quaternions_wxyz,
        translations_xyz,
    }
}

/// A spherical tile rig: `n` co-centric pinhole tiles discretising the
/// sphere. All tiles share one pinhole camera; only rotation varies;
/// translations are all zero. Sensors are anonymous.
fn spherical_tile_rig(n: usize, overlap_factor: f64) -> CamRigData {
    let directions = fibonacci_sphere(n);
    // Synthetic-but-plausible sizing (see specs/core/spherical/spherical-tiles-rig.md).
    let nn_angle = (4.0 * std::f64::consts::PI / n as f64).sqrt();
    let half_fov_rad = 0.5 * nn_angle * overlap_factor;
    let arc_per_pixel = nn_angle / 16.0;
    let patch_size = ((2.0 * half_fov_rad / arc_per_pixel).ceil() as u32).max(5);
    let f = (patch_size as f64 / 2.0) / half_fov_rad.tan();
    let c = patch_size as f64 / 2.0;
    let atlas_cols = (n as f64).sqrt().ceil() as u32;

    let cameras = vec![pinhole(patch_size, patch_size, f, f, c, c)];
    let quats: Vec<[f64; 4]> = directions
        .iter()
        .map(|&d| shortest_arc_from_neg_z(d))
        .collect();
    let trans = vec![[0.0; 3]; n];
    let (quaternions_wxyz, translations_xyz) = pose_arrays(&quats, &trans);

    let attributes = serde_json::json!({
        "n": n,
        "arc_per_pixel": arc_per_pixel,
        "overlap_factor": overlap_factor,
        "half_fov_rad": half_fov_rad,
        "patch_size": patch_size,
        "atlas_cols": atlas_cols,
        "centre": [0.0, 0.0, 0.0],
        "measured_max_nn_angle": nn_angle,
        "measured_max_coverage_angle": 0.5 * nn_angle,
        "relax_seed": 42,
    });
    CamRigData {
        metadata: metadata(
            &format!("spherical_tiles_n{n}"),
            n,
            1,
            "spherical_tiles",
            attributes,
        ),
        content_hash: CamRigContentHash::default(),
        cameras,
        sensor_image_patterns: vec![], // anonymous
        camera_indexes: vec![0; n],
        quaternions_wxyz,
        translations_xyz,
    }
}

// ── Round-trip assertion ────────────────────────────────────────────

fn assert_round_trip(data: &CamRigData, label: &str) -> CamRigData {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join(format!("{label}.camrig"));

    write_camrig(&path, data, 3).unwrap_or_else(|e| panic!("write {label}: {e}"));
    let loaded = read_camrig(&path).unwrap_or_else(|e| panic!("read {label}: {e}"));

    assert_eq!(loaded.metadata.version, data.metadata.version);
    assert_eq!(loaded.metadata.name, data.metadata.name);
    assert_eq!(loaded.metadata.sensor_count, data.metadata.sensor_count);
    assert_eq!(loaded.metadata.camera_count, data.metadata.camera_count);
    assert_eq!(loaded.metadata.rig_type, data.metadata.rig_type);
    assert_eq!(loaded.metadata.rig_attributes, data.metadata.rig_attributes);
    assert_eq!(loaded.cameras, data.cameras);
    assert_eq!(loaded.sensor_image_patterns, data.sensor_image_patterns);
    assert_eq!(loaded.camera_indexes, data.camera_indexes);
    assert_eq!(loaded.quaternions_wxyz, data.quaternions_wxyz);
    assert_eq!(loaded.translations_xyz, data.translations_xyz);

    let (valid, errors) = verify_camrig(&path).unwrap();
    assert!(valid, "verify {label} failed: {errors:?}");

    let (meta_only, hash_only) = read_camrig_metadata(&path).unwrap();
    assert_eq!(meta_only.sensor_count, data.metadata.sensor_count);
    assert_eq!(hash_only.content_xxh128, loaded.content_hash.content_xxh128);
    assert_eq!(hash_only.content_xxh128.len(), 32);

    loaded
}

// ── Tests ───────────────────────────────────────────────────────────

#[test]
fn round_trip_single_camera() {
    let loaded = assert_round_trip(&single_camera_rig(), "single");
    assert_eq!(
        loaded.content_hash.content_xxh128,
        "e4178f4be2e0af68a36d48b146ff8725"
    );
    // The same rig labelled version 2 has the hash the version 2 writer gave
    // it (frozen at HEAD 6528c746): only the version number changed it.
    let tmp = tempfile::tempdir().unwrap();
    let v2 = tmp.path().join("v2.camrig");
    write_labelled(&v2, &single_camera_rig(), 2);
    assert_eq!(
        read_camrig(&v2).unwrap().content_hash.content_xxh128,
        "49e0f7bf297a165a8834f8ef6bab7e53"
    );
}

#[test]
fn round_trip_insv2_rig() {
    let loaded = assert_round_trip(&insv2_rig(), "insv2");
    assert_eq!(loaded.sensor_count(), 2);
    assert_eq!(
        loaded.cameras.len(),
        1,
        "both fisheye sensors share intrinsics"
    );
    assert_eq!(loaded.metadata.rig_type, "fisheye_360");
    assert_eq!(loaded.cameras[0].model, "OPENCV_FISHEYE");
}

#[test]
fn round_trip_stereo_pair_rig() {
    let loaded = assert_round_trip(&stereo_pair_rig(), "stereo");
    assert_eq!(loaded.sensor_count(), 2);
    assert_eq!(loaded.cameras.len(), 1);
    assert_eq!(loaded.metadata.rig_type, "stereo_pair");
    // Side-by-side ⇒ a non-zero baseline translation on the right sensor.
    assert_eq!(loaded.translations_xyz[[1, 0]], -0.12);
    assert_eq!(loaded.translations_xyz[[0, 0]], 0.0);
}

#[test]
fn round_trip_cubemap_rig() {
    let loaded = assert_round_trip(&cubemap_rig(512), "cubemap");
    assert_eq!(loaded.sensor_count(), 6);
    assert_eq!(loaded.cameras.len(), 1);
    assert_eq!(loaded.sensor_image_patterns[2], "back/frame_%04d.jpg");
}

#[test]
fn round_trip_spherical_tile_rigs_varied_sizes() {
    for &n in &[2usize, 80, 1280, 20_000] {
        let label = format!("sph_n{n}");
        let loaded = assert_round_trip(&spherical_tile_rig(n, 1.15), &label);
        assert_eq!(loaded.sensor_count(), n);
        assert_eq!(loaded.cameras.len(), 1, "all tiles share one camera");
        assert!(loaded.is_anonymous());
        assert_eq!(loaded.metadata.rig_type, "spherical_tiles");
    }
}

#[test]
fn round_trip_spherical_tile_rigs_varied_overlap() {
    for &overlap in &[1.0, 1.15, 1.5, 2.0] {
        let label = format!("sph_ov{}", (overlap * 100.0) as u32);
        let loaded = assert_round_trip(&spherical_tile_rig(1280, overlap), &label);
        let attrs = &loaded.metadata.rig_attributes;
        assert_eq!(attrs["overlap_factor"].as_f64().unwrap(), overlap);
        // Wider overlap ⇒ wider FOV ⇒ shorter focal length.
        assert!(attrs["half_fov_rad"].as_f64().unwrap() > 0.0);
    }
}

#[test]
fn round_trip_spherical_tile_rig_100k() {
    let loaded = assert_round_trip(&spherical_tile_rig(100_000, 1.15), "sph_100k");
    assert_eq!(loaded.sensor_count(), 100_000);
    assert_eq!(loaded.cameras.len(), 1);
}

#[test]
fn large_co_centric_rig_compresses_small() {
    // A 100k-tile rig has one camera and all-zero translations; the file
    // should stay far below the 100k×4×8 = 3.2 MB raw quaternion size.
    let data = spherical_tile_rig(100_000, 1.15);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("big.camrig");
    write_camrig(&path, &data, 3).unwrap();
    let size = std::fs::metadata(&path).unwrap().len();
    assert!(
        size < 4_000_000,
        "100k-sensor rig file unexpectedly large: {size} bytes"
    );
}

#[test]
fn anonymous_and_named_sensors_both_round_trip() {
    // Named (cubemap) and anonymous (spherical tiles) both already
    // covered; assert the anonymous marker explicitly.
    let anon = spherical_tile_rig(80, 1.15);
    assert!(anon.is_anonymous());
    let named = cubemap_rig(256);
    assert!(!named.is_anonymous());
    assert_round_trip(&anon, "anon");
    assert_round_trip(&named, "named");
}

#[test]
fn verify_detects_tampering() {
    let data = cubemap_rig(256);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("c.camrig");
    write_camrig(&path, &data, 3).unwrap();

    // Corrupt a 64-byte run that lands inside the compressed payload of
    // the first archive members (well past the ~47-byte local header of
    // `metadata.json.zst`), guaranteeing hashed content is altered.
    let mut bytes = std::fs::read(&path).unwrap();
    assert!(bytes.len() > 128, "test file unexpectedly small");
    for b in &mut bytes[64..128] {
        *b ^= 0xFF;
    }
    std::fs::write(&path, &bytes).unwrap();

    // Either the ZIP/zstd layer rejects it, or the content hash fails.
    if let Ok((valid, _errors)) = verify_camrig(&path) {
        assert!(!valid, "tampered file passed verification");
    }
}

#[test]
fn write_rejects_wrong_quaternion_shape() {
    let mut data = cubemap_rig(256);
    data.quaternions_wxyz = Array2::zeros((6, 3)); // should be (6, 4)
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_bad_quat.camrig");
    let err = write_camrig(&path, &data, 3).unwrap_err();
    assert!(format!("{err}").contains("quaternions_wxyz"));
}

#[test]
fn no_sensor_need_be_at_the_identity_pose() {
    // A spherical tile rig's sensor 0 (tile 0) is not at identity — the
    // format places no pose constraint on any sensor.
    let data = spherical_tile_rig(80, 1.15);
    let q0 = data.quaternions_wxyz.row(0).to_vec();
    assert!(
        (q0[0] - 1.0).abs() > 1e-6,
        "tile 0 should not be at the identity pose"
    );
    assert_round_trip(&data, "nonident_sensor0");
}

#[test]
fn write_rejects_out_of_range_camera_index() {
    let mut data = cubemap_rig(256);
    data.camera_indexes[3] = 5; // pool has only 1 camera
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_bad_idx.camrig");
    let err = write_camrig(&path, &data, 3).unwrap_err();
    assert!(format!("{err}").contains("out of range"));
}

#[test]
fn write_rejects_non_unit_quaternion() {
    let mut data = cubemap_rig(256);
    data.quaternions_wxyz[[1, 1]] = 0.5; // breaks unit length on sensor 1
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_bad_norm.camrig");
    let err = write_camrig(&path, &data, 3).unwrap_err();
    assert!(format!("{err}").contains("unit length"));
}

#[test]
fn write_rejects_mismatched_sensor_image_patterns_length() {
    let mut data = cubemap_rig(256);
    data.sensor_image_patterns = vec!["only_one".into()]; // 1 name for 6 sensors
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_bad_names.camrig");
    let err = write_camrig(&path, &data, 3).unwrap_err();
    assert!(format!("{err}").contains("sensor_image_patterns"));
}

#[test]
fn write_rejects_multi_sensor_pattern_without_frame_field() {
    // A glob-only pattern groups frames positionally, which a multi-sensor
    // rig cannot use — every pattern must carry a `%d` / `%0Nd` field.
    let mut data = cubemap_rig(256);
    data.sensor_image_patterns[2] = "back/*.jpg".into();
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_no_frame_field.camrig");
    let err = write_camrig(&path, &data, 3).unwrap_err();
    assert!(format!("{err}").contains("frame field"));
}

#[test]
fn single_sensor_glob_pattern_without_frame_field_round_trips() {
    // The motivating case: a one-camera rig dropped beside a directory of
    // images, its sole pattern a bare glob. Positional frame grouping is
    // well-defined for a single sensor, so this is valid.
    let mut data = single_camera_rig();
    data.sensor_image_patterns = vec!["*.jpg".into()];
    let loaded = assert_round_trip(&data, "single_glob");
    assert_eq!(loaded.sensor_image_patterns, vec!["*.jpg".to_string()]);
}

#[test]
fn write_rejects_pattern_with_two_frame_fields() {
    // A pattern carries at most one frame field; a second `%d` makes the
    // captured frame index ambiguous, so validate() rejects it — even for
    // a single-sensor rig.
    let mut data = single_camera_rig();
    data.sensor_image_patterns = vec!["cam_%d_%04d.jpg".into()];
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_two_frame_fields.camrig");
    let err = write_camrig(&path, &data, 3).unwrap_err();
    assert!(format!("{err}").contains("at most one"));
}

#[test]
fn write_rejects_camera_with_zero_dimension() {
    // A zero width or height is a degenerate camera; consumers that scale
    // intrinsics by aspect ratio would divide by zero, so validate()
    // rejects it.
    let mut data = single_camera_rig();
    data.cameras[0].height = 0;
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_zero_dimension.camrig");
    let err = write_camrig(&path, &data, 3).unwrap_err();
    assert!(format!("{err}").contains("non-positive dimension"));
}

#[test]
fn write_handles_non_contiguous_pose_arrays() {
    // The pose arrays are public fields; a caller may hand in a
    // non-contiguous array. Re-store the values in Fortran (column-major)
    // layout, where `as_slice()` returns `None`. Writing must not panic,
    // and the values must round-trip.
    use ndarray::ShapeBuilder;
    let to_fortran = |a: &Array2<f64>| -> Array2<f64> {
        let (rows, cols) = a.dim();
        let mut col_major = Vec::with_capacity(rows * cols);
        for j in 0..cols {
            for i in 0..rows {
                col_major.push(a[[i, j]]);
            }
        }
        Array2::from_shape_vec((rows, cols).f(), col_major).unwrap()
    };

    let mut data = cubemap_rig(256);
    data.quaternions_wxyz = to_fortran(&data.quaternions_wxyz);
    data.translations_xyz = to_fortran(&data.translations_xyz);
    assert!(data.quaternions_wxyz.as_slice().is_none());
    assert_round_trip(&data, "noncontig");
}

// The write path validates, so deliberately-invalid files are produced
// with `write_camrig_unchecked` to exercise the read/verify paths.

#[test]
fn read_rejects_out_of_range_camera_index() {
    let mut data = cubemap_rig(256);
    data.camera_indexes[3] = 5; // pool has only 1 camera
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_read_bad_idx.camrig");
    crate::write::write_camrig_unchecked(&path, &data, 3).unwrap();

    let err = read_camrig(&path).unwrap_err();
    assert!(format!("{err}").contains("out of range"));

    let (valid, errors) = verify_camrig(&path).unwrap();
    assert!(!valid);
    assert!(errors.iter().any(|e| e.contains("Structural validation")));
}

#[test]
fn write_and_read_reject_a_space_padded_frame_field() {
    // `%4d` pads with spaces; a pattern takes `%04d` or `%d` instead.
    let mut data = single_camera_rig();
    data.sensor_image_patterns = vec!["cam_%4d.jpg".into()];
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_space_padded_field.camrig");
    let err = write_camrig(&path, &data, 3).unwrap_err();
    assert!(
        format!("{err}").contains("the frame field '%4d', which pads a number with spaces"),
        "{err}"
    );
    crate::write::write_camrig_unchecked(&path, &data, 3).unwrap();
    let err = read_camrig(&path).unwrap_err();
    assert!(format!("{err}").contains("use '%04d'"), "{err}");
}

#[test]
fn read_rejects_non_unit_quaternion() {
    let mut data = cubemap_rig(256);
    data.quaternions_wxyz[[2, 1]] = 0.5; // breaks unit length on sensor 2
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_read_bad_norm.camrig");
    crate::write::write_camrig_unchecked(&path, &data, 3).unwrap();

    let err = read_camrig(&path).unwrap_err();
    assert!(format!("{err}").contains("unit length"));
}

/// A sensor pose with a component that is not finite is refused by write, read
/// and verify, naming the sensor and the field.
#[test]
fn a_sensor_pose_that_is_not_finite_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for field in ["quaternion", "translation"] {
            let mut data = cubemap_rig(256);
            if field == "quaternion" {
                data.quaternions_wxyz[[2, 1]] = bad;
            } else {
                data.translations_xyz[[2, 1]] = bad;
            }
            let needle = format!("sensor 2 {field} is not finite");
            let path = tmp.path().join("camrig_not_finite.camrig");
            let _ = std::fs::remove_file(&path);
            let err = write_camrig(&path, &data, 3).unwrap_err().to_string();
            assert!(err.contains(&needle), "{err}");
            assert!(!path.exists());

            crate::write::write_camrig_unchecked(&path, &data, 3).unwrap();
            let err = read_camrig(&path).unwrap_err().to_string();
            assert!(err.contains(&needle), "{err}");
            let (valid, errors) = verify_camrig(&path).unwrap();
            assert!(!valid);
            assert!(errors.iter().any(|e| e.contains(&needle)), "{errors:?}");
        }
    }
}

#[test]
fn spherical_tiles_rig_requires_its_four_rig_attributes() {
    // Each required key, removed or given the wrong type, is refused by
    // write, read and verify, with a message that names the key.
    let cases: [(&str, serde_json::Value); 8] = [
        ("centre", serde_json::Value::Null),
        ("centre", serde_json::json!([0.0, 0.0])),
        ("centre", serde_json::json!([0.0, "a", 0.0])),
        ("measured_max_nn_angle", serde_json::Value::Null),
        ("measured_max_coverage_angle", serde_json::json!("0.1")),
        ("atlas_cols", serde_json::Value::Null),
        ("atlas_cols", serde_json::json!(0)),
        ("atlas_cols", serde_json::json!(4_294_967_296_u64)),
    ];
    let tmp = tempfile::tempdir().unwrap();
    for (i, (key, value)) in cases.into_iter().enumerate() {
        let mut data = spherical_tile_rig(8, 1.15);
        let attrs = data.metadata.rig_attributes.as_object_mut().unwrap();
        if value.is_null() {
            attrs.remove(key);
        } else {
            attrs.insert(key.into(), value);
        }
        let path = tmp.path().join(format!("tiles_bad_{i}.camrig"));
        let err = write_camrig(&path, &data, 3).unwrap_err();
        assert!(
            format!("{err}").contains(&format!("{key:?}")),
            "case {i}: {err}"
        );

        crate::write::write_camrig_unchecked(&path, &data, 3).unwrap();
        for (reader, error) in every_reader_error(&path) {
            let err = error.unwrap_or_else(|| panic!("case {i}: {reader} read the file"));
            assert!(
                format!("{err}").contains(&format!("{key:?}")),
                "case {i}: {reader}: {err}"
            );
        }
        let (valid, errors) = verify_camrig(&path).unwrap();
        assert!(!valid, "case {i}");
        assert!(
            errors.iter().any(|e| e.contains(key)),
            "case {i}: {errors:?}"
        );
    }
}

/// A `rig_attributes` that is not a JSON object is refused by write, by both
/// readers and by verify, whatever the rig type, with a message naming the
/// JSON type it has.
#[test]
fn rig_attributes_that_is_not_an_object_is_refused() {
    let cases = [
        (serde_json::json!(3), "a number"),
        (serde_json::Value::Null, "null"),
        (serde_json::json!([1.0]), "an array"),
        (serde_json::json!("x"), "a string"),
        (serde_json::json!(true), "a boolean"),
    ];
    let tmp = tempfile::tempdir().unwrap();
    for (i, (value, kind)) in cases.into_iter().enumerate() {
        for mut data in [insv2_rig(), spherical_tile_rig(8, 1.15)] {
            let rig_type = data.metadata.rig_type.clone();
            data.metadata.rig_attributes = value.clone();
            let expected = format!("Invalid format: rig_attributes is {kind}, not a JSON object");
            let path = tmp.path().join(format!("attrs_{i}_{rig_type}.camrig"));

            let err = write_camrig(&path, &data, 3).unwrap_err();
            assert_eq!(err.to_string(), expected, "{rig_type} write");
            assert!(!path.exists(), "{rig_type}: write left a file");

            crate::write::write_camrig_unchecked(&path, &data, 3).unwrap();
            for (reader, error) in every_reader_error(&path) {
                assert_eq!(
                    error.map(|e| problem_in(e, &path).to_string()),
                    Some(expected.clone()),
                    "{rig_type} {reader}"
                );
            }
            assert_eq!(
                verify_camrig(&path).unwrap(),
                (
                    false,
                    vec![format!("Structural validation failed: {expected}")]
                ),
                "{rig_type}"
            );
        }
    }
}

/// `read_camrig_metadata` checks the metadata's own rules, not only its
/// version: a file with no sensors or no cameras is refused by it, as by
/// `read_camrig`.
#[test]
fn read_camrig_metadata_checks_the_metadata_rules() {
    let tmp = tempfile::tempdir().unwrap();
    let no_sensors = CamRigData {
        metadata: metadata("empty", 0, 1, "generic", serde_json::json!({})),
        content_hash: CamRigContentHash::default(),
        cameras: vec![pinhole(640, 480, 500.0, 500.0, 320.0, 240.0)],
        sensor_image_patterns: vec![],
        camera_indexes: vec![],
        quaternions_wxyz: Array2::zeros((0, 4)),
        translations_xyz: Array2::zeros((0, 3)),
    };
    let mut no_cameras = insv2_rig();
    no_cameras.metadata.camera_count = 0;
    for (label, data, expected) in [
        (
            "sensors",
            no_sensors,
            "Invalid format: rig must have at least one sensor",
        ),
        (
            "cameras",
            no_cameras,
            "Invalid format: rig must have at least one camera",
        ),
    ] {
        let path = tmp.path().join(format!("no_{label}.camrig"));
        crate::write::write_camrig_unchecked(&path, &data, 3).unwrap();
        for (reader, error) in every_reader_error(&path) {
            assert_eq!(
                error.map(|e| problem_in(e, &path).to_string()).as_deref(),
                Some(expected),
                "{reader}"
            );
        }
    }
}

#[test]
fn spherical_tiles_attributes_are_read_and_other_rig_types_need_none() {
    let data = spherical_tile_rig(8, 1.15);
    let attrs =
        SphericalTilesAttributes::from_rig_attributes(&data.metadata.rig_attributes).unwrap();
    let nn_angle = (4.0 * std::f64::consts::PI / 8.0).sqrt();
    assert_eq!(
        attrs,
        SphericalTilesAttributes {
            centre: [0.0, 0.0, 0.0],
            measured_max_nn_angle: nn_angle,
            measured_max_coverage_angle: 0.5 * nn_angle,
            atlas_cols: 3,
        }
    );

    // The same tables under another rig_type carry no required keys.
    let mut generic = data;
    generic.metadata.rig_type = "generic".into();
    generic.metadata.rig_attributes = serde_json::json!({});
    generic.validate().unwrap();
}

#[test]
fn writer_always_writes_current_version() {
    let mut data = cubemap_rig(256);
    data.metadata.version = 1; // stale caller-supplied version is overridden
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("camrig_write_version.camrig");
    write_camrig(&path, &data, 3).unwrap();

    let (meta, _) = read_camrig_metadata(&path).unwrap();
    assert_eq!(meta.version, CAMRIG_FORMAT_VERSION);
}

/// Write `data` to `path` labelled `version`, through the unchecked writer,
/// which computes the hashes of what it writes, so the version is the only
/// thing that differs from a valid current file.
fn write_labelled(path: &std::path::Path, data: &CamRigData, version: u32) {
    let mut data = data.clone();
    data.metadata.version = version;
    crate::write::write_camrig_unchecked(path, &data, 3).unwrap();
}

/// Every reader of the crate, each giving the error it returns for `path`, or
/// `None` where it read the file.
fn every_reader_error(path: &std::path::Path) -> Vec<(&'static str, Option<CamRigError>)> {
    vec![
        ("read_camrig", read_camrig(path).err()),
        ("read_camrig_metadata", read_camrig_metadata(path).err()),
    ]
}

/// A version 1 file, which no release wrote and the version just below the
/// oldest read, is refused by every reader and by `verify_camrig` with the one
/// message that names the file, its version, the oldest version read and the
/// last release that reads it, whether the rig is body-anchored or a
/// `spherical_tiles` rig.
#[test]
fn a_version_1_file_is_refused_naming_the_last_release_that_reads_it() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    for (label, data) in [
        ("insv2", insv2_rig()),
        ("tiles", spherical_tile_rig(8, 1.3)),
    ] {
        let path = dir.join(format!("{label}_v1.camrig"));
        write_labelled(&path, &data, 1);
        let expected = format!(
            "{} is a version 1 .camrig file, and this sfmtool reads .camrig files of version 2 \
             or later. sfmtool 0.4.1 is the last release that reads version 1: install it, run \
             `sfm ws upgrade` on the workspace, then use the file with this release.",
            path.display()
        );
        for (reader, error) in every_reader_error(&path) {
            match error {
                Some(CamRigError::VersionNoLongerRead {
                    path: p,
                    version: v,
                }) => assert_eq!((p.as_path(), v), (path.as_path(), 1), "{reader}"),
                other => panic!("{reader} gave {other:?}"),
            }
        }
        assert_eq!(read_camrig(&path).err().unwrap().to_string(), expected);
        assert_eq!(verify_camrig(&path).unwrap(), (false, vec![expected]));
    }
}

/// A version newer than this build's, and version 0, which no writer has
/// produced, are refused as unsupported, by every reader and by
/// `verify_camrig`, without naming a release.
#[test]
fn a_version_above_the_current_one_or_zero_is_refused_as_unsupported() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    for version in [CAMRIG_FORMAT_VERSION + 1, 0] {
        let path = dir.join(format!("v{version}.camrig"));
        write_labelled(&path, &cubemap_rig(16), version);
        let expected = format!(
            "unsupported .camrig format version {version} (this build reads versions 2 to 3)"
        );
        for (reader, error) in every_reader_error(&path) {
            match error.map(|e| problem_in(e, &path)) {
                Some(CamRigError::InvalidFormat(m)) => assert_eq!(m, expected, "{reader}"),
                other => panic!("{reader} gave {other:?}"),
            }
        }
        assert_eq!(
            verify_camrig(&path).unwrap(),
            (false, vec![format!("Invalid format: {expected}")])
        );
    }
}

/// The largest `u32` version, and versions too large for a `u32`, are refused
/// as unsupported, naming the version the file gives.
#[test]
fn a_version_at_or_beyond_the_largest_u32_is_refused_by_its_own_number() {
    for version in [u64::from(u32::MAX), 1 << 32, u64::MAX] {
        let metadata = serde_json::json!({ "version": version });
        match crate::read::parse_metadata(metadata, std::path::Path::new("far.camrig")) {
            Err(CamRigError::InvalidFormat(message)) => assert_eq!(
                message,
                format!(
                    "unsupported .camrig format version {version} (this build reads versions 2 to 3)"
                )
            ),
            other => panic!("version {version} gave {other:?}"),
        }
    }
}

/// `validate` checks the version of a value in memory, which has no file to
/// name, so it refuses a version no longer read as unsupported.
#[test]
fn validate_refuses_each_version_outside_those_read_as_unsupported() {
    let mut metadata = insv2_rig().metadata;
    for version in [CAMRIG_OLDEST_READ_VERSION, CAMRIG_FORMAT_VERSION] {
        metadata.version = version;
        metadata.validate().unwrap();
    }
    for version in [0, 1, 4] {
        metadata.version = version;
        assert_eq!(
            metadata.validate().unwrap_err().to_string(),
            format!(
                "Invalid format: unsupported .camrig format version {version} (this build reads \
                 versions 2 to 3)"
            )
        );
    }
}

/// The same rig at the current version reads and verifies, so the refusals
/// above are the version's alone.
#[test]
fn the_current_version_is_read() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("v3.camrig");
    write_labelled(&path, &cubemap_rig(16), CAMRIG_FORMAT_VERSION);
    assert_eq!(read_camrig_metadata(&path).unwrap().0.version, 3);
    assert_eq!(read_camrig(&path).unwrap().metadata.version, 3);
    assert_eq!(verify_camrig(&path).unwrap(), (true, vec![]));
}

/// A rig with an `OPENCV_FISHEYE` camera and a distortion-free equidistant
/// fisheye camera stored under the name `model`.
fn equidistant_rig(model: &str) -> CamRigData {
    let (quaternions_wxyz, translations_xyz) =
        pose_arrays(&[[1.0, 0.0, 0.0, 0.0]; 2], &[[0.0, 0.0, 0.0]; 2]);
    CamRigData {
        metadata: metadata("equidistant", 2, 2, "generic", serde_json::json!({})),
        content_hash: CamRigContentHash::default(),
        cameras: vec![
            opencv_fisheye(480, 480),
            CamRigCamera {
                model: model.into(),
                width: 640,
                height: 480,
                parameters: [
                    ("focal_length".to_string(), 130.12345678901234),
                    ("principal_point_x".to_string(), 321.5),
                    ("principal_point_y".to_string(), 239.1),
                ]
                .into_iter()
                .collect(),
            },
        ],
        sensor_image_patterns: vec!["a/%04d.jpg".into(), "b/%04d.jpg".into()],
        camera_indexes: vec![0, 1],
        quaternions_wxyz,
        translations_xyz,
    }
}

/// A version 2 file, whose name for the distortion-free equidistant fisheye
/// model is `EQUIDISTANT_FISHEYE`, reads with that camera named
/// `SIMPLE_FISHEYE` and everything else as stored, verifies over the bytes it
/// stores, and is written back at the current version.
#[test]
fn a_version_2_file_reads_its_equidistant_camera_under_the_current_name() {
    let tmp = tempfile::tempdir().unwrap();
    let old = tmp.path().join("v2.camrig");
    write_labelled(&old, &equidistant_rig("EQUIDISTANT_FISHEYE"), 2);
    assert_eq!(verify_camrig(&old).unwrap(), (true, vec![]));

    let read = read_camrig(&old).unwrap();
    assert_eq!(read.metadata.version, 2);
    let current = equidistant_rig("SIMPLE_FISHEYE");
    assert_eq!(read.cameras, current.cameras);

    let new = tmp.path().join("v3.camrig");
    write_camrig(&new, &read, 3).unwrap();
    assert_eq!(verify_camrig(&new).unwrap(), (true, vec![]));
    let written = read_camrig(&new).unwrap();
    assert_eq!(written.metadata.version, 3);
    assert_eq!(written.cameras, current.cameras);
    assert_ne!(
        written.content_hash.content_xxh128,
        read.content_hash.content_xxh128
    );
}

/// A camera of the model `FISHEYE`, new in version 3, reads as stored from a
/// version 2 file and a version 3 one.
#[test]
fn a_fisheye_camera_reads_as_stored_from_a_file_of_either_version() {
    let tmp = tempfile::tempdir().unwrap();
    let mut rig = equidistant_rig("FISHEYE");
    rig.cameras[1].parameters = four_parameters([130.12345678901234, 129.7, 321.5, 239.1]);
    for version in [2, 3] {
        let path = tmp.path().join(format!("v{version}.camrig"));
        write_labelled(&path, &rig, version);
        assert_eq!(verify_camrig(&path).unwrap(), (true, vec![]));
        let read = read_camrig(&path).unwrap();
        assert_eq!(read.metadata.version, version);
        assert_eq!(read.cameras, rig.cameras, "version {version}");
    }
}

/// The name only version 2 uses is refused in a version 3 file, by the reader,
/// the verifier and the writer, which writes nothing.
#[test]
fn a_version_3_file_with_the_version_2_camera_name_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let rig = equidistant_rig("EQUIDISTANT_FISHEYE");
    let refusal = "Invalid format: camera 1 has the model EQUIDISTANT_FISHEYE, a name only older \
                   format versions use; this version names the same model SIMPLE_FISHEYE";
    let path = tmp.path().join("wrong.camrig");
    write_labelled(&path, &rig, 3);
    assert_eq!(
        problem_in(read_camrig(&path).unwrap_err(), &path).to_string(),
        refusal
    );
    assert_eq!(
        verify_camrig(&path).unwrap(),
        (
            false,
            vec![format!("Structural validation failed: {refusal}")]
        )
    );
    let unwritten = tmp.path().join("unwritten.camrig");
    assert_eq!(
        write_camrig(&unwritten, &rig, 3).unwrap_err().to_string(),
        refusal
    );
    assert!(!unwritten.exists());
}

/// [`equidistant_rig`] with camera 1 a 2000×1000 panorama that has
/// `parameters`.
fn panorama_rig(parameters: BTreeMap<String, f64>) -> CamRigData {
    let mut rig = equidistant_rig("EQUIRECTANGULAR");
    let camera = &mut rig.cameras[1];
    (camera.width, camera.height) = (2000, 1000);
    camera.parameters = parameters;
    rig
}

/// The four parameters of a `FISHEYE` camera, and those version 2 gives a
/// panorama.
fn four_parameters([fx, fy, cx, cy]: [f64; 4]) -> BTreeMap<String, f64> {
    BTreeMap::from([
        ("focal_length_x".to_string(), fx),
        ("focal_length_y".to_string(), fy),
        ("principal_point_x".to_string(), cx),
        ("principal_point_y".to_string(), cy),
    ])
}

/// Those of the full 2000×1000 panorama.
fn full_panorama_parameters() -> BTreeMap<String, f64> {
    use std::f64::consts::PI;
    four_parameters([2000.0 / (2.0 * PI), 1000.0 / PI, 1000.0, 500.0])
}

/// A version 2 file reads its full panorama as an `EQUIRECTANGULAR` camera with
/// no parameters, verifies over the bytes it stores, and is written back at
/// the current version with an empty parameter map.
#[test]
fn a_version_2_file_reads_its_full_panorama_without_its_four_parameters() {
    let tmp = tempfile::tempdir().unwrap();
    let old = tmp.path().join("v2.camrig");
    write_labelled(&old, &panorama_rig(full_panorama_parameters()), 2);
    assert_eq!(verify_camrig(&old).unwrap(), (true, vec![]));

    let read = read_camrig(&old).unwrap();
    assert_eq!(read.metadata.version, 2);
    let current = panorama_rig(BTreeMap::new());
    assert_eq!(read.cameras, current.cameras);

    let new = tmp.path().join("v3.camrig");
    write_camrig(&new, &read, 3).unwrap();
    assert_eq!(verify_camrig(&new).unwrap(), (true, vec![]));
    let written = read_camrig(&new).unwrap();
    assert_eq!(written.metadata.version, 3);
    assert_eq!(written.cameras, current.cameras);
}

/// A partial panorama of version 2 has no current form, so the reader refuses
/// the file and the verifier reports it, both naming the camera.
#[test]
fn a_version_2_file_with_a_partial_panorama_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let old = tmp.path().join("v2.camrig");
    let partial = four_parameters([500.0, 500.0, 1000.0, 500.0]);
    write_labelled(&old, &panorama_rig(partial), 2);
    let error = problem_in(read_camrig(&old).unwrap_err(), &old).to_string();
    assert!(
        error.starts_with(
            "Invalid format: camera 1 is a partial EQUIRECTANGULAR panorama (focal lengths 500, \
             500 and principal point 1000, 500 on a 2000x1000 image), and partial panoramas are \
             no longer supported"
        ),
        "{error}"
    );
    assert_eq!(
        verify_camrig(&old).unwrap(),
        (
            false,
            vec![format!("Could not parse archive contents: {error}")]
        )
    );
}

/// A parameter on a version 3 panorama is refused by the reader, the verifier
/// and the writer, which writes nothing, even where the four version 2 values
/// describe the full panorama.
#[test]
fn a_version_3_file_with_a_panorama_that_has_parameters_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let rig = panorama_rig(full_panorama_parameters());
    let refusal = "Invalid format: camera 1 is EQUIRECTANGULAR and has the parameter \
                   focal_length_x; the model has no parameters in this format version, since it \
                   is always the full 360° × 180° panorama of its image size";
    let path = tmp.path().join("wrong.camrig");
    write_labelled(&path, &rig, 3);
    assert_eq!(
        problem_in(read_camrig(&path).unwrap_err(), &path).to_string(),
        refusal
    );
    assert_eq!(
        verify_camrig(&path).unwrap(),
        (
            false,
            vec![format!("Structural validation failed: {refusal}")]
        )
    );
    let unwritten = tmp.path().join("unwritten.camrig");
    assert_eq!(
        write_camrig(&unwritten, &rig, 3).unwrap_err().to_string(),
        refusal
    );
    assert!(!unwritten.exists());
}

/// A camera whose model, parameter names or parameter values break the rule
/// `.sfmr` cameras obey is refused by the reader, the verifier and the writer,
/// which writes nothing, in a file of either version.
#[test]
fn a_camera_that_is_not_its_models_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let good = four_parameters([130.0, 131.0, -20.0, 9e3]);
    let mut missing = good.clone();
    missing.remove("focal_length_y");
    let mut foreign = good.clone();
    foreign.insert("radial_distortion_k1".to_string(), 0.1);
    for (model, parameters, refusal) in [
        ("PINHOLE", good.clone(), None),
        (
            "PINHOLE",
            missing,
            Some("missing parameter 'focal_length_y' for camera model 'PINHOLE'"),
        ),
        (
            "PINHOLE",
            foreign,
            Some("unknown parameter 'radial_distortion_k1' for camera model 'PINHOLE'"),
        ),
        (
            "PINHOLE",
            four_parameters([130.0, -97.0, 240.0, 236.0]),
            Some(
                "invalid parameter 'focal_length_y' for camera model 'PINHOLE': -97 is not \
                 positive and finite",
            ),
        ),
        (
            "NO_SUCH_MODEL",
            good,
            Some("unknown camera model: NO_SUCH_MODEL"),
        ),
    ] {
        let mut rig = panorama_rig(parameters);
        rig.cameras[1].model = model.to_string();
        let refusal = refusal.map(|r| format!("Invalid format: camera 1: {r}"));
        for version in [CAMRIG_OLDEST_READ_VERSION, CAMRIG_FORMAT_VERSION] {
            let path = tmp.path().join("labelled.camrig");
            write_labelled(&path, &rig, version);
            assert_eq!(
                read_camrig(&path)
                    .err()
                    .map(|e| problem_in(e, &path).to_string()),
                refusal
            );
            assert_eq!(
                verify_camrig(&path).unwrap(),
                (
                    refusal.is_none(),
                    refusal
                        .iter()
                        .map(|r| format!("Structural validation failed: {r}"))
                        .collect()
                )
            );
        }
        let path = tmp.path().join("written.camrig");
        let written = write_camrig(&path, &rig, 3);
        assert_eq!(written.err().map(|e| e.to_string()), refusal);
        assert_eq!(path.exists(), refusal.is_none());
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn read_nonexistent_file_reports_path() {
    let err = read_camrig(std::path::Path::new("does_not_exist.camrig")).unwrap_err();
    assert!(err.to_string().contains("does_not_exist.camrig"));
}

// Every entry MUST use ZIP's STORE method — entries are already
// zstd-compressed, and STORE preserves random access by seek.
#[test]
fn archive_uses_stored_compression() {
    let data = insv2_rig();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("s.camrig");
    write_camrig(&path, &data, 3).unwrap();

    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert!(!archive.is_empty());
    for i in 0..archive.len() {
        let entry = archive.by_index(i).unwrap();
        assert_eq!(
            entry.compression(),
            zip::CompressionMethod::Stored,
            "entry '{}' is not STORE",
            entry.name().unwrap()
        );
    }
}
