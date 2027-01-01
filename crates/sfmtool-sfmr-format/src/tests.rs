// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use crate::*;
use ndarray::{Array1, Array2, Array4};
use std::collections::BTreeMap;

mod annotations;
mod colour_model;
mod entry_names;
mod former_cameras;
mod image_names;
mod image_readings;
mod labels;
mod layout;
mod lens_corrections;
mod observation_readings;
mod patch_normals;
mod patch_parents;
mod patch_surface;
mod per_image_adjustments;
mod sift_files_keypoints;
mod stored_json;
mod track_points;
mod view_direction_terms;

/// Image readings for `image_count` images: image `i` has sharpness
/// `(i + 1) / 64` and tensor `[0.002 · (i + 1), 0.001 · (i + 1), -0.0005]`,
/// under the BT.709 conversion. Each sharpness is a `float16`, so a round
/// trip gives back these values; the tests of the rounding use their own.
pub(crate) fn test_image_readings(image_count: usize) -> ImageReadingColumns {
    ImageReadingColumns {
        image_to_gray: serde_json::json!({"formula": "0.2126*R + 0.7152*G + 0.0722*B"}),
        sharpness: Array1::from_iter((0..image_count).map(|i| (i + 1) as f32 / 64.0)),
        gradient_structure_tensors_xx_yy_xy: Array2::from_shape_fn((image_count, 3), |(i, k)| {
            [0.002 * (i + 1) as f32, 0.001 * (i + 1) as f32, -0.0005][k]
        }),
    }
}

/// The patch parents of `data` with its patch frame and no patch that has a
/// parent.
pub(crate) fn no_patch_parents(data: &SfmrData) -> Option<Array1<u32>> {
    let point_count = data.metadata.point_count as usize;
    Some(Array1::from_elem(point_count, NO_PATCH_PARENT))
}

/// `entries` (decompressed) without the patch parents, which no file older
/// than version 23 holds. The hashes are left as they are.
pub(crate) fn without_patch_parents(mut entries: Vec<(String, Vec<u8>)>) -> Vec<(String, Vec<u8>)> {
    entries.retain(|(name, _)| !name.starts_with("points3d/patch_parent_point_indexes."));
    entries
}

/// What `err`, an error of reading the file at `path`, says is wrong with it,
/// checking that it names the file.
fn problem_in(err: SfmrError, path: &std::path::Path) -> SfmrError {
    match err {
        SfmrError::InFile {
            path: named,
            source,
        } if named == path => *source,
        other => panic!("{other:?} does not name {}", path.display()),
    }
}

/// Create minimal valid SfmrData for testing.
fn make_test_data() -> SfmrData {
    let image_count = 3;
    let point_count = 5;
    let observation_count = 8;
    let num_buckets = 128;

    // Build track arrays sorted by (point_indexes, image_indexes)
    // Point 0: observed by images 0, 1 (2 obs)
    // Point 1: observed by images 0, 1, 2 (3 obs)
    // Point 2: observed by image 2 (1 obs)
    // Point 3: observed by image 1 (1 obs)
    // Point 4: observed by image 0 (1 obs)
    let point_indexes = Array1::from_vec(vec![0, 0, 1, 1, 1, 2, 3, 4]);
    let image_indexes = Array1::from_vec(vec![0, 1, 0, 1, 2, 2, 1, 0]);
    let feature_indexes = Array1::from_vec(vec![0, 0, 1, 1, 0, 1, 2, 2]);
    let observation_counts = Array1::from_vec(vec![2, 3, 1, 1, 1]);

    SfmrData {
        workspace_dir: None,
        metadata: SfmrMetadata {
            version: 2,
            operation: "sfm_solve".into(),
            tool: "colmap".into(),
            tool_version: "3.10".into(),
            tool_options: BTreeMap::new(),
            workspace: WorkspaceMetadata {
                absolute_path: "/tmp/workspace".into(),
                relative_path: "..".into(),
                contents: WorkspaceContents {
                    feature_tool: "colmap".into(),
                    feature_type: "sift".into(),
                    feature_options: serde_json::json!({}),
                    feature_prefix_dir: String::new(),
                },
            },
            timestamp: "2025-12-21T14:32:15.123456Z".into(),
            image_count: image_count as u32,
            point_count: point_count as u32,
            infinity_point_count: 0,
            observation_count: observation_count as u32,
            camera_count: 1,
            rig_count: None,
            sensor_count: None,
            frame_count: None,
            annotation_distance_count: None,
            annotation_edge_count: None,
            world_space_unit: None,
            feature_source: FEATURE_SOURCE_SIFT_FILES.to_string(),
        },
        content_hash: ContentHash {
            derived_xxh128: String::new(),
            metadata_xxh128: String::new(),
            cameras_xxh128: String::new(),
            rigs_xxh128: None,
            frames_xxh128: None,
            images_xxh128: String::new(),
            points3d_xxh128: String::new(),
            tracks_xxh128: String::new(),
            annotations_xxh128: None,
            colour_model_xxh128: None,
            content_xxh128: String::new(),
        },
        rig_frame_data: None,
        cameras: vec![SfmrCamera {
            model: "PINHOLE".into(),
            width: 1920,
            height: 1080,
            per_image_adjustments: Vec::new(),
            rolling_shutter_scanlines: None,
            parameters: [
                ("focal_length_x".into(), 1000.0),
                ("focal_length_y".into(), 1000.0),
                ("principal_point_x".into(), 960.0),
                ("principal_point_y".into(), 540.0),
            ]
            .into_iter()
            .collect(),
        }],
        image_names: vec![
            "frame_001.jpg".into(),
            "frame_002.jpg".into(),
            "frame_003.jpg".into(),
        ],
        camera_indexes: Array1::from_vec(vec![0, 0, 0]),
        quaternions_wxyz: {
            const FRAC_1_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
            Array2::from_shape_vec(
                (image_count, 4),
                vec![
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.9239,
                    0.0,
                    0.3827,
                    0.0,
                    FRAC_1_SQRT_2,
                    0.0,
                    FRAC_1_SQRT_2,
                    0.0,
                ],
            )
            .unwrap()
        },
        translations_xyz: Array2::zeros((image_count, 3)),
        feature_tool_hashes: Some(vec![[0u8; 16]; image_count]),
        sift_content_hashes: Some(vec![[1u8; 16]; image_count]),
        image_file_hashes: None,
        thumbnails_y_x_rgb: Some(Array4::zeros((image_count, 128, 128, 3))),
        focal_adjustments: None,
        principal_point_adjustments_xy: None,
        radial_bspline_adjustments: None,
        rolling_shutter_rates_xyz: None,
        image_readings: Some(test_image_readings(image_count)),
        // Points sit at negative z: in front of the identity camera in the
        // canonical convention (the camera looks down −Z).
        positions_xyzw: Array2::from_shape_vec(
            (point_count, 4),
            vec![
                0.0, 0.0, -5.0, 1.0, // finite point, w=1
                1.0, 0.0, -6.0, 1.0, //
                -1.0, 1.0, -4.0, 1.0, //
                0.5, -0.5, -7.0, 1.0, //
                -0.5, 0.5, -3.0, 1.0, //
            ],
        )
        .unwrap(),
        colors_rgb: Array2::from_shape_vec(
            (point_count, 3),
            vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 0, 0, 128, 128],
        )
        .unwrap(),
        reprojection_errors: Array1::from_vec(vec![0.5, 0.6, 0.7, 0.8, 0.4]),
        normals_xyz: Some(
            Array2::from_shape_vec(
                (point_count, 3),
                vec![
                    0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ],
            )
            .unwrap(),
        ),
        normal_confidence: None,
        point_constraints: None,
        constraint_distances: None,
        constraint_reference_images: None,
        patch_u_halfvec_xyz: None,
        patch_v_halfvec_xyz: None,
        patch_bitmaps_y_x_rgba: None,
        patch_surface: None,
        image_indexes,
        feature_indexes: Some(feature_indexes),
        // Sub-pixel keypoints inside the 1920x1080 camera, one per observation.
        keypoints_xy: Some(Array2::from_shape_fn((observation_count, 2), |(i, k)| {
            [300.5 + i as f32, 400.75 + i as f32][k]
        })),
        observation_confidence: None,
        observation_readings: None,
        point_indexes,
        observation_counts,
        reference_observations: None,
        patch_parent_point_indexes: None,
        depth_statistics: DepthStatistics {
            num_histogram_buckets: num_buckets as u32,
            images: vec![
                ImageDepthStats {
                    histogram_min_z: Some(3.0),
                    histogram_max_z: Some(7.0),
                    observed: ObservedDepthStats {
                        count: 3,
                        infinity_count: 0,
                        min_z: Some(3.0),
                        max_z: Some(7.0),
                        median_z: Some(5.0),
                        mean_z: Some(5.0),
                    },
                },
                ImageDepthStats {
                    histogram_min_z: Some(4.0),
                    histogram_max_z: Some(7.0),
                    observed: ObservedDepthStats {
                        count: 3,
                        infinity_count: 0,
                        min_z: Some(4.0),
                        max_z: Some(7.0),
                        median_z: Some(5.5),
                        mean_z: Some(5.5),
                    },
                },
                ImageDepthStats {
                    histogram_min_z: Some(4.0),
                    histogram_max_z: Some(6.0),
                    observed: ObservedDepthStats {
                        count: 2,
                        infinity_count: 0,
                        min_z: Some(4.0),
                        max_z: Some(6.0),
                        median_z: Some(5.0),
                        mean_z: Some(5.0),
                    },
                },
            ],
        },
        observed_depth_histogram_counts: Array2::zeros((image_count, num_buckets)),
        annotations: Default::default(),
        colour_model: None,
        view_direction_terms: None,
    }
}

#[test]
fn test_round_trip() {
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    // Write with skip_recompute_depth_stats to test exact round-trip fidelity
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    write_sfmr_with_options(&path, &mut data, &options).unwrap();

    // Read back
    let loaded = read_sfmr(&path).unwrap();

    // Verify metadata
    assert_eq!(loaded.metadata.operation, "sfm_solve");
    assert_eq!(loaded.metadata.tool, "colmap");
    assert_eq!(loaded.metadata.image_count, 3);
    assert_eq!(loaded.metadata.point_count, 5);
    assert_eq!(loaded.metadata.observation_count, 8);
    assert_eq!(loaded.metadata.camera_count, 1);

    // Verify cameras
    assert_eq!(loaded.cameras.len(), 1);
    assert_eq!(loaded.cameras[0].model, "PINHOLE");
    assert_eq!(loaded.cameras[0].width, 1920);

    // Verify images
    assert_eq!(loaded.image_names, data.image_names);
    assert_eq!(loaded.camera_indexes, data.camera_indexes);
    assert_eq!(loaded.quaternions_wxyz, data.quaternions_wxyz);
    assert_eq!(loaded.translations_xyz, data.translations_xyz);
    assert_eq!(loaded.feature_tool_hashes, data.feature_tool_hashes);
    assert_eq!(loaded.sift_content_hashes, data.sift_content_hashes);
    assert_eq!(loaded.thumbnails_y_x_rgb, data.thumbnails_y_x_rgb);

    // Verify points3d
    assert_eq!(loaded.positions_xyzw, data.positions_xyzw);
    assert_eq!(loaded.colors_rgb, data.colors_rgb);
    assert_eq!(loaded.reprojection_errors, data.reprojection_errors);
    assert_eq!(loaded.normals_xyz, data.normals_xyz);

    // Verify tracks
    assert_eq!(loaded.image_indexes, data.image_indexes);
    assert_eq!(loaded.feature_indexes, data.feature_indexes);
    assert_eq!(loaded.point_indexes, data.point_indexes);
    assert_eq!(loaded.observation_counts, data.observation_counts);

    // Verify depth statistics
    assert_eq!(
        loaded.depth_statistics.num_histogram_buckets,
        data.depth_statistics.num_histogram_buckets
    );
    assert_eq!(
        loaded.observed_depth_histogram_counts,
        data.observed_depth_histogram_counts
    );

    // Clean up
}

/// Convert the SIFT-referenced test fixture into an `embedded_patches` one:
/// drop the `.sift`-link arrays, add inline keypoints and a direct image hash.
fn make_embedded_test_data() -> SfmrData {
    let mut data = make_test_data();
    let m = data.metadata.observation_count as usize;
    let n = data.metadata.image_count as usize;
    let p = data.metadata.point_count as usize;
    data.metadata.feature_source = FEATURE_SOURCE_EMBEDDED_PATCHES.to_string();
    data.feature_tool_hashes = None;
    data.sift_content_hashes = None;
    data.image_file_hashes = Some(vec![[2u8; 16]; n]);
    data.feature_indexes = None;
    // Sub-pixel keypoints inside the 1920x1080 camera, one per observation.
    let kp: Vec<f32> = (0..m)
        .flat_map(|i| [100.5 + i as f32, 200.25 + i as f32])
        .collect();
    data.keypoints_xy = Some(Array2::from_shape_vec((m, 2), kp).unwrap());
    // An embedded_patches file requires the per-point patch frame (has_uv_frames).
    let u: Vec<f32> = (0..p).flat_map(|_| [0.5f32, 0.0, 0.0]).collect();
    let v: Vec<f32> = (0..p).flat_map(|_| [0.0f32, 0.5, 0.0]).collect();
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(Array2::from_shape_vec((p, 3), u).unwrap());
    data.patch_v_halfvec_xyz = Some(Array2::from_shape_vec((p, 3), v).unwrap());
    data.reference_observations = Some(Array1::from_elem(p, NO_REFERENCE_OBSERVATION));
    data
}

#[test]
fn test_embedded_patches_round_trip() {
    let mut data = make_embedded_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    write_sfmr_with_options(&path, &mut data, &options).unwrap();

    // Written as the current version with the embedded_patches source.
    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.metadata.version, SFMR_FORMAT_VERSION);
    assert_eq!(
        loaded.metadata.feature_source,
        FEATURE_SOURCE_EMBEDDED_PATCHES
    );

    // The inline keypoints and direct image hash round-trip; the .sift-link
    // arrays are absent.
    assert_eq!(loaded.keypoints_xy, data.keypoints_xy);
    assert_eq!(loaded.image_file_hashes, data.image_file_hashes);
    assert!(loaded.feature_indexes.is_none());
    assert!(loaded.feature_tool_hashes.is_none());
    assert!(loaded.sift_content_hashes.is_none());

    // The shared columns are unchanged.
    assert_eq!(loaded.image_indexes, data.image_indexes);
    assert_eq!(loaded.point_indexes, data.point_indexes);
    assert_eq!(loaded.observation_counts, data.observation_counts);

    // The required patch frame round-trips.
    assert_eq!(loaded.patch_u_halfvec_xyz, data.patch_u_halfvec_xyz);
    assert_eq!(loaded.patch_v_halfvec_xyz, data.patch_v_halfvec_xyz);

    // Integrity verification passes for the embedded-patches layout.
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "verification failed: {errors:?}");
}

#[test]
fn test_sift_files_round_trip_with_inline_keypoints() {
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    write_sfmr_with_options(&path, &mut data, &options).unwrap();

    // Still a sift_files file: the .sift link is intact, the image-bytes hash
    // (the embedded_patches identity column) stays absent, and the inline
    // keypoints ride along beside them.
    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.metadata.feature_source, FEATURE_SOURCE_SIFT_FILES);
    assert_eq!(loaded.feature_indexes, data.feature_indexes);
    assert_eq!(loaded.feature_tool_hashes, data.feature_tool_hashes);
    assert_eq!(loaded.sift_content_hashes, data.sift_content_hashes);
    assert!(loaded.image_file_hashes.is_none());
    assert_eq!(loaded.keypoints_xy, data.keypoints_xy);

    // The column is hashed in its lexicographic slot like any other, so
    // verification passes and the tracks hash differs from the same
    // reconstruction written with one keypoint moved.
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "verification failed: {errors:?}");

    let mut moved = make_test_data();
    moved.keypoints_xy.as_mut().unwrap()[[0, 0]] += 1.0;
    let moved_path = dir.join("moved.sfmr");
    write_sfmr_with_options(&moved_path, &mut moved, &options).unwrap();
    assert_ne!(
        read_sfmr(&moved_path).unwrap().content_hash.tracks_xxh128,
        loaded.content_hash.tracks_xxh128,
        "the inline keypoints must participate in the tracks hash"
    );
}

/// Write `data`, then copy it to `dst` with the `index`-th float of
/// `tracks/keypoints_xy` set to `value` — a keypoint the writer refuses, so the
/// reader's and verifier's own checks can be exercised.
fn write_with_keypoint(
    dir: &std::path::Path,
    data: &mut SfmrData,
    index: usize,
    value: f32,
    dst: &std::path::Path,
) {
    let src = dir.join("valid.sfmr");
    write_sfmr(&src, data).unwrap();
    rewrite_entries(&src, dst, |name, raw| {
        name.starts_with("tracks/keypoints_xy.").then(|| {
            let mut raw = raw.to_vec();
            raw[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
            raw
        })
    });
}

#[test]
fn test_sift_files_inline_keypoints_validated_on_read_and_verify() {
    // The bounds check is the column's, not the mode's: an out-of-bounds inline
    // keypoint is rejected in a sift_files file exactly as in an embedded one.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut oob = make_test_data();
    oob.keypoints_xy.as_mut().unwrap()[[2, 1]] = 5000.0;
    let path = dir.join("oob.sfmr");
    let err = write_sfmr(&path, &mut oob).err().unwrap();
    assert!(format!("{err}").contains("image bounds"), "{err}");
    write_with_keypoint(&dir, &mut make_test_data(), 2 * 2 + 1, 5000.0, &path);
    let err = read_sfmr(&path).err().unwrap();
    assert!(format!("{err}").contains("image bounds"), "{err}");
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(
        !valid && errors.iter().any(|e| e.contains("image bounds")),
        "{errors:?}"
    );
}

#[test]
fn test_sift_files_sort_reorders_inline_keypoints_in_lockstep() {
    // Deliberately unsorted tracks, each keypoint tagged (image+0.25,
    // point+0.25): after the write-time sort every row's keypoint must still
    // match its own (point, image), as the feature indexes do.
    let mut d = make_test_data();
    let pts = [2u32, 0, 4, 1, 0, 3, 1, 1];
    let imgs = [0u32, 0, 2, 0, 1, 1, 1, 2];
    d.point_indexes = Array1::from_vec(pts.to_vec());
    d.image_indexes = Array1::from_vec(imgs.to_vec());
    d.observation_counts = Array1::from_vec(vec![2, 3, 1, 1, 1]); // per point 0..4
    let kp: Vec<f32> = (0..8)
        .flat_map(|j| [imgs[j] as f32 + 0.25, pts[j] as f32 + 0.25])
        .collect();
    d.keypoints_xy = Some(Array2::from_shape_vec((8, 2), kp).unwrap());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("u.sfmr");
    write_sfmr(&path, &mut d).unwrap();
    let loaded = read_sfmr(&path).unwrap();

    let kp = loaded.keypoints_xy.unwrap();
    for j in 0..8 {
        let p = loaded.point_indexes[j] as f32 + 0.25;
        let i = loaded.image_indexes[j] as f32 + 0.25;
        assert_eq!(
            (kp[[j, 0]], kp[[j, 1]]),
            (i, p),
            "row {j} keypoint misaligned"
        );
    }
}

#[test]
fn test_embedded_patches_requires_patch_frame() {
    // An embedded_patches file without the per-point patch frame is rejected
    // (the keypoint anchors a patch that only exists with a u/v frame).
    let mut data = make_embedded_test_data();
    data.patch_parent_point_indexes = None;
    data.patch_u_halfvec_xyz = None;
    data.patch_v_halfvec_xyz = None;
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    let err = write_sfmr_with_options(&path, &mut data, &options).unwrap_err();
    assert!(
        err.to_string().contains("patch_u_halfvec_xyz"),
        "expected a patch-frame requirement error, got: {err}"
    );
}

#[test]
fn test_write_rejects_contradictory_columns() {
    // sift_files must not also carry the embedded_patches image hash: that
    // column is the substitute for the .sift link, not an addition to it.
    let mut d = make_test_data();
    d.image_file_hashes = Some(vec![[3u8; 16]; d.metadata.image_count as usize]);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let err = write_sfmr(&dir.join("a.sfmr"), &mut d).unwrap_err();
    assert!(
        format!("{err}").contains("must not carry image_file_hashes"),
        "{err}"
    );

    // embedded_patches must not also carry feature_indexes.
    let mut e = make_embedded_test_data();
    e.feature_indexes = Some(Array1::from_vec(vec![
        0u32;
        e.metadata.observation_count as usize
    ]));
    let err = write_sfmr(&dir.join("b.sfmr"), &mut e).unwrap_err();
    assert!(
        format!("{err}").contains("must not carry feature_indexes"),
        "{err}"
    );

    // An unknown feature_source is rejected outright.
    let mut f = make_test_data();
    f.metadata.feature_source = "bogus".into();
    let err = write_sfmr(&dir.join("c.sfmr"), &mut f).unwrap_err();
    assert!(format!("{err}").contains("unknown feature_source"), "{err}");
}

#[test]
fn test_embedded_keypoints_validated_on_read_and_verify() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    // Out-of-bounds keypoint (camera is 1920x1080) is rejected on read+verify.
    let mut oob = make_embedded_test_data();
    oob.keypoints_xy.as_mut().unwrap()[[0, 0]] = 5000.0;
    let path = dir.join("oob.sfmr");
    let err = write_sfmr(&path, &mut oob).err().unwrap();
    assert!(format!("{err}").contains("image bounds"), "{err}");
    write_with_keypoint(&dir, &mut make_embedded_test_data(), 0, 5000.0, &path);
    let err = read_sfmr(&path).err().unwrap();
    assert!(format!("{err}").contains("image bounds"), "{err}");
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(
        !valid && errors.iter().any(|e| e.contains("image bounds")),
        "{errors:?}"
    );

    // A non-finite keypoint is rejected too.
    let mut nan = make_embedded_test_data();
    nan.keypoints_xy.as_mut().unwrap()[[1, 1]] = f32::NAN;
    let path = dir.join("nan.sfmr");
    let err = write_sfmr(&path, &mut nan).err().unwrap();
    assert!(format!("{err}").contains("not finite"), "{err}");
    write_with_keypoint(&dir, &mut make_embedded_test_data(), 3, f32::NAN, &path);
    let err = read_sfmr(&path).err().unwrap();
    assert!(format!("{err}").contains("not finite"), "{err}");
}

#[test]
fn test_keypoints_are_folded_into_tracks_hash() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    let mut a = make_embedded_test_data();
    write_sfmr(&dir.join("a.sfmr"), &mut a).unwrap();
    let ha = read_sfmr(&dir.join("a.sfmr"))
        .unwrap()
        .content_hash
        .tracks_xxh128;

    let mut b = make_embedded_test_data();
    b.keypoints_xy.as_mut().unwrap()[[0, 0]] += 1.0; // still in bounds
    write_sfmr(&dir.join("b.sfmr"), &mut b).unwrap();
    let hb = read_sfmr(&dir.join("b.sfmr"))
        .unwrap()
        .content_hash
        .tracks_xxh128;

    assert_ne!(ha, hb, "changing a keypoint must change the tracks hash");
}

#[test]
fn test_embedded_sort_reorders_keypoints_in_lockstep() {
    // Deliberately unsorted tracks, each keypoint tagged (image+0.25,
    // point+0.25). After the write-time sort, every row's keypoint must still
    // match its own (point, image) — proving keypoints are permuted with the
    // index arrays.
    let mut d = make_embedded_test_data();
    let pts = [2u32, 0, 4, 1, 0, 3, 1, 1];
    let imgs = [0u32, 0, 2, 0, 1, 1, 1, 2];
    d.point_indexes = Array1::from_vec(pts.to_vec());
    d.image_indexes = Array1::from_vec(imgs.to_vec());
    d.observation_counts = Array1::from_vec(vec![2, 3, 1, 1, 1]); // per point 0..4
    let kp: Vec<f32> = (0..8)
        .flat_map(|j| [imgs[j] as f32 + 0.25, pts[j] as f32 + 0.25])
        .collect();
    d.keypoints_xy = Some(Array2::from_shape_vec((8, 2), kp).unwrap());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("u.sfmr");
    write_sfmr(&path, &mut d).unwrap();
    let loaded = read_sfmr(&path).unwrap();

    let kp = loaded.keypoints_xy.unwrap();
    for j in 0..8 {
        let p = loaded.point_indexes[j] as f32 + 0.25;
        let i = loaded.image_indexes[j] as f32 + 0.25;
        assert_eq!(
            (kp[[j, 0]], kp[[j, 1]]),
            (i, p),
            "row {j} keypoint misaligned"
        );
    }
}

#[test]
fn test_round_trip_verify() {
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    write_sfmr(&path, &mut data).unwrap();

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "Verification failed: {:?}", errors);
    assert!(errors.is_empty());
}

#[test]
fn test_read_metadata_only() {
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    write_sfmr(&path, &mut data).unwrap();

    let metadata = read_sfmr_metadata(&path).unwrap();
    assert_eq!(metadata.operation, "sfm_solve");
    assert_eq!(metadata.image_count, 3);

    let (metadata, names) = read_sfmr_image_names(&path).unwrap();
    assert_eq!(metadata.operation, "sfm_solve");
    assert_eq!(names, data.image_names);
}

/// `read_sfmr_image_names` reports a file it cannot open with its path, and
/// a names entry whose length is not the metadata's `image_count`.
#[test]
fn test_read_image_names_errors() {
    use std::io::{Read, Write};

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let missing = dir.join("missing.sfmr");
    let err = read_sfmr_image_names(&missing).unwrap_err();
    assert!(
        matches!(&err, SfmrError::IoPath { path, .. } if *path == missing),
        "{err}"
    );

    let src = dir.join("current.sfmr");
    write_sfmr(&src, &mut make_test_data()).unwrap();
    let dst = dir.join("short.sfmr");
    let mut archive = zip::ZipArchive::new(std::fs::File::open(&src).unwrap()).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&dst).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for name in &names {
        let mut compressed = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut compressed)
            .unwrap();
        zip.start_file(name, stored).unwrap();
        if name == "images/names.json.zst" {
            let bytes = zstd::bulk::compress(br#"["only_one.jpg"]"#, 3).unwrap();
            zip.write_all(&bytes).unwrap();
        } else {
            zip.write_all(&compressed).unwrap();
        }
    }
    zip.finish().unwrap();
    let err = problem_in(read_sfmr_image_names(&dst).unwrap_err(), &dst);
    assert!(
        matches!(&err, SfmrError::ShapeMismatch(m) if m.contains("1 != image_count 3")),
        "{err}"
    );
}

#[test]
fn test_content_hash_populated() {
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    write_sfmr(&path, &mut data).unwrap();
    let loaded = read_sfmr(&path).unwrap();
    // Frozen at format version 23, which stamps the new version into
    // `metadata.json`, hashed; the fixture has no patch frame, so no patch
    // parents, and nothing else of it changed, which the end of this test
    // checks against the two hashes frozen before. Before that it was frozen
    // at format version 22, which stamps the new version into
    // `metadata.json`, hashed; the fixture has no annotation, so nothing else
    // of it changed, which the end of this test checks against the hash
    // frozen before. Before that it was frozen at format version 21 as it
    // changed in place, which no release wrote: the `colour_model/` section
    // holds the two view-direction entries and their legend; the fixture has no
    // term. Before that it was frozen at format version 21 as it changed in
    // place: the `clipped` text of the colour model's `model` object names
    // 255 alone. Before that it was frozen at format version 21 as it changed
    // in place: the standard error of each image's colour record became two
    // entries, of the exposure offset and of the channel offsets, in place
    // of one per channel, and the fixture's identity model holds both, all
    // `NaN`. Before that it was frozen at format version 21, which stamps the
    // new version into `metadata.json`, hashed; the fixture's identity model
    // has no calibration record, so no `colour_test` key. Before that it was frozen
    // at format version 20, which stamps the new version into
    // `metadata.json`, hashed, and adds the three camera response entries,
    // the `camera_response_status_names` legend and the response stage of
    // the `model` text to the `colour_model/` section; the fixture holds the
    // identity model. Before that it was frozen at format version 19, which
    // stamps the new version into `metadata.json`, hashed, and folds the
    // hash of the `colour_model/` section into the content hash. Before that
    // it was frozen at format version 18, which stamps the new
    // version into
    // `metadata.json` and writes `has_patch_surface` and
    // `patch_surface_resolution` into `points3d/metadata.json`, both hashed;
    // the fixture has no patch surface. Before that it was frozen at format
    // version 17, which stamps the new version into
    // `metadata.json`, hashed, and requires `tracks/keypoints_xy` in a
    // `sift_files` file, so the fixture gained that column; it has no
    // measurements. Before that it was frozen at format
    // version 16, which stores the fixture's sharpness as
    // float16 and stamps the new version; the fixture's sharpness values
    // were also changed then, to float16 values. Before that it was frozen at
    // format version 15, which adds the fixture's image readings, two columns
    // and the `image_to_gray` key of `images/metadata.json`, to the images
    // section, and stamps the new version. Before that it was
    // frozen at format version 14, which stamps the new version into
    // `metadata.json`, hashed; this fixture has no per-image corrections and
    // no scanlines setting, so its cameras and images sections are what
    // version 13 wrote. Before that it was frozen at version 13, which also
    // stamped its version only: this fixture has no per-image adjustments, so
    // its cameras and images sections are what version 12 wrote. Before that
    // it was frozen at version 12, where this fixture had no patch frame and so
    // no reference observations, and before that at version 11, which
    // writes `has_thumbnails` into `images/metadata.json`, and before that at
    // b7ce9ece, where version 10
    // moved the depth statistics out of `images/` and into `derived/`, whose
    // digest is deliberately not folded in here.
    //
    // It should not change again. A diff here means either the bytes of a
    // hashed section moved or a section entered or left the fold, and both
    // rename every file and every `pt3d_<content hash>_<index>` id in the
    // wild. Re-freeze it only alongside a format version bump that intends
    // that; otherwise the writer has regressed.
    assert_eq!(
        loaded.content_hash.content_xxh128,
        "29752aef271074c49d985ae5b9f8a3c5"
    );
    // The same entries labelled with each version before have the hash frozen
    // then.
    for (version, frozen) in [
        (22, "05821d0f3eb6f9206214713acda38d55"),
        (21, "8cb1aa25b93a2386b76a834a2d74974d"),
    ] {
        let entries: Vec<(String, Vec<u8>)> = decompressed_entries(&path)
            .into_iter()
            .map(|(name, raw)| {
                if name != "metadata.json.zst" {
                    return (name, raw);
                }
                let text = String::from_utf8(raw).unwrap();
                let relabelled = text.replace("\"version\":23", &format!("\"version\":{version}"));
                assert_ne!(relabelled, text);
                (name, relabelled.into_bytes())
            })
            .collect();
        assert_eq!(
            restamped_content_hash(&entries).hash.content_xxh128,
            frozen,
            "version {version}"
        );
    }

    // All hashes should be non-empty 32-char hex strings
    assert_eq!(loaded.content_hash.metadata_xxh128.len(), 32);
    assert_eq!(loaded.content_hash.cameras_xxh128.len(), 32);
    assert_eq!(loaded.content_hash.images_xxh128.len(), 32);
    assert_eq!(loaded.content_hash.points3d_xxh128.len(), 32);
    assert_eq!(loaded.content_hash.tracks_xxh128.len(), 32);
    assert_eq!(loaded.content_hash.content_xxh128.len(), 32);
    // Hashed like any other section even though it stays out of
    // `content_xxh128`.
    assert_eq!(loaded.content_hash.derived_xxh128.len(), 32);
}

/// Copy the archive at `src` to `dst` with `metadata.json`'s version set to
/// `version`. For a version before the colour model the `colour_model/`
/// section and its hash key are left out too
/// ([`without_colour_model`]), since no file of such a version holds them,
/// for one before the distances were annotations they are stored as such
/// a version stores them ([`with_distances_in_measurements`]), and for one
/// before the patch parents those are left out. Nothing else
/// is changed, and no other hash is recomputed.
fn relabel_version(src: &std::path::Path, dst: &std::path::Path, version: u64) {
    use std::io::Write;
    let mut entries = decompressed_entries(src);
    if version < u64::from(PATCH_PARENTS_FORMAT_VERSION) {
        entries = without_patch_parents(entries);
    }
    if version < u64::from(COLOUR_MODEL_FORMAT_VERSION) {
        entries = without_colour_model(entries);
    }
    if version < u64::from(ANNOTATION_DISTANCE_FORMAT_VERSION) {
        entries = with_distances_in_measurements(entries);
    }
    let mut zip = zip::ZipWriter::new(std::fs::File::create(dst).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, raw) in entries {
        let raw = if name == "metadata.json.zst" {
            let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            json["version"] = serde_json::json!(version);
            serde_json::to_vec(&json).unwrap()
        } else {
            raw
        };
        zip.start_file(name, stored).unwrap();
        zip.write_all(&zstd::bulk::compress(&raw, 3).unwrap())
            .unwrap();
    }
    zip.finish().unwrap();
}

/// `entries` (decompressed) without the `colour_model/` section and without
/// the `colour_model_xxh128` key of `content_hash.json`: what a file older
/// than version 19 holds of them. The other hashes are left as they are.
pub(crate) fn without_colour_model(entries: Vec<(String, Vec<u8>)>) -> Vec<(String, Vec<u8>)> {
    entries
        .into_iter()
        .filter(|(name, _)| !name.starts_with("colour_model/"))
        .map(|(name, raw)| {
            if name != "content_hash.json.zst" {
                return (name, raw);
            }
            let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            json.as_object_mut().unwrap().remove("colour_model_xxh128");
            (name, serde_json::to_vec(&json).unwrap())
        })
        .collect()
}

/// `entries` (decompressed) of a file this build wrote, with its distances
/// stored as a file older than version 22 stores them: the entries under
/// `measurements/distance/`, their number named `distance_measurement_count`
/// in the two `metadata.json` entries, and the two sections each with its own
/// hash key. The other hashes are left as they are. A file without distances
/// comes back unchanged.
pub(crate) fn with_distances_in_measurements(
    entries: Vec<(String, Vec<u8>)>,
) -> Vec<(String, Vec<u8>)> {
    let edit = |raw: &[u8], f: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>)| {
        let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
        f(json.as_object_mut().unwrap());
        serde_json::to_vec(&json).unwrap()
    };
    if !(entries.iter()).any(|(name, _)| name.starts_with("annotations/distance/")) {
        return entries;
    }
    let mut entries: Vec<(String, Vec<u8>)> = entries
        .into_iter()
        .map(|(name, raw)| {
            let raw = match name.as_str() {
                "metadata.json.zst" | "annotations/distance/metadata.json.zst" => {
                    edit(&raw, &|o| {
                        let count = o.remove("annotation_distance_count").unwrap();
                        o.insert("distance_measurement_count".into(), count);
                    })
                }
                _ => raw,
            };
            let name = name.replace("annotations/distance/", "measurements/distance/");
            (name, raw)
        })
        .collect();
    let hash = |prefix| section_digest(&entries, prefix).map(sfmtool_archive_io::format_hash);
    let keys = [
        ("measurements_xxh128", hash("measurements/")),
        ("annotations_xxh128", hash("annotations/")),
    ];
    for (name, raw) in &mut entries {
        if name == "content_hash.json.zst" {
            *raw = edit(raw, &|o| {
                for (key, hash) in &keys {
                    match hash {
                        Some(hash) => o.insert((*key).into(), hash.as_str().into()),
                        None => o.remove(*key),
                    };
                }
            });
        }
    }
    entries
}

/// The patch surface of `data` at resolution `r` whose every point is
/// unmeasured: zero rows for the points with no patch surface and their
/// observations, the default rows for the rest.
pub(crate) fn unmeasured_surface(data: &SfmrData, r: usize) -> Option<PatchSurfaceColumns> {
    let u = data.patch_u_halfvec_xyz.as_ref()?;
    let v = data.patch_v_halfvec_xyz.as_ref()?;
    let has_patch = points_with_a_patch_surface(u.as_slice()?, v.as_slice()?)?;
    PatchSurfaceColumns::default_rows(r, &has_patch, data.point_indexes.as_slice()?)
}

/// Every entry of the archive at `path`, decompressed, in archive order.
pub(crate) fn decompressed_entries(path: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    use std::io::Read;
    let mut archive = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();
    names
        .into_iter()
        .map(|name| {
            let mut compressed = Vec::new();
            archive
                .by_name(&name)
                .unwrap()
                .read_to_end(&mut compressed)
                .unwrap();
            let raw = zstd::stream::decode_all(&compressed[..]).unwrap();
            (name, raw)
        })
        .collect()
}

/// XXH128 over the entries of `entries` under `prefix`, in lexicographic
/// path order: the format's section rule, spelled out rather than borrowed
/// from the writer. `None` where no entry is under `prefix`.
pub(crate) fn section_digest(entries: &[(String, Vec<u8>)], prefix: &str) -> Option<u128> {
    let mut section: Vec<&(String, Vec<u8>)> = entries
        .iter()
        .filter(|(name, _)| name.starts_with(prefix))
        .collect();
    if section.is_empty() {
        return None;
    }
    section.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    for (_, raw) in section {
        hasher.update(raw);
    }
    Some(hasher.digest128())
}

/// The `content_hash.json` of `entries` (decompressed): every hash
/// recomputed from them by the format's rule.
pub(crate) fn restamped_content_hash(entries: &[(String, Vec<u8>)]) -> StoredContentHash {
    use sfmtool_archive_io::{format_hash, SectionDigests};
    let digest = |prefix: &str| section_digest(entries, prefix);
    let hex = |h: Option<u128>| h.map(format_hash);
    let metadata = digest("metadata.json.zst").unwrap();
    let cameras = digest("cameras/").unwrap();
    let (rigs, frames) = (digest("rigs/"), digest("frames/"));
    let images = digest("images/").unwrap();
    let points3d = digest("points3d/").unwrap();
    let tracks = digest("tracks/").unwrap();
    let measurements = digest("measurements/");
    let annotations = digest("annotations/");
    let colour_model = digest("colour_model/");
    let mut digests = SectionDigests::new();
    for h in [Some(metadata), Some(cameras), rigs, frames]
        .into_iter()
        .chain([
            Some(images),
            Some(points3d),
            Some(tracks),
            measurements,
            annotations,
            colour_model,
        ])
        .flatten()
    {
        digests.push(h);
    }
    let hash = ContentHash {
        metadata_xxh128: format_hash(metadata),
        cameras_xxh128: format_hash(cameras),
        rigs_xxh128: hex(rigs),
        frames_xxh128: hex(frames),
        images_xxh128: format_hash(images),
        points3d_xxh128: format_hash(points3d),
        tracks_xxh128: format_hash(tracks),
        annotations_xxh128: hex(annotations),
        colour_model_xxh128: hex(colour_model),
        derived_xxh128: format_hash(digest("derived/").unwrap()),
        content_xxh128: format_hash(digests.finish()),
    };
    StoredContentHash {
        hash,
        measurements_xxh128: hex(measurements),
    }
}

/// The JSON of `hashes` as a writer of any version wrote it: the keys of
/// [`ContentHash`] in its order, `measurements_xxh128` after `tracks_xxh128`.
pub(crate) fn content_hash_json(hashes: &StoredContentHash) -> Vec<u8> {
    let mut text = serde_json::to_string(&hashes.hash).unwrap();
    if let Some(measurements) = &hashes.measurements_xxh128 {
        let tracks = format!("\"tracks_xxh128\":\"{}\",", hashes.hash.tracks_xxh128);
        let both = format!("{tracks}\"measurements_xxh128\":\"{measurements}\",");
        assert_eq!(text.matches(&tracks).count(), 1);
        text = text.replace(&tracks, &both);
    }
    text.into_bytes()
}

/// Write `entries` (decompressed) to `dst` with every hash in
/// `content_hash.json` recomputed from them by the format's rule, so the
/// verifier judges the archive by its structure alone.
pub(crate) fn write_restamped(entries: &[(String, Vec<u8>)], dst: &std::path::Path) {
    use std::io::Write;
    let hashes = restamped_content_hash(entries);
    let hash_bytes = content_hash_json(&hashes);
    let mut zip = zip::ZipWriter::new(std::fs::File::create(dst).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, raw) in entries {
        let raw = if name == "content_hash.json.zst" {
            &hash_bytes
        } else {
            raw
        };
        zip.start_file(name, stored).unwrap();
        zip.write_all(&zstd::bulk::compress(raw, 3).unwrap())
            .unwrap();
    }
    zip.finish().unwrap();
}

/// `entries` of a file this build wrote, edited into what a writer of
/// `version`, 16 or 17, wrote for the same value: `metadata.json` at
/// `version`, and none of the patch surface's keys in `points3d/metadata.json`
/// and `tracks/metadata.json`, which those versions do not define. A file with
/// a patch surface has no such version, so its entries stay. The
/// `colour_model/` section, which those versions do not define either, is
/// left out ([`without_colour_model`]), and distances are stored as those
/// versions store them ([`with_distances_in_measurements`]).
pub(crate) fn as_version_before_patch_surface(
    entries: Vec<(String, Vec<u8>)>,
    version: u32,
) -> Vec<(String, Vec<u8>)> {
    assert!(version < PATCH_SURFACE_FORMAT_VERSION);
    let entries =
        with_distances_in_measurements(without_colour_model(without_patch_parents(entries)));
    let edit = |raw: &[u8], f: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>)| {
        let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
        f(json.as_object_mut().unwrap());
        serde_json::to_vec(&json).unwrap()
    };
    entries
        .into_iter()
        .map(|(name, raw)| {
            let raw = match name.as_str() {
                "metadata.json.zst" => edit(&raw, &|o| {
                    o.insert("version".into(), version.into());
                }),
                "points3d/metadata.json.zst" => edit(&raw, &|o| {
                    o.remove("has_patch_surface");
                    o.remove("patch_surface_resolution");
                    o.remove("patch_surface_status_names");
                    o.remove("patch_height_coding");
                }),
                "tracks/metadata.json.zst" => edit(&raw, &|o| {
                    o.remove("patch_visibility_coding");
                }),
                _ => raw,
            };
            (name, raw)
        })
        .collect()
}

/// Copy the file `src`, which this build wrote without a patch surface, to
/// `dst` as the file a writer of `version`, 16 or 17, wrote for the same
/// value ([`as_version_before_patch_surface`]), with its hashes restamped.
pub(crate) fn rewrite_as_version_before_patch_surface(
    src: &std::path::Path,
    dst: &std::path::Path,
    version: u32,
) {
    write_restamped(
        &as_version_before_patch_surface(decompressed_entries(src), version),
        dst,
    );
}

/// Every reader of the crate, each giving the error it returns for `path`, or
/// `None` where it read the file.
fn every_reader_error(path: &std::path::Path) -> Vec<(&'static str, Option<SfmrError>)> {
    vec![
        ("read_sfmr", read_sfmr(path).err()),
        ("read_sfmr_metadata", read_sfmr_metadata(path).err()),
        ("read_sfmr_image_names", read_sfmr_image_names(path).err()),
        ("read_sfmr_content_hash", read_sfmr_content_hash(path).err()),
    ]
}

/// Assert that every reader and `verify_sfmr` refuse `path` as a file of
/// `version`, no longer read, with the one message that names the file, its
/// version, the oldest version read and the last release that reads it.
fn assert_refused_as_no_longer_read(path: &std::path::Path, version: u32) {
    let expected = format!(
        "{} is a version {version} .sfmr file, and this sfmtool reads .sfmr files of version \
         16 or later. sfmtool 0.4.1 is the last release that reads version {version}: install \
         it, run `sfm ws upgrade` on the workspace, then use the file with this release.",
        path.display()
    );
    for (reader, error) in every_reader_error(path) {
        match error {
            Some(SfmrError::VersionNoLongerRead {
                path: p,
                version: v,
            }) => {
                assert_eq!((p.as_path(), v), (path, version), "{reader}");
            }
            other => panic!("{reader} gave {other:?}"),
        }
    }
    assert_eq!(read_sfmr(path).err().unwrap().to_string(), expected);
    assert_eq!(verify_sfmr(path).unwrap(), (false, vec![expected]));
}

/// A version 15 file, the version just below the oldest read, is refused by
/// every reader for its version: the file is the version 15 layout of a value
/// this build wrote (`float32` readings, the full normals column), whose
/// other entries this build would read.
#[test]
fn a_version_15_file_is_refused_naming_the_last_release_that_reads_it() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let current = dir.join("current.sfmr");
    let old = dir.join("v15.sfmr");
    write_sfmr(&current, &mut data_with_every_optional_column()).unwrap();
    rewrite_as_version_15(&current, &old, &dir);
    assert_refused_as_no_longer_read(&old, 15);

    // The version alone decides it: the current layout labelled 15 is refused
    // the same way.
    let relabelled = dir.join("relabelled.sfmr");
    relabel_version(&current, &relabelled, 15);
    assert_refused_as_no_longer_read(&relabelled, 15);
}

/// Rewrite a current `.sfmr` file into the version 1 on-disk layout: Euclidean
/// `positions_xyz` `(P, 3)`, the track point-index array named
/// `points3d_indexes`, the normals named `estimated_normals_xyz`, the
/// `points3d_count` metadata key, no `infinity_point_count` or
/// `feature_source` key, the derived statistics under `images/`, the
/// timestamp in `metadata.json` with no `written.json`, and no derived hash.
fn rewrite_current_as_v1(current: &std::path::Path, v1_path: &std::path::Path) {
    use std::io::{Read, Write};

    let file = std::fs::File::open(current).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();

    let out = std::fs::File::create(v1_path).unwrap();
    let mut zip = zip::ZipWriter::new(out);
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let edit_json = |compressed: &[u8], edit: &dyn Fn(&mut serde_json::Map<_, _>)| -> Vec<u8> {
        let mut json: serde_json::Value =
            serde_json::from_slice(&zstd::stream::decode_all(compressed).unwrap()).unwrap();
        edit(json.as_object_mut().unwrap());
        zstd::bulk::compress(&serde_json::to_vec(&json).unwrap(), 3).unwrap()
    };
    let to_v1_keys = |obj: &mut serde_json::Map<String, serde_json::Value>| {
        if let Some(pc) = obj.remove("point_count") {
            obj.insert("points3d_count".into(), pc);
        }
        obj.remove("infinity_point_count");
    };

    for name in &names {
        let mut compressed = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut compressed)
            .unwrap();
        let (v1_name, bytes) = if name == "written.json.zst" {
            continue;
        } else if name == "metadata.json.zst" {
            let bytes = edit_json(&compressed, &|obj| {
                to_v1_keys(obj);
                obj.remove("feature_source");
                obj.insert("version".into(), serde_json::json!(1));
                obj.insert(
                    "timestamp".into(),
                    serde_json::json!("2025-12-21T14:32:15.123456+00:00"),
                );
            });
            (name.clone(), bytes)
        } else if name == "content_hash.json.zst" {
            let bytes = edit_json(&compressed, &|obj| {
                obj.remove("derived_xxh128");
            });
            (name.clone(), bytes)
        } else if name == "points3d/metadata.json.zst" {
            (name.clone(), edit_json(&compressed, &|obj| to_v1_keys(obj)))
        } else if name.starts_with("points3d/positions_xyzw.") {
            // Drop the homogeneous `w` column: keep the first 3 of every 4
            // little-endian f64 values (24 of every 32 bytes).
            let xyzw = zstd::stream::decode_all(&compressed[..]).unwrap();
            let mut xyz = Vec::with_capacity(xyzw.len() / 4 * 3);
            for row in xyzw.as_chunks::<32>().0 {
                xyz.extend_from_slice(&row[..24]);
            }
            let v1_name = name
                .replace("positions_xyzw", "positions_xyz")
                .replace(".4.float64", ".3.float64");
            (v1_name, zstd::bulk::compress(&xyz, 3).unwrap())
        } else if name.starts_with("tracks/point_indexes.") {
            (
                name.replace("point_indexes", "points3d_indexes"),
                compressed,
            )
        } else if let Some(rest) = name.strip_prefix("derived/") {
            (format!("images/{rest}"), compressed)
        } else if name.starts_with("points3d/normals_xyz.") {
            (
                name.replace("normals_xyz", "estimated_normals_xyz"),
                compressed,
            )
        } else {
            (name.clone(), compressed)
        };
        zip.start_file(&v1_name, stored).unwrap();
        zip.write_all(&bytes).unwrap();
    }
    zip.finish().unwrap();
}

/// A version 1 file lacks keys and entries the readers would otherwise
/// require, and is still refused for its version: the version is checked
/// before anything that depends on it is parsed.
#[test]
fn a_version_1_file_is_refused_for_its_version_before_what_it_lacks() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let current = dir.join("current.sfmr");
    let v1 = dir.join("v1.sfmr");
    write_sfmr(&current, &mut make_test_data()).unwrap();
    rewrite_current_as_v1(&current, &v1);
    assert_refused_as_no_longer_read(&v1, 1);
}

/// A version newer than this build's, and version 0, which no writer has
/// produced, are refused as unsupported, by every reader and by
/// `verify_sfmr`, without naming a release.
#[test]
fn a_version_above_the_current_one_or_zero_is_refused_as_unsupported() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let src = dir.join("current.sfmr");
    write_sfmr(&src, &mut make_test_data()).unwrap();

    for version in [SFMR_FORMAT_VERSION + 1, 0] {
        let dst = dir.join(format!("v{version}.sfmr"));
        relabel_version(&src, &dst, version.into());
        let expected = format!(
            "unsupported .sfmr format version {version} (this build reads versions 16 to 23)"
        );
        for (reader, error) in every_reader_error(&dst) {
            match error.map(|e| problem_in(e, &dst)) {
                Some(SfmrError::InvalidFormat(m)) => assert_eq!(m, expected, "{reader}"),
                other => panic!("{reader} gave {other:?}"),
            }
        }
        assert_eq!(
            verify_sfmr(&dst).unwrap(),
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
        match crate::read::parse_metadata(metadata, std::path::Path::new("far.sfmr")) {
            Err(SfmrError::InvalidFormat(message)) => assert_eq!(
                message,
                format!(
                    "unsupported .sfmr format version {version} (this build reads versions 16 to 23)"
                )
            ),
            other => panic!("version {version} gave {other:?}"),
        }
    }
}

#[test]
fn test_point_at_infinity_round_trip() {
    let mut data = make_test_data();
    // Turn point 4 (observed only by image 0) into a point at infinity:
    // a unit direction with `w == 0`.
    data.positions_xyzw[[4, 0]] = 0.0;
    data.positions_xyzw[[4, 1]] = 0.0;
    data.positions_xyzw[[4, 2]] = -1.0; // toward the content seen by image 0 (−Z)
    data.positions_xyzw[[4, 3]] = 0.0;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    write_sfmr(&path, &mut data).unwrap();

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "Verification failed: {:?}", errors);

    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.metadata.infinity_point_count, 1);
    assert_eq!(loaded.positions_xyzw[[4, 3]], 0.0);

    // Depth statistics count the infinity point separately. Image 0 also
    // observes finite points 0 and 1, so its finite `count` stays 2.
    let img0 = &loaded.depth_statistics.images[0];
    assert_eq!(img0.observed.infinity_count, 1);
    assert_eq!(img0.observed.count, 2);
}

// NOTE: test_reconstruction_round_trip is intentionally omitted here.
// It tests SfmrReconstruction which lives in sfmtool-core, not sfmtool-sfmr-format.
// That test remains in sfmtool-core.

#[test]
fn test_empty_reconstruction() {
    let num_buckets = 128;
    let mut data = SfmrData {
        workspace_dir: None,
        metadata: SfmrMetadata {
            version: 2,
            operation: "sfm_solve".into(),
            tool: "colmap".into(),
            tool_version: "3.10".into(),
            tool_options: BTreeMap::new(),
            workspace: WorkspaceMetadata {
                absolute_path: "/tmp/workspace".into(),
                relative_path: "..".into(),
                contents: WorkspaceContents {
                    feature_tool: "colmap".into(),
                    feature_type: "sift".into(),
                    feature_options: serde_json::json!({}),
                    feature_prefix_dir: String::new(),
                },
            },
            timestamp: "2025-12-21T14:32:15.123456Z".into(),
            image_count: 0,
            point_count: 0,
            infinity_point_count: 0,
            observation_count: 0,
            camera_count: 0,
            rig_count: None,
            sensor_count: None,
            frame_count: None,
            annotation_distance_count: None,
            annotation_edge_count: None,
            world_space_unit: None,
            feature_source: FEATURE_SOURCE_SIFT_FILES.to_string(),
        },
        content_hash: ContentHash {
            derived_xxh128: String::new(),
            metadata_xxh128: String::new(),
            cameras_xxh128: String::new(),
            rigs_xxh128: None,
            frames_xxh128: None,
            images_xxh128: String::new(),
            points3d_xxh128: String::new(),
            tracks_xxh128: String::new(),
            annotations_xxh128: None,
            colour_model_xxh128: None,
            content_xxh128: String::new(),
        },
        rig_frame_data: None,
        cameras: vec![],
        image_names: vec![],
        camera_indexes: Array1::from_vec(vec![]),
        quaternions_wxyz: Array2::zeros((0, 4)),
        translations_xyz: Array2::zeros((0, 3)),
        feature_tool_hashes: Some(vec![]),
        sift_content_hashes: Some(vec![]),
        image_file_hashes: None,
        thumbnails_y_x_rgb: Some(Array4::zeros((0, 128, 128, 3))),
        focal_adjustments: None,
        principal_point_adjustments_xy: None,
        radial_bspline_adjustments: None,
        rolling_shutter_rates_xyz: None,
        image_readings: Some(test_image_readings(0)),
        positions_xyzw: Array2::zeros((0, 4)),
        colors_rgb: Array2::zeros((0, 3)),
        reprojection_errors: Array1::from_vec(vec![]),
        normals_xyz: Some(Array2::zeros((0, 3))),
        normal_confidence: None,
        point_constraints: None,
        constraint_distances: None,
        constraint_reference_images: None,
        patch_u_halfvec_xyz: None,
        patch_v_halfvec_xyz: None,
        patch_bitmaps_y_x_rgba: None,
        patch_surface: None,
        image_indexes: Array1::from_vec(vec![]),
        feature_indexes: Some(Array1::from_vec(vec![])),
        keypoints_xy: Some(Array2::zeros((0, 2))),
        observation_confidence: None,
        observation_readings: None,
        point_indexes: Array1::from_vec(vec![]),
        observation_counts: Array1::from_vec(vec![]),
        reference_observations: None,
        patch_parent_point_indexes: None,
        depth_statistics: DepthStatistics {
            num_histogram_buckets: num_buckets as u32,
            images: vec![],
        },
        observed_depth_histogram_counts: Array2::zeros((0, num_buckets)),
        annotations: Default::default(),
        colour_model: None,
        view_direction_terms: None,
    };

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    write_sfmr_with_options(&path, &mut data, &options).unwrap();

    // Read back
    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.metadata.image_count, 0);
    assert_eq!(loaded.metadata.point_count, 0);
    assert_eq!(loaded.metadata.observation_count, 0);
    assert_eq!(loaded.cameras.len(), 0);
    assert_eq!(loaded.image_names.len(), 0);
    assert_eq!(loaded.positions_xyzw.shape(), &[0, 4]);

    // Verify
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(
        valid,
        "Empty reconstruction verification failed: {:?}",
        errors
    );
}

#[test]
fn test_multiple_cameras() {
    let mut data = make_test_data();
    // Add a second camera (OPENCV model)
    data.cameras.push(SfmrCamera {
        model: "OPENCV".into(),
        width: 3840,
        height: 2160,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: [
            ("focal_length_x".into(), 2000.0),
            ("focal_length_y".into(), 2000.0),
            ("principal_point_x".into(), 1920.0),
            ("principal_point_y".into(), 1080.0),
            ("radial_distortion_k1".into(), 0.01),
            ("radial_distortion_k2".into(), -0.02),
            ("tangential_distortion_p1".into(), 0.001),
            ("tangential_distortion_p2".into(), -0.001),
        ]
        .into_iter()
        .collect(),
    });
    data.metadata.camera_count = 2;
    // Assign image 2 to camera 1
    data.camera_indexes[2] = 1;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.cameras.len(), 2);
    assert_eq!(loaded.cameras[0].model, "PINHOLE");
    assert_eq!(loaded.cameras[1].model, "OPENCV");
    assert_eq!(loaded.cameras[1].width, 3840);
    assert_eq!(loaded.camera_indexes[2], 1);

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "Multi-camera verification failed: {:?}", errors);
}

#[test]
fn test_normals_are_unit_vectors() {
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    write_sfmr(&path, &mut data).unwrap();
    let loaded = read_sfmr(&path).unwrap();

    // Verify all normals are unit vectors
    let normals = loaded.normals_xyz.expect("normals present");
    for i in 0..normals.shape()[0] {
        let nx = normals[[i, 0]] as f64;
        let ny = normals[[i, 1]] as f64;
        let nz = normals[[i, 2]] as f64;
        let norm = (nx * nx + ny * ny + nz * nz).sqrt();
        assert!(
            (norm - 1.0).abs() < 0.01,
            "Normal {i} should be unit vector, got norm = {norm}"
        );
    }
}

#[test]
fn test_write_preserves_set_normals_and_fills_missing() {
    // The default write preserves any normal already set and recomputes only
    // the missing (zero) rows from geometry. In make_test_data all cameras
    // sit at the origin (zero translations), so the mean-viewing recompute
    // for a point P points roughly toward -P — distinguishable from a set
    // normal that disagrees with it.
    let mut data = make_test_data();

    // Point 0 is at (0, 0, -5); its mean-viewing normal (toward the origin
    // cameras) would be (0, 0, 1). Store the opposite, (0, 0, -1): a *set*
    // normal that recompute would flip.
    let set = data.normals_xyz.as_mut().unwrap();
    set[[0, 0]] = 0.0;
    set[[0, 1]] = 0.0;
    set[[0, 2]] = -1.0;
    // Point 1 has no normal yet — the zero vector. It must be filled.
    set[[1, 0]] = 0.0;
    set[[1, 1]] = 0.0;
    set[[1, 2]] = 0.0;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();
    let loaded = read_sfmr(&path).unwrap();
    let normals = loaded.normals_xyz.expect("normals present");

    // Point 0's set normal is preserved (z = -1), not overwritten with the
    // recomputed mean-viewing normal (which would have z = +1).
    assert!(
        normals[[0, 2]] < -0.5,
        "set normal should be preserved, got {:?}",
        normals.row(0)
    );

    // Point 1's missing normal is filled from the recompute: a non-zero unit
    // vector pointing roughly toward -P = -(1, 0, -6).
    let n1 = normals.row(1);
    let norm1 = (n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]).sqrt();
    assert!(
        (norm1 - 1.0).abs() < 0.01,
        "missing normal should be filled"
    );
    assert!(
        n1[0] < 0.0 && n1[2] > 0.0,
        "filled normal should point toward -P"
    );
}

#[test]
fn a_near_zero_normal_is_filled_whether_or_not_the_write_skips_statistics() {
    // A row within the missing-normal tolerance of zero is filled by every
    // write, so skipping the statistics pass does not change which rows count
    // as missing.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut filled = Vec::new();
    for skip in [false, true] {
        let mut data = make_test_data();
        let set = data.normals_xyz.as_mut().unwrap();
        set[[1, 0]] = 1e-4;
        set[[1, 1]] = 0.0;
        set[[1, 2]] = 0.0;
        let path = dir.join(format!("skip_{skip}.sfmr"));
        let options = WriteOptions {
            skip_recompute_depth_stats: skip,
            ..WriteOptions::default()
        };
        write_sfmr_with_options(&path, &mut data, &options).unwrap();
        let normals = read_sfmr(&path).unwrap().normals_xyz.unwrap();
        let n1 = normals.row(1).to_owned();
        let norm = n1.dot(&n1).sqrt();
        assert!(
            (norm - 1.0).abs() < 0.01,
            "skip={skip}: near-zero normal should be filled, got {n1:?}"
        );
        filled.push(n1);
    }
    assert_eq!(filled[0], filled[1]);
}

#[test]
fn test_round_trip_without_normals() {
    // Normals are optional: `None` opts out entirely, so no normals are
    // written and the reloaded data carries `None`.
    let mut data = make_test_data();
    data.normals_xyz = None;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.normals_xyz.is_none());

    // The normals entry is absent from the archive.
    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert!(archive
        .by_name("points3d/normals_xyz.5.3.float32.zst")
        .is_err());

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "no-normals verification failed: {errors:?}");
}

/// Copy a `.sfmr` archive, dropping `key` from the JSON entry `meta_entry`
/// (e.g. `points3d/metadata.json.zst`) — the shape of a file written before
/// that flag existed. Section hashes are not recomputed (the reader does not
/// check them; `verify_sfmr` does).
fn rewrite_without_meta_key(
    src: &std::path::Path,
    dst: &std::path::Path,
    meta_entry: &str,
    key: &str,
) {
    use std::io::{Read, Write};

    let file = std::fs::File::open(src).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();

    let out = std::fs::File::create(dst).unwrap();
    let mut zip = zip::ZipWriter::new(out);
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);

    for name in &names {
        let mut compressed = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut compressed)
            .unwrap();
        zip.start_file(name, stored).unwrap();
        if name == meta_entry {
            let mut json: serde_json::Value =
                serde_json::from_slice(&zstd::stream::decode_all(&compressed[..]).unwrap())
                    .unwrap();
            json.as_object_mut().unwrap().remove(key);
            let bytes = zstd::bulk::compress(&serde_json::to_vec(&json).unwrap(), 3).unwrap();
            zip.write_all(&bytes).unwrap();
        } else {
            zip.write_all(&compressed).unwrap();
        }
    }
    zip.finish().unwrap();
}

/// `points3d/metadata.json` of a written `.sfmr`, as JSON.
fn read_points3d_metadata(path: &std::path::Path) -> serde_json::Value {
    use std::io::Read;

    let file = std::fs::File::open(path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    let mut compressed = Vec::new();
    archive
        .by_name("points3d/metadata.json.zst")
        .unwrap()
        .read_to_end(&mut compressed)
        .unwrap();
    serde_json::from_slice(&zstd::stream::decode_all(&compressed[..]).unwrap()).unwrap()
}

/// Copy a `.sfmr` archive, replacing the decompressed payload of every entry
/// `edit` hands back a new one for -- the shape of a file some other writer, or
/// a hand edit, produced. Section hashes are not recomputed, so `verify_sfmr`
/// reports the section's own mismatch alongside whatever the edit broke.
fn rewrite_entries(
    src: &std::path::Path,
    dst: &std::path::Path,
    edit: impl Fn(&str, &[u8]) -> Option<Vec<u8>>,
) {
    use std::io::{Read, Write};

    let file = std::fs::File::open(src).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();

    let out = std::fs::File::create(dst).unwrap();
    let mut zip = zip::ZipWriter::new(out);
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);

    for name in &names {
        let mut compressed = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut compressed)
            .unwrap();
        zip.start_file(name, stored).unwrap();
        let raw = zstd::stream::decode_all(&compressed[..]).unwrap();
        match edit(name, &raw) {
            Some(replacement) => zip
                .write_all(&zstd::bulk::compress(&replacement, 3).unwrap())
                .unwrap(),
            None => zip.write_all(&compressed).unwrap(),
        }
    }
    zip.finish().unwrap();
}

/// Copy a `.sfmr` archive, renaming and replacing the decompressed payload of
/// every entry `edit` hands back a new name and payload for. Section hashes
/// are not recomputed.
fn rewrite_renaming(
    src: &std::path::Path,
    dst: &std::path::Path,
    edit: impl Fn(&str, &[u8]) -> Option<(String, Vec<u8>)>,
) {
    use std::io::{Read, Write};

    let mut archive = zip::ZipArchive::new(std::fs::File::open(src).unwrap()).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();
    let mut zip = zip::ZipWriter::new(std::fs::File::create(dst).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for name in &names {
        let mut compressed = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut compressed)
            .unwrap();
        let raw = zstd::stream::decode_all(&compressed[..]).unwrap();
        match edit(name, &raw) {
            Some((new_name, replacement)) => {
                zip.start_file(&new_name, stored).unwrap();
                zip.write_all(&zstd::bulk::compress(&replacement, 3).unwrap())
                    .unwrap();
            }
            None => {
                zip.start_file(name, stored).unwrap();
                zip.write_all(&compressed).unwrap();
            }
        }
    }
    zip.finish().unwrap();
}

/// The values of a little-endian `float16` payload, widened.
fn float16_payload(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| half::f16::from_le_bytes(*b).to_f32())
        .collect()
}

/// The little-endian bytes of `values`.
fn float32_payload(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `current`, a file this build wrote, rewritten in the version 15 layout of
/// the same values: every `.float16.` reading entry widened to `.float32.`
/// (a score's `_zncc_deficit` entry `w` as its `_zncc` entry `1 − w`), the
/// full normals column in place of the underived normals, and the version 15.
/// The hashes are not restamped, since no reader of this build gets past the
/// version.
fn rewrite_as_version_15(current: &std::path::Path, path: &std::path::Path, dir: &std::path::Path) {
    rewrite_renaming(current, path, |name, raw| {
        if name == "metadata.json.zst" {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["version"] = serde_json::json!(15);
            return Some((name.to_string(), serde_json::to_vec(&json).unwrap()));
        }
        // A score's deficit entry becomes the score's own entry, 1 − w.
        let deficit = name.contains("_zncc_deficit.");
        let renamed = name
            .replace("_zncc_deficit.", "_zncc.")
            .replace(".float16.", ".float32.");
        if renamed == name {
            return None;
        }
        let mut values = float16_payload(raw);
        if deficit {
            values.iter_mut().for_each(|w| *w = 1.0 - *w);
        }
        Some((renamed, float32_payload(&values)))
    });
    let normals = read_sfmr(current).unwrap().normals_xyz;
    with_full_normals(path, dir, normals.as_ref());
}

/// Rewrite `path`, a file this build wrote and then edited, with its normals
/// as a version 15 file stores them: the full `points3d/normals_xyz`
/// column `normals`, the normals the value written held after the write, in
/// place of any `points3d/underived_normals_xyz` entry. Nothing changes for a
/// file without the patch frame or without normals. Hashes are not
/// restamped.
fn with_full_normals(path: &std::path::Path, dir: &std::path::Path, normals: Option<&Array2<f32>>) {
    use std::io::{Read, Write};

    let meta = read_points3d_metadata(path);
    let Some(normals) = normals.filter(|_| meta["has_uv_frames"] == true) else {
        return;
    };

    let staged = dir.join("full_normals.sfmr");
    let mut archive = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&staged).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for name in &names {
        if name.starts_with("points3d/underived_normals_xyz.") {
            continue;
        }
        let mut compressed = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut compressed)
            .unwrap();
        zip.start_file(name, stored).unwrap();
        zip.write_all(&compressed).unwrap();
    }
    zip.start_file(
        format!("points3d/normals_xyz.{}.3.float32.zst", normals.nrows()),
        stored,
    )
    .unwrap();
    zip.write_all(&zstd::bulk::compress(&float32_payload(normals.as_slice().unwrap()), 3).unwrap())
        .unwrap();
    zip.finish().unwrap();
    drop(archive);
    std::fs::rename(&staged, path).unwrap();
}

/// Copy a `.sfmr` archive with `edit` applied to `points3d/metadata.json`.
fn rewrite_points3d_metadata(
    src: &std::path::Path,
    dst: &std::path::Path,
    edit: impl Fn(&mut serde_json::Value),
) {
    rewrite_entries(src, dst, |name, raw| {
        (name == "points3d/metadata.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            edit(&mut json);
            serde_json::to_vec(&json).unwrap()
        })
    });
}

/// A constraint triple over `make_test_data`'s five points: point 1 held,
/// point 2 ranged at 12.5 m from image 2, point 3 ranged at infinity (so its
/// `w` is set to 0 by the caller), and the rest free.
fn with_point_constraints(data: &mut SfmrData) {
    data.point_constraints = Some(Array1::from_vec(vec![
        POINT_CONSTRAINT_FREE,
        POINT_CONSTRAINT_HELD,
        POINT_CONSTRAINT_RANGED,
        POINT_CONSTRAINT_RANGED,
        POINT_CONSTRAINT_FREE,
    ]));
    data.constraint_distances = Some(Array1::from_vec(vec![
        f64::NAN,
        f64::NAN,
        12.5,
        f64::INFINITY,
        f64::NAN,
    ]));
    data.constraint_reference_images = Some(Array1::from_vec(vec![
        NO_REFERENCE_IMAGE,
        NO_REFERENCE_IMAGE,
        2,
        NO_REFERENCE_IMAGE,
        NO_REFERENCE_IMAGE,
    ]));
    // A ranged point at an infinite distance is a direction, which is what its
    // `w` has to say.
    data.positions_xyzw[[3, 3]] = 0.0;
    data.metadata.infinity_point_count = 1;
}

#[test]
fn test_point_constraints_round_trip() {
    // The three columns are written verbatim, read back identically, and the
    // file still verifies.
    let mut data = make_test_data();
    with_point_constraints(&mut data);
    let expected = (
        data.point_constraints.clone().unwrap(),
        data.constraint_reference_images.clone().unwrap(),
    );

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.point_constraints, Some(expected.0));
    assert_eq!(loaded.constraint_reference_images, Some(expected.1));
    // NaN is not equal to itself, so the distances are compared bit for bit.
    let distances = loaded.constraint_distances.unwrap();
    assert!(distances[0].is_nan() && distances[1].is_nan() && distances[4].is_nan());
    assert_eq!(distances[2], 12.5);
    assert_eq!(distances[3], f64::INFINITY);

    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    for name in [
        "points3d/point_constraints.5.uint8.zst",
        "points3d/constraint_distances.5.float64.zst",
        "points3d/constraint_reference_images.5.uint32.zst",
    ] {
        assert!(archive.by_name(name).is_ok(), "missing {name}");
    }

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "constraint verification failed: {errors:?}");
}

#[test]
fn test_point_constraint_code_is_its_place_in_the_legend() {
    // The writer emits `NAMES` as the legend and `code()` as the row, so a code
    // is only readable if the two agree entry for entry.
    for (i, constraint) in PointConstraint::ALL.into_iter().enumerate() {
        assert_eq!(constraint.code() as usize, i);
        assert_eq!(constraint.name(), PointConstraint::NAMES[i]);
        assert_eq!(
            PointConstraint::from_name(constraint.name()),
            Some(constraint)
        );
    }
    assert_eq!(PointConstraint::from_name("Free"), None);
    assert_eq!(PointConstraint::from_name("fixed"), None);
}

#[test]
fn test_point_constraint_legend_round_trip() {
    // The column is numeric and the legend beside it says what each number
    // means, so the file explains its own codes -- and a file that constrains
    // nothing has no codes to explain.
    let mut data = make_test_data();
    with_point_constraints(&mut data);

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    // The writer states the whole canonical legend, in the order that makes each
    // name's position the code stored for it.
    let meta = read_points3d_metadata(&path);
    assert_eq!(
        meta.get("point_constraint_names").unwrap(),
        &serde_json::json!(["free", "ranged", "held"])
    );
    let loaded = read_sfmr(&path).unwrap();
    let named: Vec<&str> = loaded
        .point_constraints
        .as_ref()
        .unwrap()
        .iter()
        .map(|&code| PointConstraint::ALL[code as usize].name())
        .collect();
    assert_eq!(named, ["free", "held", "ranged", "ranged", "free"]);

    // Writing back what was read reproduces the section byte for byte: reading
    // a canonical file changes nothing about its column or its legend.
    let mut again = loaded;
    let round_tripped = dir.join("again.sfmr");
    write_sfmr(&round_tripped, &mut again).unwrap();
    assert_eq!(
        read_sfmr(&round_tripped)
            .unwrap()
            .content_hash
            .points3d_xxh128,
        read_sfmr(&path).unwrap().content_hash.points3d_xxh128
    );

    // A file with no constraints carries no legend to read them through.
    let mut plain = make_test_data();
    let plain_path = dir.join("plain.sfmr");
    write_sfmr(&plain_path, &mut plain).unwrap();
    assert!(read_points3d_metadata(&plain_path)
        .get("point_constraint_names")
        .is_none());
}

#[test]
fn test_point_constraints_read_through_a_permuted_legend() {
    // A file another writer numbered differently is legal, and the reader
    // normalises it: the codes a consumer sees are the canonical ones whatever
    // legend the file stored its column on.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let mut data = make_test_data();
    with_point_constraints(&mut data);
    write_sfmr(&good, &mut data).unwrap();

    // held = 0, free = 1, ranged = 2 in this file.
    let permuted = [
        PointConstraint::Held,
        PointConstraint::Free,
        PointConstraint::Ranged,
    ];
    let permuted_path = dir.join("permuted.sfmr");
    rewrite_entries(&good, &permuted_path, |name, raw| {
        if name == "points3d/metadata.json.zst" {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json.as_object_mut().unwrap().insert(
                "point_constraint_names".into(),
                serde_json::json!(permuted.map(|k| k.name())),
            );
            Some(serde_json::to_vec(&json).unwrap())
        } else if name == "points3d/point_constraints.5.uint8.zst" {
            Some(
                raw.iter()
                    .map(|&code| {
                        let constraint = PointConstraint::ALL[code as usize];
                        permuted.iter().position(|&k| k == constraint).unwrap() as u8
                    })
                    .collect(),
            )
        } else {
            None
        }
    });

    let loaded = read_sfmr(&permuted_path).unwrap();
    assert_eq!(
        loaded.point_constraints.unwrap().to_vec(),
        vec![
            POINT_CONSTRAINT_FREE,
            POINT_CONSTRAINT_HELD,
            POINT_CONSTRAINT_RANGED,
            POINT_CONSTRAINT_RANGED,
            POINT_CONSTRAINT_FREE,
        ]
    );
}

#[test]
fn test_point_constraints_read_through_a_subset_legend() {
    // A legend names only the constraints its file uses: a file with no ranged
    // point may carry `["held", "free"]`, two codes, and the reader still
    // normalises onto the canonical numbering.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let mut data = make_test_data();
    data.point_constraints = Some(Array1::from_vec(vec![
        POINT_CONSTRAINT_FREE,
        POINT_CONSTRAINT_HELD,
        POINT_CONSTRAINT_FREE,
        POINT_CONSTRAINT_HELD,
        POINT_CONSTRAINT_FREE,
    ]));
    data.constraint_distances = Some(Array1::from_vec(vec![f64::NAN; 5]));
    data.constraint_reference_images = Some(Array1::from_vec(vec![NO_REFERENCE_IMAGE; 5]));
    write_sfmr(&good, &mut data).unwrap();

    // held = 0, free = 1 in this file; ranged has no code at all.
    let subset = [PointConstraint::Held, PointConstraint::Free];
    let subset_path = dir.join("subset.sfmr");
    rewrite_entries(&good, &subset_path, |name, raw| {
        if name == "points3d/metadata.json.zst" {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json.as_object_mut().unwrap().insert(
                "point_constraint_names".into(),
                serde_json::json!(subset.map(|k| k.name())),
            );
            Some(serde_json::to_vec(&json).unwrap())
        } else if name == "points3d/point_constraints.5.uint8.zst" {
            Some(
                raw.iter()
                    .map(|&code| {
                        let constraint = PointConstraint::ALL[code as usize];
                        subset.iter().position(|&k| k == constraint).unwrap() as u8
                    })
                    .collect(),
            )
        } else {
            None
        }
    });

    let loaded = read_sfmr(&subset_path).unwrap();
    assert_eq!(
        loaded.point_constraints.unwrap().to_vec(),
        vec![
            POINT_CONSTRAINT_FREE,
            POINT_CONSTRAINT_HELD,
            POINT_CONSTRAINT_FREE,
            POINT_CONSTRAINT_HELD,
            POINT_CONSTRAINT_FREE,
        ]
    );
    verify_sfmr(&subset_path).unwrap();
}

#[test]
fn test_malformed_point_constraint_legend_rejected() {
    // Every rule the legend is held to, applied to the archive bytes of a file
    // that was valid when written -- which is where a hand-edited or
    // foreign-written legend shows up. Each case is refused by the reader and
    // reported by `verify_sfmr`.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let mut data = make_test_data();
    with_point_constraints(&mut data);
    write_sfmr(&good, &mut data).unwrap();

    /// One rejection case: what is broken, the legend the file ends up with
    /// (`None` removes the key), and the phrase the resulting error carries.
    type Case = (&'static str, Option<serde_json::Value>, &'static str);
    let cases: Vec<Case> = vec![
        (
            "a code past the end of the legend",
            Some(serde_json::json!(["free", "ranged"])),
            "past the 2 names its legend gives",
        ),
        (
            "a name the format does not define",
            Some(serde_json::json!(["free", "ranged", "holded"])),
            "not one of",
        ),
        (
            "a name given two codes",
            Some(serde_json::json!(["free", "free", "held"])),
            "repeats",
        ),
        (
            "no legend at all",
            None,
            "carries no point_constraint_names",
        ),
        (
            "a legend that is not a list of names",
            Some(serde_json::json!("free")),
            "not a list of names",
        ),
        (
            "a legend naming nothing",
            Some(serde_json::json!([])),
            "names no constraint at all",
        ),
    ];

    for (what, legend, expected) in cases {
        let path = dir.join("bad.sfmr");
        let _ = std::fs::remove_file(&path);
        rewrite_points3d_metadata(&good, &path, |meta| {
            let object = meta.as_object_mut().unwrap();
            match &legend {
                Some(value) => {
                    object.insert("point_constraint_names".into(), value.clone());
                }
                None => {
                    object.remove("point_constraint_names");
                }
            }
        });

        let err = match read_sfmr(&path) {
            Ok(_) => panic!("{what}: the reader accepted it"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains(expected),
            "{what}: expected {expected:?} in {err:?}"
        );
        let (valid, errors) = verify_sfmr(&path).unwrap();
        assert!(!valid, "{what}: verify accepted it");
        assert!(
            errors.iter().any(|e| e.contains(expected)),
            "{what}: expected {expected:?} in {errors:?}"
        );
    }
}

#[test]
fn test_all_free_point_constraints_are_not_written() {
    // A set in which every point is free says exactly what carrying no set
    // says, so the writer drops it and the reader reports `None`.
    let mut data = make_test_data();
    data.point_constraints = Some(Array1::from_vec(vec![POINT_CONSTRAINT_FREE; 5]));
    data.constraint_distances = Some(Array1::from_vec(vec![f64::NAN; 5]));
    data.constraint_reference_images = Some(Array1::from_vec(vec![NO_REFERENCE_IMAGE; 5]));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.point_constraints.is_none());
    assert!(loaded.constraint_distances.is_none());
    assert!(loaded.constraint_reference_images.is_none());

    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert!(archive
        .by_name("points3d/point_constraints.5.uint8.zst")
        .is_err());
}

#[test]
fn test_round_trip_without_point_constraints() {
    // Absent by default: no entries, no flag, and every point reads as free.
    let mut data = make_test_data();
    assert!(data.point_constraints.is_none());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.point_constraints.is_none());
    assert!(loaded.constraint_distances.is_none());
    assert!(loaded.constraint_reference_images.is_none());

    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    for name in [
        "points3d/point_constraints.5.uint8.zst",
        "points3d/constraint_distances.5.float64.zst",
        "points3d/constraint_reference_images.5.uint32.zst",
    ] {
        assert!(archive.by_name(name).is_err(), "unexpected {name}");
    }
}

#[test]
fn test_point_constraints_covered_by_points3d_hash() {
    // Changing a constraint changes the section digest, so the columns are
    // inside the integrity envelope rather than beside it.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    let mut a = make_test_data();
    with_point_constraints(&mut a);
    let pa = dir.join("a.sfmr");
    write_sfmr(&pa, &mut a).unwrap();

    let mut b = make_test_data();
    with_point_constraints(&mut b);
    b.point_constraints.as_mut().unwrap()[0] = POINT_CONSTRAINT_HELD;
    let pb = dir.join("b.sfmr");
    write_sfmr(&pb, &mut b).unwrap();

    let mut c = make_test_data();
    let pc = dir.join("c.sfmr");
    write_sfmr(&pc, &mut c).unwrap();

    let ha = read_sfmr(&pa).unwrap().content_hash.points3d_xxh128;
    let hb = read_sfmr(&pb).unwrap().content_hash.points3d_xxh128;
    let hc = read_sfmr(&pc).unwrap().content_hash.points3d_xxh128;
    assert_ne!(ha, hb);
    assert_ne!(ha, hc);
}

#[test]
fn test_malformed_point_constraints_rejected() {
    // Every rule the triple is held to, each as its own write attempt. The
    // table names what is broken so a failure says which rule stopped firing.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("bad.sfmr");

    /// One rejection case: what is broken, the edit that breaks it, and the
    /// phrase the resulting error has to carry.
    type Case = (&'static str, Box<dyn Fn(&mut SfmrData)>, &'static str);
    let cases: Vec<Case> = vec![
        (
            "only the constraint column",
            Box::new(|d: &mut SfmrData| {
                d.constraint_distances = None;
                d.constraint_reference_images = None;
            }),
            "present together",
        ),
        (
            "a code outside the canonical numbering",
            Box::new(|d: &mut SfmrData| d.point_constraints.as_mut().unwrap()[0] = 3),
            "past the 3 names its legend gives",
        ),
        (
            "a distance on a free row",
            Box::new(|d: &mut SfmrData| d.constraint_distances.as_mut().unwrap()[0] = 4.0),
            "carries no distance",
        ),
        (
            "a reference on a held row",
            Box::new(|d: &mut SfmrData| d.constraint_reference_images.as_mut().unwrap()[1] = 0),
            "measured from nothing",
        ),
        (
            "a ranged row with no distance",
            Box::new(|d: &mut SfmrData| d.constraint_distances.as_mut().unwrap()[2] = f64::NAN),
            "strictly positive distance",
        ),
        (
            "a finite distance measured from no image",
            Box::new(|d: &mut SfmrData| {
                d.constraint_reference_images.as_mut().unwrap()[2] = NO_REFERENCE_IMAGE
            }),
            "past the 3 images",
        ),
        (
            "a finite distance measured from an image past the end",
            Box::new(|d: &mut SfmrData| d.constraint_reference_images.as_mut().unwrap()[2] = 3),
            "past the 3 images",
        ),
        (
            "a `w` that disagrees with an infinite distance",
            Box::new(|d: &mut SfmrData| {
                d.positions_xyzw[[3, 3]] = 1.0;
                d.metadata.infinity_point_count = 0;
            }),
            "a direction exactly at an infinite distance",
        ),
        (
            "a short column",
            Box::new(|d: &mut SfmrData| {
                d.point_constraints = Some(Array1::from_vec(vec![POINT_CONSTRAINT_FREE; 4]))
            }),
            "len 4 != point_count 5",
        ),
    ];

    for (what, break_it, expected) in cases {
        let mut data = make_test_data();
        with_point_constraints(&mut data);
        break_it(&mut data);
        let err = write_sfmr(&path, &mut data).unwrap_err().to_string();
        assert!(
            err.contains(expected),
            "{what}: expected {expected:?} in {err:?}"
        );
    }
}

#[test]
fn test_normal_confidence_round_trip() {
    // The optional per-point confidence is written verbatim and read back
    // identically, and the file still verifies.
    let mut data = make_test_data();
    let confidence = Array1::from_vec(vec![255u8, 0, 255, 0, 128]);
    data.normal_confidence = Some(confidence.clone());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.normal_confidence, Some(confidence));

    // The entry exists under the spec's name and the flag is set.
    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert!(archive
        .by_name("points3d/normal_confidence.5.uint8.zst")
        .is_ok());

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "confidence verification failed: {errors:?}");
}

#[test]
fn test_round_trip_without_normal_confidence() {
    // Absent by default: no entry, no flag, and the reader reports `None`
    // (meaning "no confidence information", not "all confident").
    let mut data = make_test_data();
    assert!(data.normal_confidence.is_none());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.normal_confidence.is_none());

    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert!(archive
        .by_name("points3d/normal_confidence.5.uint8.zst")
        .is_err());
}

#[test]
fn test_missing_normal_confidence_flag_reads_as_absent() {
    // A file written before the flag existed carries neither the key nor the
    // array; a missing flag must default to `false` rather than erroring.
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    let legacy_path = dir.join("legacy.sfmr");
    write_sfmr(&path, &mut data).unwrap();
    rewrite_without_meta_key(
        &path,
        &legacy_path,
        "points3d/metadata.json.zst",
        "has_normal_confidence",
    );

    let loaded = read_sfmr(&legacy_path).unwrap();
    assert!(loaded.normal_confidence.is_none());
}

#[test]
fn test_normal_confidence_length_mismatch_rejected() {
    // The column must be exactly one value per point.
    let mut data = make_test_data();
    data.normal_confidence = Some(Array1::from_vec(vec![255u8, 0, 255]));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    let err = write_sfmr(&path, &mut data).unwrap_err();
    assert!(
        format!("{err}").contains("normal_confidence len 3 != point_count 5"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_normal_confidence_without_normals_rejected() {
    // A confidence rates the stored normals; without `normals_xyz` there is
    // nothing for it to rate, mirroring the bitmaps-require-frame rule.
    let mut data = make_test_data();
    data.normals_xyz = None;
    data.normal_confidence = Some(Array1::from_vec(vec![255u8, 0, 255, 0, 128]));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    let err = write_sfmr(&path, &mut data).unwrap_err();
    assert!(
        format!("{err}").contains("normal_confidence requires normals_xyz"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_normal_confidence_covered_by_points3d_hash() {
    // The confidence array joins the points3d section hash, so two files that
    // differ only in it have different `points3d_xxh128`.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    let mut a = make_test_data();
    a.normal_confidence = Some(Array1::from_vec(vec![255u8, 255, 255, 255, 255]));
    let path_a = dir.join("a.sfmr");
    write_sfmr(&path_a, &mut a).unwrap();

    let mut b = make_test_data();
    b.normal_confidence = Some(Array1::from_vec(vec![255u8, 255, 0, 255, 255]));
    let path_b = dir.join("b.sfmr");
    write_sfmr(&path_b, &mut b).unwrap();

    let hash_a = read_sfmr(&path_a).unwrap().content_hash.points3d_xxh128;
    let hash_b = read_sfmr(&path_b).unwrap().content_hash.points3d_xxh128;
    assert_ne!(hash_a, hash_b);

    // And a file with no confidence at all differs from both.
    let mut c = make_test_data();
    c.normal_confidence = None;
    let path_c = dir.join("c.sfmr");
    write_sfmr(&path_c, &mut c).unwrap();
    let hash_c = read_sfmr(&path_c).unwrap().content_hash.points3d_xxh128;
    assert_ne!(hash_a, hash_c);
}

#[test]
fn test_observation_confidence_round_trip() {
    // The optional per-observation confidence is written verbatim and read back
    // identically, and the file still verifies.
    let mut data = make_test_data();
    let confidence = Array1::from_vec(vec![255u8, 1, 0, 128, 64, 0, 200, 1]);
    data.observation_confidence = Some(confidence.clone());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.observation_confidence, Some(confidence));

    // The entry exists under the spec's name (one value per observation).
    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert!(archive
        .by_name("tracks/observation_confidence.8.uint8.zst")
        .is_ok());

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "confidence verification failed: {errors:?}");
}

#[test]
fn test_embedded_observation_confidence_round_trip() {
    // The column rates observations, which exist in both feature sources, so an
    // `embedded_patches` file carries it just the same.
    let mut data = make_embedded_test_data();
    let confidence = Array1::from_vec(vec![0u8, 1, 2, 3, 250, 251, 252, 255]);
    data.observation_confidence = Some(confidence.clone());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(
        loaded.metadata.feature_source,
        FEATURE_SOURCE_EMBEDDED_PATCHES
    );
    assert_eq!(loaded.observation_confidence, Some(confidence));

    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert!(archive
        .by_name("tracks/observation_confidence.8.uint8.zst")
        .is_ok());

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "embedded confidence verification failed: {errors:?}");
}

#[test]
fn test_round_trip_without_observation_confidence() {
    // Absent by default: no entry, no flag, and the reader reports `None`
    // (meaning "no information at all", not "every observation is sharp").
    let mut data = make_test_data();
    assert!(data.observation_confidence.is_none());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.observation_confidence.is_none());

    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert!(archive
        .by_name("tracks/observation_confidence.8.uint8.zst")
        .is_err());
}

#[test]
fn test_missing_observation_confidence_flag_reads_as_absent() {
    // A file written before the flag existed carries neither the key nor the
    // array; a missing flag must default to `false` rather than erroring.
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    let legacy_path = dir.join("legacy.sfmr");
    write_sfmr(&path, &mut data).unwrap();
    rewrite_without_meta_key(
        &path,
        &legacy_path,
        "tracks/metadata.json.zst",
        "has_observation_confidence",
    );

    let loaded = read_sfmr(&legacy_path).unwrap();
    assert!(loaded.observation_confidence.is_none());
}

#[test]
fn test_observation_confidence_length_mismatch_rejected() {
    // The column must be exactly one value per observation.
    let mut data = make_test_data();
    data.observation_confidence = Some(Array1::from_vec(vec![255u8, 0, 255]));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    let err = write_sfmr(&path, &mut data).unwrap_err();
    assert!(
        format!("{err}").contains("observation_confidence len 3 != observation_count 8"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_observation_confidence_covered_by_tracks_hash() {
    // The confidence array joins the tracks section hash, so two files that
    // differ only in it have different `tracks_xxh128`.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    let mut a = make_test_data();
    a.observation_confidence = Some(Array1::from_vec(vec![255u8; 8]));
    let path_a = dir.join("a.sfmr");
    write_sfmr(&path_a, &mut a).unwrap();

    let mut b = make_test_data();
    b.observation_confidence = Some(Array1::from_vec(vec![
        255u8, 255, 1, 255, 255, 255, 255, 255,
    ]));
    let path_b = dir.join("b.sfmr");
    write_sfmr(&path_b, &mut b).unwrap();

    let hash_a = read_sfmr(&path_a).unwrap().content_hash.tracks_xxh128;
    let hash_b = read_sfmr(&path_b).unwrap().content_hash.tracks_xxh128;
    assert_ne!(hash_a, hash_b);

    // And a file with no confidence at all differs from both.
    let mut c = make_test_data();
    c.observation_confidence = None;
    let path_c = dir.join("c.sfmr");
    write_sfmr(&path_c, &mut c).unwrap();
    let hash_c = read_sfmr(&path_c).unwrap().content_hash.tracks_xxh128;
    assert_ne!(hash_a, hash_c);
    assert_ne!(hash_b, hash_c);
}

#[test]
fn test_observation_confidence_reordered_in_lockstep_by_sort() {
    // Deliberately unsorted tracks, each confidence tagged `1 + point*8 + image`
    // (unique per observation). After the write-time sort, every row's
    // confidence must still match its own (point, image) — proving the column is
    // permuted with the index arrays.
    let mut d = make_test_data();
    let pts = [2u32, 0, 4, 1, 0, 3, 1, 1];
    let imgs = [0u32, 0, 2, 0, 1, 1, 1, 2];
    d.point_indexes = Array1::from_vec(pts.to_vec());
    d.image_indexes = Array1::from_vec(imgs.to_vec());
    d.observation_counts = Array1::from_vec(vec![2, 3, 1, 1, 1]); // per point 0..4
    let tag = |p: u32, i: u32| (1 + p * 8 + i) as u8;
    d.observation_confidence = Some(Array1::from_vec(
        (0..8).map(|j| tag(pts[j], imgs[j])).collect(),
    ));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("u.sfmr");
    write_sfmr(&path, &mut d).unwrap();
    let loaded = read_sfmr(&path).unwrap();

    let confidence = loaded.observation_confidence.unwrap();
    for j in 0..8 {
        assert_eq!(
            confidence[j],
            tag(loaded.point_indexes[j], loaded.image_indexes[j]),
            "row {j} confidence misaligned"
        );
    }
}

/// `make_test_data` with a patch frame and patch bitmaps, so it carries
/// reference observations.
fn make_framed_test_data(references: Vec<i32>) -> SfmrData {
    let mut data = make_test_data();
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(Array2::from_elem((5, 3), 0.5));
    data.patch_v_halfvec_xyz = Some(Array2::from_elem((5, 3), 0.25));
    data.patch_bitmaps_y_x_rgba = Some(Array4::<u8>::zeros((5, 4, 4, 4)));
    data.reference_observations = Some(Array1::from_vec(references));
    data
}

#[test]
fn test_reference_observations_follow_their_observation_through_the_sort() {
    // Point 1's observations are handed in as images 2, 0, 1; its reference is
    // the first of them, image 2, which the sort moves to the end of the run.
    // Point 0's are images 1, 0, and its reference, image 0, moves to the front.
    let mut d = make_framed_test_data(vec![1, 0, 0, 0, -1]);
    let pts = [1u32, 0, 1, 0, 1, 2, 3, 4];
    let imgs = [2u32, 1, 0, 0, 1, 2, 1, 0];
    d.point_indexes = Array1::from_vec(pts.to_vec());
    d.image_indexes = Array1::from_vec(imgs.to_vec());
    d.feature_indexes = Some(Array1::from_vec(vec![0; 8]));
    d.observation_counts = Array1::from_vec(vec![2, 3, 1, 1, 1]);

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("u.sfmr");
    write_sfmr(&path, &mut d).unwrap();
    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.point_indexes.to_vec(), vec![0, 0, 1, 1, 1, 2, 3, 4]);
    assert_eq!(loaded.image_indexes.to_vec(), vec![0, 1, 0, 1, 2, 2, 1, 0]);
    assert_eq!(
        loaded.reference_observations.unwrap().to_vec(),
        vec![0, 2, 0, 0, -1]
    );
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "{errors:?}");
}

#[test]
fn test_reference_observations_without_bitmaps_round_trip_and_verify() {
    // A file that drops its bitmaps keeps its references: they name the
    // observation a later render renders each point from.
    let mut d = make_framed_test_data(vec![1, 0, -1, 0, -1]);
    d.patch_bitmaps_y_x_rgba = None;
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("bare.sfmr");
    write_sfmr(&path, &mut d).unwrap();
    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.patch_bitmaps_y_x_rgba.is_none());
    assert_eq!(
        loaded.reference_observations.unwrap().to_vec(),
        vec![1, 0, -1, 0, -1]
    );
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "{errors:?}");
}

#[test]
fn test_reference_observations_out_of_range_refused_when_the_tracks_arrive_unsorted() {
    // The same refusal as for sorted tracks: the sort leaves an index past
    // its track as it is rather than turning it into -1.
    let mut d = make_framed_test_data(vec![3, 0, 0, 0, -1]);
    d.point_indexes = Array1::from_vec(vec![1u32, 0, 1, 0, 1, 2, 3, 4]);
    d.image_indexes = Array1::from_vec(vec![2u32, 1, 0, 0, 1, 2, 1, 0]);
    d.feature_indexes = Some(Array1::from_vec(vec![0; 8]));
    d.observation_counts = Array1::from_vec(vec![2, 3, 1, 1, 1]);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("u.sfmr");
    let result = write_sfmr(&path, &mut d);
    assert!(
        matches!(&result, Err(SfmrError::ShapeMismatch(m)) if m.contains("row 0")),
        "{result:?}"
    );
}

#[test]
fn test_reference_observations_presence_and_range_refused_on_write() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("r.sfmr");

    // Required with the patch frame.
    let mut data = make_framed_test_data(vec![-1; 5]);
    data.reference_observations = None;
    let result = write_sfmr(&path, &mut data);
    assert!(
        matches!(&result, Err(SfmrError::ShapeMismatch(m)) if m.contains("required with the patch frame")),
        "{result:?}"
    );

    // Absent without it.
    let mut data = make_test_data();
    data.reference_observations = Some(Array1::from_elem(5, -1));
    let result = write_sfmr(&path, &mut data);
    assert!(
        matches!(&result, Err(SfmrError::ShapeMismatch(m)) if m.contains("requires the patch frame")),
        "{result:?}"
    );

    // Without the bitmaps the references still name observations: they say
    // which observation a later render renders each point from.
    let mut data = make_framed_test_data(vec![-1, 0, -1, -1, -1]);
    data.patch_bitmaps_y_x_rgba = None;
    write_sfmr(&path, &mut data).expect("a reference without bitmaps");
    std::fs::remove_file(&path).unwrap();

    // Point 0 has two observations, so 2 is past its track; -2 is not -1.
    for bad in [vec![2, 0, 0, 0, 0], vec![-2, 0, 0, 0, 0]] {
        let mut data = make_framed_test_data(bad);
        let result = write_sfmr(&path, &mut data);
        assert!(
            matches!(&result, Err(SfmrError::ShapeMismatch(m)) if m.contains("row 0")),
            "{result:?}"
        );
    }
    assert!(!path.exists());
}

#[test]
fn test_reference_observations_out_of_range_refused_on_read_and_verify() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("valid.sfmr");
    write_sfmr(&path, &mut make_framed_test_data(vec![1, 2, 0, -1, 0])).unwrap();
    let edited = dir.join("edited.sfmr");
    rewrite_entries(&path, &edited, |name, _| {
        name.starts_with("tracks/reference_observations")
            .then(|| bytemuck::cast_slice::<i32, u8>(&[1, 3, 0, -1, 0]).to_vec())
    });
    let Err(err) = read_sfmr(&edited).map_err(|e| problem_in(e, &edited)) else {
        panic!("a reference past its track was read");
    };
    assert!(
        matches!(&err, SfmrError::InvalidFormat(m) if m.contains("row 1 = 3")),
        "{err}"
    );
    let (valid, errors) = verify_sfmr(&edited).unwrap();
    assert!(!valid);
    assert!(errors.iter().any(|e| e.contains("row 1 = 3")), "{errors:?}");
}

#[test]
fn a_file_without_the_patch_frame_reads_no_reference_observations() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let plain = dir.join("plain.sfmr");
    write_sfmr(&plain, &mut make_test_data()).unwrap();
    assert!(read_sfmr(&plain).unwrap().reference_observations.is_none());
}

/// Copy a `.sfmr` archive and add the entry `name`, holding `payload`
/// zstd-compressed, as a writer that kept an entry the file's flags say it
/// does not hold would.
fn copy_with_extra_entry(src: &std::path::Path, dst: &std::path::Path, name: &str, payload: &[u8]) {
    use std::io::Write;

    let mut archive = zip::ZipArchive::new(std::fs::File::open(src).unwrap()).unwrap();
    let mut out = zip::ZipWriter::new(std::fs::File::create(dst).unwrap());
    for i in 0..archive.len() {
        out.raw_copy_file(archive.by_index_raw(i).unwrap()).unwrap();
    }
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    out.start_file(name, stored).unwrap();
    out.write_all(&zstd::bulk::compress(payload, 3).unwrap())
        .unwrap();
    out.finish().unwrap();
}

#[test]
fn an_entry_its_flag_source_or_section_rules_out_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    // A sift_files file with no patch frame, no normal confidence and no rigs,
    // and an embedded_patches one.
    let plain = dir.join("plain.sfmr");
    write_sfmr(&plain, &mut make_test_data()).unwrap();
    let embedded = dir.join("embedded.sfmr");
    write_sfmr(&embedded, &mut make_embedded_test_data()).unwrap();
    for valid in [&plain, &embedded] {
        read_sfmr(valid).unwrap();
        assert_eq!(verify_sfmr(valid).unwrap(), (true, vec![]));
    }

    let no_frame = "the file has no patch frame: points3d/metadata.json does not set has_uv_frames";
    let cases: [(&std::path::Path, &str, &str); 8] = [
        (
            &plain,
            "tracks/reference_observations.5.int32.zst",
            no_frame,
        ),
        // The stem is what ties an entry, whatever count its name carries.
        (
            &plain,
            "tracks/reference_observations.7.int32.zst",
            no_frame,
        ),
        (
            &plain,
            "points3d/patch_u_halfvec_xyz.5.3.float32.zst",
            no_frame,
        ),
        (
            &plain,
            "points3d/normal_confidence.5.uint8.zst",
            "points3d/metadata.json does not set has_normal_confidence",
        ),
        (
            &plain,
            "images/image_file_hashes.3.uint128.zst",
            "the file's feature_source is \"sift_files\", not \"embedded_patches\"",
        ),
        (
            &embedded,
            "tracks/feature_indexes.8.uint32.zst",
            "the file's feature_source is \"embedded_patches\", not \"sift_files\"",
        ),
        (
            &plain,
            "rigs/sensor_camera_indexes.1.uint32.zst",
            "the file has no rigs/metadata.json.zst",
        ),
        // Named for 4 images in a file of 3; the column named for 3 is refused
        // by the adjustment rules themselves.
        (
            &plain,
            "images/focal_adjustments.4.float64.zst",
            "no camera lists \"focal\" in per_image_adjustments",
        ),
    ];
    for (base, name, because) in cases {
        let bad = dir.join("bad.sfmr");
        copy_with_extra_entry(base, &bad, name, &[0u8; 20]);
        let expected = format!("{name} is present, and {because}");
        let Err(err) = read_sfmr(&bad).map_err(|e| problem_in(e, &bad)) else {
            panic!("{name}: the reader accepted it");
        };
        assert!(
            matches!(&err, SfmrError::InvalidFormat(m) if *m == expected),
            "{name}: {err}"
        );
        // The entry is the only thing wrong, so it is the one error.
        assert_eq!(
            verify_sfmr(&bad).unwrap(),
            (false, vec![expected]),
            "{name}"
        );
    }

    // An entry whose stem the version does not define is an unknown entry,
    // read as absent.
    let unknown = dir.join("unknown.sfmr");
    copy_with_extra_entry(
        &plain,
        &unknown,
        "tracks/reference_observation_scores.5.int32.zst",
        &[0u8; 20],
    );
    read_sfmr(&unknown).unwrap();
    assert_eq!(verify_sfmr(&unknown).unwrap(), (true, vec![]));
}

#[test]
fn test_reference_observations_are_hashed_in_the_tracks_section() {
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    let a = content_hash_of(&mut make_framed_test_data(vec![0, 0, 0, 0, 0]), &options).unwrap();
    let b = content_hash_of(&mut make_framed_test_data(vec![1, 0, 0, 0, 0]), &options).unwrap();
    assert_ne!(a.tracks_xxh128, b.tracks_xxh128);
    assert_eq!(a.points3d_xxh128, b.points3d_xxh128);
}

#[test]
fn test_depth_statistics_structure() {
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    write_sfmr(&path, &mut data).unwrap();
    let loaded = read_sfmr(&path).unwrap();

    // Verify structure
    assert_eq!(loaded.depth_statistics.num_histogram_buckets, 128);
    assert_eq!(
        loaded.depth_statistics.images.len(),
        loaded.metadata.image_count as usize
    );
    assert_eq!(
        loaded.observed_depth_histogram_counts.shape(),
        &[loaded.metadata.image_count as usize, 128]
    );

    // Each image should have observed stats with count
    for (i, img_stats) in loaded.depth_statistics.images.iter().enumerate() {
        assert!(
            img_stats.observed.count > 0 || loaded.metadata.observation_count == 0,
            "Image {i} should have observations"
        );
    }
}

#[test]
fn test_read_nonexistent_file() {
    let result = read_sfmr(std::path::Path::new("nonexistent.sfmr"));
    match result {
        Err(err) => {
            let msg = err.to_string();
            assert!(
                msg.contains("nonexistent.sfmr"),
                "Error message should contain the file path, got: {msg}"
            );
        }
        Ok(_) => panic!("Expected error for nonexistent file"),
    }
}

/// `make_test_data` with a stereo rig: two sensors, two frames.
fn make_rig_test_data() -> SfmrData {
    let mut data = make_test_data();

    // Add rig and frame data: a stereo rig with 2 sensors
    data.metadata.rig_count = Some(1);
    data.metadata.sensor_count = Some(2);
    data.metadata.frame_count = Some(2);

    data.rig_frame_data = Some(RigFrameData {
        rigs_metadata: RigsMetadata {
            rig_count: 1,
            sensor_count: 2,
            rigs: vec![RigDefinition {
                name: "stereo".into(),
                sensor_count: 2,
                sensor_offset: 0,
                ref_sensor_name: "left".into(),
                sensor_names: vec!["left".into(), "right".into()],
            }],
        },
        sensor_camera_indexes: Array1::from_vec(vec![0, 0]),
        sensor_quaternions_wxyz: Array2::from_shape_vec(
            (2, 4),
            vec![
                1.0, 0.0, 0.0, 0.0, // identity for ref sensor
                0.8, 0.0, 0.6, 0.0, // rotation for second sensor
            ],
        )
        .unwrap(),
        sensor_translations_xyz: Array2::from_shape_vec(
            (2, 3),
            vec![
                0.0, 0.0, 0.0, // zero for ref sensor
                0.1, 0.0, 0.0, // baseline for second sensor
            ],
        )
        .unwrap(),
        frames_metadata: FramesMetadata { frame_count: 2 },
        rig_indexes: Array1::from_vec(vec![0, 0]),
        // 3 images: img0 → sensor 0, frame 0; img1 → sensor 1, frame 0; img2 → sensor 0, frame 1
        image_sensor_indexes: Array1::from_vec(vec![0, 1, 0]),
        image_frame_indexes: Array1::from_vec(vec![0, 0, 1]),
    });
    data
}

/// A sensor pose that is not finite, or a sensor rotation that is not a unit
/// quaternion, is refused by the writer, the reader and the verifier, each
/// naming the entry and the sensor.
#[test]
fn a_bad_sensor_pose_is_refused_by_writer_reader_and_verifier() {
    const QUATERNIONS: &str = "rigs/sensor_quaternions_wxyz.2.4.float64.zst";
    const TRANSLATIONS: &str = "rigs/sensor_translations_xyz.2.3.float64.zst";
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    write_sfmr_with_options(&good, &mut make_rig_test_data(), &options).unwrap();
    assert_eq!(verify_sfmr(&good).unwrap(), (true, vec![]));

    let (nan, inf) = (f64::NAN, f64::INFINITY);
    let not_finite = "'right' of rig 'stereo') quaternion is not finite";
    let not_unit = "'right' of rig 'stereo') quaternion is not unit length";
    let translation = "'right' of rig 'stereo') translation is not finite";
    let cases: [(&str, Vec<f64>, &str); 6] = [
        (QUATERNIONS, vec![nan, 0.0, 0.0, 0.0], not_finite),
        (QUATERNIONS, vec![1.0, 0.0, inf, 0.0], not_finite),
        (QUATERNIONS, vec![0.0, 0.0, 0.0, 0.0], not_unit),
        (QUATERNIONS, vec![0.9239, 0.0, 0.3827, 0.0], not_unit),
        (TRANSLATIONS, vec![0.0, nan, 0.0], translation),
        (TRANSLATIONS, vec![0.0, 0.0, -inf], translation),
    ];
    for (i, (entry, row, needle)) in cases.into_iter().enumerate() {
        let mut data = make_rig_test_data();
        let rig = data.rig_frame_data.as_mut().unwrap();
        let column = if entry == QUATERNIONS {
            &mut rig.sensor_quaternions_wxyz
        } else {
            &mut rig.sensor_translations_xyz
        };
        column.row_mut(1).assign(&Array1::from_vec(row));
        let values = column.as_slice().unwrap().to_vec();

        let refused = tmp.path().join(format!("refused_{i}.sfmr"));
        let err = write_sfmr_with_options(&refused, &mut data, &options)
            .unwrap_err()
            .to_string();
        let stem = entry.split('.').next().unwrap();
        for part in [stem, "sensor 1 (", needle] {
            assert!(err.contains(part), "writer, case {i}: {err}");
        }
        assert!(!refused.exists());

        // The file an earlier writer made of the same value.
        let bad = tmp.path().join(format!("bad_{i}.sfmr"));
        rewrite_entries(&good, &bad, |name, _| {
            (name == entry).then(|| bytemuck::cast_slice(&values).to_vec())
        });
        let Err(read) = read_sfmr(&bad).map_err(|e| problem_in(e, &bad)) else {
            panic!("the reader accepted case {i}");
        };
        assert_eq!(read.to_string(), err);
        let (valid, errors) = verify_sfmr(&bad).unwrap();
        assert!(!valid);
        assert!(
            errors
                .iter()
                .any(|e| e.contains(stem) && e.contains(needle)),
            "verifier, case {i}: {errors:?}"
        );
    }

    // A column that is not one row per sensor is reported, not a panic.
    let short = tmp.path().join("short.sfmr");
    rewrite_entries(&good, &short, |name, raw| {
        (name == TRANSLATIONS).then(|| raw[..24].to_vec())
    });
    assert!(read_sfmr(&short).is_err());
    let (_, errors) = verify_sfmr(&short).unwrap();
    assert!(
        errors
            .iter()
            .any(|e| e.contains("64 and 24 bytes, not 64 and 48")),
        "{errors:?}"
    );
}

/// A sensor pose names its sensor by index alone where the rigs metadata gives
/// it no name, and an image without a pose, whose row is not finite, is stored.
#[test]
fn an_unnamed_sensor_is_named_by_index_and_an_unposed_image_is_stored() {
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("unposed.sfmr");
    let mut data = make_rig_test_data();
    data.quaternions_wxyz.row_mut(1).fill(f64::NAN);
    data.translations_xyz.row_mut(1).fill(f64::NAN);
    write_sfmr_with_options(&path, &mut data, &options).unwrap();
    assert!(read_sfmr(&path).unwrap().quaternions_wxyz[[1, 0]].is_nan());
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));

    let rig = data.rig_frame_data.as_mut().unwrap();
    rig.rigs_metadata.rigs[0].sensor_offset = 5;
    rig.sensor_translations_xyz[[1, 0]] = f64::NAN;
    let err = write_sfmr_with_options(&path, &mut data, &options)
        .unwrap_err()
        .to_string();
    assert!(err.contains("sensor 1 translation is not finite"), "{err}");
}

#[test]
fn test_round_trip_with_rigs() {
    let mut data = make_rig_test_data();

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    write_sfmr_with_options(&path, &mut data, &options).unwrap();

    // Read back
    let loaded = read_sfmr(&path).unwrap();

    // Verify rig data was preserved
    let rf = loaded
        .rig_frame_data
        .as_ref()
        .expect("rig_frame_data should be present");
    assert_eq!(rf.rigs_metadata.rig_count, 1);
    assert_eq!(rf.rigs_metadata.sensor_count, 2);
    assert_eq!(rf.rigs_metadata.rigs[0].name, "stereo");
    assert_eq!(
        rf.rigs_metadata.rigs[0].sensor_names,
        vec!["left".to_string(), "right".to_string()]
    );
    assert_eq!(rf.sensor_camera_indexes, Array1::from_vec(vec![0, 0]));
    assert_eq!(rf.sensor_quaternions_wxyz.shape(), &[2, 4]);
    assert_eq!(rf.sensor_translations_xyz.shape(), &[2, 3]);

    // Verify frame data was preserved
    assert_eq!(rf.frames_metadata.frame_count, 2);
    assert_eq!(rf.rig_indexes, Array1::from_vec(vec![0, 0]));
    assert_eq!(rf.image_sensor_indexes, Array1::from_vec(vec![0, 1, 0]));
    assert_eq!(rf.image_frame_indexes, Array1::from_vec(vec![0, 0, 1]));

    // Verify metadata counts
    assert_eq!(loaded.metadata.rig_count, Some(1));
    assert_eq!(loaded.metadata.sensor_count, Some(2));
    assert_eq!(loaded.metadata.frame_count, Some(2));

    // Verify content hashes
    assert!(loaded.content_hash.rigs_xxh128.is_some());
    assert!(loaded.content_hash.frames_xxh128.is_some());

    // Verify integrity
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "Rig round-trip verification failed: {:?}", errors);
}

// The spec requires `rigs/` and `frames/` to be present together. The reader
// keys rig data on `rigs/`, so a file that keeps `frames/` and drops `rigs/`
// must be refused rather than read as a file without rigs.
#[test]
fn test_frames_without_rigs_rejected() {
    use std::io::{Read, Write};

    let mut data = make_rig_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("rigs.sfmr");
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    write_sfmr_with_options(&path, &mut data, &options).unwrap();

    // Copy the archive without its `rigs/` entries.
    let stripped = dir.join("frames_only.sfmr");
    let mut archive = zip::ZipArchive::new(std::fs::File::open(&path).unwrap()).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&stripped).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for name in names.iter().filter(|n| !n.starts_with("rigs/")) {
        let mut bytes = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        zip.start_file(name, stored).unwrap();
        zip.write_all(&bytes).unwrap();
    }
    zip.finish().unwrap();

    let Err(err) = read_sfmr(&stripped) else {
        panic!("a frames/ section without rigs/ was read");
    };
    assert!(
        err.to_string()
            .contains("frames/ section is present without a rigs/"),
        "unexpected error: {err}"
    );

    let (valid, errors) = verify_sfmr(&stripped).unwrap();
    assert!(!valid);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("frames/ section is present without a rigs/")),
        "unexpected errors: {errors:?}"
    );
}

// Every entry in a .sfmr archive MUST use ZIP's STORE method. Entries are already
// zstandard-compressed; applying ZIP-level DEFLATE would double-compress and break
// the spec guarantee of random access via simple seek.
#[test]
fn test_archive_uses_stored_compression() {
    let mut data = make_test_data();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");

    write_sfmr(&path, &mut data).unwrap();

    let file = std::fs::File::open(&path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert!(archive.len() > 10, "expected a populated archive");
    for i in 0..archive.len() {
        let entry = archive.by_index(i).unwrap();
        assert_eq!(
            entry.compression(),
            zip::CompressionMethod::Stored,
            "entry '{}' uses {:?}, expected Stored",
            entry.name().unwrap(),
            entry.compression(),
        );
    }
}

#[test]
fn test_round_trip_with_patches_and_bitmaps() {
    let mut data = make_test_data();
    // Per-point patch frame over all 5 points, with R=4 bitmaps. Distinct
    // per-cell values catch any reshape/transposition bug on round trip.
    let point_count = 5;
    let r = 4;
    let u_halfvec_xyz = Array2::from_shape_fn((point_count, 3), |(i, j)| (i * 3 + j) as f32 * 0.1);
    let v_halfvec_xyz =
        Array2::from_shape_fn((point_count, 3), |(i, j)| (i * 3 + j) as f32 * 0.01 + 1.0);
    // 4 channels: RGB + an alpha confidence plane.
    let bitmaps = Array4::<u8>::from_shape_fn((point_count, r, r, 4), |(i, y, x, c)| {
        ((i * 37 + y * 11 + x * 5 + c) % 256) as u8
    });
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(u_halfvec_xyz.clone());
    data.patch_v_halfvec_xyz = Some(v_halfvec_xyz.clone());
    data.patch_bitmaps_y_x_rgba = Some(bitmaps.clone());
    // Observation counts are 2, 3, 1, 1, 1.
    let references = Array1::from_vec(vec![1, 2, 0, -1, 0]);
    data.reference_observations = Some(references.clone());

    // Snapshot every points3d array the writer may touch so we can assert
    // the patch frame round-trips without disturbing its neighbours.
    let positions_xyzw = data.positions_xyzw.clone();
    let colors_rgb = data.colors_rgb.clone();
    let reprojection_errors = data.reprojection_errors.clone();
    let normals_xyz = data.normals_xyz.clone().unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let meta = read_sfmr_metadata(&path).unwrap();
    assert_eq!(meta.version, SFMR_FORMAT_VERSION);

    let loaded = read_sfmr(&path).unwrap();
    // Patch arrays are parallel to the points and round-trip exactly.
    assert_eq!(loaded.patch_u_halfvec_xyz.unwrap(), u_halfvec_xyz);
    assert_eq!(loaded.patch_v_halfvec_xyz.unwrap(), v_halfvec_xyz);
    assert_eq!(loaded.patch_bitmaps_y_x_rgba.unwrap(), bitmaps);
    assert_eq!(loaded.reference_observations.unwrap(), references);
    // The rest of the points3d section round-trips unchanged alongside it.
    assert_eq!(loaded.positions_xyzw, positions_xyzw);
    assert_eq!(loaded.colors_rgb, colors_rgb);
    assert_eq!(loaded.reprojection_errors, reprojection_errors);
    // Every point is finite with a patch, so its normal is its frame's
    // normalize(u × v), which the write also set in the value.
    let loaded_normals = loaded.normals_xyz.unwrap();
    assert_eq!(&loaded_normals, data.normals_xyz.as_ref().unwrap());
    assert_ne!(loaded_normals, normals_xyz);
    for i in 0..point_count {
        let n = patch_normals::cross_normal_f64(
            u_halfvec_xyz.row(i).to_vec(),
            v_halfvec_xyz.row(i).to_vec(),
        );
        for k in 0..3 {
            assert!(
                (f64::from(loaded_normals[[i, k]]) - n[k]).abs() < 1e-6,
                "point {i}"
            );
        }
    }
    // The patch frame is hashed inside the points3d section.
    assert_eq!(loaded.content_hash.points3d_xxh128.len(), 32);

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "patch round-trip verification failed: {errors:?}");
}

#[test]
fn test_round_trip_with_patches_no_bitmaps() {
    let mut data = make_test_data();
    // A patch frame without bitmaps exercises the has_patch_bitmaps=false path.
    let u_halfvec_xyz = Array2::from_shape_fn((5, 3), |(i, j)| (i * 3 + j) as f32 * 0.1);
    let v_halfvec_xyz = Array2::from_shape_fn((5, 3), |(i, j)| (i * 3 + j) as f32 * 0.05 - 0.5);
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(u_halfvec_xyz.clone());
    data.patch_v_halfvec_xyz = Some(v_halfvec_xyz.clone());
    data.reference_observations = Some(Array1::from_elem(5, NO_REFERENCE_OBSERVATION));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    // The frame round-trips by value; bitmaps stay absent.
    assert_eq!(loaded.patch_u_halfvec_xyz.unwrap(), u_halfvec_xyz);
    assert_eq!(loaded.patch_v_halfvec_xyz.unwrap(), v_halfvec_xyz);
    assert!(loaded.patch_bitmaps_y_x_rgba.is_none());

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "{errors:?}");
}

#[test]
fn test_patch_frame_without_normals_round_trips() {
    // A patch frame is independent of normals: storing the frame with
    // `normals_xyz = None` is well-formed (the normal is implied by the
    // frame), so it must round-trip.
    let mut data = make_test_data();
    data.normals_xyz = None;
    let u_halfvec_xyz = Array2::from_shape_fn((5, 3), |(i, j)| (i * 3 + j) as f32 * 0.1);
    let v_halfvec_xyz = Array2::from_shape_fn((5, 3), |(i, j)| (i * 3 + j) as f32 * 0.05 - 0.5);
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(u_halfvec_xyz.clone());
    data.patch_v_halfvec_xyz = Some(v_halfvec_xyz.clone());
    data.reference_observations = Some(Array1::from_elem(5, NO_REFERENCE_OBSERVATION));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.normals_xyz.is_none());
    assert_eq!(loaded.patch_u_halfvec_xyz.unwrap(), u_halfvec_xyz);
    assert_eq!(loaded.patch_v_halfvec_xyz.unwrap(), v_halfvec_xyz);

    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "{errors:?}");
}

#[test]
fn test_patch_bitmaps_without_frame_rejected() {
    // The one cross-restriction: bitmaps require the patch frame. Bitmaps
    // with no `u`/`v` must be rejected at write time.
    let mut data = make_test_data();
    data.patch_bitmaps_y_x_rgba = Some(Array4::<u8>::zeros((5, 4, 4, 4)));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    let result = write_sfmr(&path, &mut data);
    assert!(
        matches!(&result, Err(SfmrError::InvalidFormat(m)) if m.contains("requires the patch frame")),
        "bitmaps without a frame should be rejected, got {result:?}"
    );
}

/// Write `data`, copy the file with `edit` applied to its
/// `points3d/metadata.json`, and assert that the reader refuses the copy and
/// the verifier reports it, both with a message containing `expected`.
fn assert_points3d_flags_refused(
    test_name: &str,
    mut data: SfmrData,
    edit: impl Fn(&mut serde_json::Value),
    expected: &str,
) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("valid.sfmr");
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    write_sfmr_with_options(&path, &mut data, &options).unwrap();
    let edited = dir.join("edited.sfmr");
    rewrite_points3d_metadata(&path, &edited, edit);

    let Err(err) = read_sfmr(&edited).map_err(|e| problem_in(e, &edited)) else {
        panic!("{test_name}: the edited file was read");
    };
    assert!(
        matches!(&err, SfmrError::InvalidFormat(m) if m.contains(expected)),
        "{test_name}: unexpected error: {err}"
    );

    let (valid, errors) = verify_sfmr(&edited).unwrap();
    assert!(!valid);
    assert!(
        errors.iter().any(|e| e.contains(expected)),
        "{test_name}: unexpected errors: {errors:?}"
    );
}

// The presence rules the writer applies are the ones the reader and verifier
// apply to a file's flags, so a file another writer or a hand edit produced is
// refused rather than read with one of the rule's pieces silently dropped.
#[test]
fn test_patch_bitmaps_without_frame_refused_on_read_and_verify() {
    let mut data = make_test_data();
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(Array2::from_elem((5, 3), 0.5));
    data.patch_v_halfvec_xyz = Some(Array2::from_elem((5, 3), 0.25));
    data.patch_bitmaps_y_x_rgba = Some(Array4::<u8>::zeros((5, 4, 4, 4)));
    data.reference_observations = Some(Array1::from_elem(5, NO_REFERENCE_OBSERVATION));
    assert_points3d_flags_refused(
        "sfmr_test_read_bitmaps_no_frame",
        data,
        |meta| meta["has_uv_frames"] = serde_json::json!(false),
        "patch_bitmaps_y_x_rgba requires the patch frame",
    );
}

#[test]
fn test_normal_confidence_without_normals_refused_on_read_and_verify() {
    let mut data = make_test_data();
    data.normal_confidence = Some(Array1::from_vec(vec![255u8, 0, 255, 0, 128]));
    assert_points3d_flags_refused(
        "sfmr_test_read_confidence_no_normals",
        data,
        |meta| meta["has_normals"] = serde_json::json!(false),
        "normal_confidence requires normals_xyz",
    );
}

#[test]
fn test_embedded_patches_without_frame_refused_on_read_and_verify() {
    assert_points3d_flags_refused(
        "sfmr_test_read_embedded_no_frame",
        make_embedded_test_data(),
        |meta| meta["has_uv_frames"] = serde_json::json!(false),
        "requires patch_u_halfvec_xyz and patch_v_halfvec_xyz",
    );
}

#[test]
fn test_verify_reports_every_broken_presence_rule() {
    // A file whose flags break two rules: the reader stops at the first, the
    // verifier reports both.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut data = make_test_data();
    data.normal_confidence = Some(Array1::from_vec(vec![255u8, 0, 255, 0, 128]));
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(Array2::from_elem((5, 3), 0.5));
    data.patch_v_halfvec_xyz = Some(Array2::from_elem((5, 3), 0.25));
    data.patch_bitmaps_y_x_rgba = Some(Array4::<u8>::zeros((5, 4, 4, 4)));
    data.reference_observations = Some(Array1::from_elem(5, NO_REFERENCE_OBSERVATION));
    let path = dir.join("valid.sfmr");
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    write_sfmr_with_options(&path, &mut data, &options).unwrap();
    let edited = dir.join("edited.sfmr");
    rewrite_points3d_metadata(&path, &edited, |meta| {
        meta["has_normals"] = serde_json::json!(false);
        meta["has_uv_frames"] = serde_json::json!(false);
    });

    assert!(matches!(
        read_sfmr(&edited).map_err(|e| problem_in(e, &edited)),
        Err(SfmrError::InvalidFormat(_))
    ));
    let (valid, errors) = verify_sfmr(&edited).unwrap();
    assert!(!valid);
    for expected in [
        "normal_confidence requires normals_xyz",
        "patch_bitmaps_y_x_rgba requires the patch frame",
    ] {
        assert!(
            errors.iter().any(|e| e.contains(expected)),
            "missing {expected:?} in {errors:?}"
        );
    }
}

#[test]
fn test_world_space_unit_checked_on_write_read_and_verify() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    // Each of the five units round-trips and verifies.
    for (unit, _) in WORLD_SPACE_UNITS {
        let mut data = make_test_data();
        data.metadata.world_space_unit = Some(unit.to_string());
        let path = dir.join(format!("{unit}.sfmr"));
        write_sfmr(&path, &mut data).unwrap();
        let loaded = read_sfmr(&path).unwrap();
        assert_eq!(loaded.metadata.world_space_unit.as_deref(), Some(unit));
        let (valid, errors) = verify_sfmr(&path).unwrap();
        assert!(valid, "{unit}: {errors:?}");
    }

    // The writer refuses any other value.
    let mut data = make_test_data();
    data.metadata.world_space_unit = Some("km".to_string());
    let result = write_sfmr(&dir.join("km.sfmr"), &mut data);
    assert!(
        matches!(&result, Err(SfmrError::InvalidFormat(m)) if m.contains("unknown world_space_unit \"km\"")),
        "unexpected result: {result:?}"
    );
    assert!(!dir.join("km.sfmr").exists());

    // A file that names another value is refused by the reader and reported
    // by the verifier.
    let edited = dir.join("edited.sfmr");
    rewrite_entries(&dir.join("m.sfmr"), &edited, |name, raw| {
        (name == "metadata.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["world_space_unit"] = serde_json::json!("metres");
            serde_json::to_vec(&json).unwrap()
        })
    });
    let Err(err) = read_sfmr(&edited).map_err(|e| problem_in(e, &edited)) else {
        panic!("a file with an unknown world_space_unit was read");
    };
    assert!(
        matches!(&err, SfmrError::InvalidFormat(m) if m.contains("unknown world_space_unit \"metres\"")),
        "unexpected error: {err}"
    );
    let (valid, errors) = verify_sfmr(&edited).unwrap();
    assert!(!valid);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("unknown world_space_unit \"metres\"")),
        "unexpected errors: {errors:?}"
    );
}

#[test]
fn test_patch_frame_half_present_rejected() {
    // `u` and `v` form the frame as a pair: one without the other is not a
    // frame and must be rejected.
    let mut data = make_test_data();
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(Array2::from_shape_fn((5, 3), |(i, j)| {
        (i * 3 + j) as f32 * 0.1
    }));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("test.sfmr");
    let result = write_sfmr(&path, &mut data);
    assert!(
        matches!(result, Err(SfmrError::ShapeMismatch(_))),
        "a half-present frame should be rejected, got {result:?}"
    );
}

/// Camera parameters and `tool_options` serialize in sorted key order.
///
/// Both were `HashMap`s until 2026-07-31, and `serde_json` emits a map in
/// iteration order — which Rust randomizes per process. Two runs writing the
/// same reconstruction therefore produced different bytes and a different
/// stored `metadata` hash. Ordered maps make writes reproducible.
///
/// An in-process double-write would *not* catch a regression here: within one
/// process, equal keys inserted into equal-capacity maps iterate identically.
/// Asserting sorted order does catch it — with eight keys, a `HashMap` landing
/// on sorted order by chance is a 1-in-40,320 event.
#[test]
fn json_maps_serialize_in_sorted_key_order() {
    let camera = SfmrCamera {
        model: "OPENCV_FISHEYE".into(),
        width: 1920,
        height: 1080,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: [
            ("radial_distortion_k1".into(), 0.1),
            ("focal_length_x".into(), 1000.0),
            ("principal_point_y".into(), 540.0),
            ("radial_distortion_k4".into(), 0.4),
            ("focal_length_y".into(), 1001.0),
            ("radial_distortion_k2".into(), 0.2),
            ("principal_point_x".into(), 960.0),
            ("radial_distortion_k3".into(), 0.3),
        ]
        .into_iter()
        .collect(),
    };

    let json = serde_json::to_string(&camera).unwrap();
    let keys: Vec<&str> = camera.parameters.keys().map(String::as_str).collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(keys, sorted, "parameters must iterate in sorted order");

    // And the serialized form must follow that order, not just the map.
    let positions: Vec<usize> = sorted
        .iter()
        .map(|k| {
            json.find(&format!("\"{k}\""))
                .expect("key missing from JSON")
        })
        .collect();
    let mut ascending = positions.clone();
    ascending.sort_unstable();
    assert_eq!(
        positions, ascending,
        "JSON key order must be sorted: {json}"
    );

    // Same property for the free-form options map on the metadata.
    let mut meta = make_test_data().metadata;
    for k in ["zebra", "alpha", "mike", "bravo"] {
        meta.tool_options
            .insert(k.into(), serde_json::Value::Bool(true));
    }
    let opt_keys: Vec<&str> = meta.tool_options.keys().map(String::as_str).collect();
    let mut opt_sorted = opt_keys.clone();
    opt_sorted.sort_unstable();
    assert_eq!(
        opt_keys, opt_sorted,
        "tool_options must iterate in sorted order"
    );
}

/// Every archive entry name, pinned against a literal.
///
/// `entries.rs` is the single source of truth for the three production paths,
/// and that is exactly why this test is needed. A name that is wrong *there* is
/// wrong **consistently**: `write`, `read` and `verify` all agree with each
/// other, every round-trip test in this file still passes, and the only symptom
/// is that the archive can no longer be exchanged with any other build of
/// sfmtool. Before the names were centralized a typo broke the round trip
/// loudly, because the writer's copy and the reader's copy disagreed; that
/// safety net is gone. This list and `archive_entry_names_pin_call_sites`
/// replace it between them — see the split of responsibilities below.
///
/// **What this pins and what it does not.** This test fixes the *spelling and
/// shape* of each template. It does **not** fix which count a given call site
/// passes — that decision lives in `read`/`write`/`verify`, and swapping
/// `point_count` for `observation_count` at all three call sites of one entry
/// leaves this test green. `archive_entry_names_pin_call_sites` covers that.
///
/// Dimension values are distinct from each other **and** from every structural
/// constant that appears in a template (`2`, `3`, `4`, `128`). That second part
/// matters: with `sensor_count = 3`, a template that hard-coded the count as
/// `rigs/sensor_translations_xyz.3.3.…` would render identically to the correct
/// one and this test would not notice.
///
/// Renaming an on-disk entry is a format change. It should require deliberately
/// editing this list, and changing the version as
/// `specs/formats/format-versions.md` says.
#[test]
fn entry_names_are_pinned() {
    use crate::entries as e;

    // Top level (no section prefix, not part of any section hash).
    assert_eq!(e::metadata(), "metadata.json.zst");
    assert_eq!(e::content_hash(), "content_hash.json.zst");

    // Fixed-name JSON sections.
    assert_eq!(e::cameras_metadata(), "cameras/metadata.json.zst");
    assert_eq!(e::rigs_metadata(), "rigs/metadata.json.zst");
    assert_eq!(e::frames_section_prefix(), "frames/");
    assert_eq!(e::frames_metadata(), "frames/metadata.json.zst");
    assert_eq!(e::images_metadata(), "images/metadata.json.zst");
    assert_eq!(e::images_names(), "images/names.json.zst");
    assert_eq!(e::depth_statistics(), "derived/depth_statistics.json.zst");
    assert_eq!(e::points3d_metadata(), "points3d/metadata.json.zst");
    assert_eq!(e::tracks_metadata(), "tracks/metadata.json.zst");
    assert_eq!(
        e::tracks_reference_observations(5),
        "tracks/reference_observations.5.int32.zst"
    );

    // Rigs / frames.  sensor_count = 19, frame_count = 23, image_count = 11.
    assert_eq!(
        e::rigs_sensor_camera_indexes(19),
        "rigs/sensor_camera_indexes.19.uint32.zst"
    );
    assert_eq!(
        e::rigs_sensor_quaternions_wxyz(19),
        "rigs/sensor_quaternions_wxyz.19.4.float64.zst"
    );
    assert_eq!(
        e::rigs_sensor_translations_xyz(19),
        "rigs/sensor_translations_xyz.19.3.float64.zst"
    );
    assert_eq!(
        e::frames_image_frame_indexes(11),
        "frames/image_frame_indexes.11.uint32.zst"
    );
    assert_eq!(
        e::frames_image_sensor_indexes(11),
        "frames/image_sensor_indexes.11.uint32.zst"
    );
    assert_eq!(
        e::frames_rig_indexes(23),
        "frames/rig_indexes.23.uint32.zst"
    );

    // Images.  image_count = 11, num_buckets = 29.
    assert_eq!(
        e::images_camera_indexes(11),
        "images/camera_indexes.11.uint32.zst"
    );
    assert_eq!(
        e::images_quaternions_wxyz(11),
        "images/quaternions_wxyz.11.4.float64.zst"
    );
    assert_eq!(
        e::images_translations_xyz(11),
        "images/translations_xyz.11.3.float64.zst"
    );
    assert_eq!(
        e::images_image_file_hashes(11),
        "images/image_file_hashes.11.uint128.zst"
    );
    assert_eq!(
        e::images_feature_tool_hashes(11),
        "images/feature_tool_hashes.11.uint128.zst"
    );
    assert_eq!(
        e::images_sift_content_hashes(11),
        "images/sift_content_hashes.11.uint128.zst"
    );
    assert_eq!(
        e::images_focal_adjustments(11),
        "images/focal_adjustments.11.float64.zst"
    );
    assert_eq!(
        e::images_principal_point_adjustments_xy(11),
        "images/principal_point_adjustments_xy.11.2.float64.zst"
    );
    assert_eq!(
        e::images_radial_bspline_adjustments(11),
        "images/radial_bspline_adjustments.11.2.float64.zst"
    );
    assert_eq!(
        e::images_rolling_shutter_rates_xyz(11),
        "images/rolling_shutter_rates_xyz.11.3.float64.zst"
    );
    // The 128s here are the fixed thumbnail edge, not a dimension.
    assert_eq!(
        e::images_thumbnails_y_x_rgb(11),
        "images/thumbnails_y_x_rgb.11.128.128.3.uint8.zst"
    );
    assert_eq!(
        e::observed_depth_histogram_counts(11, 29),
        "derived/observed_depth_histogram_counts.11.29.uint32.zst"
    );

    // Points3D.  point_count = 13, patch edge r = 31.
    assert_eq!(
        e::points3d_colors_rgb(13),
        "points3d/colors_rgb.13.3.uint8.zst"
    );
    assert_eq!(
        e::points3d_reprojection_errors(13),
        "points3d/reprojection_errors.13.float32.zst"
    );
    assert_eq!(
        e::points3d_normal_confidence(13),
        "points3d/normal_confidence.13.uint8.zst"
    );
    assert_eq!(
        e::points3d_patch_u_halfvec_xyz(13),
        "points3d/patch_u_halfvec_xyz.13.3.float32.zst"
    );
    assert_eq!(
        e::points3d_patch_v_halfvec_xyz(13),
        "points3d/patch_v_halfvec_xyz.13.3.float32.zst"
    );
    // r appears twice (square bitmap) and must not be confused with point_count.
    assert_eq!(
        e::points3d_patch_bitmaps_y_x_rgba(13, 31),
        "points3d/patch_bitmaps_y_x_rgba.13.31.31.4.uint8.zst"
    );
    // The patch surface: r twice in the height entry; the visibility entry
    // is sized by observation_count and its row bytes, 41 here.
    assert_eq!(
        e::points3d_patch_height_codes_y_x(13, 31),
        "points3d/patch_height_codes_y_x.13.31.31.int8.zst"
    );
    assert_eq!(
        e::points3d_patch_surface_status(13),
        "points3d/patch_surface_status.13.uint8.zst"
    );
    assert_eq!(
        e::tracks_patch_visibility_y_x_bits(17, 41),
        "tracks/patch_visibility_y_x_bits.17.41.uint8.zst"
    );

    // Tracks.  observation_count = 17; observation_counts is sized by points.
    assert_eq!(
        e::tracks_image_indexes(17),
        "tracks/image_indexes.17.uint32.zst"
    );
    assert_eq!(
        e::tracks_feature_indexes(17),
        "tracks/feature_indexes.17.uint32.zst"
    );
    assert_eq!(
        e::tracks_keypoints_xy(17),
        "tracks/keypoints_xy.17.2.float32.zst"
    );
    assert_eq!(
        e::tracks_observation_confidence(17),
        "tracks/observation_confidence.17.uint8.zst"
    );
    // The reading columns: the sharpness and seven observation-reading
    // columns are float16, the tensor float32 and the flags uint8.
    assert_eq!(e::images_sharpness(11), "images/sharpness.11.float16.zst");
    assert_eq!(
        e::images_gradient_structure_tensors_xx_yy_xy(11),
        "images/gradient_structure_tensors_xx_yy_xy.11.3.float32.zst"
    );
    let readings: Vec<String> = e::ReadingColumn::ALL.iter().map(|c| c.entry(17)).collect();
    let expected = [
        "tracks/blur_matched_bitmap_zncc_deficit.17.float16.zst",
        "tracks/plain_bitmap_zncc_deficit.17.float16.zst",
        "tracks/zncc_self_similarity_cos_view_angle.17.float16.zst",
        "tracks/zncc_self_similarity_ellipse_axes.17.2.float16.zst",
        "tracks/zncc_self_similarity_ellipse_axes_is_at_least.17.2.uint8.zst",
        "tracks/zncc_self_similarity_ellipse_major_angle.17.float16.zst",
        "tracks/zncc_self_similarity_tilt_angle.17.float16.zst",
        "tracks/zncc_self_similarity_zoom.17.2.float16.zst",
    ]
    .map(str::to_string);
    assert_eq!(readings, expected);
    assert_eq!(
        e::tracks_observation_counts(13),
        "tracks/observation_counts.13.uint32.zst"
    );
    assert_eq!(
        e::points3d_point_constraints(13),
        "points3d/point_constraints.13.uint8.zst"
    );
    assert_eq!(
        e::points3d_constraint_distances(13),
        "points3d/constraint_distances.13.float64.zst"
    );
    assert_eq!(
        e::points3d_constraint_reference_images(13),
        "points3d/constraint_reference_images.13.uint32.zst"
    );

    assert_eq!(
        e::points3d_positions(13),
        "points3d/positions_xyzw.13.4.float64.zst"
    );
    assert_eq!(
        e::points3d_normals(13),
        "points3d/normals_xyz.13.3.float32.zst"
    );
    assert_eq!(
        e::tracks_point_indexes(17),
        "tracks/point_indexes.17.uint32.zst"
    );

    // The colour model.  image_count = 11, camera_count = 2.
    assert_eq!(e::colour_model_section_prefix(), "colour_model/");
    assert_eq!(e::colour_model_metadata(), "colour_model/metadata.json.zst");
    assert_eq!(
        e::colour_model_image_exposure_offsets(11),
        "colour_model/image_exposure_offsets.11.float32.zst"
    );
    assert_eq!(
        e::colour_model_image_channel_offsets_rgb(11),
        "colour_model/image_channel_offsets_rgb.11.3.float32.zst"
    );
    assert_eq!(
        e::colour_model_image_status(11),
        "colour_model/image_status.11.uint8.zst"
    );
    assert_eq!(
        e::colour_model_image_exposure_offset_standard_errors(11),
        "colour_model/image_exposure_offset_standard_errors.11.float32.zst"
    );
    assert_eq!(
        e::colour_model_image_channel_offset_standard_errors(11),
        "colour_model/image_channel_offset_standard_errors.11.float32.zst"
    );
    assert_eq!(
        e::colour_model_camera_vignetting_rgb_r2_r4_r6(2),
        "colour_model/camera_vignetting_rgb_r2_r4_r6.2.3.3.float32.zst"
    );
    assert_eq!(
        e::colour_model_camera_vignetting_covered_radii(2),
        "colour_model/camera_vignetting_covered_radii.2.float32.zst"
    );

    // Edges.  annotation_edge_count = 37, edge_vertex_count = 41.
    assert_eq!(e::annotations_section_prefix(), "annotations/");
    assert_eq!(e::edge_annotations_prefix(), "annotations/edge/");
    assert_eq!(
        e::edge_annotations_metadata(),
        "annotations/edge/metadata.json.zst"
    );
    assert_eq!(
        e::edge_annotations_labels(),
        "annotations/edge/labels.json.zst"
    );
    assert_eq!(
        e::edge_annotations_vertex_counts(37),
        "annotations/edge/vertex_counts.37.uint32.zst"
    );
    assert_eq!(
        e::edge_annotations_image_indexes(41),
        "annotations/edge/image_indexes.41.uint32.zst"
    );
    assert_eq!(
        e::edge_annotations_vertices_xy(41),
        "annotations/edge/vertices_xy.41.2.float32.zst"
    );
    assert_eq!(
        e::edge_annotations_vertex_tangents_xy(41),
        "annotations/edge/vertex_tangents_xy.41.2.float32.zst"
    );
    assert_eq!(
        e::edge_annotations_vertex_sides_left_right(41),
        "annotations/edge/vertex_sides_left_right.41.2.uint8.zst"
    );

    // Distances.  annotation_distance_count = 37, under the names of each
    // layout.
    assert_eq!(e::measurements_section_prefix(), "measurements/");
    for (names, version, prefix, count_key) in [
        (
            e::DistanceNames::CURRENT,
            22,
            "annotations/distance/",
            "annotation_distance_count",
        ),
        (
            e::DistanceNames::IN_MEASUREMENTS,
            21,
            "measurements/distance/",
            "distance_measurement_count",
        ),
    ] {
        assert_eq!(e::DistanceNames::of_version(version), names);
        assert_eq!(names.prefix, prefix);
        assert_eq!(names.count_key, count_key);
        for (name, file) in [
            (names.metadata(), "metadata.json.zst"),
            (names.labels(), "labels.json.zst"),
            (names.distances(37), "distances.37.float32.zst"),
            (names.endpoints_xy(37), "endpoints_xy.37.2.2.float32.zst"),
            (names.image_indexes(37), "image_indexes.37.2.uint32.zst"),
            (names.units(37), "units.37.uint8.zst"),
        ] {
            assert_eq!(name, format!("{prefix}{file}"));
        }
    }
    assert_eq!(
        e::colour_model_point_view_direction_coefficients(37),
        "colour_model/point_view_direction_coefficients.37.3.float16.zst"
    );
    assert_eq!(
        e::colour_model_point_view_direction_status(37),
        "colour_model/point_view_direction_status.37.uint8.zst"
    );
}

/// The archive a real write produces, pinned entry by entry.
///
/// `entry_names_are_pinned` fixes each template in `entries.rs`, but the choice
/// of *which* count sizes a given entry lives at the call sites in `read`,
/// `write` and `verify` — and that choice is invisible to it. Passing
/// `observation_count` where `tracks/observation_counts` wants `point_count`,
/// at all three call sites, produces an archive no other build can read while
/// leaving every other test in this file green.
///
/// So this test writes an actual archive and pins the resulting ZIP listing.
/// `make_test_data` uses `image_count = 3`, `point_count = 5`,
/// `observation_count = 8` — all distinct, which is what makes a swapped count
/// show up here as a changed number.
#[test]
fn archive_entry_names_pin_call_sites() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("pin.sfmr");

    // Turn on the optional columns that have their own entries.
    let mut data = make_test_data();
    data.observation_confidence = Some(Array1::from_vec(vec![255u8; 8]));
    with_point_constraints(&mut data);
    data.annotations.distance = Some(annotations::distance::sample_distances(7));
    // Two edges of six vertices together, counts that differ from each other
    // and from every count above.
    data.annotations.edge = Some(annotations::sample_edges_of_six_vertices());
    // A patch frame and a patch surface at R = 9, whose rows take 11 bytes:
    // both distinct from every count above.
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(Array2::from_shape_fn((5, 3), |(_, c)| [0.1, 0.0, 0.0][c]));
    data.patch_v_halfvec_xyz = Some(Array2::from_shape_fn((5, 3), |(_, c)| [0.0, 0.1, 0.0][c]));
    data.reference_observations = Some(Array1::from_vec(vec![0; 5]));
    data.patch_surface = unmeasured_surface(&data, 9);
    write_sfmr(&path, &mut data).unwrap();

    let f = std::fs::File::open(&path).unwrap();
    let mut zip = zip::ZipArchive::new(f).unwrap();
    let mut got: Vec<String> = (0..zip.len())
        .map(|i| zip.by_index(i).unwrap().name().unwrap().into_owned())
        .collect();
    got.sort();

    let expected = [
        "annotations/distance/distances.7.float32.zst",
        "annotations/distance/endpoints_xy.7.2.2.float32.zst",
        "annotations/distance/image_indexes.7.2.uint32.zst",
        "annotations/distance/labels.json.zst",
        "annotations/distance/metadata.json.zst",
        "annotations/distance/units.7.uint8.zst",
        "annotations/edge/image_indexes.6.uint32.zst",
        "annotations/edge/labels.json.zst",
        "annotations/edge/metadata.json.zst",
        "annotations/edge/vertex_counts.2.uint32.zst",
        "annotations/edge/vertex_sides_left_right.6.2.uint8.zst",
        "annotations/edge/vertex_tangents_xy.6.2.float32.zst",
        "annotations/edge/vertices_xy.6.2.float32.zst",
        "cameras/metadata.json.zst",
        "colour_model/camera_response_covered_levels.1.float32.zst",
        "colour_model/camera_response_q2.1.float32.zst",
        "colour_model/camera_response_status.1.uint8.zst",
        "colour_model/camera_vignetting_covered_radii.1.float32.zst",
        "colour_model/camera_vignetting_rgb_r2_r4_r6.1.3.3.float32.zst",
        "colour_model/image_channel_offset_standard_errors.3.float32.zst",
        "colour_model/image_channel_offsets_rgb.3.3.float32.zst",
        "colour_model/image_exposure_offset_standard_errors.3.float32.zst",
        "colour_model/image_exposure_offsets.3.float32.zst",
        "colour_model/image_status.3.uint8.zst",
        "colour_model/metadata.json.zst",
        "colour_model/point_view_direction_coefficients.5.3.float16.zst",
        "colour_model/point_view_direction_status.5.uint8.zst",
        "content_hash.json.zst",
        "derived/depth_statistics.json.zst",
        "derived/observed_depth_histogram_counts.3.128.uint32.zst",
        "images/camera_indexes.3.uint32.zst",
        "images/feature_tool_hashes.3.uint128.zst",
        "images/gradient_structure_tensors_xx_yy_xy.3.3.float32.zst",
        "images/metadata.json.zst",
        "images/names.json.zst",
        "images/quaternions_wxyz.3.4.float64.zst",
        "images/sharpness.3.float16.zst",
        "images/sift_content_hashes.3.uint128.zst",
        "images/thumbnails_y_x_rgb.3.128.128.3.uint8.zst",
        "images/translations_xyz.3.3.float64.zst",
        "metadata.json.zst",
        "points3d/colors_rgb.5.3.uint8.zst",
        "points3d/constraint_distances.5.float64.zst",
        "points3d/constraint_reference_images.5.uint32.zst",
        "points3d/metadata.json.zst",
        "points3d/patch_height_codes_y_x.5.9.9.int8.zst",
        "points3d/patch_parent_point_indexes.5.uint32.zst",
        "points3d/patch_surface_status.5.uint8.zst",
        "points3d/patch_u_halfvec_xyz.5.3.float32.zst",
        "points3d/patch_v_halfvec_xyz.5.3.float32.zst",
        "points3d/point_constraints.5.uint8.zst",
        "points3d/positions_xyzw.5.4.float64.zst",
        "points3d/reprojection_errors.5.float32.zst",
        "tracks/feature_indexes.8.uint32.zst",
        "tracks/image_indexes.8.uint32.zst",
        "tracks/keypoints_xy.8.2.float32.zst",
        "tracks/metadata.json.zst",
        "tracks/observation_confidence.8.uint8.zst",
        "tracks/observation_counts.5.uint32.zst",
        "tracks/patch_visibility_y_x_bits.8.11.uint8.zst",
        "tracks/point_indexes.8.uint32.zst",
        "tracks/reference_observations.5.int32.zst",
        "written.json.zst",
    ];
    assert_eq!(
        got, expected,
        "archive entry listing changed — a call site is passing a different \
         count, or an entry was added, removed or renamed"
    );
}

/// `make_test_data` with every optional column turned on, so the hash the two
/// paths agree on covers every entry the format can carry.
fn data_with_every_optional_column() -> SfmrData {
    let mut data = make_test_data();
    data.observation_confidence = Some(Array1::from_vec(vec![255u8; 8]));
    data.normal_confidence = Some(Array1::from_vec(vec![7u8; 5]));
    data.keypoints_xy = Some(Array2::<f32>::from_shape_fn((8, 2), |(i, c)| {
        (i * 2 + c) as f32
    }));
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(Array2::<f32>::from_shape_fn((5, 3), |(i, c)| {
        (i + c) as f32 * 0.25
    }));
    data.patch_v_halfvec_xyz = Some(Array2::<f32>::from_shape_fn((5, 3), |(i, c)| {
        (i * 3 + c) as f32 * 0.5
    }));
    data.patch_bitmaps_y_x_rgba =
        Some(Array4::<u8>::from_shape_fn((5, 2, 2, 4), |(p, y, x, c)| {
            ((p * 17 + y * 5 + x * 3 + c) % 256) as u8
        }));
    data.reference_observations = Some(Array1::from_vec(vec![0, 1, 0, -1, 0]));
    data.patch_surface = unmeasured_surface(&data, 2);
    with_point_constraints(&mut data);
    // The per-image adjustment columns, at zero.
    data.cameras[0].per_image_adjustments = vec!["focal".into(), "principal_point".into()];
    data.focal_adjustments = Some(Array1::zeros(3));
    data.principal_point_adjustments_xy = Some(Array2::zeros((3, 2)));
    data.annotations.distance = Some(annotations::distance::sample_distances(2));
    data.annotations.edge = Some(annotations::sample_edges());
    data
}

/// Two values that differ only in their stored depth statistics are the same
/// reconstruction, and they hash the same.
///
/// This is the whole point of the derived section. The statistics are computed
/// from poses, positions and tracks, every one of which is hashed, so they add
/// nothing to what the file *is* -- and while they were part of the identity,
/// improving how one of them is computed would have renamed every file it
/// touched, taking every `pt3d_<hash>_<index>` id with it.
#[test]
fn depth_statistics_do_not_reach_the_content_hash() {
    let mut plain = data_with_every_optional_column();
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    let untouched = content_hash_of(&mut plain, &options).unwrap();

    // The same value, with a statistic nobody would recompute to.
    let mut doctored = data_with_every_optional_column();
    doctored.depth_statistics.images[0].observed.median_z = Some(-123.5);
    doctored.observed_depth_histogram_counts[[0, 0]] += 7;
    let changed = content_hash_of(&mut doctored, &options).unwrap();

    assert_eq!(
        untouched.content_xxh128, changed.content_xxh128,
        "a derived statistic moved the file's identity",
    );
    assert_ne!(
        untouched.derived_xxh128, changed.derived_xxh128,
        "the derived section hash has to notice, or nothing would",
    );
    // And every section that *is* the reconstruction agrees.
    assert_eq!(untouched.images_xxh128, changed.images_xxh128);
    assert_eq!(untouched.points3d_xxh128, changed.points3d_xxh128);
    assert_eq!(untouched.tracks_xxh128, changed.tracks_xxh128);
}

/// A corrupted derived entry is still caught. Excluding the section from the
/// identity is not the same as leaving it unchecked, and `verify_sfmr` is where
/// that distinction has to hold.
#[test]
fn a_corrupted_derived_entry_still_fails_verification() {
    use std::io::{Read, Write};

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let bad = dir.join("bad.sfmr");

    let mut data = data_with_every_optional_column();
    write_sfmr(&good, &mut data).unwrap();
    assert!(verify_sfmr(&good).unwrap().0);

    // Rewrite the histogram with different numbers, leaving every other entry
    // and every stored hash alone.
    let source = std::fs::File::open(&good).unwrap();
    let mut archive = zip::ZipArchive::new(source).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();
    let out = std::fs::File::create(&bad).unwrap();
    let mut zip = zip::ZipWriter::new(out);
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for name in &names {
        let mut compressed = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut compressed)
            .unwrap();
        zip.start_file(name, stored).unwrap();
        if name.starts_with("derived/observed_depth_histogram_counts") {
            let mut raw = zstd::stream::decode_all(&compressed[..]).unwrap();
            raw[0] ^= 0xff;
            zip.write_all(&zstd::bulk::compress(&raw, 3).unwrap())
                .unwrap();
        } else {
            zip.write_all(&compressed).unwrap();
        }
    }
    zip.finish().unwrap();

    let (ok, errors) = verify_sfmr(&bad).unwrap();
    assert!(!ok, "a corrupted derived entry passed verification");
    assert!(
        errors.iter().any(|e| e.contains("Derived section hash")),
        "the failure should name the derived section: {errors:?}",
    );
}

/// A damaged hash record reports every affected section in traversal order,
/// with the overall identity last. The derived section is checked before
/// images, even though it does not participate in the overall identity.
#[test]
fn verification_reports_multiple_section_mismatches_in_order() {
    use std::io::{Read, Write};

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let bad = dir.join("bad.sfmr");
    let mut data = data_with_every_optional_column();
    write_sfmr(&good, &mut data).unwrap();

    let mut hashes = read_sfmr_content_hash(&good).unwrap();
    let wrong = "0".repeat(32);
    hashes.metadata_xxh128 = wrong.clone();
    hashes.cameras_xxh128 = wrong.clone();
    hashes.derived_xxh128 = wrong.clone();
    hashes.images_xxh128 = wrong.clone();
    hashes.points3d_xxh128 = wrong.clone();
    hashes.tracks_xxh128 = wrong.clone();
    hashes.annotations_xxh128 = Some(wrong.clone());
    hashes.content_xxh128 = wrong;

    let source = std::fs::File::open(&good).unwrap();
    let mut archive = zip::ZipArchive::new(source).unwrap();
    let out = std::fs::File::create(&bad).unwrap();
    let mut zip = zip::ZipWriter::new(out);
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).unwrap();
        let name = entry.name().unwrap().into_owned();
        if name == "content_hash.json.zst" {
            sfmtool_archive_io::write_json_entry(&mut zip, &name, &hashes, 3).unwrap();
        } else {
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            zip.start_file(&name, options).unwrap();
            zip.write_all(&bytes).unwrap();
        }
    }
    zip.finish().unwrap();

    let (ok, errors) = verify_sfmr(&bad).unwrap();
    assert!(!ok);
    let labels: Vec<&str> = errors
        .iter()
        .map(|e| e.split(':').next().unwrap())
        .collect();
    assert_eq!(
        labels,
        [
            "Metadata hash mismatch",
            "Cameras hash mismatch",
            "Derived section hash mismatch",
            "Images hash mismatch",
            "Points3D hash mismatch",
            "Tracks hash mismatch",
            "Annotations hash mismatch",
            "Overall content hash mismatch",
        ],
    );
}

/// A file's `metadata.json` holds `feature_source` and
/// `infinity_point_count`, which a value built in memory may leave out: a file
/// without either is refused by every reader and by the verifier.
#[test]
fn a_file_without_a_required_metadata_key_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let current = dir.join("current.sfmr");
    write_sfmr(&current, &mut make_test_data()).unwrap();
    for key in ["feature_source", "infinity_point_count"] {
        let without = dir.join(format!("without_{key}.sfmr"));
        rewrite_entries(&current, &without, |name, raw| {
            (name == "metadata.json.zst").then(|| {
                let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                json.as_object_mut().unwrap().remove(key);
                serde_json::to_vec(&json).unwrap()
            })
        });
        let expected = format!("metadata.json.zst has no {key}");
        for (reader, error) in every_reader_error(&without) {
            match error.map(|e| problem_in(e, &without)) {
                Some(SfmrError::InvalidFormat(m)) => assert_eq!(m, expected, "{reader}"),
                other => panic!("{reader} gave {other:?}"),
            }
        }
        assert_eq!(
            verify_sfmr(&without).unwrap(),
            (false, vec![format!("Invalid format: {expected}")])
        );
    }
}

/// A file holds `written.json` and `content_hash.json`'s `derived_xxh128`: a
/// file without `written.json` is refused by every reader that reads the
/// metadata and reported by the verifier, and one without `derived_xxh128` is
/// refused by every reader that reads the hashes.
#[test]
fn a_file_without_its_write_record_or_derived_hash_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let current = dir.join("current.sfmr");
    write_sfmr(&current, &mut make_test_data()).unwrap();

    let without_written = dir.join("without_written.sfmr");
    {
        let mut archive = zip::ZipArchive::new(std::fs::File::open(&current).unwrap()).unwrap();
        let mut out = zip::ZipWriter::new(std::fs::File::create(&without_written).unwrap());
        for i in 0..archive.len() {
            let entry = archive.by_index_raw(i).unwrap();
            if entry.name().unwrap() != "written.json.zst" {
                out.raw_copy_file(entry).unwrap();
            }
        }
        out.finish().unwrap();
    }
    assert!(read_sfmr(&without_written).is_err());
    assert!(read_sfmr_metadata(&without_written).is_err());
    assert!(read_sfmr_image_names(&without_written).is_err());
    assert_eq!(
        verify_sfmr(&without_written).unwrap(),
        (false, vec!["written.json.zst is missing".to_string()])
    );

    let without_derived = dir.join("without_derived.sfmr");
    rewrite_entries(&current, &without_derived, |name, raw| {
        (name == "content_hash.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json.as_object_mut().unwrap().remove("derived_xxh128");
            serde_json::to_vec(&json).unwrap()
        })
    });
    assert!(read_sfmr(&without_derived).is_err());
    assert!(read_sfmr_content_hash(&without_derived).is_err());
    assert!(verify_sfmr(&without_derived).is_err());

    // The file both were taken from reads and verifies.
    assert!(read_sfmr(&current).is_ok());
    assert_eq!(verify_sfmr(&current).unwrap(), (true, vec![]));
}

/// A file says what its derived section hashes to.
#[test]
fn a_file_carries_its_derived_hash() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("derived.sfmr");

    let mut data = data_with_every_optional_column();
    write_sfmr(&path, &mut data).unwrap();

    let stored = read_sfmr_content_hash(&path).unwrap();
    assert_eq!(stored.derived_xxh128.len(), 32);
    // And it is the hash the hash-only path reports for the same value.
    let computed = content_hash_of(&mut data, &WriteOptions::default()).unwrap();
    assert_eq!(stored.derived_xxh128, computed.derived_xxh128);
    assert_eq!(stored.content_xxh128, computed.content_xxh128);

    // A file without the hash is refused.
    let without = dir.join("without.sfmr");
    rewrite_entries(&path, &without, |name, raw| {
        (name == "content_hash.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json.as_object_mut().unwrap().remove("derived_xxh128");
            serde_json::to_vec(&json).unwrap()
        })
    });
    let err = read_sfmr(&without).err().unwrap().to_string();
    assert!(err.contains("derived_xxh128"), "{err}");
    let err = verify_sfmr(&without).err().unwrap().to_string();
    assert!(err.contains("derived_xxh128"), "{err}");
}

#[test]
fn content_hash_of_matches_what_a_write_stores() {
    // The hash-only path runs no compression and builds no archive, so this is
    // what pins that it still serialises and hashes exactly what the writer
    // does, over every optional column the format has.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("hashed.sfmr");

    let mut for_hash = data_with_every_optional_column();
    let computed = content_hash_of(&mut for_hash, &WriteOptions::default()).unwrap();

    let mut for_write = data_with_every_optional_column();
    write_sfmr(&path, &mut for_write).unwrap();
    let stored = read_sfmr_content_hash(&path).unwrap();

    assert_eq!(computed.metadata_xxh128, stored.metadata_xxh128);
    assert_eq!(computed.cameras_xxh128, stored.cameras_xxh128);
    assert_eq!(computed.images_xxh128, stored.images_xxh128);
    assert_eq!(computed.points3d_xxh128, stored.points3d_xxh128);
    assert_eq!(computed.tracks_xxh128, stored.tracks_xxh128);
    assert!(stored.annotations_xxh128.is_some());
    assert_eq!(computed.annotations_xxh128, stored.annotations_xxh128);
    assert_eq!(computed.content_xxh128, stored.content_xxh128);
    // And the file verifies against the hashes it stored.
    assert!(verify_sfmr(&path).unwrap().0);
}

#[test]
fn two_saves_a_moment_apart_differ_only_in_the_timestamp() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    let first = dir.join("first.sfmr");
    let second = dir.join("second.sfmr");
    let mut data = data_with_every_optional_column();
    write_sfmr(&first, &mut data).unwrap();
    // Far enough apart that `to_rfc3339`'s sub-second field has to move.
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_sfmr(&second, &mut data).unwrap();

    let a = read_sfmr_metadata(&first).unwrap();
    let b = read_sfmr_metadata(&second).unwrap();
    assert!(!a.timestamp.is_empty(), "the write stamps a timestamp");
    assert_ne!(a.timestamp, b.timestamp, "two saves, two moments");
    assert_eq!(
        read_sfmr_content_hash(&first).unwrap().content_xxh128,
        read_sfmr_content_hash(&second).unwrap().content_xxh128,
        "the clock is outside the content digest"
    );
}

// ── The retired `lineage` key ───────────────────────────────────────────

#[test]
fn a_file_carrying_the_retired_lineage_key_reads_verifies_and_drops_it_on_a_save() {
    // The format once defined an optional top-level `lineage` array, and a
    // file may still carry one. Author such a file from a current write: the
    // same metadata with the key added, and the metadata and content hashes
    // re-derived the way the writer derives them, so the file is internally
    // consistent exactly as one of those files is.
    use sfmtool_archive_io::{format_hash, SectionDigests};

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let plain = dir.join("plain.sfmr");
    let with = dir.join("with_lineage.sfmr");
    let resaved = dir.join("resaved.sfmr");

    let mut data = make_test_data();
    write_sfmr(&plain, &mut data).unwrap();
    let stored = read_sfmr_content_hash(&plain).unwrap();
    assert!(stored.rigs_xxh128.is_none() && stored.frames_xxh128.is_none());

    let raw_metadata = |path: &std::path::Path| -> Vec<u8> {
        let file = std::fs::File::open(path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        sfmtool_archive_io::read_zst_entry(&mut archive, "metadata.json.zst").unwrap()
    };
    let mut metadata: serde_json::Value = serde_json::from_slice(&raw_metadata(&plain)).unwrap();
    metadata["lineage"] = serde_json::json!([
        { "hash": "0123456789abcdef0123456789abcdef", "kind": "base",
          "map": { "form": "monotone", "source_rows": 6, "deleted": [1], "created": [] } },
        { "hash": "fedcba9876543210fedcba9876543210", "kind": "point_edit",
          "map": { "form": "dense", "rows": [4, null] } },
    ]);
    let metadata_bytes = serde_json::to_vec(&metadata).unwrap();
    let metadata_hash = xxhash_rust::xxh3::xxh3_128(&metadata_bytes);
    let mut digests = SectionDigests::new();
    for digest in [
        metadata_hash,
        u128::from_str_radix(&stored.cameras_xxh128, 16).unwrap(),
        u128::from_str_radix(&stored.images_xxh128, 16).unwrap(),
        u128::from_str_radix(&stored.points3d_xxh128, 16).unwrap(),
        u128::from_str_radix(&stored.tracks_xxh128, 16).unwrap(),
        u128::from_str_radix(stored.colour_model_xxh128.as_ref().unwrap(), 16).unwrap(),
    ] {
        digests.push(digest);
    }
    let with_hash = ContentHash {
        metadata_xxh128: format_hash(metadata_hash),
        content_xxh128: format_hash(digests.finish()),
        ..stored.clone()
    };
    let content_hash_bytes = serde_json::to_vec(&with_hash).unwrap();
    rewrite_entries(&plain, &with, |name, _| match name {
        "metadata.json.zst" => Some(metadata_bytes.clone()),
        "content_hash.json.zst" => Some(content_hash_bytes.clone()),
        _ => None,
    });
    assert_ne!(with_hash.content_xxh128, stored.content_xxh128);

    // It verifies: `metadata_xxh128` is over the bytes stored, key and all.
    let (ok, errors) = verify_sfmr(&with).unwrap();
    assert!(ok, "a file carrying lineage verifies: {errors:?}");

    // It reads, the key skipped, under the hashes it stores.
    assert_eq!(
        read_sfmr_metadata(&with).unwrap().point_count,
        data.metadata.point_count
    );
    let mut loaded = read_sfmr(&with).unwrap();
    assert_eq!(loaded.content_hash.content_xxh128, with_hash.content_xxh128);
    let json = serde_json::to_string(&loaded.metadata).unwrap();
    assert!(!json.contains("lineage"), "{json}");

    // A save of what was read leaves the key out. The content is then the
    // file without it, so it hashes as that file does.
    write_sfmr(&resaved, &mut loaded).unwrap();
    let text = String::from_utf8(raw_metadata(&resaved)).unwrap();
    assert!(!text.contains("lineage"), "{text}");
    let resaved_hash = read_sfmr_content_hash(&resaved).unwrap();
    assert_eq!(resaved_hash.content_xxh128, stored.content_xxh128);
    let (ok, errors) = verify_sfmr(&resaved).unwrap();
    assert!(ok, "{errors:?}");
}

// ── Atomic writes ───────────────────────────────────────────────────────

#[test]
fn a_write_that_fails_leaves_an_existing_file_byte_identical() {
    // The case that matters is a save over the file it is replacing: the target
    // is the only copy, so a writer that truncated it on open would destroy it
    // on any failure. What this asserts is that `write_sfmr` goes through the
    // temporary file and cleans it up: the previous bytes are still there and
    // nothing is left beside them. The failure *after* bytes have been streamed
    // is asserted where it can be injected, in
    // `sfmtool-archive-io`'s `a_failed_write_leaves_the_previous_target_untouched`.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("recon.sfmr");

    let mut good = make_test_data();
    write_sfmr(&path, &mut good).unwrap();
    let before = std::fs::read(&path).unwrap();

    // A value the writer rejects: the metadata's point count disagrees with the
    // arrays, which validation catches after the target would have been opened.
    let mut bad = make_test_data();
    bad.metadata.point_count += 7;
    let error = write_sfmr(&path, &mut bad).expect_err("dimension validation");

    assert!(
        std::fs::read(&path).unwrap() == before,
        "the previous file survived the failed write ({error})"
    );
    // And nothing was left lying beside it.
    let names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["recon.sfmr".to_string()], "{names:?}");
}

// ── Optional thumbnails (version 11) ────────────────────────────────────

/// Decompressed JSON of the entry `name` in a written `.sfmr`.
fn read_json_entry_of(path: &std::path::Path, name: &str) -> serde_json::Value {
    use std::io::Read;

    let file = std::fs::File::open(path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    let mut compressed = Vec::new();
    archive
        .by_name(name)
        .unwrap()
        .read_to_end(&mut compressed)
        .unwrap();
    serde_json::from_slice(&zstd::stream::decode_all(&compressed[..]).unwrap()).unwrap()
}

/// XXH128 over the decompressed `images/` entries of a written file, in
/// lexicographic path order: the format's rule, spelled out rather than
/// borrowed from the writer.
fn images_digest(path: &std::path::Path) -> u128 {
    use std::io::Read;

    let file = std::fs::File::open(path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    let mut names: Vec<String> = archive
        .file_names()
        .map(Result::unwrap)
        .filter(|n| n.starts_with("images/"))
        .map(String::from)
        .collect();
    names.sort();
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    for name in &names {
        let mut compressed = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut compressed)
            .unwrap();
        hasher.update(&zstd::stream::decode_all(&compressed[..]).unwrap());
    }
    hasher.digest128()
}

fn archive_names(path: &std::path::Path) -> Vec<String> {
    let file = std::fs::File::open(path).unwrap();
    let archive = zip::ZipArchive::new(file).unwrap();
    archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect()
}

/// `make_test_data` with a thumbnail column whose rows differ, so a round trip
/// that mixed rows up would show it.
fn data_with_distinct_thumbnails() -> SfmrData {
    let mut data = make_test_data();
    data.thumbnails_y_x_rgb = Some(Array4::<u8>::from_shape_fn(
        (3, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3),
        |(i, y, x, c)| ((i * 61 + y * 7 + x * 3 + c) % 256) as u8,
    ));
    data
}

#[test]
fn a_value_without_thumbnails_round_trips_and_verifies() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("bare.sfmr");

    let mut data = make_test_data();
    data.thumbnails_y_x_rgb = None;
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.metadata.version, SFMR_FORMAT_VERSION);
    assert!(
        loaded.thumbnails_y_x_rgb.is_none(),
        "a read never fills it in"
    );
    assert_eq!(loaded.image_names, data.image_names);

    let images_meta = read_json_entry_of(&path, "images/metadata.json.zst");
    assert_eq!(images_meta["has_thumbnails"], serde_json::json!(false));
    assert_eq!(images_meta["thumbnail_size"], serde_json::Value::Null);
    assert!(
        !archive_names(&path)
            .iter()
            .any(|n| n.starts_with("images/thumbnails_y_x_rgb")),
        "no thumbnail entry is stored"
    );

    // The stored images hash is the digest over the entries that are there.
    let stored = read_sfmr_content_hash(&path).unwrap();
    assert_eq!(
        stored.images_xxh128,
        format!("{:032x}", images_digest(&path))
    );
    assert!(verify_sfmr(&path).unwrap().0);

    // And the hash-only path agrees with what the write stored.
    let mut again = make_test_data();
    again.thumbnails_y_x_rgb = None;
    let computed = content_hash_of(&mut again, &WriteOptions::default()).unwrap();
    assert_eq!(computed.images_xxh128, stored.images_xxh128);
    assert_eq!(computed.content_xxh128, stored.content_xxh128);
}

#[test]
fn a_value_with_thumbnails_round_trips_and_says_so() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("thumbs.sfmr");

    let mut data = data_with_distinct_thumbnails();
    write_sfmr(&path, &mut data).unwrap();

    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.thumbnails_y_x_rgb, data.thumbnails_y_x_rgb);
    let images_meta = read_json_entry_of(&path, "images/metadata.json.zst");
    assert_eq!(images_meta["has_thumbnails"], serde_json::json!(true));
    assert_eq!(
        images_meta["thumbnail_size"],
        serde_json::json!(THUMBNAIL_SIZE)
    );
    let stored = read_sfmr_content_hash(&path).unwrap();
    assert_eq!(
        stored.images_xxh128,
        format!("{:032x}", images_digest(&path))
    );
    assert!(verify_sfmr(&path).unwrap().0);

    // Presence is part of the identity: the same value without the column
    // hashes differently.
    let mut bare = data_with_distinct_thumbnails();
    bare.thumbnails_y_x_rgb = None;
    let bare_hash = content_hash_of(&mut bare, &WriteOptions::default()).unwrap();
    assert_ne!(bare_hash.images_xxh128, stored.images_xxh128);
    assert_ne!(bare_hash.content_xxh128, stored.content_xxh128);
}

/// `images/metadata.json`'s `has_thumbnails` key is required: a file without
/// it is refused by the reader and the verifier.
#[test]
fn a_file_without_the_thumbnails_flag_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let current = dir.join("current.sfmr");
    let without = dir.join("without.sfmr");

    write_sfmr(&current, &mut data_with_distinct_thumbnails()).unwrap();
    rewrite_entries(&current, &without, |name, raw| {
        (name == "images/metadata.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json.as_object_mut().unwrap().remove("has_thumbnails");
            serde_json::to_vec(&json).unwrap()
        })
    });

    let expected = "images/metadata.json.zst has no boolean has_thumbnails";
    let err = read_sfmr(&without).err().unwrap().to_string();
    assert!(err.contains(expected), "{err}");
    let (valid, errors) = verify_sfmr(&without).unwrap();
    assert!(!valid);
    assert!(errors.iter().any(|e| e == expected), "{errors:?}");
}

#[test]
fn a_wrong_shaped_thumbnail_column_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("bad.sfmr");

    let mut data = make_test_data();
    data.thumbnails_y_x_rgb = Some(Array4::zeros((2, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)));
    let error = write_sfmr(&path, &mut data).expect_err("shape validation");
    assert!(error.to_string().contains("thumbnails_y_x_rgb"), "{error}");
    assert!(!path.exists());
}
