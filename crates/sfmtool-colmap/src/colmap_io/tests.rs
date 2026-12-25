// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use sfmtool_sfmr_format::SfmrCamera;

use super::*;

/// Helper to create a PINHOLE camera.
fn make_pinhole_camera(width: u32, height: u32, fx: f64, fy: f64, cx: f64, cy: f64) -> SfmrCamera {
    SfmrCamera {
        model: "PINHOLE".into(),
        width,
        height,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: [
            ("focal_length_x".into(), fx),
            ("focal_length_y".into(), fy),
            ("principal_point_x".into(), cx),
            ("principal_point_y".into(), cy),
        ]
        .into_iter()
        .collect(),
    }
}

#[test]
fn test_round_trip() {
    let cameras = vec![make_pinhole_camera(
        1920, 1080, 1000.0, 1000.0, 960.0, 540.0,
    )];
    let image_names = vec![
        "frame_001.jpg".to_string(),
        "frame_002.jpg".to_string(),
        "frame_003.jpg".to_string(),
    ];
    let camera_indexes = vec![0u32, 0, 0];
    let quaternions_wxyz = vec![
        [1.0, 0.0, 0.0, 0.0],
        [0.9239, 0.0, 0.3827, 0.0],
        [
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
        ],
    ];
    let translations_xyz = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];

    // 3D points
    let positions_xyz = vec![[0.0, 0.0, 5.0], [1.0, 0.0, 6.0]];
    let colors_rgb = vec![[255u8, 0, 0], [0, 255, 0]];
    let reprojection_errors = vec![0.5, 0.6];

    // Tracks: point 0 seen by images 0,1; point 1 seen by images 1,2
    let track_point3d_indexes = vec![0u32, 0, 1, 1];
    let track_image_indexes = vec![0u32, 1, 1, 2];
    let track_feature_indexes = vec![0u32, 0, 1, 0];

    // Per-image keypoints: image 0 has 2 kps, image 1 has 2 kps, image 2 has 1 kp
    let keypoints_per_image = vec![
        vec![[100.0, 200.0], [300.0, 400.0]],
        vec![[110.0, 210.0], [310.0, 410.0]],
        vec![[120.0, 220.0]],
    ];

    let write_data = ColmapWriteData {
        cameras: &cameras,
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &positions_xyz,
        colors_rgb: &colors_rgb,
        reprojection_errors: &reprojection_errors,
        track_image_indexes: &track_image_indexes,
        track_feature_indexes: &track_feature_indexes,
        track_point3d_indexes: &track_point3d_indexes,
        keypoints_per_image: &keypoints_per_image,
        rigs: None,
        frames: None,
    };

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    write_colmap_binary(&dir, &write_data).unwrap();
    let recon = read_colmap_binary(&dir).unwrap();

    // Images are sorted by name, which is already sorted here
    assert_eq!(recon.image_names, image_names);
    assert_eq!(recon.cameras.len(), 1);
    assert_eq!(recon.cameras[0].model, "PINHOLE");
    assert_eq!(recon.cameras[0].width, 1920);
    assert_eq!(recon.cameras[0].height, 1080);
    assert!((recon.cameras[0].parameters["focal_length_x"] - 1000.0).abs() < 1e-10);

    assert_eq!(recon.camera_indexes, camera_indexes);
    assert_eq!(recon.quaternions_wxyz, quaternions_wxyz);
    assert_eq!(recon.translations_xyz, translations_xyz);

    assert_eq!(recon.positions_xyz, positions_xyz);
    assert_eq!(recon.colors_rgb, colors_rgb);
    assert!((recon.reprojection_errors[0] - 0.5).abs() < 1e-10);
    assert!((recon.reprojection_errors[1] - 0.6).abs() < 1e-10);

    // Verify tracks
    assert_eq!(recon.tracks.len(), 2);
    // Point 0 seen by images 0,1 at feature 0,0
    assert!(recon.tracks[0].contains(&(0, 0)));
    assert!(recon.tracks[0].contains(&(1, 0)));
    // Point 1 seen by images 1,2 at features 1,0
    assert!(recon.tracks[1].contains(&(1, 1)));
    assert!(recon.tracks[1].contains(&(2, 0)));

    // Verify keypoints
    assert_eq!(recon.keypoints_per_image.len(), 3);
    assert_eq!(recon.keypoints_per_image[0].len(), 2);
    assert!((recon.keypoints_per_image[0][0].x - 100.0).abs() < 1e-10);
    assert!((recon.keypoints_per_image[0][0].y - 200.0).abs() < 1e-10);
    // Image 0, feature 0 -> point 0
    assert_eq!(recon.keypoints_per_image[0][0].point3d_index, Some(0));
    // Image 0, feature 1 -> no point
    assert_eq!(recon.keypoints_per_image[0][1].point3d_index, None);
    // Image 1, feature 0 -> point 0
    assert_eq!(recon.keypoints_per_image[1][0].point3d_index, Some(0));
    // Image 1, feature 1 -> point 1
    assert_eq!(recon.keypoints_per_image[1][1].point3d_index, Some(1));
    // Image 2, feature 0 -> point 1
    assert_eq!(recon.keypoints_per_image[2][0].point3d_index, Some(1));
}

#[test]
fn images_are_read_in_the_image_name_order() {
    // Write images C, A, B, frames whose numbers outgrow their zero padding,
    // and check that read puts them in the image name order A, B, C, with
    // tracks remapped. Plain name order would leave them C, A, B.
    let cameras = vec![make_pinhole_camera(640, 480, 500.0, 500.0, 320.0, 240.0)];

    // Written in order C, A, B
    let image_names = vec![
        "f_10000.jpg".to_string(),
        "f_1018.jpg".to_string(),
        "f_9999.jpg".to_string(),
    ];
    let camera_indexes = vec![0u32, 0, 0];
    let quaternions_wxyz = vec![
        [1.0, 0.0, 0.0, 0.0], // C
        [0.9, 0.1, 0.0, 0.0], // A
        [0.8, 0.2, 0.0, 0.0], // B
    ];
    let translations_xyz = vec![
        [3.0, 0.0, 0.0], // C
        [1.0, 0.0, 0.0], // A
        [2.0, 0.0, 0.0], // B
    ];

    // Point 0 seen by image 0 (C) at feat 0, and image 1 (A) at feat 0
    let track_point3d_indexes = vec![0u32, 0];
    let track_image_indexes = vec![0u32, 1]; // C=0, A=1
    let track_feature_indexes = vec![0u32, 0];

    let positions_xyz = vec![[5.0, 5.0, 5.0]];
    let colors_rgb = vec![[128u8, 128, 128]];
    let reprojection_errors = vec![0.3];

    let keypoints_per_image = vec![vec![[10.0, 20.0]], vec![[30.0, 40.0]], vec![[50.0, 60.0]]];

    let write_data = ColmapWriteData {
        cameras: &cameras,
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &positions_xyz,
        colors_rgb: &colors_rgb,
        reprojection_errors: &reprojection_errors,
        track_image_indexes: &track_image_indexes,
        track_feature_indexes: &track_feature_indexes,
        track_point3d_indexes: &track_point3d_indexes,
        keypoints_per_image: &keypoints_per_image,
        rigs: None,
        frames: None,
    };

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    write_colmap_binary(&dir, &write_data).unwrap();
    let recon = read_colmap_binary(&dir).unwrap();

    // After sorting: A=0, B=1, C=2
    assert_eq!(
        recon.image_names,
        vec!["f_1018.jpg", "f_9999.jpg", "f_10000.jpg"]
    );

    // Verify poses are remapped: A had quat [0.9,...], B had [0.8,...], C had [1.0,...]
    assert_eq!(recon.quaternions_wxyz[0], [0.9, 0.1, 0.0, 0.0]); // A
    assert_eq!(recon.quaternions_wxyz[1], [0.8, 0.2, 0.0, 0.0]); // B
    assert_eq!(recon.quaternions_wxyz[2], [1.0, 0.0, 0.0, 0.0]); // C

    assert_eq!(recon.translations_xyz[0], [1.0, 0.0, 0.0]); // A
    assert_eq!(recon.translations_xyz[1], [2.0, 0.0, 0.0]); // B
    assert_eq!(recon.translations_xyz[2], [3.0, 0.0, 0.0]); // C

    // Verify keypoints are remapped
    assert!((recon.keypoints_per_image[0][0].x - 30.0).abs() < 1e-10); // A's kp
    assert!((recon.keypoints_per_image[1][0].x - 50.0).abs() < 1e-10); // B's kp
    assert!((recon.keypoints_per_image[2][0].x - 10.0).abs() < 1e-10); // C's kp

    // Track: point 0 was seen by C (write idx 0 -> sorted idx 2) and A (write idx 1 -> sorted idx 0)
    assert_eq!(recon.tracks.len(), 1);
    assert!(recon.tracks[0].contains(&(2, 0))); // C at feat 0
    assert!(recon.tracks[0].contains(&(0, 0))); // A at feat 0
}

#[test]
fn test_camera_model_round_trip() {
    let cameras = vec![
        SfmrCamera {
            model: "SIMPLE_PINHOLE".into(),
            width: 640,
            height: 480,
            per_image_adjustments: Vec::new(),
            rolling_shutter_scanlines: None,
            parameters: [
                ("focal_length".into(), 500.0),
                ("principal_point_x".into(), 320.0),
                ("principal_point_y".into(), 240.0),
            ]
            .into_iter()
            .collect(),
        },
        SfmrCamera {
            model: "PINHOLE".into(),
            width: 1920,
            height: 1080,
            per_image_adjustments: Vec::new(),
            rolling_shutter_scanlines: None,
            parameters: [
                ("focal_length_x".into(), 1000.0),
                ("focal_length_y".into(), 1001.0),
                ("principal_point_x".into(), 960.0),
                ("principal_point_y".into(), 540.0),
            ]
            .into_iter()
            .collect(),
        },
        SfmrCamera {
            model: "SIMPLE_RADIAL".into(),
            width: 800,
            height: 600,
            per_image_adjustments: Vec::new(),
            rolling_shutter_scanlines: None,
            parameters: [
                ("focal_length".into(), 600.0),
                ("principal_point_x".into(), 400.0),
                ("principal_point_y".into(), 300.0),
                ("radial_distortion_k1".into(), 0.01),
            ]
            .into_iter()
            .collect(),
        },
        SfmrCamera {
            model: "RADIAL".into(),
            width: 800,
            height: 600,
            per_image_adjustments: Vec::new(),
            rolling_shutter_scanlines: None,
            parameters: [
                ("focal_length".into(), 600.0),
                ("principal_point_x".into(), 400.0),
                ("principal_point_y".into(), 300.0),
                ("radial_distortion_k1".into(), 0.01),
                ("radial_distortion_k2".into(), -0.02),
            ]
            .into_iter()
            .collect(),
        },
        SfmrCamera {
            model: "OPENCV".into(),
            width: 1920,
            height: 1080,
            per_image_adjustments: Vec::new(),
            rolling_shutter_scanlines: None,
            parameters: [
                ("focal_length_x".into(), 1000.0),
                ("focal_length_y".into(), 1000.0),
                ("principal_point_x".into(), 960.0),
                ("principal_point_y".into(), 540.0),
                ("radial_distortion_k1".into(), 0.1),
                ("radial_distortion_k2".into(), -0.2),
                ("tangential_distortion_p1".into(), 0.001),
                ("tangential_distortion_p2".into(), -0.001),
            ]
            .into_iter()
            .collect(),
        },
        SfmrCamera {
            model: "FULL_OPENCV".into(),
            width: 3840,
            height: 2160,
            per_image_adjustments: Vec::new(),
            rolling_shutter_scanlines: None,
            parameters: [
                ("focal_length_x".into(), 2000.0),
                ("focal_length_y".into(), 2000.0),
                ("principal_point_x".into(), 1920.0),
                ("principal_point_y".into(), 1080.0),
                ("radial_distortion_k1".into(), 0.1),
                ("radial_distortion_k2".into(), -0.2),
                ("tangential_distortion_p1".into(), 0.001),
                ("tangential_distortion_p2".into(), -0.001),
                ("radial_distortion_k3".into(), 0.03),
                ("radial_distortion_k4".into(), -0.04),
                ("radial_distortion_k5".into(), 0.05),
                ("radial_distortion_k6".into(), -0.06),
            ]
            .into_iter()
            .collect(),
        },
        SfmrCamera {
            model: "OPENCV_FISHEYE".into(),
            width: 1280,
            height: 720,
            per_image_adjustments: Vec::new(),
            rolling_shutter_scanlines: None,
            parameters: [
                ("focal_length_x".into(), 500.0),
                ("focal_length_y".into(), 500.0),
                ("principal_point_x".into(), 640.0),
                ("principal_point_y".into(), 360.0),
                ("radial_distortion_k1".into(), 0.1),
                ("radial_distortion_k2".into(), -0.2),
                ("radial_distortion_k3".into(), 0.03),
                ("radial_distortion_k4".into(), -0.04),
            ]
            .into_iter()
            .collect(),
        },
    ];

    // Each camera assigned to one image with no keypoints
    let num_images = cameras.len();
    let image_names: Vec<String> = (0..num_images)
        .map(|i| format!("img_{:03}.jpg", i))
        .collect();
    let camera_indexes: Vec<u32> = (0..num_images as u32).collect();
    let quaternions_wxyz: Vec<[f64; 4]> = vec![[1.0, 0.0, 0.0, 0.0]; num_images];
    let translations_xyz: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0]; num_images];
    let keypoints_per_image: Vec<Vec<[f64; 2]>> = vec![vec![]; num_images];

    let write_data = ColmapWriteData {
        cameras: &cameras,
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &[],
        colors_rgb: &[],
        reprojection_errors: &[],
        track_image_indexes: &[],
        track_feature_indexes: &[],
        track_point3d_indexes: &[],
        keypoints_per_image: &keypoints_per_image,
        rigs: None,
        frames: None,
    };

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    write_colmap_binary(&dir, &write_data).unwrap();
    let recon = read_colmap_binary(&dir).unwrap();

    assert_eq!(recon.cameras.len(), cameras.len());
    for (orig, loaded) in cameras.iter().zip(recon.cameras.iter()) {
        assert_eq!(
            orig.model, loaded.model,
            "Model mismatch for {}",
            orig.model
        );
        assert_eq!(orig.width, loaded.width);
        assert_eq!(orig.height, loaded.height);
        for (key, &val) in &orig.parameters {
            let loaded_val = loaded.parameters[key];
            assert!(
                (val - loaded_val).abs() < 1e-10,
                "Param {} mismatch for {}: {} vs {}",
                key,
                orig.model,
                val,
                loaded_val
            );
        }
    }
}

#[test]
fn test_empty_reconstruction() {
    let cameras: Vec<SfmrCamera> = vec![];
    let image_names: Vec<String> = vec![];
    let camera_indexes: Vec<u32> = vec![];
    let quaternions_wxyz: Vec<[f64; 4]> = vec![];
    let translations_xyz: Vec<[f64; 3]> = vec![];
    let keypoints_per_image: Vec<Vec<[f64; 2]>> = vec![];

    let write_data = ColmapWriteData {
        cameras: &cameras,
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &[],
        colors_rgb: &[],
        reprojection_errors: &[],
        track_image_indexes: &[],
        track_feature_indexes: &[],
        track_point3d_indexes: &[],
        keypoints_per_image: &keypoints_per_image,
        rigs: None,
        frames: None,
    };

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    write_colmap_binary(&dir, &write_data).unwrap();
    let recon = read_colmap_binary(&dir).unwrap();

    assert_eq!(recon.cameras.len(), 0);
    assert_eq!(recon.image_names.len(), 0);
    assert_eq!(recon.positions_xyz.len(), 0);
    assert_eq!(recon.tracks.len(), 0);
    assert_eq!(recon.keypoints_per_image.len(), 0);
}

#[test]
fn test_rigs_frames_round_trip() {
    use types::{
        ColmapDataId, ColmapFrame, ColmapRig, ColmapRigSensor, ColmapSensor, ColmapSensorType,
    };

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    // Write a rig with a reference sensor (camera_id=1) and one non-ref sensor (camera_id=2).
    // COLMAP uses 1-based camera IDs.
    let rigs = vec![ColmapRig {
        rig_id: 1,
        ref_sensor: Some(ColmapSensor {
            sensor_type: ColmapSensorType::Camera,
            id: 1,
        }),
        non_ref_sensors: vec![ColmapRigSensor {
            sensor: ColmapSensor {
                sensor_type: ColmapSensorType::Camera,
                id: 2,
            },
            sensor_from_rig: Some((
                [0.9239, 0.0, 0.3827, 0.0], // ~45° rotation around Y
                [0.5, 0.0, 0.0],
            )),
        }],
    }];

    // Frame data_ids use 1-based COLMAP image IDs.
    // write_colmap_binary writes images sorted by name, so:
    //   image_id 1 -> "front/img_001.jpg" (sorted index 0)
    //   image_id 2 -> "front/img_002.jpg" (sorted index 1)
    //   image_id 3 -> "right/img_001.jpg" (sorted index 2)
    // But our writer writes in the order given, not sorted. The image names
    // below are already sorted, so image_id matches position + 1.
    let frames = vec![
        ColmapFrame {
            frame_id: 1,
            rig_id: 1,
            quaternion_wxyz: [1.0, 0.0, 0.0, 0.0],
            translation_xyz: [0.0, 0.0, 0.0],
            data_ids: vec![
                ColmapDataId {
                    sensor_type: ColmapSensorType::Camera,
                    sensor_id: 1,
                    data_id: 1, // image_id 1
                },
                ColmapDataId {
                    sensor_type: ColmapSensorType::Camera,
                    sensor_id: 2,
                    data_id: 2, // image_id 2
                },
            ],
        },
        ColmapFrame {
            frame_id: 2,
            rig_id: 1,
            quaternion_wxyz: [0.9239, 0.0, 0.3827, 0.0],
            translation_xyz: [1.0, 0.0, 0.0],
            data_ids: vec![ColmapDataId {
                sensor_type: ColmapSensorType::Camera,
                sensor_id: 1,
                data_id: 3, // image_id 3
            }],
        },
    ];

    // Also write minimal cameras/images/points3D for read_colmap_binary
    let cameras = vec![
        make_pinhole_camera(640, 480, 320.0, 320.0, 320.0, 240.0),
        make_pinhole_camera(640, 480, 320.0, 320.0, 320.0, 240.0),
    ];
    let image_names = vec![
        "front/img_001.jpg".to_string(),
        "right/img_001.jpg".to_string(),
        "front/img_002.jpg".to_string(),
    ];
    let camera_indexes = vec![0u32, 1, 0];
    let quaternions_wxyz = vec![
        [1.0, 0.0, 0.0, 0.0],
        [0.9239, 0.0, 0.3827, 0.0],
        [0.9239, 0.0, 0.3827, 0.0],
    ];
    let translations_xyz = vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let keypoints_per_image = vec![vec![], vec![], vec![]];

    let write_data = ColmapWriteData {
        cameras: &cameras,
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &[],
        colors_rgb: &[],
        reprojection_errors: &[],
        track_image_indexes: &[],
        track_feature_indexes: &[],
        track_point3d_indexes: &[],
        keypoints_per_image: &keypoints_per_image,
        rigs: Some(&rigs),
        frames: Some(&frames),
    };
    write_colmap_binary(&dir, &write_data).unwrap();

    // Read back and verify rig data
    let recon = read_colmap_binary(&dir).unwrap();

    // Verify rigs — sensor IDs should be remapped to 0-based camera indexes
    let read_rigs = recon.rigs.as_ref().unwrap();
    assert_eq!(read_rigs.len(), 1);
    assert_eq!(read_rigs[0].rig_id, 1);
    assert!(read_rigs[0].ref_sensor.is_some());
    assert_eq!(read_rigs[0].ref_sensor.as_ref().unwrap().id, 0); // camera_id 1 -> index 0
    assert_eq!(read_rigs[0].non_ref_sensors.len(), 1);
    let non_ref = &read_rigs[0].non_ref_sensors[0];
    assert_eq!(non_ref.sensor.id, 1); // camera_id 2 -> index 1
    let (quat, trans) = non_ref.sensor_from_rig.unwrap();
    assert!((quat[0] - 0.9239).abs() < 1e-10);
    assert!((quat[2] - 0.3827).abs() < 1e-10);
    assert!((trans[0] - 0.5).abs() < 1e-10);

    // Verify frames — data_id values should be remapped to 0-based sorted image indexes
    let read_frames = recon.frames.as_ref().unwrap();
    assert_eq!(read_frames.len(), 2);
    assert_eq!(read_frames[0].frame_id, 1);
    assert_eq!(read_frames[0].rig_id, 1);
    assert_eq!(read_frames[0].data_ids.len(), 2);
    // sensor_id remapped to 0-based camera index
    assert_eq!(read_frames[0].data_ids[0].sensor_id, 0); // camera_id 1 -> index 0
    assert_eq!(read_frames[0].data_ids[1].sensor_id, 1); // camera_id 2 -> index 1

    // data_id remapped to 0-based sorted image index.
    // Write order: ["front/img_001.jpg", "right/img_001.jpg", "front/img_002.jpg"]
    // Sorted order: ["front/img_001.jpg", "front/img_002.jpg", "right/img_001.jpg"]
    // So: image_id 1 -> sorted 0, image_id 2 -> sorted 2, image_id 3 -> sorted 1
    assert_eq!(read_frames[0].data_ids[0].data_id, 0); // image_id 1 -> sorted index 0
    assert_eq!(read_frames[0].data_ids[1].data_id, 2); // image_id 2 -> sorted index 2
    assert_eq!(read_frames[1].frame_id, 2);
    assert_eq!(read_frames[1].data_ids.len(), 1);
    assert_eq!(read_frames[1].data_ids[0].data_id, 1); // image_id 3 -> sorted index 1
}

#[test]
fn test_implicit_rigs_frames_round_trip() {
    // When ColmapWriteData has no explicit rigs/frames, write_colmap_binary
    // materializes the implicit values from the .sfmr spec: one trivial
    // single-sensor rig per camera, one frame per image. After a
    // write/read round-trip the reader's 0-based remap should yield those
    // exact values.
    let cameras = vec![
        make_pinhole_camera(640, 480, 320.0, 320.0, 320.0, 240.0),
        make_pinhole_camera(800, 600, 400.0, 400.0, 400.0, 300.0),
    ];
    // Names in sorted order so write order == reader's sorted order.
    let image_names = vec![
        "a.jpg".to_string(),
        "b.jpg".to_string(),
        "c.jpg".to_string(),
    ];
    let camera_indexes = vec![0u32, 1, 0];
    const FRAC_1_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    let quaternions_wxyz = vec![
        [1.0, 0.0, 0.0, 0.0],
        [0.9239, 0.0, 0.3827, 0.0],
        [FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0, 0.0],
    ];
    let translations_xyz = vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, 0.5, 0.25]];
    let keypoints_per_image = vec![vec![], vec![], vec![]];

    let write_data = ColmapWriteData {
        cameras: &cameras,
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &[],
        colors_rgb: &[],
        reprojection_errors: &[],
        track_image_indexes: &[],
        track_feature_indexes: &[],
        track_point3d_indexes: &[],
        keypoints_per_image: &keypoints_per_image,
        rigs: None,
        frames: None,
    };

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    write_colmap_binary(&dir, &write_data).unwrap();

    assert!(dir.join("rigs.bin").exists());
    assert!(dir.join("frames.bin").exists());

    let recon = read_colmap_binary(&dir).unwrap();
    let rigs = recon.rigs.as_ref().expect("rigs.bin should be written");
    let frames = recon.frames.as_ref().expect("frames.bin should be written");

    // One rig per camera, each a trivial single-sensor rig.
    assert_eq!(rigs.len(), cameras.len());
    for (i, rig) in rigs.iter().enumerate() {
        assert_eq!(rig.rig_id, i as u32);
        let ref_sensor = rig
            .ref_sensor
            .as_ref()
            .expect("implicit rig must have a ref sensor");
        // Reader remaps 1-based camera_id back to 0-based index.
        assert_eq!(ref_sensor.id, i as u32);
        assert!(rig.non_ref_sensors.is_empty());
    }

    // One frame per image, inheriting the image's pose and pointing at
    // the image through its camera's trivial rig.
    assert_eq!(frames.len(), image_names.len());
    for (j, frame) in frames.iter().enumerate() {
        assert_eq!(frame.frame_id, j as u32);
        assert_eq!(frame.rig_id, camera_indexes[j]);
        assert_eq!(frame.quaternion_wxyz, quaternions_wxyz[j]);
        assert_eq!(frame.translation_xyz, translations_xyz[j]);
        assert_eq!(frame.data_ids.len(), 1);
        let d = &frame.data_ids[0];
        assert_eq!(d.sensor_type, ColmapSensorType::Camera);
        // Reader remaps sensor_id to 0-based camera index, data_id to
        // 0-based sorted image index.
        assert_eq!(d.sensor_id, camera_indexes[j]);
        assert_eq!(d.data_id, j as u64);
    }
}

// ---------------------------------------------------------------------------
// SIMPLE_FISHEYE, FISHEYE and SIMPLE_RADIAL_FISHEYE each cross as themselves
//
// The first and the last are the same projection where `k1 = 0`, and neither is
// ever written or read as the other.
// ---------------------------------------------------------------------------

fn simple_fisheye_camera() -> SfmrCamera {
    SfmrCamera {
        model: "SIMPLE_FISHEYE".into(),
        width: 640,
        height: 480,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: [
            ("focal_length".into(), 130.12345678901234),
            ("principal_point_x".into(), 321.5),
            ("principal_point_y".into(), 239.1),
        ]
        .into_iter()
        .collect(),
    }
}

fn fisheye_camera() -> SfmrCamera {
    SfmrCamera {
        model: "FISHEYE".into(),
        parameters: [
            ("focal_length_x".into(), 130.12345678901234),
            ("focal_length_y".into(), 129.7),
            ("principal_point_x".into(), 321.5),
            ("principal_point_y".into(), 239.1),
        ]
        .into_iter()
        .collect(),
        ..simple_fisheye_camera()
    }
}

fn simple_radial_fisheye_camera(k: f64) -> SfmrCamera {
    SfmrCamera {
        model: "SIMPLE_RADIAL_FISHEYE".into(),
        width: 480,
        height: 480,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: [
            ("focal_length".into(), 130.0),
            ("principal_point_x".into(), 240.0),
            ("principal_point_y".into(), 240.0),
            ("radial_distortion_k1".into(), k),
        ]
        .into_iter()
        .collect(),
    }
}

/// Write cameras to a scratch COLMAP directory and read them back.
fn colmap_camera_round_trip(cameras: &[SfmrCamera]) -> Vec<SfmrCamera> {
    let n = cameras.len();
    let image_names: Vec<String> = (0..n).map(|i| format!("img_{i:03}.jpg")).collect();
    let camera_indexes: Vec<u32> = (0..n as u32).collect();
    let quaternions_wxyz: Vec<[f64; 4]> = vec![[1.0, 0.0, 0.0, 0.0]; n];
    let translations_xyz: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0]; n];
    let keypoints_per_image: Vec<Vec<[f64; 2]>> = vec![vec![]; n];
    let write_data = ColmapWriteData {
        cameras,
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &[],
        colors_rgb: &[],
        reprojection_errors: &[],
        track_image_indexes: &[],
        track_feature_indexes: &[],
        track_point3d_indexes: &[],
        keypoints_per_image: &keypoints_per_image,
        rigs: None,
        frames: None,
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    write_colmap_binary(&dir, &write_data).unwrap();
    let recon = read_colmap_binary(&dir).unwrap();
    recon.cameras
}

#[test]
fn simple_fisheye_is_colmap_model_14_with_its_own_three_parameters() {
    let cam = simple_fisheye_camera();
    assert_eq!(colmap_model_id(&cam.model).unwrap(), 14);
    assert_eq!(
        camera_params_to_array(&cam).unwrap(),
        vec![130.12345678901234, 321.5, 239.1]
    );
}

#[test]
fn fisheye_is_colmap_model_15_with_its_own_four_parameters() {
    let cam = fisheye_camera();
    assert_eq!(colmap_model_id(&cam.model).unwrap(), 15);
    assert_eq!(
        camera_params_to_array(&cam).unwrap(),
        vec![130.12345678901234, 129.7, 321.5, 239.1]
    );
}

/// Through a real write and read of `cameras.bin`, a `SIMPLE_FISHEYE`,
/// a `FISHEYE` and a `SIMPLE_RADIAL_FISHEYE` camera keep their model and exact
/// parameters, the last with `k1 = 0` too.
#[test]
fn fisheye_cameras_of_no_or_one_coefficient_read_back_as_written() {
    let cameras = vec![
        simple_fisheye_camera(),
        simple_radial_fisheye_camera(0.0),
        simple_radial_fisheye_camera(-0.017),
        fisheye_camera(),
    ];
    let loaded = colmap_camera_round_trip(&cameras);
    assert_eq!(loaded.len(), 4);
    for (loaded, written) in loaded.iter().zip(&cameras) {
        assert_eq!(loaded.model, written.model);
        assert_eq!(
            (loaded.width, loaded.height),
            (written.width, written.height)
        );
        assert_eq!(loaded.parameters, written.parameters);
    }
}

// ---------------------------------------------------------------------------
// EQUIRECTANGULAR: COLMAP's w and h are the camera's own image size
// ---------------------------------------------------------------------------

fn equirectangular_camera(width: u32, height: u32) -> SfmrCamera {
    SfmrCamera {
        model: "EQUIRECTANGULAR".into(),
        width,
        height,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: BTreeMap::new(),
    }
}

#[test]
fn equirectangular_is_colmap_model_17_with_its_image_size_as_parameters() {
    let cam = equirectangular_camera(2001, 1000);
    assert_eq!(colmap_model_id(&cam.model).unwrap(), 17);
    assert_eq!(camera_params_to_array(&cam).unwrap(), vec![2001.0, 1000.0]);

    let mut wrong = cam;
    wrong.parameters.insert("focal_length_x".into(), 318.3);
    match camera_params_to_array(&wrong) {
        Err(ColmapIoError::InvalidData(message)) => assert_eq!(
            message,
            "Camera model EQUIRECTANGULAR has no parameters, but 'focal_length_x' was given"
        ),
        other => panic!("{other:?}"),
    }
}

#[test]
fn equirectangular_cameras_read_back_as_written() {
    let cameras = vec![
        equirectangular_camera(2000, 1000),
        simple_fisheye_camera(),
        equirectangular_camera(3841, 1921),
    ];
    let loaded = colmap_camera_round_trip(&cameras);
    assert_eq!(loaded.len(), 3);
    for (loaded, written) in loaded.iter().zip(&cameras) {
        assert_eq!(loaded.model, written.model);
        assert_eq!(
            (loaded.width, loaded.height),
            (written.width, written.height)
        );
        assert_eq!(loaded.parameters, written.parameters);
    }
}

/// COLMAP takes a panorama whose `w` and `h` are not the image size, and a
/// camera here cannot hold one, so reading it names the camera and the values.
/// The rounding COLMAP leaves on a rescaled camera reads.
#[test]
fn an_equirectangular_camera_that_is_not_its_image_size_is_refused() {
    use super::types::camera_params_from_array;
    let read = |w: f64, h: f64| camera_params_from_array("EQUIRECTANGULAR", 2000, 1000, &[w, h]);
    assert_eq!(read(2000.0, 1000.0).unwrap(), BTreeMap::new());
    assert_eq!(
        read(2000.0 - 2e-13, 1000.0 + 1e-13).unwrap(),
        BTreeMap::new()
    );
    for (w, h) in [
        (4000.0, 1000.0),
        (2000.0, 999.5),
        (2000.02, 1000.0),
        (f64::NAN, 1000.0),
        (2000.0, f64::INFINITY),
    ] {
        assert!(read(w, h).is_err(), "{w} {h}");
    }

    // Through a file: `cameras.bin` holds one camera, whose two parameters are
    // its last 16 bytes.
    let tmp = tempfile::tempdir().unwrap();
    let write_data = ColmapWriteData {
        cameras: &[equirectangular_camera(2000, 1000)],
        image_names: &["a.jpg".to_string()],
        camera_indexes: &[0],
        quaternions_wxyz: &[[1.0, 0.0, 0.0, 0.0]],
        translations_xyz: &[[0.0; 3]],
        positions_xyz: &[],
        colors_rgb: &[],
        reprojection_errors: &[],
        track_image_indexes: &[],
        track_feature_indexes: &[],
        track_point3d_indexes: &[],
        keypoints_per_image: &[vec![]],
        rigs: None,
        frames: None,
    };
    write_colmap_binary(tmp.path(), &write_data).unwrap();
    let path = tmp.path().join("cameras.bin");
    let mut bytes = std::fs::read(&path).unwrap();
    let at = bytes.len() - 16;
    assert_eq!(bytes[at..at + 8], 2000.0f64.to_le_bytes());
    bytes[at..at + 8].copy_from_slice(&4000.0f64.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
    match read_colmap_binary(tmp.path()) {
        Err(ColmapIoError::InvalidData(message)) => assert_eq!(
            message,
            "camera 1: an EQUIRECTANGULAR camera has w = 4000, h = 1000 on a 2000x1000 image; \
             sfmtool reads only a panorama that covers its whole image, whose w and h are the \
             image width and height"
        ),
        other => panic!("{:?}", other.map(|r| r.cameras)),
    }
}

/// A camera whose focal length is not positive, or that holds NaN, is refused
/// with its COLMAP camera ID, since no `.sfmr` file holds one.
#[test]
fn a_camera_with_a_bad_focal_length_is_refused_naming_its_id() {
    let tmp = tempfile::tempdir().unwrap();
    for (fy, cx, refusal) in [
        (
            -97.0,
            320.0,
            "'focal_length_y' for camera model 'PINHOLE': -97 is not positive and finite",
        ),
        (
            0.0,
            320.0,
            "'focal_length_y' for camera model 'PINHOLE': 0 is not positive and finite",
        ),
        (
            97.0,
            f64::NAN,
            "'principal_point_x' for camera model 'PINHOLE': NaN is not finite",
        ),
    ] {
        let mut bytes = Vec::new();
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(1i32.to_le_bytes());
        bytes.extend(640u64.to_le_bytes());
        bytes.extend(480u64.to_le_bytes());
        for value in [500.0, fy, cx, 240.0] {
            bytes.extend(value.to_le_bytes());
        }
        std::fs::write(tmp.path().join("cameras.bin"), bytes).unwrap();
        match read_colmap_binary(tmp.path()) {
            Err(ColmapIoError::InvalidData(message)) => {
                assert_eq!(message, format!("camera 9: invalid parameter {refusal}"))
            }
            other => panic!("{:?}", other.map(|r| r.cameras)),
        }
    }
}

// ---------------------------------------------------------------------------
// Camera model IDs that are not read
// ---------------------------------------------------------------------------

/// The error of reading a `cameras.bin` whose second camera, camera 9, has the
/// model ID `model_id`. The file ends at that camera's size, since the reader
/// cannot know how many parameters follow.
fn error_reading_model_id(model_id: i32) -> String {
    let mut bytes = Vec::new();
    bytes.extend(2u64.to_le_bytes());
    for (camera_id, model_id) in [(4u32, 0), (9, model_id)] {
        bytes.extend(camera_id.to_le_bytes());
        bytes.extend(model_id.to_le_bytes());
        bytes.extend(640u64.to_le_bytes());
        bytes.extend(480u64.to_le_bytes());
        if camera_id == 4 {
            for value in [500.0f64, 320.0, 240.0] {
                bytes.extend(value.to_le_bytes());
            }
        }
    }
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("cameras.bin"), bytes).unwrap();
    match read_colmap_binary(tmp.path()) {
        Err(error) => error.to_string(),
        Ok(recon) => panic!("read {:?}", recon.cameras),
    }
}

#[test]
fn a_colmap_model_that_is_not_translated_is_refused_by_name() {
    for (id, name) in [
        (7, "FOV"),
        (12, "SIMPLE_DIVISION"),
        (13, "DIVISION"),
        (16, "EUCM"),
    ] {
        assert_eq!(
            error_reading_model_id(id),
            format!(
                "camera 9: sfmtool does not read COLMAP's camera model {name} (ID {id}); the \
                 models it reads are SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV, \
                 OPENCV_FISHEYE, FULL_OPENCV, SIMPLE_RADIAL_FISHEYE, RADIAL_FISHEYE, \
                 THIN_PRISM_FISHEYE, RAD_TAN_THIN_PRISM_FISHEYE, SIMPLE_FISHEYE, FISHEYE, \
                 EQUIRECTANGULAR"
            )
        );
    }
}

#[test]
fn a_model_id_colmap_does_not_define_is_refused_as_unknown() {
    for id in [-1, 18, i32::MAX] {
        assert_eq!(
            error_reading_model_id(id),
            format!("camera 9: unknown COLMAP camera model ID {id}")
        );
    }
}

// ---------------------------------------------------------------------------
// SFMTOOL_FISHEYE: no COLMAP model
//
// The spline fisheye has no COLMAP model that parameterizes it, so there is no
// export mapping at all: every write path must reject it with
// `UnknownModelName` rather than silently approximating.
// ---------------------------------------------------------------------------

fn sfmtool_fisheye_camera() -> SfmrCamera {
    SfmrCamera {
        model: "SFMTOOL_FISHEYE".into(),
        width: 480,
        height: 480,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: [
            ("focal_length".into(), 130.0),
            ("principal_point_x".into(), 240.0),
            ("principal_point_y".into(), 240.0),
            ("bspline_theta_max".into(), 2.0),
            ("bspline_coeff_count".into(), 4.0),
            ("bspline_c0".into(), -0.001),
            ("bspline_c1".into(), -0.01),
            ("bspline_c2".into(), -0.03),
            ("bspline_c3".into(), -0.09),
        ]
        .into_iter()
        .collect(),
    }
}

#[test]
fn sfmtool_fisheye_has_no_colmap_export() {
    let cam = sfmtool_fisheye_camera();
    assert!(matches!(
        colmap_model_id(&cam.model),
        Err(ColmapIoError::UnknownModelName(ref name)) if name == "SFMTOOL_FISHEYE"
    ));
    assert!(matches!(
        camera_params_to_array(&cam),
        Err(ColmapIoError::UnknownModelName(ref name)) if name == "SFMTOOL_FISHEYE"
    ));
}

#[test]
fn sfmtool_fisheye_fails_the_binary_write_path() {
    // The whole-reconstruction writer surfaces the same error before it
    // creates the output directory, so an export cannot partially succeed and
    // leave a broken cameras.bin behind.
    let cam = sfmtool_fisheye_camera();
    let image_names = vec!["img_000.jpg".to_string()];
    let camera_indexes = vec![0u32];
    let quaternions_wxyz = vec![[1.0, 0.0, 0.0, 0.0]];
    let translations_xyz = vec![[0.0, 0.0, 0.0]];
    let keypoints_per_image: Vec<Vec<[f64; 2]>> = vec![vec![]];
    let write_data = ColmapWriteData {
        cameras: std::slice::from_ref(&cam),
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &[],
        colors_rgb: &[],
        reprojection_errors: &[],
        track_image_indexes: &[],
        track_feature_indexes: &[],
        track_point3d_indexes: &[],
        keypoints_per_image: &keypoints_per_image,
        rigs: None,
        frames: None,
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("out");
    let err = write_colmap_binary(&dir, &write_data).unwrap_err();
    assert!(
        matches!(err, ColmapIoError::UnknownModelName(ref name) if name == "SFMTOOL_FISHEYE"),
        "unexpected error: {err:?}"
    );
    assert!(!dir.exists());
}

// ---------------------------------------------------------------------------
// SFMTOOL_PINHOLE: no COLMAP model either
//
// The spline pinhole shares the fisheye's position: no COLMAP model
// parameterizes a B-spline radial correction, so both export paths reject it
// by name rather than approximating it with a polynomial.
// ---------------------------------------------------------------------------

fn sfmtool_pinhole_camera() -> SfmrCamera {
    SfmrCamera {
        model: "SFMTOOL_PINHOLE".into(),
        width: 1920,
        height: 1080,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: [
            ("focal_length".into(), 1210.4),
            ("principal_point_x".into(), 960.0),
            ("principal_point_y".into(), 540.0),
            ("bspline_rho_max".into(), 0.9),
            ("bspline_coeff_count".into(), 2.0),
            ("bspline_c0".into(), 0.0031),
            ("bspline_c1".into(), 0.0118),
        ]
        .into_iter()
        .collect(),
    }
}

#[test]
fn sfmtool_pinhole_has_no_colmap_export() {
    let cam = sfmtool_pinhole_camera();
    assert!(matches!(
        colmap_model_id(&cam.model),
        Err(ColmapIoError::UnknownModelName(ref name)) if name == "SFMTOOL_PINHOLE"
    ));
    assert!(matches!(
        camera_params_to_array(&cam),
        Err(ColmapIoError::UnknownModelName(ref name)) if name == "SFMTOOL_PINHOLE"
    ));
}

#[test]
fn sfmtool_pinhole_fails_the_binary_write_path() {
    let cam = sfmtool_pinhole_camera();
    let image_names = vec!["img_000.jpg".to_string()];
    let camera_indexes = vec![0u32];
    let quaternions_wxyz = vec![[1.0, 0.0, 0.0, 0.0]];
    let translations_xyz = vec![[0.0, 0.0, 0.0]];
    let keypoints_per_image: Vec<Vec<[f64; 2]>> = vec![vec![]];
    let write_data = ColmapWriteData {
        cameras: std::slice::from_ref(&cam),
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &[],
        colors_rgb: &[],
        reprojection_errors: &[],
        track_image_indexes: &[],
        track_feature_indexes: &[],
        track_point3d_indexes: &[],
        keypoints_per_image: &keypoints_per_image,
        rigs: None,
        frames: None,
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("out");
    let err = write_colmap_binary(&dir, &write_data).unwrap_err();
    assert!(
        matches!(err, ColmapIoError::UnknownModelName(ref name) if name == "SFMTOOL_PINHOLE"),
        "unexpected error: {err:?}"
    );
    assert!(!dir.exists());
}

#[test]
fn a_camera_missing_a_parameter_is_refused_before_writing() {
    let mut cam = make_pinhole_camera(640, 480, 500.0, 500.0, 320.0, 240.0);
    cam.parameters.remove("principal_point_y");
    let image_names = vec!["img_000.jpg".to_string()];
    let camera_indexes = vec![0u32];
    let quaternions_wxyz = vec![[1.0, 0.0, 0.0, 0.0]];
    let translations_xyz = vec![[0.0, 0.0, 0.0]];
    let keypoints_per_image: Vec<Vec<[f64; 2]>> = vec![vec![]];
    let write_data = ColmapWriteData {
        cameras: std::slice::from_ref(&cam),
        image_names: &image_names,
        camera_indexes: &camera_indexes,
        quaternions_wxyz: &quaternions_wxyz,
        translations_xyz: &translations_xyz,
        positions_xyz: &[],
        colors_rgb: &[],
        reprojection_errors: &[],
        track_image_indexes: &[],
        track_feature_indexes: &[],
        track_point3d_indexes: &[],
        keypoints_per_image: &keypoints_per_image,
        rigs: None,
        frames: None,
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("out");
    let err = write_colmap_binary(&dir, &write_data).unwrap_err();
    assert_eq!(
        err.to_string(),
        ColmapIoError::InvalidData(
            "Camera model PINHOLE missing parameter 'principal_point_y'".into()
        )
        .to_string()
    );
    assert!(!dir.exists());
}

#[test]
fn an_out_of_range_camera_or_track_index_is_refused_before_writing() {
    let cameras = vec![make_pinhole_camera(640, 480, 500.0, 500.0, 320.0, 240.0)];
    let image_names = vec!["a.jpg".to_string(), "b.jpg".to_string()];
    let quaternions_wxyz = vec![[1.0, 0.0, 0.0, 0.0]; 2];
    let translations_xyz = vec![[0.0, 0.0, 0.0]; 2];
    // Image 0 has one keypoint and image 1 has two.
    let keypoints_per_image: Vec<Vec<[f64; 2]>> =
        vec![vec![[1.0, 2.0]], vec![[3.0, 4.0], [5.0, 6.0]]];
    let positions_xyz = vec![[0.0, 0.0, 1.0]];
    let colors_rgb = vec![[0u8, 0, 0]];
    let reprojection_errors = vec![0.0];

    // (camera_indexes, track_image_indexes, track_feature_indexes,
    // track_point3d_indexes, message); an empty message is a valid call.
    type Case<'a> = (&'a [u32], &'a [u32], &'a [u32], &'a [u32], &'a str);
    let cases: [Case; 6] = [
        (&[0, 0], &[0, 1], &[0, 1], &[0, 0], ""),
        (
            &[0, 1],
            &[0, 1],
            &[0, 1],
            &[0, 0],
            "camera_indexes[1] is 1, out of range for 1 cameras",
        ),
        (
            &[0, 0],
            &[0, 2],
            &[0, 1],
            &[0, 0],
            "track_image_indexes[1] is 2, out of range for 2 images",
        ),
        (
            &[0, 0],
            &[0, 1],
            &[0, 1],
            &[0, 1],
            "track_point3d_indexes[1] is 1, out of range for 1 points",
        ),
        (
            &[0, 0],
            &[0, 1],
            &[0, 2],
            &[0, 0],
            "track_feature_indexes[1] is 2, out of range for 2 keypoints in image 1",
        ),
        // Feature index 1 is in range for image 1 but not for image 0.
        (
            &[0, 0],
            &[0, 1],
            &[1, 1],
            &[0, 0],
            "track_feature_indexes[0] is 1, out of range for 1 keypoints in image 0",
        ),
    ];
    let tmp = tempfile::tempdir().unwrap();
    for (
        i,
        (
            camera_indexes,
            track_image_indexes,
            track_feature_indexes,
            track_point3d_indexes,
            message,
        ),
    ) in cases.into_iter().enumerate()
    {
        let write_data = ColmapWriteData {
            cameras: &cameras,
            image_names: &image_names,
            camera_indexes,
            quaternions_wxyz: &quaternions_wxyz,
            translations_xyz: &translations_xyz,
            positions_xyz: &positions_xyz,
            colors_rgb: &colors_rgb,
            reprojection_errors: &reprojection_errors,
            track_image_indexes,
            track_feature_indexes,
            track_point3d_indexes,
            keypoints_per_image: &keypoints_per_image,
            rigs: None,
            frames: None,
        };
        let dir = tmp.path().join(i.to_string());
        let result = write_colmap_binary(&dir, &write_data);
        if message.is_empty() {
            result.unwrap();
        } else {
            let err = result.unwrap_err();
            assert_eq!(
                err.to_string(),
                ColmapIoError::InvalidData(message.into()).to_string()
            );
            assert!(!dir.exists(), "{message}");
        }
    }
}
