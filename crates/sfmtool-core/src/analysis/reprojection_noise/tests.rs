// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The measured reprojection noise: a known noise level recovered from both
//! observation sources, per camera, with points at infinity left out.

use nalgebra::Point3;
use ndarray::{Array2, Array3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;
use tempfile::TempDir;

use crate::camera::{CameraIntrinsics, CameraModel};
use crate::progress::Progress;
use crate::{ObservationSource, SfmrReconstruction};

/// The demo reconstruction with a second camera (the odd images use it) and an
/// inline keypoint per observation: its point's projection plus Gaussian noise
/// of `sigma_px[camera]` per axis.
///
/// The result is `sift_files` with the inline column, which every reader takes
/// in preference to the `.sift` files; [`as_embedded`] and [`as_sift_only`]
/// state the same pixels in the other two ways.
pub(crate) fn noisy_demo(num_points: usize, sigma_px: [f64; 2], seed: u64) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(num_points);
    let second = recon.image_set.cameras[0].clone();
    recon.image_set.cameras.push(second);
    for (i, image) in recon.image_set.images.iter_mut().enumerate() {
        image.camera_index = (i % 2) as u32;
    }
    observe(&mut recon, sigma_px, seed);
    recon
}

/// Replace `recon`'s inline keypoints with each observation's projection of
/// its point as stored (a direction through the rotation alone for a point at
/// infinity) plus Gaussian noise of `sigma_px[camera]` per axis. `recon` must
/// be `sift_files`, and every point in front of the cameras observing it.
pub(crate) fn observe(recon: &mut SfmrReconstruction, sigma_px: [f64; 2], seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let tracks = &recon.point_set.tracks;
    let mut keypoints = Array2::<f32>::zeros((tracks.len(), 2));
    for (row, obs) in tracks.iter().enumerate() {
        let image = &recon.image_set.images[obs.image_index as usize];
        let camera = &recon.image_set.cameras[image.camera_index as usize];
        let point = &recon.point_set.points[obs.point_index as usize];
        let p_cam = if point.is_at_infinity() {
            image.quaternion_wxyz * point.position.coords
        } else {
            image.quaternion_wxyz * point.position.coords + image.translation_xyz
        };
        let (u, v) = camera
            .ray_to_pixel([p_cam.x, p_cam.y, p_cam.z])
            .expect("the point is in front of its cameras");
        let s = sigma_px[(image.camera_index as usize).min(1)];
        let du: f64 = rng.sample(StandardNormal);
        let dv: f64 = rng.sample(StandardNormal);
        keypoints[[row, 0]] = (u + s * du) as f32;
        keypoints[[row, 1]] = (v + s * dv) as f32;
    }
    recon.point_set.keypoints_xy = Some(keypoints);
}

/// `recon` as an `embedded_patches` reconstruction with the same pixels.
pub(crate) fn as_embedded(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let mut out = recon.clone();
    let keypoints = recon.keypoints_xy().expect("inline pixels").clone();
    out.point_set.keypoints_xy = Some(keypoints);
    out.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[7u8; 16]; recon.image_count()],
    };
    out.rebuild_derived_fields();
    out
}

/// `recon` with no inline column and its pixels in a `.sift` file per image
/// under `dir`, at the feature indexes its observations name.
pub(crate) fn as_sift_only(recon: &SfmrReconstruction, dir: &TempDir) -> SfmrReconstruction {
    let mut out = recon.clone();
    out.workspace_dir = dir.path().to_path_buf();
    out.metadata.workspace.contents.feature_prefix_dir = "features".into();
    let keypoints = recon.keypoints_xy().expect("inline pixels").clone();
    let features = recon.feature_indexes().expect("sift_files").to_vec();
    for image in 0..out.image_count() {
        let count = out.point_set.max_track_feature_index[image] as usize + 1;
        let mut positions = Array2::<f32>::zeros((count, 2));
        for (row, obs) in out.point_set.tracks.iter().enumerate() {
            if obs.image_index as usize == image {
                positions[[features[row] as usize, 0]] = keypoints[[row, 0]];
                positions[[features[row] as usize, 1]] = keypoints[[row, 1]];
            }
        }
        let data = sfmtool_sift_format::SiftData {
            feature_tool_metadata: sfmtool_sift_format::FeatureToolMetadata {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({"image_to_gray": {"formula": "G"}}),
            },
            metadata: sfmtool_sift_format::SiftMetadata {
                version: sfmtool_sift_format::SIFT_FORMAT_VERSION,
                image_name: out.image_set.images[image].name.clone(),
                image_file_xxh128: "0".repeat(32),
                image_file_size: 1,
                image_width: out.image_set.cameras[0].width,
                image_height: out.image_set.cameras[0].height,
                feature_count: count as u32,
                sharpness: 0.0,
                gradient_structure_tensor_xx_yy_xy: [0.0; 3],
            },
            content_hash: sfmtool_sift_format::SiftContentHash::default(),
            positions_xy: positions,
            // A scale of its own for each feature, for a patch sized from it.
            affine_shapes: Array3::from_shape_fn((count, 2, 2), |(feature, r, c)| {
                if r == c {
                    2.0 + feature as f32
                } else {
                    0.0
                }
            }),
            descriptors: Array2::<u8>::zeros((count, 128)),
            thumbnail_y_x_rgb: Array3::<u8>::zeros((128, 128, 3)),
        };
        let path = out.sift_path_for_image(image).unwrap();
        std::fs::create_dir_all(path.parent().expect("a feature directory")).unwrap();
        sfmtool_sift_format::write_sift(&path, &data, 3, &crate::progress::Progress::none())
            .unwrap();
    }
    out.record_sift_content_hashes();
    out.point_set.keypoints_xy = None;
    out
}

#[test]
fn recovers_a_known_noise_level() {
    let recon = noisy_demo(3000, [0.4, 0.4], 1);
    let noise = recon.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(noise.observation_count, 6000);
    let sigma = noise.sigma_px.unwrap();
    // 12,000 residual components: the RMS is within about 1% of 0.4.
    assert!((sigma - 0.4).abs() < 0.015, "sigma {sigma}");
    assert_eq!(
        recon.reprojection_noise_px(&Progress::none()).unwrap(),
        Some(sigma)
    );
}

#[test]
fn measures_each_camera_separately() {
    let recon = noisy_demo(3000, [0.3, 0.9], 2);
    let noise = recon.reprojection_noise(&Progress::none()).unwrap();
    let [n0, n1] = [
        noise.per_camera_observation_count[0],
        noise.per_camera_observation_count[1],
    ];
    assert_eq!(n0 + n1, noise.observation_count);
    let s0 = noise.per_camera_sigma_px[0].unwrap();
    let s1 = noise.per_camera_sigma_px[1].unwrap();
    assert!((s0 - 0.3).abs() < 0.015, "camera 0: {s0}");
    assert!((s1 - 0.9).abs() < 0.04, "camera 1: {s1}");
    // The overall value pools the squared residuals of both.
    let pooled = ((n0 as f64 * s0 * s0 + n1 as f64 * s1 * s1) / (n0 + n1) as f64).sqrt();
    assert!((noise.sigma_px.unwrap() - pooled).abs() < 1e-12);
}

#[test]
fn every_observation_source_gives_the_same_value() {
    let recon = noisy_demo(200, [0.5, 0.5], 3);
    let inline = recon.reprojection_noise(&Progress::none()).unwrap();
    let embedded_recon = as_embedded(&recon);
    assert_eq!(embedded_recon.feature_source(), "embedded_patches");
    let embedded = embedded_recon
        .reprojection_noise(&Progress::none())
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let sift_only = as_sift_only(&recon, &dir);
    assert!(sift_only.keypoints_xy().is_none());
    let from_sift = sift_only.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(inline, embedded);
    assert_eq!(inline, from_sift);
}

#[test]
fn a_sift_only_reconstruction_without_its_files_is_an_error() {
    let recon = noisy_demo(20, [0.5, 0.5], 4);
    let dir = tempfile::tempdir().unwrap();
    let mut sift_only = as_sift_only(&recon, &dir);
    sift_only.workspace_dir = dir.path().join("elsewhere");
    assert!(sift_only.reprojection_noise(&Progress::none()).is_err());
}

#[test]
fn points_at_infinity_are_left_out() {
    let recon = noisy_demo(400, [0.5, 0.5], 5);
    let before = recon.reprojection_noise(&Progress::none()).unwrap();

    // Demote every third point to a bearing whose observations are far off:
    // the measure then counts only the remaining finite points' observations,
    // with their residuals unchanged.
    let mut demoted = recon.clone();
    let mut kept_sq = 0.0;
    let mut kept = 0usize;
    for (p, point) in demoted.point_set.points.iter_mut().enumerate() {
        if p % 3 == 0 {
            point.position = Point3::new(0.0, 0.0, 1.0);
            point.w = 0.0;
        }
    }
    demoted.rebuild_derived_fields();
    let keypoints = recon.keypoints_xy().unwrap();
    for (row, obs) in recon.point_set.tracks.iter().enumerate() {
        if obs.point_index % 3 == 0 {
            continue;
        }
        let image = &recon.image_set.images[obs.image_index as usize];
        let camera = &recon.image_set.cameras[image.camera_index as usize];
        let p = &recon.point_set.points[obs.point_index as usize].position;
        let p_cam = image.quaternion_wxyz * p.coords + image.translation_xyz;
        let (u, v) = camera.ray_to_pixel([p_cam.x, p_cam.y, p_cam.z]).unwrap();
        let du = u - keypoints[[row, 0]] as f64;
        let dv = v - keypoints[[row, 1]] as f64;
        kept_sq += du * du + dv * dv;
        kept += 1;
    }
    let after = demoted.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(after.observation_count, kept);
    assert!(after.observation_count < before.observation_count);
    let expected = (kept_sq / (2 * kept) as f64).sqrt();
    assert!((after.sigma_px.unwrap() - expected).abs() < 1e-12);
}

#[test]
fn no_finite_point_gives_none() {
    let mut recon = noisy_demo(10, [0.5, 0.5], 6);
    for point in &mut recon.point_set.points {
        point.position = Point3::new(1.0, 0.0, 0.0);
        point.w = 0.0;
    }
    recon.rebuild_derived_fields();
    let noise = recon.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(noise.sigma_px, None);
    assert_eq!(noise.observation_count, 0);
    assert_eq!(noise.per_camera_sigma_px, vec![None, None]);
    assert_eq!(noise.per_camera_observation_count, vec![0, 0]);

    let empty = SfmrReconstruction::demo(0);
    assert_eq!(
        empty.reprojection_noise_px(&Progress::none()).unwrap(),
        None
    );
}

#[test]
fn a_non_finite_pixel_is_left_out() {
    let mut recon = noisy_demo(50, [0.5, 0.5], 7);
    let before = recon.reprojection_noise(&Progress::none()).unwrap();
    if let Some(k) = recon.point_set.keypoints_xy.as_mut() {
        k[[0, 0]] = f32::NAN;
    }
    let after = recon.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(after.observation_count, before.observation_count - 1);
}

/// Set the inline keypoint of observation `row`.
fn set_keypoint(recon: &mut SfmrReconstruction, row: usize, xy: [f32; 2]) {
    if let Some(k) = recon.point_set.keypoints_xy.as_mut() {
        k[[row, 0]] = xy[0];
        k[[row, 1]] = xy[1];
    }
}

#[test]
fn a_gross_outlier_is_left_out_of_the_rms() {
    let clean = noisy_demo(1000, [0.5, 0.5], 8);
    let before = clean.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(before.outlier_count, 0);
    assert_eq!(before.observation_count, 2000);

    // One mismatched keypoint 40 px off its projection (80 robust spreads):
    // the plain RMS would rise to about 0.97 px. It is counted as an outlier
    // and the rest give the noise level.
    let mut planted = clean.clone();
    let k = clean.keypoints_xy().unwrap();
    set_keypoint(&mut planted, 7, [k[[7, 0]] + 40.0, k[[7, 1]]]);
    let after = planted.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(after.outlier_count, 1);
    assert_eq!(after.observation_count, 1999);
    let sigma = after.sigma_px.unwrap();
    assert!((sigma - 0.5).abs() < 0.03, "sigma {sigma}");
    assert!((sigma - before.sigma_px.unwrap()).abs() < 0.01);

    // The case that made σ 7e7 px: two keypoints set to 1e9.
    let mut huge = clean.clone();
    set_keypoint(&mut huge, 3, [1.0e9, 1.0e9]);
    set_keypoint(&mut huge, 1500, [1.0e9, 1.0e9]);
    let huge_noise = huge.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(huge_noise.outlier_count, 2);
    assert_eq!(huge_noise.observation_count, 1998);
    assert!((huge_noise.sigma_px.unwrap() - 0.5).abs() < 0.03);
}

#[test]
fn the_gate_reads_each_cameras_own_spread() {
    // Camera 1 is three times as noisy as camera 0. Gated at a spread pooled
    // over both, camera 1's own tail would be cut; gated per camera, neither
    // loses an observation and both are recovered.
    let recon = noisy_demo(3000, [0.3, 0.9], 9);
    let noise = recon.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(noise.outlier_count, 0);
    let s1 = noise.per_camera_sigma_px[1].unwrap();
    assert!((s1 - 0.9).abs() < 0.04, "camera 1: {s1}");
}

#[test]
fn an_observation_the_ray_construction_declines_is_left_out() {
    // A fisheye whose distortion folds at θ_d = 0.770 (radius 385 px): a pixel
    // past it un-projects to a ray that projects elsewhere, so observed_ray
    // declines it and the point-or-bearing test gives it no ray. The measure
    // leaves it out too, rather than counting it as an outlier.
    let mut recon = SfmrReconstruction::demo(200);
    recon.image_set.cameras[0] = CameraIntrinsics {
        model: CameraModel::OpenCVFisheye {
            focal_length_x: 500.0,
            focal_length_y: 500.0,
            principal_point_x: 960.0,
            principal_point_y: 540.0,
            radial_distortion_k1: -0.25,
            radial_distortion_k2: 0.0,
            radial_distortion_k3: 0.0,
            radial_distortion_k4: 0.0,
        },
        width: 1920,
        height: 1080,
        rolling_shutter: None,
    };
    observe(&mut recon, [0.5, 0.5], 10);
    let before = recon.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(before.observation_count, 400);

    set_keypoint(&mut recon, 11, [960.0 + 500.0 * 0.85, 540.0]);
    let after = recon.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(after.observation_count, 399);
    assert_eq!(after.outlier_count, 0);
}

#[test]
fn round_off_residuals_are_not_outliers() {
    // Keypoints exact up to their f32 storage: every residual is round-off,
    // spread evenly over a few hundred-thousandths of a pixel, and the gate
    // leaves every one in.
    let mut recon = SfmrReconstruction::demo(50);
    observe(&mut recon, [0.0, 0.0], 11);
    let noise = recon.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(noise.outlier_count, 0);
    assert_eq!(noise.observation_count, 100);
    assert!(noise.sigma_px.unwrap() < 1e-3);
    // And the level is never finer than such a keypoint can be stored.
    let resolution = super::keypoint_resolution_px(&recon);
    assert!(noise.sigma_px.unwrap() >= resolution);
    for (sigma, camera) in noise
        .per_camera_sigma_px
        .iter()
        .zip(&recon.image_set.cameras)
    {
        if let Some(sigma) = sigma {
            assert!(*sigma >= super::camera_keypoint_resolution_px(camera));
        }
    }
    assert!(noise.per_camera_sigma_px.iter().flatten().count() > 0);
}

#[test]
fn residuals_are_read_through_each_images_intrinsics() {
    // Noise-free observations made through each image's own intrinsics: the
    // level is the keypoints' resolution and every stored error is near zero.
    // The same pixels read through the shared cameras are off by the
    // adjustments, a few pixels on this 1920 × 1080 camera.
    use crate::reconstruction::data::adjusted_fixture::{adjust_and_reproject, varied_adjustment};
    use crate::IntrinsicAdjustment;
    let mut recon = as_embedded(&noisy_demo(500, [0.0, 0.0], 3));
    adjust_and_reproject(&mut recon, varied_adjustment);
    let sigma = recon
        .reprojection_noise(&Progress::none())
        .unwrap()
        .sigma_px
        .unwrap();
    assert!(sigma < 1e-3, "sigma {sigma}");
    let mut scored = recon.clone();
    scored.recompute_point_errors().unwrap();
    for (p, point) in scored.point_set.points.iter().enumerate() {
        assert!(
            point.rms_reprojection_error < 1e-3,
            "point {p}: {} px",
            point.rms_reprojection_error
        );
    }
    let errors = recon.compute_observation_reprojection_errors(3).unwrap();
    assert!(errors.iter().all(|&(_, e)| e < 1e-3), "{errors:?}");

    let mut shared = recon.clone();
    for image in &mut shared.image_set.images {
        image.intrinsic_adjustment = IntrinsicAdjustment::default();
    }
    let sigma = shared
        .reprojection_noise(&Progress::none())
        .unwrap()
        .sigma_px
        .unwrap();
    assert!(sigma > 1.0, "sigma {sigma}");
}

// ── The median noise ────────────────────────────────────────────────────

/// The median noise recovers a known per-axis noise level, and a twentieth of
/// the observations moved by about 3 px, a tail the gated RMS keeps, moves it
/// by a few percent where it moves the RMS by a third.
#[test]
fn the_median_noise_recovers_a_known_level_and_is_not_moved_by_a_tail() {
    let clean = noisy_demo(1000, [0.5, 0.5], 9);
    let sigma = clean
        .median_noise_px(&crate::progress::Progress::none())
        .unwrap()
        .unwrap();
    // 2,000 residual norms: the median is within a few percent of 0.5.
    assert!((sigma - 0.5).abs() < 0.03, "sigma {sigma}");

    let mut moved = clean.clone();
    let k = clean.keypoints_xy().unwrap().clone();
    for row in (0..k.nrows()).step_by(20) {
        set_keypoint(&mut moved, row, [k[[row, 0]] + 2.0, k[[row, 1]] - 2.0]);
    }
    let median = moved
        .median_noise_px(&crate::progress::Progress::none())
        .unwrap()
        .unwrap();
    let rms = moved.reprojection_noise(&Progress::none()).unwrap();
    assert_eq!(rms.outlier_count, 0, "the gate kept the tail");
    let rms = rms.sigma_px.unwrap();
    // A twentieth of the norms at about 2.8 px moves the median to the
    // 53rd percentile of the rest, about 4% up; the RMS rises to about 0.67.
    assert!((median - 0.5).abs() < 0.035, "median {median}");
    assert!(rms > 0.62, "rms {rms}");
}

/// An observation with no valid residual is not counted, and a reconstruction
/// none of whose observations has one has no median noise.
#[test]
fn the_median_noise_of_no_valid_residual_is_none() {
    let mut recon = noisy_demo(20, [0.5, 0.5], 10);
    assert!(recon
        .median_noise_px(&crate::progress::Progress::none())
        .unwrap()
        .is_some());
    if let Some(k) = recon.point_set.keypoints_xy.as_mut() {
        k.fill(f32::NAN);
    }
    assert_eq!(
        recon
            .median_noise_px(&crate::progress::Progress::none())
            .unwrap(),
        None
    );
}

/// Points at infinity count, as they do in the adjustment's estimate: their
/// residuals are pixels, read through the bearing.
#[test]
fn the_median_noise_reads_points_at_infinity() {
    let mut recon = noisy_demo(400, [0.5, 0.5], 11);
    // Each point becomes the bearing from the first camera's centre to it,
    // where every camera that observes it images that bearing.
    let image = &recon.image_set.images[0];
    let centre = -(image.quaternion_wxyz.inverse() * image.translation_xyz);
    let mut bearings = 0;
    for p in 0..recon.point_set.points.len() {
        let d = (recon.point_set.points[p].position.coords - centre).normalize();
        let imaged = recon
            .point_set
            .tracks
            .iter()
            .filter(|o| o.point_index as usize == p)
            .all(|o| {
                let image = &recon.image_set.images[o.image_index as usize];
                let camera = &recon.image_set.cameras[image.camera_index as usize];
                let local = image.quaternion_wxyz * d;
                camera.ray_to_pixel([local.x, local.y, local.z]).is_some()
            });
        if imaged {
            recon.point_set.points[p].position = Point3::from(d);
            recon.point_set.points[p].w = 0.0;
            bearings += 1;
        }
    }
    assert!(bearings > 100, "{bearings}");
    recon.rebuild_derived_fields();
    // Pixels observed at the bearings, so the noise is the same 0.5 px.
    observe(&mut recon, [0.5, 0.5], 11);
    // The finite points' observations state no pixel, so what is measured is
    // the bearings' alone.
    let finite: Vec<usize> = recon
        .point_set
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, o)| !recon.point_set.points[o.point_index as usize].is_at_infinity())
        .map(|(row, _)| row)
        .collect();
    for row in finite {
        set_keypoint(&mut recon, row, [f32::NAN, f32::NAN]);
    }
    assert_eq!(
        recon.reprojection_noise_px(&Progress::none()).unwrap(),
        None
    );
    let sigma = recon
        .median_noise_px(&crate::progress::Progress::none())
        .unwrap()
        .unwrap();
    assert!((sigma - 0.5).abs() < 0.05, "sigma {sigma}");
}

/// A cancelled measurement of the median noise says so rather than answering.
#[test]
fn the_median_noise_reports_a_cancel() {
    use std::sync::atomic::AtomicBool;
    let recon = noisy_demo(20, [0.5, 0.5], 13);
    let flag = AtomicBool::new(true);
    let progress = crate::progress::Progress::none().cancelled_by(&flag);
    assert!(matches!(
        recon.median_noise_px(&progress),
        Err(crate::reconstruction::ReconstructionError::Cancelled)
    ));
}

// ── Progress and cancellation of the reprojection noise ─────────────────

/// The reprojection noise reads its pixels in a `read pixels` phase, here
/// from `.sift` files, counting the images read, then counts the observations
/// in a `residuals` phase, each from none up to all of them.
#[test]
fn the_reprojection_noise_reports_its_phases_and_counts() {
    use crate::progress::Event;
    use std::sync::Mutex;
    let recon = noisy_demo(20, [0.5, 0.5], 14);
    let dir = tempfile::tempdir().unwrap();
    let sift_only = as_sift_only(&recon, &dir);
    let entered = Mutex::new(Vec::new());
    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, .. } => entered.lock().unwrap().push(phase.to_string()),
        Event::Count { done, total, unit } => {
            counts.lock().unwrap().push((done, total, unit.to_string()))
        }
        _ => {}
    };
    let noise = sift_only.reprojection_noise(&Progress::to(&sink)).unwrap();
    assert_eq!(noise, recon.reprojection_noise(&Progress::none()).unwrap());
    assert_eq!(entered.into_inner().unwrap(), ["read pixels", "residuals"]);
    let counts = counts.into_inner().unwrap();
    let n_images = recon.image_set.images.len() as u64;
    let images: Vec<_> = counts.iter().filter(|c| c.2 == "images").collect();
    assert_eq!(images.len() as u64, n_images + 1);
    for (k, &&(done, total, _)) in images.iter().enumerate() {
        assert_eq!((done, total), (k as u64, Some(n_images)));
    }
    let total = recon.point_set.tracks.len() as u64;
    let observations: Vec<_> = counts.iter().filter(|c| c.2 == "observations").collect();
    assert_eq!(
        observations,
        [
            &(0, Some(total), "observations".to_string()),
            &(total, Some(total), "observations".to_string()),
        ]
    );
    // The images are counted before the observations.
    assert_eq!(counts.last().unwrap().2, "observations");
    assert_eq!(counts[n_images as usize].2, "images");
}

/// A reprojection noise measurement cancelled at the start of either phase
/// stops there and says so rather than answering, through both
/// `reprojection_noise` and `reprojection_noise_px`.
#[test]
fn the_reprojection_noise_reports_a_cancel() {
    use crate::progress::Event;
    use crate::reconstruction::ReconstructionError;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    let recon = noisy_demo(20, [0.5, 0.5], 15);
    for at in ["read pixels", "residuals"] {
        let flag = AtomicBool::new(false);
        let entered = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Enter { phase, .. } = event {
                entered.lock().unwrap().push(phase.to_string());
                if phase == at {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        };
        let progress = Progress::to(&sink).cancelled_by(&flag);
        assert!(
            matches!(
                recon.reprojection_noise(&progress),
                Err(ReconstructionError::Cancelled)
            ),
            "cancelled at {at}"
        );
        assert_eq!(
            entered.into_inner().unwrap().last().map(String::as_str),
            Some(at),
            "cancelled at {at}"
        );
    }
    let flag = AtomicBool::new(true);
    assert!(matches!(
        recon.reprojection_noise_px(&Progress::none().cancelled_by(&flag)),
        Err(ReconstructionError::Cancelled)
    ));
}

/// A measurement cancelled partway through its `.sift` reads stops before
/// the next read and says so.
#[test]
fn the_reprojection_noise_is_cancelled_between_sift_reads() {
    use crate::progress::Event;
    use crate::reconstruction::ReconstructionError;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    let recon = noisy_demo(20, [0.5, 0.5], 17);
    let dir = tempfile::tempdir().unwrap();
    let sift_only = as_sift_only(&recon, &dir);
    let n_images = sift_only.image_set.images.len() as u64;
    assert!(n_images > 2);
    let flag = AtomicBool::new(false);
    let read = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, unit, .. } = event {
            if unit == "images" {
                read.lock().unwrap().push(done);
                if done == 1 {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        }
    };
    let progress = Progress::to(&sink).cancelled_by(&flag);
    assert!(matches!(
        sift_only.reprojection_noise(&progress),
        Err(ReconstructionError::Cancelled)
    ));
    assert_eq!(read.into_inner().unwrap(), [0, 1]);
}

/// What a call reported: a `> name` entry for each phase entered and a
/// `done/total unit` one for each count, in order, and every fraction.
#[derive(Debug, Default)]
pub(crate) struct Reported {
    pub entries: Vec<String>,
    pub fractions: Vec<f32>,
}

impl Reported {
    /// Check that the fraction never goes back and ends at the whole, both to
    /// within the rounding of the shares' `f32` ends.
    pub(crate) fn check_fraction(&self) {
        let f = &self.fractions;
        assert!(
            f.windows(2).all(|w| w[0] <= w[1] + 1e-6),
            "went back: {f:?}"
        );
        let last = *f.last().expect("a fraction was reported");
        assert!((last - 1.0).abs() < 1e-6, "ended at {last}");
    }
}

/// Run `call` under a `Progress` that records what it reports and, for
/// `Some(k)`, is cancelled as entry `k` arrives.
pub(crate) fn reported<T>(
    cancel_at: Option<usize>,
    call: impl FnOnce(&Progress<'_>) -> T,
) -> (T, Reported) {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    let flag = AtomicBool::new(false);
    let seen = Mutex::new(Reported::default());
    let sink = |event: Event<'_>| {
        let mut seen = seen.lock().unwrap();
        let entry = match event {
            Event::Enter { phase, .. } => format!("> {phase}"),
            Event::Count { done, total, unit } => format!("{done}/{} {unit}", total.unwrap()),
            Event::Fraction { of_whole } => return seen.fractions.push(of_whole),
            _ => return,
        };
        if cancel_at == Some(seen.entries.len()) {
            flag.store(true, Ordering::Relaxed);
        }
        seen.entries.push(entry);
    };
    let result = call(&Progress::to(&sink).cancelled_by(&flag));
    (result, seen.into_inner().unwrap())
}

/// Cancel `call` as each of the entries before `until` that it reports when
/// left alone arrives: `check` is given each result, and the call opens no
/// further phase and no further `.sift` file. A read counts `k` files as it
/// opens file `k`, so one cancelled there ends that file, and where it is the
/// last one reports the closing count.
pub(crate) fn cancel_at_each_entry<T>(
    until: &str,
    call: impl Fn(&Progress<'_>) -> T,
    check: impl Fn(T, &str),
) {
    let (_, whole) = reported(None, &call);
    let end = whole.entries.iter().rposition(|e| e == until);
    let end = end.unwrap_or_else(|| panic!("no {until} in {:?}", whole.entries));
    assert!(end > 0);
    for k in 0..end {
        let (result, stopped) = reported(Some(k), &call);
        let at = &whole.entries[k];
        check(result, at);
        assert_eq!(stopped.entries[..=k], whole.entries[..=k]);
        let later = &stopped.entries[k + 1..];
        let closing = whole.entries.get(k + 1).filter(|e| {
            let count = e.strip_suffix(" images").and_then(|c| c.split_once('/'));
            count.is_some_and(|(done, total)| done == total)
        });
        assert!(
            !later
                .iter()
                .any(|e| { e.starts_with("> ") || (e.ends_with(" images") && Some(e) != closing) }),
            "cancelled at {at}, then {later:?}"
        );
    }
}
