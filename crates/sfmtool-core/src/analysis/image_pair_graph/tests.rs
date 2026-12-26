// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::progress::Progress;
use approx::assert_relative_eq;
use std::f64::consts::PI;

/// Identity quaternion: w=1, x=0, y=0, z=0.
fn identity_quat() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

/// Quaternion for 180-degree rotation around Y axis.
fn quat_180_around_y() -> [f64; 4] {
    // 180° around Y: w=cos(90°)=0, x=0, y=sin(90°)=1, z=0
    [0.0, 0.0, 1.0, 0.0]
}

#[test]
fn test_camera_directions_identity() {
    let quaternions = identity_quat();
    let dirs = compute_camera_directions(&quaternions, 1);

    assert_eq!(dirs.len(), 3);
    // Identity rotation: camera looks down -Z in camera space.
    // R_world_from_cam = I, so direction = -I[:, 2] = (0, 0, -1)
    assert_relative_eq!(dirs[0], 0.0, epsilon = 1e-10);
    assert_relative_eq!(dirs[1], 0.0, epsilon = 1e-10);
    assert_relative_eq!(dirs[2], -1.0, epsilon = 1e-10);
}

#[test]
fn test_camera_directions_rotated() {
    let quaternions = quat_180_around_y();
    let dirs = compute_camera_directions(&quaternions, 1);

    assert_eq!(dirs.len(), 3);
    // 180° around Y: the Z axis flips, so direction = (0, 0, 1)
    assert_relative_eq!(dirs[0], 0.0, epsilon = 1e-10);
    assert_relative_eq!(dirs[1], 0.0, epsilon = 1e-10);
    assert_relative_eq!(dirs[2], 1.0, epsilon = 1e-10);
}

/// Locks the viewing-direction sign to the canonical convention (camera
/// looks down −Z): for a world-to-camera look-at rotation built with rows
/// `[right, up, −forward]`, `compute_camera_directions` must return the
/// *forward* vector (toward the target), not its negation. Under the old
/// COLMAP-convention data the `−column(2)` formula silently produced the
/// negated direction (which self-cancelled in pairwise comparisons); this
/// test prevents that regressing again.
#[test]
fn test_camera_direction_sign_matches_look_at_forward() {
    use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};

    // Camera at `position` looking at the origin, world up = +Z (the same
    // construction as `SfmrReconstruction::demo`).
    let position = Vector3::new(3.0, -2.0, 1.5);
    let forward = (-position).normalize();
    let world_up = Vector3::z();
    let right = forward.cross(&world_up).normalize();
    let up = right.cross(&forward).normalize();
    // Canonical world-to-camera rows: X=right, Y=up, Z=−forward.
    let r = Matrix3::new(
        right.x, right.y, right.z, up.x, up.y, up.z, -forward.x, -forward.y, -forward.z,
    );
    let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
    let quat = [q.w, q.i, q.j, q.k];

    let dirs = compute_camera_directions(&quat, 1);
    assert_relative_eq!(dirs[0], forward.x, epsilon = 1e-10);
    assert_relative_eq!(dirs[1], forward.y, epsilon = 1e-10);
    assert_relative_eq!(dirs[2], forward.z, epsilon = 1e-10);
}

#[test]
fn test_covisibility_simple() {
    // 3 images, all identity quaternions (all pointing same direction)
    let quaternions: Vec<f64> = [identity_quat(), identity_quat(), identity_quat()].concat();

    // Point 0 observed by images 0 and 1
    // Point 1 observed by images 0 and 2
    let track_point_indexes = [0_u32, 0, 1, 1];
    let track_image_indexes = [0_u32, 1, 0, 2];

    let pairs = build_covisibility_pairs(
        &quaternions,
        3,
        &track_point_indexes,
        &track_image_indexes,
        90.0,
    )
    .unwrap();

    assert_eq!(pairs.len(), 2);

    // Both pairs have count 1; check we have the right pairs
    let pair_set: std::collections::HashSet<(u32, u32)> =
        pairs.iter().map(|&(i, j, _)| (i, j)).collect();
    assert!(pair_set.contains(&(0, 1)));
    assert!(pair_set.contains(&(0, 2)));

    // All counts should be 1
    for &(_, _, count) in &pairs {
        assert_eq!(count, 1);
    }
}

#[test]
fn test_covisibility_angle_culling() {
    // Two cameras pointing opposite directions: identity and 180° around Y
    let quaternions: Vec<f64> = [identity_quat(), quat_180_around_y()].concat();

    // Point 0 observed by both images
    let track_point_indexes = [0_u32, 0];
    let track_image_indexes = [0_u32, 1];

    // Angle between directions is 180° which exceeds 90° threshold
    let pairs = build_covisibility_pairs(
        &quaternions,
        2,
        &track_point_indexes,
        &track_image_indexes,
        90.0,
    )
    .unwrap();

    assert!(
        pairs.is_empty(),
        "Cameras pointing opposite directions should be filtered at 90° threshold"
    );
}

#[test]
fn test_estimate_z_from_histogram() {
    // Uniform histogram: 4 bins each with 10 counts, min=0, max=4
    let hist_counts = [10_u32, 10, 10, 10];
    let z = estimate_z_from_histogram(&hist_counts, 0.0, 4.0, 50.0);

    // 50th percentile of uniform [0, 4] should be ~2.0
    // Bin width = 1.0, target count = 20 out of 40
    // cumsum = [10, 20, ...], bin_idx = 1, center = 0 + (1 + 0.5) * 1.0 = 1.5
    // This is the bin center which is an approximation
    assert_relative_eq!(z, 1.5, epsilon = 1e-10);
}

#[test]
fn test_estimate_z_from_histogram_empty() {
    let hist_counts = [0_u32, 0, 0, 0];
    let z = estimate_z_from_histogram(&hist_counts, 1.0, 5.0, 50.0);
    assert_relative_eq!(z, 3.0, epsilon = 1e-10);
}

#[test]
fn test_build_frustum_intersection_pairs_identical_cameras() {
    let num_images = 2;
    let quaternions: Vec<f64> = [identity_quat(), identity_quat()].concat();
    let translations = vec![0.0; num_images * 3]; // both at origin

    let fx_vals = vec![500.0; num_images];
    let fy_vals = vec![500.0; num_images];
    let cx_vals = vec![320.0; num_images];
    let cy_vals = vec![240.0; num_images];
    let widths = vec![640_u32; num_images];
    let heights = vec![480_u32; num_images];

    // Uniform depth histograms
    let num_bins = 10;
    let hist_counts: Vec<u32> = vec![10; num_images * num_bins];
    let histogram_min_z = vec![1.0; num_images];
    let histogram_max_z = vec![10.0; num_images];

    let pairs = build_frustum_intersection_pairs(
        &quaternions,
        &translations,
        num_images,
        &fx_vals,
        &fy_vals,
        &cx_vals,
        &cy_vals,
        &widths,
        &heights,
        &hist_counts,
        &histogram_min_z,
        &histogram_max_z,
        num_bins,
        5.0,
        95.0,
        1000,
        90.0,
        42,
    )
    .unwrap();

    assert_eq!(pairs.len(), 1, "Should find exactly one pair");
    assert_eq!(pairs[0].0, 0);
    assert_eq!(pairs[0].1, 1);

    // Identical cameras should have high intersection volume
    let volume = pairs[0].2;
    assert!(
        volume > 0.0,
        "Identical cameras should have positive intersection volume, got {}",
        volume
    );

    // Compare to analytical frustum volume
    // With 5th and 95th percentile on uniform [1, 10], near ~ bin center,
    // far ~ bin center. The intersection should be a large fraction of the volume.
    let expected_near = estimate_z_from_histogram(&hist_counts[..num_bins], 1.0, 10.0, 5.0);
    let expected_far = estimate_z_from_histogram(&hist_counts[..num_bins], 1.0, 10.0, 95.0);
    let full_volume =
        frustum::compute_frustum_volume(640, 480, 500.0, 500.0, expected_near, expected_far);

    // Monte Carlo estimate should be within 50% of full volume for identical cameras
    assert!(
        volume > full_volume * 0.5,
        "Intersection volume ({:.4}) should be at least 50% of full volume ({:.4})",
        volume,
        full_volume
    );
}

#[test]
fn test_build_frustum_intersection_pairs_nan_skipped() {
    let num_images = 2;
    let quaternions: Vec<f64> = [identity_quat(), identity_quat()].concat();
    let translations = vec![0.0; num_images * 3];

    let fx_vals = vec![500.0; num_images];
    let fy_vals = vec![500.0; num_images];
    let cx_vals = vec![320.0; num_images];
    let cy_vals = vec![240.0; num_images];
    let widths = vec![640_u32; num_images];
    let heights = vec![480_u32; num_images];

    let num_bins = 4;
    let hist_counts = vec![10_u32; num_images * num_bins];
    // First image has NAN min_z -> should be skipped
    let histogram_min_z = vec![f64::NAN, 1.0];
    let histogram_max_z = vec![f64::NAN, 10.0];

    let pairs = build_frustum_intersection_pairs(
        &quaternions,
        &translations,
        num_images,
        &fx_vals,
        &fy_vals,
        &cx_vals,
        &cy_vals,
        &widths,
        &heights,
        &hist_counts,
        &histogram_min_z,
        &histogram_max_z,
        num_bins,
        5.0,
        95.0,
        100,
        90.0,
        42,
    )
    .unwrap();

    assert!(
        pairs.is_empty(),
        "Should find no pairs when one image has NAN depth stats"
    );
}

#[test]
fn test_camera_directions_multiple() {
    // Test with multiple images
    let quaternions: Vec<f64> = [identity_quat(), identity_quat(), quat_180_around_y()].concat();

    let dirs = compute_camera_directions(&quaternions, 3);
    assert_eq!(dirs.len(), 9);

    // First two should be (0, 0, -1)
    assert_relative_eq!(dirs[2], -1.0, epsilon = 1e-10);
    assert_relative_eq!(dirs[5], -1.0, epsilon = 1e-10);

    // Third should be (0, 0, 1)
    assert_relative_eq!(dirs[8], 1.0, epsilon = 1e-10);
}

#[test]
fn test_camera_directions_90_around_y() {
    // 90° rotation around Y axis: w=cos(45°), x=0, y=sin(45°), z=0
    let half = (PI / 4.0).cos();
    let quaternions = [half, 0.0, half, 0.0];

    let dirs = compute_camera_directions(&quaternions, 1);

    // R_cam_from_world = R_y(90°), R_world_from_cam = R_y(90°)^T
    // direction = -col2(R_world_from_cam) = (1, 0, 0)
    // Verified against Python numpy-quaternion implementation.
    assert_relative_eq!(dirs[0], 1.0, epsilon = 1e-10);
    assert_relative_eq!(dirs[1], 0.0, epsilon = 1e-10);
    assert_relative_eq!(dirs[2], 0.0, epsilon = 1e-10);
}

#[test]
fn test_covisibility_input_errors() {
    let quaternions = identity_quat();
    // Image 5 with 1 image.
    let err = build_covisibility_pairs(&quaternions, 1, &[0, 0], &[0, 5], 90.0).unwrap_err();
    assert_eq!(
        err,
        ImagePairGraphError::ImageIndexOutOfRange {
            image: 5,
            num_images: 1,
        }
    );
    assert_eq!(
        err.to_string(),
        "track_image_indexes holds image 5, out of range for 1 images"
    );
    assert_eq!(
        build_covisibility_pairs(&quaternions, 1, &[0], &[0, 0], 90.0),
        Err(ImagePairGraphError::TrackColumnLength {
            track_point_indexes: 1,
            track_image_indexes: 2,
        })
    );
    assert_eq!(
        build_covisibility_pairs(&quaternions, 2, &[], &[], 90.0),
        Err(ImagePairGraphError::ArrayLength {
            array: "quaternions_wxyz",
            len: 4,
            num_images: 2,
            width: 4,
        })
    );
}

#[test]
fn test_frustum_intersection_input_errors() {
    let quaternions = [identity_quat(), identity_quat()].concat();
    let translations = [0.0; 6];
    let two = [1.0; 2];
    let sizes = [10_u32; 2];
    let hist = [1_u32; 8];
    let call = |fx: &[f64], hist: &[u32]| {
        build_frustum_intersection_pairs(
            &quaternions,
            &translations,
            2,
            fx,
            &two,
            &two,
            &two,
            &sizes,
            &sizes,
            hist,
            &two,
            &[2.0; 2],
            4,
            5.0,
            95.0,
            10,
            90.0,
            0,
        )
    };
    // One intrinsics row for two images.
    let err = call(&[1.0], &hist).unwrap_err();
    assert_eq!(
        err,
        ImagePairGraphError::ArrayLength {
            array: "fx",
            len: 1,
            num_images: 2,
            width: 1,
        }
    );
    assert_eq!(
        err.to_string(),
        "fx has 1 values but 2 images of 1 values each need 2"
    );
    assert_eq!(
        call(&two, &hist[..4]),
        Err(ImagePairGraphError::ArrayLength {
            array: "histogram_counts",
            len: 4,
            num_images: 2,
            width: 4,
        })
    );
    assert!(call(&two, &hist).is_ok());
}

/// The demo scene's cameras all look at the origin, so each direction is the
/// unit vector from the camera centre toward the origin.
#[test]
fn reconstruction_camera_directions_point_from_each_camera_to_the_origin() {
    let recon = SfmrReconstruction::demo(10);
    let dirs = reconstruction_camera_directions(&recon);
    assert_eq!(dirs.len(), recon.image_count() * 3);
    for (i, image) in recon.image_set.images.iter().enumerate() {
        let toward_origin = (-image.camera_center().coords).normalize();
        assert_relative_eq!(dirs[i * 3], toward_origin.x, epsilon = 1e-10);
        assert_relative_eq!(dirs[i * 3 + 1], toward_origin.y, epsilon = 1e-10);
        assert_relative_eq!(dirs[i * 3 + 2], toward_origin.z, epsilon = 1e-10);
    }
}

#[test]
fn reconstruction_covisibility_pairs_reads_the_poses_and_tracks() {
    let recon = SfmrReconstruction::demo(200);
    let quaternions = pose_quaternions(&recon);
    let tracks = &recon.point_set.tracks;
    let points: Vec<u32> = tracks.iter().map(|t| t.point_index).collect();
    let images: Vec<u32> = tracks.iter().map(|t| t.image_index).collect();
    for angle in [45.0, 180.0] {
        let mut from_recon = reconstruction_covisibility_pairs(&recon, angle).unwrap();
        let mut from_slices =
            build_covisibility_pairs(&quaternions, recon.image_count(), &points, &images, angle)
                .unwrap();
        assert!(!from_recon.is_empty());
        // Ties in the count come out in hash order, so compare as sets.
        from_recon.sort_unstable();
        from_slices.sort_unstable();
        assert_eq!(from_recon, from_slices);
    }
    // The quaternions are the poses', in w, x, y, z order.
    let q = recon.image_set.images[3].quaternion_wxyz.quaternion();
    assert_eq!(quaternions[12..16], [q.w, q.i, q.j, q.k]);
}

#[test]
fn reconstruction_frustum_intersection_pairs_needs_depth_statistics() {
    // The demo carries no depth statistics until they are computed.
    let mut recon = SfmrReconstruction::demo(200);
    let options = FrustumIntersectionOptions::default();
    let err = reconstruction_frustum_intersection_pairs(&recon, &options).unwrap_err();
    assert_eq!(err, ImagePairGraphError::NoDepthStatistics);
    assert!(err.to_string().contains("depth statistics"));

    recon.recompute_depth_statistics(&Progress::none()).unwrap();
    let pairs = reconstruction_frustum_intersection_pairs(&recon, &options).unwrap();
    assert!(!pairs.is_empty());
    assert!(pairs.iter().all(|&(i, j, v)| i < j && v > 0.0));
    assert!(pairs.windows(2).all(|w| w[0].2 >= w[1].2));
    // The same seed gives the same pairs; the volumes are estimates, so
    // another seed moves some of them.
    assert_eq!(
        reconstruction_frustum_intersection_pairs(&recon, &options).unwrap(),
        pairs
    );
    let reseeded = FrustumIntersectionOptions { seed: 7, ..options };
    assert_ne!(
        reconstruction_frustum_intersection_pairs(&recon, &reseeded).unwrap(),
        pairs
    );
}

#[test]
fn reconstruction_frustum_intersection_pairs_reads_the_intrinsics_and_histograms() {
    let mut recon = SfmrReconstruction::demo(200);
    recon.recompute_depth_statistics(&Progress::none()).unwrap();
    // Leave image 0 without a histogram range: it is left out of every pair.
    recon.image_set.depth_statistics.images[0].histogram_min_z = None;
    let n = recon.image_count();
    let k: Vec<_> = (0..n)
        .map(|i| recon.image_intrinsics(i).intrinsic_matrix())
        .collect();
    let size: Vec<_> = (0..n)
        .map(|i| {
            let c = recon.image_intrinsics(i);
            (c.width, c.height)
        })
        .collect();
    let translations: Vec<f64> = recon
        .image_set
        .images
        .iter()
        .flat_map(|im| {
            [
                im.translation_xyz.x,
                im.translation_xyz.y,
                im.translation_xyz.z,
            ]
        })
        .collect();
    let stats = &recon.image_set.depth_statistics;
    let min_z: Vec<f64> = stats
        .images
        .iter()
        .map(|s| s.histogram_min_z.unwrap_or(f64::NAN))
        .collect();
    let max_z: Vec<f64> = stats
        .images
        .iter()
        .map(|s| s.histogram_max_z.unwrap_or(f64::NAN))
        .collect();
    let options = FrustumIntersectionOptions {
        near_percentile: 10.0,
        far_percentile: 80.0,
        num_samples: 30,
        angle_threshold_deg: 120.0,
        seed: 3,
    };
    let from_slices = build_frustum_intersection_pairs(
        &pose_quaternions(&recon),
        &translations,
        n,
        &k.iter().map(|k| k[(0, 0)]).collect::<Vec<_>>(),
        &k.iter().map(|k| k[(1, 1)]).collect::<Vec<_>>(),
        &k.iter().map(|k| k[(0, 2)]).collect::<Vec<_>>(),
        &k.iter().map(|k| k[(1, 2)]).collect::<Vec<_>>(),
        &size.iter().map(|s| s.0).collect::<Vec<_>>(),
        &size.iter().map(|s| s.1).collect::<Vec<_>>(),
        &recon.image_set.depth_histogram_counts.concat(),
        &min_z,
        &max_z,
        stats.num_histogram_buckets as usize,
        options.near_percentile,
        options.far_percentile,
        options.num_samples,
        options.angle_threshold_deg,
        options.seed,
    )
    .unwrap();
    let from_recon = reconstruction_frustum_intersection_pairs(&recon, &options).unwrap();
    assert!(!from_recon.is_empty());
    assert_eq!(from_recon, from_slices);
    assert!(from_recon.iter().all(|&(i, _, _)| i != 0));
}

#[test]
fn frustum_pairs_of_a_panorama_are_refused() {
    let mut recon = SfmrReconstruction::demo(50);
    recon.recompute_depth_statistics(&Progress::none()).unwrap();
    recon.image_set.cameras[0].model = crate::camera::CameraModel::Equirectangular;
    let options = FrustumIntersectionOptions::default();
    let err = reconstruction_frustum_intersection_pairs(&recon, &options).unwrap_err();
    let image = (0..recon.image_count())
        .find(|&i| recon.image_set.images[i].camera_index == 0)
        .unwrap();
    assert_eq!(err, ImagePairGraphError::NoFrustum { image, camera: 0 });
    assert!(err.to_string().contains("covisibility"), "{err}");
}
