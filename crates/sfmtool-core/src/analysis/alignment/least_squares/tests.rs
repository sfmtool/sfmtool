// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use approx::assert_relative_eq;

#[test]
fn test_zero_points_is_error() {
    let result = estimate_alignment(&[], &[], 0, AlignmentParams::default());
    assert_eq!(result.unwrap_err(), AlignmentError::NoPoints);
}

#[test]
fn test_point_slice_length_is_error() {
    let err = estimate_alignment(&[0.0; 6], &[0.0; 5], 2, AlignmentParams::default()).unwrap_err();
    assert_eq!(
        err,
        AlignmentError::PointsLength {
            array: "target_points",
            len: 5,
            n_points: 2,
        }
    );
}

#[test]
fn test_single_point_gives_translation() {
    // With a single point, rotation is identity, scale is 1, and
    // translation bridges the two points.
    let source = [1.0, 2.0, 3.0];
    let target = [4.0, 5.0, 6.0];
    let t = estimate_alignment(&source, &target, 1, AlignmentParams::default()).unwrap();
    let rot = t.rotation.to_rotation_matrix();

    assert_relative_eq!(rot, Matrix3::identity(), epsilon = 1e-10);
    assert_relative_eq!(t.scale, 1.0, epsilon = 1e-10);
    assert_relative_eq!(t.translation, Vector3::new(3.0, 3.0, 3.0), epsilon = 1e-10);
}

#[test]
fn test_coincident_source_points() {
    // All identical source points — rotation/scale undetermined,
    // defaults to identity rotation, scale 1, translation to target centroid.
    let source = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
    let target = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let t = estimate_alignment(&source, &target, 2, AlignmentParams::default()).unwrap();
    let rot = t.rotation.to_rotation_matrix();

    assert_relative_eq!(rot, Matrix3::identity(), epsilon = 1e-10);
    assert_relative_eq!(t.scale, 1.0, epsilon = 1e-10);
    // Target centroid is (5.5, 6.5, 7.5), source centroid is (1, 2, 3)
    assert_relative_eq!(t.translation, Vector3::new(4.5, 4.5, 4.5), epsilon = 1e-10);
}

#[test]
fn test_collinear_points_identity() {
    // Collinear points mapped to themselves — should recover identity transform.
    let points = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let t = estimate_alignment(&points, &points, 3, AlignmentParams::default()).unwrap();
    let rot = t.rotation.to_rotation_matrix();

    assert_relative_eq!(rot, Matrix3::identity(), epsilon = 1e-10);
    assert_relative_eq!(t.translation, Vector3::zeros(), epsilon = 1e-10);
    assert_relative_eq!(t.scale, 1.0, epsilon = 1e-10);
}

#[test]
fn test_collinear_points_with_transform() {
    // Collinear points with a known translation + scale (no rotation component
    // along the line).  The cross-axis rotation is unconstrained but the
    // transform should still map source to target correctly.
    let source = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let target: Vec<f64> = source.iter().map(|&x| x * 2.0 + 5.0).collect();

    let t = estimate_alignment(&source, &target, 3, AlignmentParams::default()).unwrap();

    // Verify the transform maps source to target
    for i in 0..3 {
        let s = nalgebra::Point3::new(source[i * 3], source[i * 3 + 1], source[i * 3 + 2]);
        let expected = Vector3::new(target[i * 3], target[i * 3 + 1], target[i * 3 + 2]);
        let transformed = t.apply_to_point(&s);
        assert_relative_eq!(transformed.coords, expected, epsilon = 1e-10);
    }
}

#[test]
fn test_identity_alignment() {
    // Same non-collinear points should give identity transform
    let points = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let t = estimate_alignment(&points, &points, 4, AlignmentParams::default()).unwrap();
    let rot = t.rotation.to_rotation_matrix();

    assert_relative_eq!(rot, Matrix3::identity(), epsilon = 1e-10);
    assert_relative_eq!(t.translation, Vector3::zeros(), epsilon = 1e-10);
    assert_relative_eq!(t.scale, 1.0, epsilon = 1e-10);
}

#[test]
fn test_known_rotation() {
    // 90-degree rotation around Z axis: (x, y, z) -> (-y, x, z)
    let source = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let target = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

    let t = estimate_alignment(&source, &target, 3, AlignmentParams::default()).unwrap();
    let rot = t.rotation.to_rotation_matrix();

    assert_relative_eq!(t.scale, 1.0, epsilon = 1e-10);
    assert_relative_eq!(t.translation.norm(), 0.0, epsilon = 1e-10);

    // Check that rotation maps source to target
    for i in 0..3 {
        let s = Vector3::new(source[i * 3], source[i * 3 + 1], source[i * 3 + 2]);
        let expected = Vector3::new(target[i * 3], target[i * 3 + 1], target[i * 3 + 2]);
        let transformed = rot * s;
        assert_relative_eq!(transformed, expected, epsilon = 1e-10);
    }
}

#[test]
fn test_known_scale() {
    // Scale by factor of 2 with translation
    let source = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let target: Vec<f64> = source
        .chunks(3)
        .flat_map(|p| [p[0] * 2.0 + 1.0, p[1] * 2.0 + 2.0, p[2] * 2.0 + 3.0])
        .collect();

    let t = estimate_alignment(&source, &target, 4, AlignmentParams::default()).unwrap();
    let rot = t.rotation.to_rotation_matrix();

    assert_relative_eq!(t.scale, 2.0, epsilon = 1e-10);
    assert_relative_eq!(rot, Matrix3::identity(), epsilon = 1e-10);
    assert_relative_eq!(t.translation, Vector3::new(1.0, 2.0, 3.0), epsilon = 1e-10);
}

#[test]
fn test_random_similarity_round_trip() {
    use rand::rngs::StdRng;
    use rand::RngExt;
    use rand::SeedableRng;

    let mut rng = StdRng::seed_from_u64(12345);
    let n_points = 20;

    for _ in 0..10 {
        // Random rotation via Rodrigues formula on a random axis/angle
        let axis = Vector3::new(
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        )
        .normalize();
        let angle: f64 = rng.random_range(-std::f64::consts::PI..std::f64::consts::PI);
        let k = Matrix3::new(
            0.0, -axis[2], axis[1], axis[2], 0.0, -axis[0], -axis[1], axis[0], 0.0,
        );
        let expected_rot = Matrix3::identity() + angle.sin() * k + (1.0 - angle.cos()) * k * k;

        let expected_scale: f64 = rng.random_range(0.1..10.0);
        let expected_trans = Vector3::new(
            rng.random_range(-10.0..10.0),
            rng.random_range(-10.0..10.0),
            rng.random_range(-10.0..10.0),
        );

        // Generate random 3D source points
        let mut source = vec![0.0f64; n_points * 3];
        for v in source.iter_mut() {
            *v = rng.random_range(-5.0..5.0);
        }

        // Apply similarity transform: target = scale * R * source + translation
        let mut target = vec![0.0f64; n_points * 3];
        for i in 0..n_points {
            let s = Vector3::new(source[i * 3], source[i * 3 + 1], source[i * 3 + 2]);
            let t = expected_scale * (expected_rot * s) + expected_trans;
            target[i * 3] = t[0];
            target[i * 3 + 1] = t[1];
            target[i * 3 + 2] = t[2];
        }

        let result =
            estimate_alignment(&source, &target, n_points, AlignmentParams::default()).unwrap();
        let rot = result.rotation.to_rotation_matrix();

        assert_relative_eq!(result.scale, expected_scale, epsilon = 1e-8);
        assert_relative_eq!(rot, expected_rot, epsilon = 1e-8);
        assert_relative_eq!(result.translation, expected_trans, epsilon = 1e-8);
    }
}

#[test]
fn test_single_round_matches_default() {
    // rounds = 1, keep = 1.0 reduces to the plain similarity fit.
    let source = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let target: Vec<f64> = source
        .chunks(3)
        .flat_map(|p| [p[0] * 2.0 + 1.0, p[1] * 2.0 + 2.0, p[2] * 2.0 + 3.0])
        .collect();

    let plain = estimate_alignment(&source, &target, 4, AlignmentParams::default()).unwrap();
    let trimmed = estimate_alignment(
        &source,
        &target,
        4,
        AlignmentParams {
            rounds: 1,
            keep_fraction: 1.0,
            estimate_scale: true,
        },
    )
    .unwrap();
    assert_relative_eq!(trimmed.scale, plain.scale, epsilon = 1e-12);
    assert_relative_eq!(
        trimmed.rotation.to_rotation_matrix(),
        plain.rotation.to_rotation_matrix(),
        epsilon = 1e-12
    );
    assert_relative_eq!(trimmed.translation, plain.translation, epsilon = 1e-12);
}

#[test]
fn test_trimmed_rejects_outliers() {
    use rand::rngs::StdRng;
    use rand::RngExt;
    use rand::SeedableRng;

    let mut rng = StdRng::seed_from_u64(99);
    let n_points = 30;
    let expected_scale = 1.7;
    let expected_trans = Vector3::new(2.0, -3.0, 1.0);
    // 90-degree rotation about Z.
    let expected_rot = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);

    let mut source = vec![0.0f64; n_points * 3];
    for v in source.iter_mut() {
        *v = rng.random_range(-5.0..5.0);
    }
    let mut target = vec![0.0f64; n_points * 3];
    for i in 0..n_points {
        let s = Vector3::new(source[i * 3], source[i * 3 + 1], source[i * 3 + 2]);
        let t = expected_scale * (expected_rot * s) + expected_trans;
        target[i * 3] = t[0];
        target[i * 3 + 1] = t[1];
        target[i * 3 + 2] = t[2];
    }
    // Corrupt ~20% of correspondences with large target offsets.
    for i in (0..n_points).step_by(5) {
        target[i * 3] += 40.0;
        target[i * 3 + 1] -= 35.0;
        target[i * 3 + 2] += 30.0;
    }

    let trimmed = estimate_alignment(
        &source,
        &target,
        n_points,
        AlignmentParams {
            rounds: 5,
            keep_fraction: 0.7,
            estimate_scale: true,
        },
    )
    .unwrap();
    assert_relative_eq!(trimmed.scale, expected_scale, epsilon = 1e-6);
    assert_relative_eq!(
        trimmed.rotation.to_rotation_matrix(),
        expected_rot,
        epsilon = 1e-6
    );
    assert_relative_eq!(trimmed.translation, expected_trans, epsilon = 1e-6);
}

#[test]
fn test_trimmed_rigid_keeps_scale_one() {
    // A scaled target, but a rigid fit must report scale exactly 1.0.
    let source = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let target: Vec<f64> = source.iter().map(|&x| x * 3.0).collect();
    let rigid = estimate_alignment(
        &source,
        &target,
        4,
        AlignmentParams {
            rounds: 3,
            keep_fraction: 0.6,
            estimate_scale: false,
        },
    )
    .unwrap();
    assert_relative_eq!(rigid.scale, 1.0, epsilon = 1e-12);
}

/// Noisy correspondences of a similarity, flat, `n` of them.
fn noisy_pairs(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    let mut rng = StdRng::seed_from_u64(seed);
    let rotation = RotQuaternion::from_axis_angle(Vector3::new(0.2, 0.9, -0.4), 1.1)
        .unwrap()
        .to_rotation_matrix();
    let mut source = Vec::with_capacity(3 * n);
    let mut target = Vec::with_capacity(3 * n);
    for _ in 0..n {
        let s = Vector3::new(
            rng.random_range(-5.0..5.0),
            rng.random_range(-5.0..5.0),
            rng.random_range(-5.0..5.0),
        );
        let t = 3.0 * (rotation * s) + Vector3::new(1.0, -2.0, 0.5);
        source.extend_from_slice(s.as_slice());
        target.extend([
            t.x + rng.random_range(-0.3..0.3),
            t.y + rng.random_range(-0.3..0.3),
            t.z + rng.random_range(-0.3..0.3),
        ]);
    }
    (source, target)
}

#[test]
fn a_weighted_fit_of_the_swapped_sets_is_the_inverse() {
    let (source, target) = noisy_pairs(30, 7);
    let weights: Vec<f64> = (0..30).map(|i| 1.0 + (i % 5) as f64).collect();

    let forward = estimate_weighted_alignment(&source, &target, &weights, true).unwrap();
    let backward = estimate_weighted_alignment(&target, &source, &weights, true).unwrap();

    let round_trip = forward.compose(&backward);
    for i in 0..30 {
        let p = nalgebra::Point3::new(source[3 * i], source[3 * i + 1], source[3 * i + 2]);
        assert_relative_eq!(round_trip.apply_to_point(&p), p, epsilon = 1e-10);
    }
    // Umeyama's scale is not symmetric on noisy sets: the uniform fit's
    // two directions are not each other's inverse.
    let uniform_forward = estimate_alignment(&source, &target, 30, AlignmentParams::default());
    let uniform_backward = estimate_alignment(&target, &source, 30, AlignmentParams::default());
    let product = uniform_forward.unwrap().scale * uniform_backward.unwrap().scale;
    assert!((product - 1.0).abs() > 1e-4, "scale product {product}");
}

#[test]
fn a_zero_weight_leaves_its_correspondence_out() {
    let (mut source, mut target) = noisy_pairs(20, 8);
    let without = estimate_weighted_alignment(&source, &target, &[2.0; 20], true).unwrap();
    // A wild extra correspondence, weighted 0.
    source.extend([100.0, -40.0, 7.0]);
    target.extend([-3.0, 50.0, 900.0]);
    let mut weights = vec![2.0; 20];
    weights.push(0.0);
    let with = estimate_weighted_alignment(&source, &target, &weights, true).unwrap();

    assert_relative_eq!(with.scale, without.scale, epsilon = 1e-12);
    assert_relative_eq!(with.translation, without.translation, epsilon = 1e-10);
}

#[test]
fn weights_that_cannot_weight_are_refused() {
    let (source, target) = noisy_pairs(3, 9);
    for bad in [[1.0, -1.0, 1.0], [0.0, 0.0, 0.0], [1.0, f64::NAN, 1.0]] {
        assert_eq!(
            estimate_weighted_alignment(&source, &target, &bad, true).unwrap_err(),
            AlignmentError::Weights
        );
    }
    assert_eq!(
        estimate_weighted_alignment(&source, &target, &[], true).unwrap_err(),
        AlignmentError::NoPoints
    );
}

#[test]
fn a_fit_at_a_given_rotation_fits_only_the_scale_and_translation() {
    let (source, _) = noisy_pairs(12, 5);
    let rotation = *nalgebra::Rotation3::from_euler_angles(0.4, -0.9, 1.3).matrix();
    let shift = Vector3::new(4.0, -1.0, 2.5);
    let mut target: Vec<f64> = (0..12)
        .flat_map(|i| <[f64; 3]>::from(7.0 * (rotation * point_at(&source, i)) + shift))
        .collect();
    // Two correspondences of the twelve are far off, and trimmed.
    target[0] += 300.0;
    target[4] -= 200.0;
    let params = AlignmentParams {
        rounds: 3,
        keep_fraction: 0.8,
        estimate_scale: true,
    };
    let fit = estimate_alignment_at_rotation(&source, &target, 12, &rotation, params).unwrap();
    assert_relative_eq!(fit.scale, 7.0, epsilon = 1e-9);
    assert_relative_eq!(fit.translation, shift, epsilon = 1e-8);
    assert_relative_eq!(fit.rotation.to_rotation_matrix(), rotation, epsilon = 1e-9);

    // The rotation given is kept where the points ask for another.
    let given = Matrix3::identity();
    let fit = estimate_alignment_at_rotation(&source, &target, 12, &given, params).unwrap();
    assert_relative_eq!(fit.rotation.to_rotation_matrix(), given, epsilon = 1e-12);

    let err = estimate_alignment_at_rotation(&source, &target, 13, &rotation, params).unwrap_err();
    assert!(matches!(err, AlignmentError::PointsLength { .. }));
}
