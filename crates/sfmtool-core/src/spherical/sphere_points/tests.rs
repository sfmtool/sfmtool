// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn assert_unit_norm(points: &[f32], tol: f32) {
    for chunk in points.as_chunks::<3>().0 {
        let norm = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
        assert!((norm - 1.0).abs() < tol, "point not unit norm: norm={norm}");
    }
}

fn std_dev(values: &[f32]) -> f32 {
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32;
    variance.sqrt()
}

fn nn_distances(points: &[f32]) -> Vec<f32> {
    let n = points.len() / 3;
    PointCloud3::<f32>::new(points, n).nearest_neighbor_distances()
}

#[test]
fn random_points_have_unit_norm() {
    let points = random_sphere_points(200, None).unwrap();
    assert_eq!(points.len(), 600);
    assert_unit_norm(&points, 1e-5);
}

#[test]
fn random_points_cover_sphere() {
    // A simple smoke check: octant occupancy should be roughly balanced.
    let points = random_sphere_points(8000, None).unwrap();
    let mut counts = [0usize; 8];
    for chunk in points.as_chunks::<3>().0 {
        let i = (chunk[0] >= 0.0) as usize
            | (((chunk[1] >= 0.0) as usize) << 1)
            | (((chunk[2] >= 0.0) as usize) << 2);
        counts[i] += 1;
    }
    // Uniform expectation per octant is 1000; allow plenty of slack.
    for c in counts {
        assert!(c > 700 && c < 1300, "octant count out of range: {c}");
    }
}

#[test]
fn relaxation_improves_uniformity() {
    let n = 500;
    let initial = random_sphere_points(n, None).unwrap();
    let rough_std = std_dev(&nn_distances(&initial));

    let mut relaxed = initial.clone();
    relax_sphere_points(&mut relaxed, &RelaxConfig::default()).unwrap();
    let smooth_std = std_dev(&nn_distances(&relaxed));

    // Random uniform sampling has high NN variance; relaxation should
    // cut it dramatically (well over 2x in practice).
    assert!(
        smooth_std < rough_std * 0.5,
        "relaxation did not cut NN variance enough: rough_std={rough_std}, smooth_std={smooth_std}"
    );
}

#[test]
fn relaxed_points_remain_on_unit_sphere() {
    let mut points = random_sphere_points(300, None).unwrap();
    relax_sphere_points(&mut points, &RelaxConfig::default()).unwrap();
    assert_unit_norm(&points, 1e-4);
}

#[test]
fn evenly_distributed_returns_unit_norm_points() {
    let points = evenly_distributed_sphere_points(50, &RelaxConfig::default()).unwrap();
    assert_eq!(points.len(), 150);
    assert_unit_norm(&points, 1e-4);
}

#[test]
fn empty_input_is_a_noop() {
    let mut empty: Vec<f32> = vec![];
    relax_sphere_points(&mut empty, &RelaxConfig::default()).unwrap();
    assert!(empty.is_empty());
}

#[test]
fn single_point_is_a_noop() {
    let mut single = vec![1.0, 0.0, 0.0];
    relax_sphere_points(&mut single, &RelaxConfig::default()).unwrap();
    assert_eq!(single, vec![1.0, 0.0, 0.0]);
}

#[test]
fn two_points_become_approximately_antipodal() {
    // With fixed step length the algorithm has a limit cycle around
    // antipodal (≈ one step of angular travel), so the threshold here
    // is loose. The point is just to confirm the repulsion drives them
    // into opposite hemispheres from a random start.
    let mut points = random_sphere_points(2, None).unwrap();
    let config = RelaxConfig {
        iterations: 500,
        ..Default::default()
    };
    relax_sphere_points(&mut points, &config).unwrap();
    let dot = points[0] * points[3] + points[1] * points[4] + points[2] * points[5];
    assert!(
        dot < -0.95,
        "two points did not converge near antipodal: dot={dot}"
    );
}

#[test]
fn zero_iterations_leaves_points_unchanged() {
    let mut points = random_sphere_points(10, None).unwrap();
    let snapshot = points.clone();
    let config = RelaxConfig {
        iterations: 0,
        ..Default::default()
    };
    relax_sphere_points(&mut points, &config).unwrap();
    assert_eq!(points, snapshot);
}

#[test]
fn same_seed_produces_identical_random_points() {
    let a = random_sphere_points(50, Some(42)).unwrap();
    let b = random_sphere_points(50, Some(42)).unwrap();
    assert_eq!(a, b);
}

#[test]
fn different_seeds_produce_different_random_points() {
    let a = random_sphere_points(50, Some(1)).unwrap();
    let b = random_sphere_points(50, Some(2)).unwrap();
    assert_ne!(a, b);
}

#[test]
fn seed_makes_evenly_distributed_deterministic() {
    let cfg = RelaxConfig {
        seed: Some(7),
        ..Default::default()
    };
    let a = evenly_distributed_sphere_points(80, &cfg).unwrap();
    let b = evenly_distributed_sphere_points(80, &cfg).unwrap();
    assert_eq!(a, b);
}

#[test]
fn points_and_settings_that_cannot_be_relaxed_are_refused() {
    let ok = RelaxConfig::default();
    let with_step = |step_size| RelaxConfig {
        step_size,
        ..RelaxConfig::default()
    };
    let nan_cutoff = RelaxConfig {
        cutoff_multiplier: f32::NAN,
        ..RelaxConfig::default()
    };
    let two = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let cases = [
        (
            vec![0.0; 7],
            ok.clone(),
            "points must hold three coordinates per point, got 7 values",
        ),
        (
            vec![1.0, 0.0, 0.0, 0.0, f32::NAN, 0.0],
            ok,
            "point 1 has length NaN, which cannot be scaled to unit length",
        ),
        (
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            with_step(0.0),
            "point 0 has length 0, which cannot be scaled to unit length",
        ),
        (
            two.clone(),
            with_step(f32::NAN),
            "step_size = NaN is not finite, or too large to step by",
        ),
        (
            two.clone(),
            with_step(-1e19),
            "step_size = -10000000000000000000 is not finite, or too large to step by",
        ),
        (two, nan_cutoff, "cutoff_multiplier is NaN"),
    ];
    for (points, config, message) in cases {
        let mut relaxed = points.clone();
        let error = relax_sphere_points(&mut relaxed, &config).unwrap_err();
        assert_eq!(error.to_string(), message);
        let bits = |p: &[f32]| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&relaxed),
            bits(&points),
            "a refused call moved a point"
        );
    }
}

#[test]
fn a_large_step_stays_on_the_sphere() {
    // Near the largest step accepted, whose square still fits an `f32`.
    let config = RelaxConfig {
        step_size: 1e18,
        iterations: 3,
        seed: Some(1),
        ..Default::default()
    };
    let points = evenly_distributed_sphere_points(50, &config).unwrap();
    assert_unit_norm(&points, 1e-5);
}

#[test]
fn more_points_than_the_bound_are_refused() {
    let n = MAX_SPHERE_POINTS + 1;
    let refused = Err(SpherePointsError::TooManyPoints { n });
    assert_eq!(random_sphere_points(n, Some(1)), refused);
    // No iterations, so that this fails rather than runs on without the bound.
    let config = RelaxConfig {
        iterations: 0,
        ..Default::default()
    };
    assert_eq!(evenly_distributed_sphere_points(n, &config), refused);
    assert_eq!(
        SpherePointsError::TooManyPoints { n }.to_string(),
        "n = 16777217 exceeds the 16777216 sphere points supported"
    );
}

/// One relaxation step of every point against every other, summed in `f64` with
/// no neighbor lookup.
fn step_against_every_point(points: &[f32], step_size: f64) -> Vec<f64> {
    let p: Vec<[f64; 3]> = points
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| c.map(f64::from))
        .collect();
    let step = step_size * (4.0 * std::f64::consts::PI / p.len() as f64).sqrt();
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut out = Vec::new();
    for (i, a) in p.iter().enumerate() {
        let mut force = [0.0f64; 3];
        for (_, b) in p.iter().enumerate().filter(|&(j, _)| j != i) {
            let away = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            let r2 = dot(away, away);
            for c in 0..3 {
                force[c] += away[c] / (r2 * r2.sqrt());
            }
        }
        let radial = dot(force, *a);
        let tangent: [f64; 3] = std::array::from_fn(|c| force[c] - radial * a[c]);
        let length = dot(tangent, tangent).sqrt();
        let moved: [f64; 3] = std::array::from_fn(|c| a[c] + step * tangent[c] / length);
        let norm = dot(moved, moved).sqrt();
        out.extend(moved.map(|v| v / norm));
    }
    out
}

#[test]
fn an_infinite_cutoff_repels_from_every_point() {
    let start = random_sphere_points(300, Some(5)).unwrap();
    let step_size = 0.5;
    let want = step_against_every_point(&start, f64::from(step_size));
    let largest_gap = |cutoff_multiplier| {
        let mut points = start.clone();
        let config = RelaxConfig {
            iterations: 1,
            step_size,
            cutoff_multiplier,
            seed: None,
        };
        relax_sphere_points(&mut points, &config).unwrap();
        points
            .iter()
            .zip(&want)
            .map(|(&got, want)| (f64::from(got) - want).abs())
            .fold(0.0, f64::max)
    };
    assert!(largest_gap(f32::INFINITY) < 1e-4);
    // The default cutoff leaves points out, so the bar above can tell.
    assert!(largest_gap(5.0) > 1e-3);
}
