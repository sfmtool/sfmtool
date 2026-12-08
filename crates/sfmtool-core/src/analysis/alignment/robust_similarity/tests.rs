// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The robust weighted fit on synthetic correspondences whose true similarity
//! is known.

use nalgebra::{Point3, Vector3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use super::*;
use crate::RotQuaternion;

/// A similarity with a rotation about a slanted axis, a translation and a
/// scale of 2.
fn truth() -> Se3Transform {
    Se3Transform::new(
        RotQuaternion::from_axis_angle(Vector3::new(0.3, -0.7, 0.6), 0.9).unwrap(),
        Vector3::new(4.0, -2.5, 1.25),
        2.0,
    )
}

/// A point uniformly in a box of half-size `half` about the origin.
fn place(rng: &mut StdRng, half: f64) -> Point3<f64> {
    Point3::new(
        rng.random_range(-half..half),
        rng.random_range(-half..half),
        rng.random_range(-half..half),
    )
}

/// A displacement of length about `sigma` in a random direction.
fn noise(rng: &mut StdRng, sigma: f64) -> Vector3<f64> {
    Vector3::new(
        rng.random_range(-1.0..1.0),
        rng.random_range(-1.0..1.0),
        rng.random_range(-1.0..1.0),
    ) * sigma
}

/// `count` correspondences of `truth` with noise of `sigma` on each side, in
/// a box of half-size `half`.
fn noisy(rng: &mut StdRng, count: usize, half: f64, sigma: f64) -> Vec<WeightedCorrespondence> {
    let t = truth();
    (0..count)
        .map(|_| {
            let a = place(rng, half);
            let b = t.apply_to_point(&a);
            WeightedCorrespondence {
                source: a + noise(rng, sigma),
                target: b + noise(rng, sigma * t.scale),
                source_sigma: sigma,
                target_sigma: sigma * t.scale,
            }
        })
        .collect()
}

/// The largest distance, over `probes`, between where `fit` and `truth()`
/// put them.
fn worst_landing(fit: &Se3Transform, probes: &[Point3<f64>]) -> f64 {
    let t = truth();
    probes
        .iter()
        .map(|p| (fit.apply_to_point(p) - t.apply_to_point(p)).norm())
        .fold(0.0, f64::max)
}

fn probes() -> Vec<Point3<f64>> {
    vec![
        Point3::new(1.0, 1.0, 1.0),
        Point3::new(-1.0, 0.5, 0.0),
        Point3::new(0.0, -1.0, 1.0),
    ]
}

#[test]
fn exact_correspondences_give_the_exact_similarity_and_are_all_inliers() {
    let mut rng = StdRng::seed_from_u64(1);
    let c = noisy(&mut rng, 40, 1.0, 0.0);
    // Exact correspondences with a nominal 1-σ length.
    let c: Vec<_> = c
        .into_iter()
        .map(|c| WeightedCorrespondence {
            source_sigma: 0.01,
            target_sigma: 0.02,
            ..c
        })
        .collect();

    let fit = fit_robust_similarity(&c, true).expect("a fit");

    assert!(worst_landing(&fit.transform, &probes()) < 1e-9);
    assert!(fit.inliers.iter().all(|&i| i), "an exact pair has outliers");
}

#[test]
fn a_third_of_wrong_correspondences_does_not_move_the_fit() {
    let mut rng = StdRng::seed_from_u64(2);
    let mut c = noisy(&mut rng, 300, 1.0, 0.001);
    for k in 0..100 {
        c[3 * k].target = place(&mut rng, 5.0);
    }

    let fit = fit_robust_similarity(&c, true).expect("a fit");

    assert!(
        worst_landing(&fit.transform, &probes()) < 0.01,
        "landed {} off",
        worst_landing(&fit.transform, &probes())
    );
    let wrong_kept = (0..100).filter(|k| fit.inliers[3 * k]).count();
    assert!(wrong_kept <= 2, "{wrong_kept} wrong correspondences kept");
    let right_kept = (0..300).filter(|i| i % 3 != 0 && fit.inliers[*i]).count();
    assert!(
        right_kept >= 190,
        "only {right_kept} of 200 right ones kept"
    );
}

/// Correspondences as a reconstruction of an object before a distant
/// background gives them: half at distances 1 to 3 from the source's origin,
/// half at 10 to 30. The 1-σ length grows with the square of the distance, as
/// a triangulated point's does (`0.01·d²` in the source, twice that in the
/// target), and the target places are pushed away from the centre by a warp
/// that grows with the cube of the distance (`0.001·d³`), so that the far
/// places, with the most leverage, fit a scale 10 % to 90 % too large while the
/// near ones hold the truth to within 1 %.
fn depth_warped(rng: &mut StdRng) -> Vec<WeightedCorrespondence> {
    let t = truth();
    let centre = t.apply_to_point(&Point3::origin());
    (0..400)
        .map(|i| {
            let d = if i % 2 == 0 {
                rng.random_range(1.0..3.0)
            } else {
                rng.random_range(10.0..30.0)
            };
            let a = Point3::from(noise(rng, 1.0).normalize() * d);
            let b = t.apply_to_point(&a);
            let warp = (b - centre).normalize() * 0.001 * d.powi(3) * t.scale;
            let sigma = 0.01 * d * d;
            WeightedCorrespondence {
                source: a,
                target: b + warp + noise(rng, sigma * t.scale),
                source_sigma: sigma,
                target_sigma: sigma * t.scale,
            }
        })
        .collect()
}

#[test]
fn the_weights_let_the_well_placed_correspondences_set_the_scale() {
    let mut rng = StdRng::seed_from_u64(3);
    let c = depth_warped(&mut rng);

    let weighted = fit_robust_similarity(&c, true).expect("a fit");
    assert!(
        (weighted.transform.scale / 2.0 - 1.0).abs() < 0.02,
        "weighted scale {}",
        weighted.transform.scale
    );

    // The same correspondences with one uncertainty for all: the far ones,
    // with the most leverage, set the scale.
    let uniform: Vec<_> = c
        .iter()
        .map(|c| WeightedCorrespondence {
            source_sigma: 1.0,
            target_sigma: 1.0,
            ..*c
        })
        .collect();
    let plain = fit_robust_similarity(&uniform, true).expect("a fit");
    assert!(
        (plain.transform.scale / 2.0 - 1.0).abs() > 0.1,
        "uniform scale {}",
        plain.transform.scale
    );
}

#[test]
fn the_fit_of_the_swapped_correspondences_is_the_inverse() {
    let mut rng = StdRng::seed_from_u64(4);
    let mut c = depth_warped(&mut rng);
    for k in 0..30 {
        c[7 * k].target = place(&mut rng, 20.0);
    }
    let swapped: Vec<_> = c.iter().map(WeightedCorrespondence::swapped).collect();

    let forward = fit_robust_similarity(&c, true).expect("a fit");
    let backward = fit_robust_similarity(&swapped, true).expect("a fit");

    let round_trip = |p: &Point3<f64>| {
        (backward
            .transform
            .apply_to_point(&forward.transform.apply_to_point(p))
            - p)
            .norm()
    };
    let worst = c.iter().map(|c| round_trip(&c.source)).fold(0.0, f64::max);
    assert!(worst < 1e-9, "B→A after A→B moves a point by {worst}");
    assert_eq!(forward.inliers, backward.inliers);
}

#[test]
fn a_rigid_fit_keeps_the_scale_at_one() {
    let mut rng = StdRng::seed_from_u64(5);
    let c = noisy(&mut rng, 50, 1.0, 0.001);
    let fit = fit_robust_similarity(&c, false).expect("a fit");
    assert_eq!(fit.transform.scale, 1.0);
}

#[test]
fn three_correspondences_that_are_not_on_a_line_are_enough() {
    let mut rng = StdRng::seed_from_u64(6);
    let c = noisy(&mut rng, 3, 1.0, 0.0);
    let c: Vec<_> = c
        .into_iter()
        .map(|c| WeightedCorrespondence {
            source_sigma: 0.01,
            target_sigma: 0.02,
            ..c
        })
        .collect();
    let fit = fit_robust_similarity(&c, true).expect("a fit");
    assert!(worst_landing(&fit.transform, &probes()) < 1e-9);
}

#[test]
fn too_few_or_collinear_correspondences_are_refused_with_a_reason() {
    let along = |x: f64| WeightedCorrespondence {
        source: Point3::new(x, 0.0, 0.0),
        target: Point3::new(2.0 * x, 1.0, 0.0),
        source_sigma: 1.0,
        target_sigma: 1.0,
    };
    let two = [along(0.0), along(1.0)];
    let err = fit_robust_similarity(&two, true).unwrap_err();
    assert_eq!(err, RobustFitError::TooFew { count: 2 });
    assert!(err.to_string().contains("at least 3"), "{err}");

    let line: Vec<_> = (0..20).map(|i| along(f64::from(i))).collect();
    let err = fit_robust_similarity(&line, true).unwrap_err();
    assert_eq!(err, RobustFitError::Collinear { count: 20 });
    assert!(err.to_string().contains("one line"), "{err}");
}

#[test]
fn a_correspondence_that_is_not_finite_is_refused() {
    let mut rng = StdRng::seed_from_u64(7);
    let mut c = noisy(&mut rng, 10, 1.0, 0.001);
    c[4].target_sigma = 0.0;
    assert_eq!(
        fit_robust_similarity(&c, true).unwrap_err(),
        RobustFitError::NotFinite { index: 4 }
    );
    c[4].target_sigma = 1.0;
    c[6].source.x = f64::NAN;
    assert_eq!(
        fit_robust_similarity(&c, true).unwrap_err(),
        RobustFitError::NotFinite { index: 6 }
    );
}

/// Two transforms each fitted by a different 40 % of the correspondences, and
/// a fifth fitted by both: points on the axis the two transforms differ by a
/// turn about. The second 40 % is the first turned about that axis, the same
/// source places with their targets and noise turned, so the two transforms
/// leave the same residuals and neither fits better. Under either, 60 % of the
/// correspondences fit to their noise, so the least-median stage starts from
/// whichever of the two its best-scoring sample happens to fit, which depends
/// on the samples it draws, and the reweighting keeps it there: the other 40 %
/// lie far outside the spread.
fn two_basins(rng: &mut StdRng) -> Vec<WeightedCorrespondence> {
    let first = truth();
    let turn = RotQuaternion::from_axis_angle(Vector3::new(0.0, 0.0, 1.0), 0.6).unwrap();
    // `compose` applies its receiver first: `first`, then the turn.
    let second = first.compose(&Se3Transform::new(turn.clone(), Vector3::zeros(), 1.0));
    let sigma = 0.01;
    let correspondence = |a: Point3<f64>, b: Point3<f64>| WeightedCorrespondence {
        source: a,
        target: b,
        source_sigma: sigma,
        target_sigma: sigma,
    };
    let mut c = Vec::new();
    for _ in 0..40 {
        let a = place(rng, 1.0);
        let n = noise(rng, 0.2 * sigma);
        c.push(correspondence(a, first.apply_to_point(&a) + n));
        c.push(correspondence(
            a,
            second.apply_to_point(&a) + turn.rotate_vector(&n),
        ));
    }
    let to_axis = first.inverse().unwrap();
    for _ in 0..20 {
        let a = to_axis.apply_to_point(&Point3::new(0.0, 0.0, rng.random_range(-2.0..2.0)));
        c.push(correspondence(
            a,
            first.apply_to_point(&a) + noise(rng, 0.2 * sigma),
        ));
    }
    c
}

#[test]
fn the_fit_does_not_depend_on_the_order_of_the_correspondences() {
    let mut rng = StdRng::seed_from_u64(11);
    let c = two_basins(&mut rng);
    let reference = fit_robust_similarity(&c, true).expect("a fit").transform;

    for seed in 0..8u64 {
        // The swapped correspondences in another order: their fit must be the
        // inverse of the reference, and so in the same basin.
        let mut shuffled: Vec<WeightedCorrespondence> =
            c.iter().map(WeightedCorrespondence::swapped).collect();
        let mut order = StdRng::seed_from_u64(100 + seed);
        for i in (1..shuffled.len()).rev() {
            shuffled.swap(i, order.random_range(0..=i));
        }
        let back = fit_robust_similarity(&shuffled, true)
            .expect("a fit")
            .transform;
        let worst = probes()
            .iter()
            .map(|p| (back.apply_to_point(&reference.apply_to_point(p)) - p).norm())
            .fold(0.0, f64::max);
        assert!(
            worst < 1e-9,
            "order {seed}: B→A after A→B moves a point by {worst}"
        );
    }
}

#[test]
fn residuals_within_one_pixel_of_noise_are_never_outliers() {
    // Most correspondences fit to a hundredth of their spread; a tenth are off
    // by half of it, which one pixel of noise explains. Without the floor on
    // the spread, the bar would be three times 1.48 hundredths, and those
    // would be called outliers.
    let t = truth();
    let mut rng = StdRng::seed_from_u64(12);
    let c: Vec<_> = (0..100)
        .map(|k| {
            let a = place(&mut rng, 1.0);
            let off = if k % 10 == 0 { 0.5 } else { 0.01 };
            let sigma = 0.01;
            let spread = (t.scale * sigma).hypot(sigma);
            WeightedCorrespondence {
                source: a,
                target: t.apply_to_point(&a) + Vector3::new(off * spread, 0.0, 0.0),
                source_sigma: sigma,
                target_sigma: sigma,
            }
        })
        .collect();

    let fit = fit_robust_similarity(&c, true).expect("a fit");

    assert!(fit.residual_spread < 0.1, "spread {}", fit.residual_spread);
    let outliers = fit.inliers.iter().filter(|&&i| !i).count();
    assert_eq!(outliers, 0, "{outliers} correspondences called outliers");
}

#[test]
fn a_line_only_a_few_uncertainties_wide_is_refused() {
    // A line 100 long and 0.005 wide, each of its 50 places uncertain by
    // 0.01: the spread across the line fixes the rotation about it to within
    // about a radian. Its second principal spread is 2.5·10⁻⁹ of its first,
    // above the tolerance that catches an exact line.
    let t = truth();
    let mut rng = StdRng::seed_from_u64(13);
    let near_line: Vec<_> = (0..50)
        .map(|_| {
            let a = Point3::new(
                rng.random_range(-50.0..50.0),
                rng.random_range(-2.5e-3..2.5e-3),
                rng.random_range(-2.5e-3..2.5e-3),
            );
            WeightedCorrespondence {
                source: a,
                target: t.apply_to_point(&a),
                source_sigma: 0.01,
                target_sigma: 0.02,
            }
        })
        .collect();
    assert_eq!(
        fit_robust_similarity(&near_line, true).unwrap_err(),
        RobustFitError::Collinear { count: 50 }
    );

    // The same line 2 wide is well beyond its places' uncertainty, and fits.
    let wide: Vec<_> = near_line
        .iter()
        .map(|c| {
            let a = Point3::new(c.source.x, c.source.y * 400.0, c.source.z * 400.0);
            WeightedCorrespondence {
                source: a,
                target: t.apply_to_point(&a),
                ..*c
            }
        })
        .collect();
    let fit = fit_robust_similarity(&wide, true).expect("a fit");
    assert!(worst_landing(&fit.transform, &probes()) < 1e-6);
}

#[test]
fn a_noisy_line_is_refused_however_many_places_it_has() {
    // Places on a line 100 long and 10⁻⁵ to 10⁻³ wide, each coordinate on
    // both sides moved by noise of standard deviation σ = 0.01, the σ they
    // declare. Their spread across the line is the noise, which fixes the
    // rotation about it at random however many places there are.
    let t = truth();
    let sigma = 0.01;
    let spread = sigma * 3f64.sqrt(); // a uniform noise of standard deviation σ
    for (count, width, seed) in [(200, 1e-3, 21), (50, 1e-4, 22), (20, 1e-5, 23)] {
        let mut rng = StdRng::seed_from_u64(seed);
        let c: Vec<_> = (0..count)
            .map(|_| {
                let a = Point3::new(
                    rng.random_range(-50.0..50.0),
                    rng.random_range(-width / 2.0..width / 2.0),
                    rng.random_range(-width / 2.0..width / 2.0),
                );
                WeightedCorrespondence {
                    source: a + noise(&mut rng, spread),
                    target: t.apply_to_point(&a) + noise(&mut rng, spread * t.scale),
                    source_sigma: sigma,
                    target_sigma: sigma * t.scale,
                }
            })
            .collect();
        assert_eq!(
            fit_robust_similarity(&c, true).unwrap_err(),
            RobustFitError::Collinear { count },
            "{count} places on a line {width} wide"
        );
    }
}
