// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The point-or-bearing test over a reconstruction: the same numbers as the
//! primitives called by hand, aligned to the indexes asked for, from every
//! observation source.

use nalgebra::{Matrix2x3, Point3, Vector3};

use super::*;
use crate::analysis::reprojection_noise::tests::{
    as_embedded, as_sift_only, cancel_at_each_entry, noisy_demo, reported,
};
use crate::reconstruction::triangulation::point_or_bearing::{
    bearing_score, fit_point_and_bearing,
};

/// Rays, centres and weights.
type Rays = (Vec<Vector3<f64>>, Vec<Point3<f64>>, Vec<Matrix2x3<f64>>);

/// One point's rays, centres and weights, built from its inline keypoints with
/// `observed_ray` directly.
fn rays_by_hand(recon: &SfmrReconstruction, point: usize, sigma_px: f64) -> Rays {
    let keypoints = recon.keypoints_xy().unwrap();
    let start = recon.point_set.observation_offsets[point];
    let (mut dirs, mut centers, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    for (k, obs) in recon
        .observations_for_point(point)
        .unwrap()
        .iter()
        .enumerate()
    {
        let image = &recon.image_set.images[obs.image_index as usize];
        let camera = &recon.image_set.cameras[image.camera_index as usize];
        let pixel = [
            keypoints[[start + k, 0]] as f64,
            keypoints[[start + k, 1]] as f64,
        ];
        if let Some(ray) = observed_ray(camera, &image.quaternion_wxyz, pixel, sigma_px) {
            dirs.push(ray.dir);
            centers.push(image.camera_center());
            weights.push(ray.weight);
        }
    }
    (dirs, centers, weights)
}

#[test]
fn matches_the_primitives_called_by_hand() {
    let recon = noisy_demo(40, [0.5, 0.5], 11);
    let sigma = 0.7;
    let options = PointBearingFitOptions {
        soft_l1_scale: None,
        ..PointBearingFitOptions::default()
    };
    let result = recon
        .point_or_bearing_scores(None, Some(sigma), Some(&options), &Progress::none())
        .unwrap();
    assert_eq!(result.sigma_px, sigma);
    assert_eq!(result.point_indexes, (0..40).collect::<Vec<_>>());
    let fits = result.fits.as_ref().unwrap();
    for (p, fit) in fits.iter().enumerate() {
        let (dirs, centers, weights) = rays_by_hand(&recon, p, sigma);
        assert_eq!(
            result.scores[p],
            bearing_score(&dirs, &centers, &weights).unwrap()
        );
        let start = Some(recon.point_set.points[p].position);
        assert_eq!(
            *fit,
            fit_point_and_bearing(&dirs, &centers, &weights, start, None, &options).unwrap()
        );
    }
}

#[test]
fn defaults_to_the_measured_noise_level() {
    let recon = noisy_demo(40, [0.5, 0.5], 12);
    let measured = recon
        .reprojection_noise_px(&crate::progress::Progress::none())
        .unwrap()
        .unwrap();
    let by_default = recon
        .point_or_bearing_scores(None, None, None, &Progress::none())
        .unwrap();
    let given = recon
        .point_or_bearing_scores(None, Some(measured), None, &Progress::none())
        .unwrap();
    assert_eq!(by_default.sigma_px, measured);
    assert_eq!(by_default, given);
    assert!(by_default.fits.is_none());
}

#[test]
fn results_follow_the_indexes_asked_for() {
    let recon = noisy_demo(20, [0.5, 0.5], 13);
    let all = recon
        .point_or_bearing_scores(
            None,
            Some(0.5),
            Some(&PointBearingFitOptions::default()),
            &Progress::none(),
        )
        .unwrap();
    let idx = [7, 2, 7, 19];
    let some = recon
        .point_or_bearing_scores(
            Some(&idx),
            Some(0.5),
            Some(&PointBearingFitOptions::default()),
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(some.point_indexes, idx.to_vec());
    let all_fits = all.fits.unwrap();
    let some_fits = some.fits.unwrap();
    for (k, &p) in idx.iter().enumerate() {
        assert_eq!(some.scores[k], all.scores[p]);
        assert_eq!(some_fits[k], all_fits[p]);
    }
    let none = recon
        .point_or_bearing_scores(Some(&[]), Some(0.5), None, &Progress::none())
        .unwrap();
    assert!(none.scores.is_empty());
}

#[test]
fn fewer_than_two_usable_rays_gives_none() {
    let mut recon = noisy_demo(10, [0.5, 0.5], 14);
    // Point 3's first observation loses its pixel, leaving one ray.
    let row = recon.point_set.observation_offsets[3];
    if let Some(k) = recon.point_set.keypoints_xy.as_mut() {
        k[[row, 0]] = f32::NAN;
    }
    let result = recon
        .point_or_bearing_scores(
            None,
            Some(0.5),
            Some(&PointBearingFitOptions::default()),
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(result.scores[3], None);
    assert_eq!(result.fits.as_ref().unwrap()[3], None);
    assert!(result.scores[2].is_some());
    assert!(result.scores[4].is_some());
}

#[test]
fn points_at_infinity_are_scored() {
    let mut recon = noisy_demo(10, [0.5, 0.5], 15);
    recon.point_set.points[4].position = Point3::new(0.0, 0.0, 1.0);
    recon.point_set.points[4].w = 0.0;
    recon.rebuild_derived_fields();
    let options = PointBearingFitOptions::default();
    let result = recon
        .point_or_bearing_scores(None, Some(0.5), Some(&options), &Progress::none())
        .unwrap();
    // Its keypoints still say where the finite point was, so it is scored, and
    // its fit has no stored position to start from.
    let (dirs, centers, weights) = rays_by_hand(&recon, 4, 0.5);
    assert_eq!(
        result.scores[4],
        bearing_score(&dirs, &centers, &weights).unwrap()
    );
    assert!(result.scores[4].is_some());
    assert_eq!(
        result.fits.unwrap()[4],
        fit_point_and_bearing(&dirs, &centers, &weights, None, None, &options).unwrap()
    );
}

#[test]
fn every_observation_source_gives_the_same_scores() {
    let recon = noisy_demo(30, [0.5, 0.5], 16);
    let inline = recon
        .point_or_bearing_scores(None, None, None, &Progress::none())
        .unwrap();
    let embedded = as_embedded(&recon)
        .point_or_bearing_scores(None, None, None, &Progress::none())
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let from_sift = as_sift_only(&recon, &dir)
        .point_or_bearing_scores(Some(&[3, 5]), None, None, &Progress::none())
        .unwrap();
    assert_eq!(inline, embedded);
    assert_eq!(from_sift.scores, vec![inline.scores[3], inline.scores[5]]);
}

#[test]
fn refuses_what_it_cannot_run() {
    let recon = noisy_demo(5, [0.5, 0.5], 17);
    assert!(matches!(
        recon.point_or_bearing_scores(Some(&[1, 5]), None, None, &Progress::none()),
        Err(PointOrBearingError::PointIndexOutOfRange {
            index: 5,
            point_count: 5
        })
    ));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            recon.point_or_bearing_scores(None, Some(bad), None, &Progress::none()),
            Err(PointOrBearingError::InvalidNoiseLevel(_))
        ));
    }

    let mut bearings = recon.clone();
    for point in &mut bearings.point_set.points {
        point.position = Point3::new(1.0, 0.0, 0.0);
        point.w = 0.0;
    }
    bearings.rebuild_derived_fields();
    assert!(matches!(
        bearings.point_or_bearing_scores(None, None, None, &Progress::none()),
        Err(PointOrBearingError::NoNoiseLevel)
    ));
    assert!(bearings
        .point_or_bearing_scores(None, Some(0.5), None, &Progress::none())
        .is_ok());
}

#[test]
fn observation_ray_is_observed_ray_with_the_camera_centre() {
    let recon = noisy_demo(5, [0.5, 0.5], 18);
    let image_set = &recon.image_set;
    let image = &image_set.images[3];
    let camera = &image_set.cameras[image.camera_index as usize];
    let pixel = [900.0, 500.0];
    let ray = observation_ray(image_set, 3, pixel, 0.5).unwrap();
    let direct = observed_ray(camera, &image.quaternion_wxyz, pixel, 0.5).unwrap();
    assert_eq!(ray.dir, direct.dir);
    assert_eq!(ray.weight, direct.weight);
    assert_eq!(ray.center, image.camera_center());

    assert_eq!(observation_ray(image_set, 99, pixel, 0.5), None);
    assert_eq!(observation_ray(image_set, 3, [f64::NAN, 500.0], 0.5), None);
    assert_eq!(observation_ray(image_set, 3, pixel, 0.0), None);
}

#[test]
fn track_rays_keeps_one_track_per_input_track() {
    let recon = noisy_demo(5, [0.5, 0.5], 19);
    let image_set = &recon.image_set;
    let observations = [
        (0, [900.0, 500.0]),
        (1, [950.0, 520.0]),
        (2, [f64::NAN, 0.0]),
        (5, [960.0, 540.0]),
    ];
    // Track 0 has two rays, track 1 none, track 2 one usable of two.
    let rays = track_rays(image_set, &observations, &[0, 2, 2, 4], 0.5).unwrap();
    assert_eq!(rays.offsets, vec![0, 2, 2, 3]);
    assert_eq!(rays.dirs.len(), 3);
    let last = observation_ray(image_set, 5, [960.0, 540.0], 0.5).unwrap();
    assert_eq!(
        (rays.dirs[2], rays.centers[2], rays.weights[2]),
        (last.dir, last.center, last.weight)
    );
    let scores =
        bearing_score_batch(&rays.dirs, &rays.centers, &rays.offsets, &rays.weights).unwrap();
    assert!(scores[0].is_some());
    assert_eq!(scores[1], None);
    assert_eq!(scores[2], None);
    assert_eq!(
        track_rays(image_set, &[], &[0], 0.5).unwrap().offsets,
        vec![0]
    );
}

#[test]
fn track_rays_refuses_offsets_that_do_not_fit_the_observations() {
    let recon = noisy_demo(5, [0.5, 0.5], 19);
    let observations = [(0, [900.0, 500.0]), (1, [950.0, 520.0])];
    assert_eq!(
        track_rays(&recon.image_set, &observations, &[0, 2, 1], 0.5).unwrap_err(),
        PointBearingInputError::OffsetsDecreasing {
            index: 2,
            value: 1,
            previous: 2
        }
    );
    assert_eq!(
        track_rays(&recon.image_set, &observations, &[0, 3], 0.5).unwrap_err(),
        PointBearingInputError::OffsetsPastRays { last: 3, rays: 2 }
    );
}

/// Rays from three cameras on a line to `target`, weighted for an isotropic
/// angular noise of a milliradian.
fn rays_to_target(target: Point3<f64>) -> Rays {
    let centers = vec![
        Point3::new(-1.0, 0.0, 0.0),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
    ];
    let dirs: Vec<Vector3<f64>> = centers.iter().map(|c| (target - c).normalize()).collect();
    let weights = dirs
        .iter()
        .map(|d| crate::reconstruction::triangulation::isotropic_ray_weight(d, 1e-3))
        .collect();
    (dirs, centers, weights)
}

#[test]
fn a_usable_point_is_in_front_and_beyond_the_minimum_depth() {
    let (dirs, centers, _) = rays_to_target(Point3::new(0.0, 0.0, 10.0));
    let usable = |x: Point3<f64>, min_depth: f64| is_usable_point(&x, &dirs, &centers, min_depth);
    assert!(usable(Point3::new(0.0, 0.0, 10.0), 0.1));
    // Behind the cameras.
    assert!(!usable(Point3::new(0.0, 0.0, -10.0), 0.1));
    // In front, but nearer a camera centre than the minimum depth.
    assert!(!usable(Point3::new(0.0, 0.0, 10.0), 20.0));
    // Not a point at all.
    assert!(!usable(Point3::new(f64::NAN, 0.0, 10.0), 0.1));
}

#[test]
fn the_usable_fit_keeps_only_a_point_that_clears_the_rule() {
    let target = Point3::new(0.0, 0.0, 10.0);
    let (dirs, centers, weights) = rays_to_target(target);
    let placed = fit_usable_point(&dirs, &centers, &weights, None, 0.1, 25.0).unwrap();
    let fit = placed.fit.expect("three rays fit");
    assert!(fit.depth_likelihood_ratio >= 25.0);
    assert!((placed.point.expect("a usable point") - target).norm() < 1e-6);

    // The same fit, refused by the minimum depth and by a threshold above its
    // likelihood ratio.
    let deep = fit_usable_point(&dirs, &centers, &weights, None, 50.0, 25.0).unwrap();
    assert_eq!(deep.fit, placed.fit);
    assert_eq!(deep.point, None);
    let high = fit.depth_likelihood_ratio * 2.0;
    assert_eq!(
        fit_usable_point(&dirs, &centers, &weights, None, 0.1, high)
            .unwrap()
            .point,
        None
    );
    // A threshold of 0 asks nothing of the likelihood ratio.
    assert!(fit_usable_point(&dirs, &centers, &weights, None, 0.1, 0.0)
        .unwrap()
        .point
        .is_some());
}

/// A soft-L1 scale the fit cannot use is refused through the reconstruction's
/// test, and rays that do not fit together through the usable-point fit.
#[test]
fn bad_fit_input_is_refused() {
    let recon = noisy_demo(5, [0.5, 0.5], 17);
    let bad = PointBearingFitOptions {
        soft_l1_scale: Some(-1.0),
        ..PointBearingFitOptions::default()
    };
    let err = recon
        .point_or_bearing_scores(None, Some(0.5), Some(&bad), &Progress::none())
        .unwrap_err();
    assert!(
        matches!(err, PointOrBearingError::Fit(PointBearingInputError::SoftL1Scale(s)) if s == -1.0),
        "{err:?}"
    );

    let (dirs, centers, weights) = rays_to_target(Point3::new(0.0, 0.0, 10.0));
    assert_eq!(
        fit_usable_point(&dirs, &centers, &weights[..2], None, 0.1, 25.0).unwrap_err(),
        PointBearingInputError::WeightsLength {
            weights: 2,
            rays: 3
        }
    );
}

// ── Progress and cancellation ───────────────────────────────────────────

fn is_cancelled<T>(result: &Result<T, PointOrBearingError>) -> bool {
    matches!(
        result,
        Err(PointOrBearingError::Reconstruction(
            ReconstructionError::Cancelled
        ))
    )
}

/// The counts of `total` items of `unit` from none up to all, one at a time.
fn one_at_a_time(total: usize, unit: &str) -> impl Iterator<Item = String> + '_ {
    (0..=total).map(move |k| format!("{k}/{total} {unit}"))
}

/// The scores report each stage as a phase with its count, the fraction
/// running once from the start to the end, and give what they give unwatched.
#[test]
fn the_scores_report_their_phases_and_counts() {
    let recon = noisy_demo(20, [0.5, 0.5], 21);
    let dir = tempfile::tempdir().unwrap();
    let sift_only = as_sift_only(&recon, &dir);
    let options = PointBearingFitOptions::default();
    let (result, seen) = reported(None, |p| {
        sift_only.point_or_bearing_scores(None, None, Some(&options), p)
    });
    assert_eq!(
        result.unwrap(),
        recon
            .point_or_bearing_scores(None, None, Some(&options), &Progress::none())
            .unwrap()
    );
    let mut expected = vec!["> read pixels".to_string()];
    expected.extend(one_at_a_time(recon.image_count(), "images"));
    for entry in [
        "> residuals",
        "0/40 observations",
        "40/40 observations",
        "> score points",
        "0/20 points",
        "20/20 points",
        "> fit points",
        "0/20 points",
        "20/20 points",
    ] {
        expected.push(entry.to_string());
    }
    assert_eq!(seen.entries, expected);
    seen.check_fraction();

    // With inline pixels, a given noise level and no fit, scoring is the only
    // stage with a share of the range.
    let (_, seen) = reported(None, |p| {
        recon.point_or_bearing_scores(Some(&[3, 5]), Some(0.5), None, p)
    });
    assert_eq!(
        seen.entries,
        [
            "> read pixels",
            "> score points",
            "0/2 points",
            "2/2 points"
        ]
    );
    seen.check_fraction();
    assert_eq!(seen.fractions[0], 0.0);
}

/// A cancel in any stage stops the scores there with the crate's own error.
#[test]
fn the_scores_are_cancelled_in_every_phase() {
    let recon = noisy_demo(20, [0.5, 0.5], 22);
    let dir = tempfile::tempdir().unwrap();
    let sift_only = as_sift_only(&recon, &dir);
    let options = PointBearingFitOptions::default();
    // Every point fits in one block, so the count that opens the fits is the
    // first entry with no read of the flag after it.
    cancel_at_each_entry(
        "0/20 points",
        |p| sift_only.point_or_bearing_scores(None, None, Some(&options), p),
        |result, at| assert!(is_cancelled(&result), "cancelled at {at}"),
    );
}

/// More observations than one block holds are scored and fitted in blocks,
/// each counted, with a read of the cancel flag between them, and give the
/// scores the points have on their own.
#[test]
fn many_points_are_scored_and_fitted_in_blocks() {
    let recon = noisy_demo(20, [0.5, 0.5], 23);
    // Two observations a point: 280,000 of them, over one block of 262,144.
    let count = 140_000;
    let first_block = PARALLEL_OBSERVATION_BLOCK / 2;
    let indexes: Vec<usize> = (0..count).map(|k| k % 20).collect();
    let options = PointBearingFitOptions {
        max_iterations: 1,
        ..PointBearingFitOptions::default()
    };
    let score = |p: &Progress<'_>| {
        recon.point_or_bearing_scores(Some(&indexes), Some(0.5), Some(&options), p)
    };
    let (result, seen) = reported(None, score);
    let result = result.unwrap();
    let counts = [0, first_block, count].map(|k| format!("{k}/{count} points"));
    assert_eq!(seen.entries[1], "> score points");
    assert_eq!(seen.entries[2..5], counts);
    assert_eq!(seen.entries[5], "> fit points");
    assert_eq!(seen.entries[6..], counts);
    seen.check_fraction();
    let alone = recon
        .point_or_bearing_scores(None, Some(0.5), Some(&options), &Progress::none())
        .unwrap();
    let (fits, fits_alone) = (result.fits.unwrap(), alone.fits.unwrap());
    assert_eq!(result.scores.len(), count);
    assert_eq!(fits.len(), count);
    for (k, &p) in indexes.iter().enumerate() {
        assert_eq!(result.scores[k], alone.scores[p]);
        assert_eq!(fits[k], fits_alone[p]);
    }
    // Cancelled as the first block of either stage is counted, the second
    // block is not started.
    for at in [2, 6] {
        let (result, stopped) = reported(Some(at), score);
        assert!(is_cancelled(&result));
        assert_eq!(stopped.entries.len(), at + 1);
    }
}
