// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The decision steps on synthetic residuals whose right answer is known: the
//! noise estimate, the image classes, the mismatch test and the track test,
//! with their margins, protected observations, points at infinity and
//! refusals. The plain solve's tests are in `bundle_adjust/tests/solve.rs`,
//! beside the kernel's scenes they run on.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;

use super::*;
use crate::numeric::median;

/// One observation: its image, its point and its residual norm.
type Obs = (u32, u32, f64);

/// The arrays of a list of observations.
fn split(obs: &[Obs]) -> (Vec<f64>, Vec<u32>, Vec<u32>) {
    (
        obs.iter().map(|o| o.2).collect(),
        obs.iter().map(|o| o.0).collect(),
        obs.iter().map(|o| o.1).collect(),
    )
}

/// `n` residual norms of two-dimensional Gaussian residuals of per-axis
/// spread `sigma`.
fn gaussian_norms(rng: &mut StdRng, n: usize, sigma: f64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let x: f64 = rng.sample(StandardNormal);
            let y: f64 = rng.sample(StandardNormal);
            sigma * x.hypot(y)
        })
        .collect()
}

/// `per_image` Gaussian observations in each of `n_img` images, from image
/// `first_img` on, each of its own point from `first_pt` on.
fn gaussian_images(
    rng: &mut StdRng,
    first_img: u32,
    n_img: u32,
    per_image: usize,
    first_pt: u32,
    sigma: f64,
) -> Vec<Obs> {
    let mut out = Vec::new();
    for img in first_img..first_img + n_img {
        for r in gaussian_norms(rng, per_image, sigma) {
            out.push((img, first_pt + out.len() as u32, r));
        }
    }
    out
}

/// A noise estimate of `sigma` for the capture and for each of `n_img`
/// images.
fn flat_noise(sigma: f64, n_img: usize) -> MedianNoise {
    MedianNoise {
        sigma_px: Some(sigma),
        image_sigma_px: vec![Some(sigma); n_img],
        image_observations: vec![0; n_img],
        observations: 0,
    }
}

/// The largest point index in `obs`, plus one.
fn n_points(obs: &[Obs]) -> usize {
    obs.iter().map(|o| o.1 as usize + 1).max().unwrap_or(0)
}

#[test]
fn the_median_norm_constant_is_the_square_root_of_two_ln_two() {
    let exact = (2.0 * std::f64::consts::LN_2).sqrt();
    assert!((MEDIAN_NORM_PER_SIGMA - exact).abs() < 1e-15);
}

#[test]
fn sigma_is_the_noise_of_gaussian_residuals() {
    let mut rng = StdRng::seed_from_u64(7);
    let obs = gaussian_images(&mut rng, 0, 10, 400, 0, 0.5);
    let (r, img, pt) = split(&obs);
    let inclusion = Inclusion::everything(obs.len(), n_points(&obs), 10);
    let noise = median_noise(
        &r,
        &img,
        &pt,
        &inclusion,
        1e-4,
        &MedianNoiseOptions::default(),
    )
    .unwrap();
    // The sample median of N Rayleigh norms, divided by √(2 ln 2), has a
    // relative standard error of about 0.72/√N: 1.1% at N = 4000. 5% is over
    // four standard errors.
    let sigma = noise.sigma_px.unwrap();
    assert!((sigma / 0.5 - 1.0).abs() < 0.05, "sigma {sigma}");
    assert_eq!(noise.observations, 4000);
    assert_eq!(noise.image_observations, vec![400; 10]);
    for s in &noise.image_sigma_px {
        let s = s.unwrap();
        assert!(s >= sigma);
        // N = 400: a relative standard error of 3.6%; 15% is over four.
        assert!((s / 0.5 - 1.0).abs() < 0.15, "image sigma {s}");
    }
}

#[test]
fn sigma_is_not_moved_by_a_stuck_image_or_set_aside_residuals() {
    let mut rng = StdRng::seed_from_u64(11);
    let clean = gaussian_images(&mut rng, 0, 10, 400, 0, 0.5);
    let n_clean_pt = n_points(&clean) as u32;
    let mut obs = clean.clone();
    // Image 10, stuck, with every residual large.
    for k in 0..400 {
        obs.push((10, n_clean_pt + k, 50.0));
    }
    let set_aside_from = obs.len();
    // 100 mismatches set aside in image 0.
    for k in 0..100 {
        obs.push((0, n_clean_pt + 400 + k, 100.0));
    }
    let excluded_from = obs.len();
    // 50 observations the caller excluded, in image 1.
    for k in 0..50 {
        obs.push((1, n_clean_pt + 500 + k, 100.0));
    }
    // A point set aside, seen in images 1 and 2.
    let set_aside_point = n_clean_pt + 550;
    obs.push((1, set_aside_point, 80.0));
    obs.push((2, set_aside_point, 80.0));
    // 50 included observations with no valid residual, in image 3.
    for k in 0..50 {
        obs.push((3, n_clean_pt + 551 + k, f64::INFINITY));
    }
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(obs.len(), n_points(&obs), 11);
    inclusion.images[10] = ImageClass::Stuck;
    for o in set_aside_from..excluded_from {
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    for o in excluded_from..excluded_from + 50 {
        inclusion.observations[o] = ObservationInclusion::Excluded;
    }
    inclusion.points[set_aside_point as usize] = PointInclusion::Inconsistent;
    let options = MedianNoiseOptions::default();
    let noise = median_noise(&r, &img, &pt, &inclusion, 1e-4, &options).unwrap();

    let (cr, cimg, cpt) = split(&clean);
    let clean_inclusion = Inclusion::everything(clean.len(), clean.len(), 11);
    let reference = median_noise(&cr, &cimg, &cpt, &clean_inclusion, 1e-4, &options).unwrap();
    assert_eq!(noise.sigma_px, reference.sigma_px);
    assert_eq!(noise.observations, 4000);
    // Image 0's own σ reads its 400 included observations, not the 100
    // mismatches.
    assert_eq!(noise.image_observations[0], 400);
    assert_eq!(noise.image_sigma_px[0], reference.image_sigma_px[0]);
    // The stuck image's own σ is still measured, for the mismatch test.
    assert_eq!(noise.image_observations[10], 400);
    assert!((noise.image_sigma_px[10].unwrap() - 50.0 / MEDIAN_NORM_PER_SIGMA).abs() < 1e-12);
}

#[test]
fn an_image_sigma_is_floored_at_the_capture_sigma_and_needs_enough_observations() {
    let mut rng = StdRng::seed_from_u64(3);
    let mut obs = gaussian_images(&mut rng, 0, 10, 400, 0, 0.5);
    let sharp = gaussian_images(&mut rng, 10, 1, 400, obs.len() as u32, 0.1);
    obs.extend(sharp);
    let blurred_from = obs.len();
    let blurred = gaussian_images(&mut rng, 11, 1, 400, obs.len() as u32, 2.0);
    obs.extend(blurred);
    let few = gaussian_images(&mut rng, 12, 1, 9, obs.len() as u32, 2.0);
    obs.extend(few);
    // Image 13 has no observation.
    let (r, img, pt) = split(&obs);
    let inclusion = Inclusion::everything(obs.len(), n_points(&obs), 14);
    let noise = median_noise(
        &r,
        &img,
        &pt,
        &inclusion,
        1e-4,
        &MedianNoiseOptions::default(),
    )
    .unwrap();
    let sigma = noise.sigma_px.unwrap();
    // The sharp image's own σ is under the capture's: it reads the capture's.
    assert_eq!(noise.image_sigma_px[10], Some(sigma));
    // The blurred image's own σ is over it: it reads its own.
    let own = median(&r[blurred_from..blurred_from + 400]) / MEDIAN_NORM_PER_SIGMA;
    assert!(own > 1.5 * sigma);
    assert_eq!(noise.image_sigma_px[11], Some(own));
    // Nine observations, under the default ten: the capture's.
    assert_eq!(noise.image_observations[12], 9);
    assert_eq!(noise.image_sigma_px[12], Some(sigma));
    // With a minimum of nine, its own.
    let nine = median_noise(
        &r,
        &img,
        &pt,
        &inclusion,
        1e-4,
        &MedianNoiseOptions {
            min_image_observations: 9,
        },
    )
    .unwrap();
    assert!(nine.image_sigma_px[12].unwrap() > sigma);
    // No observation: the capture's.
    assert_eq!(noise.image_observations[13], 0);
    assert_eq!(noise.image_sigma_px[13], Some(sigma));
}

#[test]
fn sigma_is_never_under_the_keypoint_resolution() {
    let obs: Vec<Obs> = (0..20).map(|k| (0, k, 0.0)).collect();
    let (r, img, pt) = split(&obs);
    let inclusion = Inclusion::everything(20, 20, 1);
    let noise = median_noise(
        &r,
        &img,
        &pt,
        &inclusion,
        2e-4,
        &MedianNoiseOptions::default(),
    )
    .unwrap();
    assert_eq!(noise.sigma_px, Some(2e-4));
    assert_eq!(noise.image_sigma_px, vec![Some(2e-4)]);
}

#[test]
fn a_misplaced_image_is_stuck_against_the_capture_sigma() {
    let mut rng = StdRng::seed_from_u64(5);
    let mut obs = gaussian_images(&mut rng, 0, 10, 200, 0, 0.5);
    let misplaced_from = obs.len();
    // Image 10 is misplaced: every residual is 15 px and more.
    let far = gaussian_norms(&mut rng, 200, 2.0);
    for (k, d) in far.into_iter().enumerate() {
        obs.push((10, (misplaced_from + k) as u32, 15.0 + d));
    }
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(obs.len(), n_points(&obs), 11);
    let noise = median_noise(
        &r,
        &img,
        &pt,
        &inclusion,
        1e-4,
        &MedianNoiseOptions::default(),
    )
    .unwrap();
    let options = ImageClassOptions::default();
    let classes = classify_images(&r, &img, &pt, None, &noise, &mut inclusion, &options).unwrap();
    assert_eq!(inclusion.images[10], ImageClass::Stuck);
    assert_eq!(classes.inlier_fraction[10], 0.0);
    assert_eq!(classes.changed, vec![10]);
    for i in 0..10 {
        assert_eq!(inclusion.images[i], ImageClass::Fitting, "image {i}");
    }
    // Its own σ would hide it: nearly all of its residuals are within 5 of
    // its own σ, over the stuck bar.
    let own = noise.image_sigma_px[10].unwrap();
    let within_own = r[misplaced_from..]
        .iter()
        .filter(|&&x| x <= options.inlier_sigmas * own)
        .count() as f64
        / 200.0;
    assert!(within_own > options.stuck_fraction, "{within_own}");

    // The next pass measures σ without the stuck image, back to the clean
    // capture's.
    let again = median_noise(
        &r,
        &img,
        &pt,
        &inclusion,
        1e-4,
        &MedianNoiseOptions::default(),
    )
    .unwrap();
    let clean = median(&r[..misplaced_from]) / MEDIAN_NORM_PER_SIGMA;
    assert_eq!(again.sigma_px, Some(clean));
    assert!(again.sigma_px.unwrap() < noise.sigma_px.unwrap());
}

#[test]
fn an_image_with_too_few_observations_is_unconstrained_not_stuck() {
    let mut obs = Vec::new();
    // Image 0: fitting, 20 observations within the test.
    for k in 0..20 {
        obs.push((0, k, 0.5));
    }
    // Image 1: 5 observations of finite points, all far off.
    for k in 0..5 {
        obs.push((1, 20 + k, 100.0));
    }
    // Image 2: no observation.
    // Image 3: 6 observations, all far off: stuck.
    for k in 0..6 {
        obs.push((3, 25 + k, 100.0));
    }
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(obs.len(), n_points(&obs), 4);
    let classes = classify_images(
        &r,
        &img,
        &pt,
        None,
        &flat_noise(1.0, 4),
        &mut inclusion,
        &ImageClassOptions::default(),
    )
    .unwrap();
    assert_eq!(
        inclusion.images,
        vec![
            ImageClass::Fitting,
            ImageClass::Unconstrained,
            ImageClass::Unconstrained,
            ImageClass::Stuck
        ]
    );
    assert_eq!(classes.observations_of_finite_points, vec![20, 5, 0, 6]);
    assert_eq!(classes.inlier_fraction[1], 0.0);
    assert!(classes.inlier_fraction[2].is_nan());
    assert_eq!(classes.changed, vec![1, 2, 3]);
}

#[test]
fn an_image_turned_until_its_points_are_behind_it_is_stuck() {
    let mut obs: Vec<Obs> = (0..20).map(|k| (0, k, 0.5)).collect();
    obs.extend((0..10).map(|k| (1, 20 + k, f64::INFINITY)));
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(obs.len(), n_points(&obs), 2);
    let classes = classify_images(
        &r,
        &img,
        &pt,
        None,
        &flat_noise(1.0, 2),
        &mut inclusion,
        &ImageClassOptions::default(),
    )
    .unwrap();
    assert_eq!(inclusion.images[1], ImageClass::Stuck);
    assert_eq!(classes.observations_of_finite_points[1], 10);
    assert_eq!(classes.inlier_fraction[1], 0.0);
}

/// One image of 100 observations, `within` of them within the inlier test
/// and the rest far off.
fn image_with_share(within: usize) -> Vec<f64> {
    (0..100)
        .map(|k| if k < within { 0.1 } else { 100.0 })
        .collect()
}

#[test]
fn the_stuck_margin_holds_an_image_near_the_bar() {
    let img = vec![0u32; 100];
    let pt: Vec<u32> = (0..100).collect();
    let noise = flat_noise(1.0, 1);
    let run = |options: &ImageClassOptions| {
        let mut inclusion = Inclusion::everything(100, 100, 1);
        [45, 55, 58, 62, 55, 52, 48]
            .iter()
            .map(|&within| {
                let r = image_with_share(within);
                classify_images(&r, &img, &pt, None, &noise, &mut inclusion, options).unwrap();
                inclusion.images[0]
            })
            .collect::<Vec<_>>()
    };
    use ImageClass::{Fitting, Stuck};
    // Stuck under 0.5; out of it only at 0.6; back in only under 0.5.
    assert_eq!(
        run(&ImageClassOptions::default()),
        vec![Stuck, Stuck, Stuck, Fitting, Fitting, Fitting, Stuck]
    );
    // With no margin the same shares change the class at every step across
    // the bar.
    let no_margin = ImageClassOptions {
        leave_stuck_fraction: 0.5,
        ..ImageClassOptions::default()
    };
    assert_eq!(
        run(&no_margin),
        vec![Stuck, Fitting, Fitting, Fitting, Fitting, Fitting, Stuck]
    );
}

#[test]
fn an_unconstrained_image_is_classed_afresh_once_it_has_enough_observations() {
    // Previously stuck, then unconstrained, then with enough observations
    // at a share between the bars: the margin is the stuck class's, and an
    // unconstrained image does not carry it.
    let img = vec![0u32; 100];
    let pt: Vec<u32> = (0..100).collect();
    let mut inclusion = Inclusion::everything(100, 100, 1);
    inclusion.images[0] = ImageClass::Unconstrained;
    classify_images(
        &image_with_share(55),
        &img,
        &pt,
        None,
        &flat_noise(1.0, 1),
        &mut inclusion,
        &ImageClassOptions::default(),
    )
    .unwrap();
    assert_eq!(inclusion.images[0], ImageClass::Fitting);
}

#[test]
fn mismatches_are_set_aside_only_in_fitting_images_and_points_in_the_solve() {
    let obs: Vec<Obs> = vec![
        (0, 0, 10.0),          // 0: fitting image, over: set aside
        (0, 1, 1.0),           // 1: fitting image, within: kept
        (1, 2, 10.0),          // 2: stuck image: not set aside
        (2, 3, 10.0),          // 3: unconstrained image: not set aside
        (0, 4, 10.0),          // 4: point set aside: not set aside
        (0, 5, f64::INFINITY), // 5: no valid residual: set aside
        (1, 6, 1.0),           // 6: set aside, in a stuck image, fits: re-admitted
        (0, 7, 1.0),           // 7: excluded by the caller: never re-admitted
        (2, 8, 1.0),           // 8: set aside, in an unconstrained image, fits: re-admitted
        (0, 4, 1.0),           // 9: set aside, of a point set aside, fits: re-admitted
        (1, 9, 10.0),          // 10: set aside, in a stuck image, far off: stays set aside
    ];
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(obs.len(), n_points(&obs), 3);
    inclusion.images[1] = ImageClass::Stuck;
    inclusion.images[2] = ImageClass::Unconstrained;
    inclusion.points[4] = PointInclusion::Inconsistent;
    for o in [6, 8, 9, 10] {
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    inclusion.observations[7] = ObservationInclusion::Excluded;
    let report = decide_mismatches(
        &r,
        &img,
        &pt,
        None,
        &flat_noise(1.0, 3),
        &mut inclusion,
        &MismatchOptions::default(),
    )
    .unwrap();
    assert_eq!(report.set_aside, vec![0, 5]);
    assert_eq!(report.readmitted, vec![6, 8, 9]);
    use ObservationInclusion::{Excluded, Included, Mismatch};
    assert_eq!(
        inclusion.observations,
        vec![
            Mismatch, Included, Included, Included, Included, Mismatch, Included, Excluded,
            Included, Included, Mismatch
        ]
    );
}

#[test]
fn the_mismatch_test_reads_each_image_sigma() {
    let obs: Vec<Obs> = vec![(0, 0, 7.0), (1, 1, 7.0), (1, 2, 11.0)];
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(3, 3, 2);
    let noise = MedianNoise {
        sigma_px: Some(1.0),
        image_sigma_px: vec![Some(1.0), Some(2.0)],
        image_observations: vec![0, 0],
        observations: 0,
    };
    let report = decide_mismatches(
        &r,
        &img,
        &pt,
        None,
        &noise,
        &mut inclusion,
        &MismatchOptions::default(),
    )
    .unwrap();
    // 7 is over 5 · 1 in image 0 but within 5 · 2 in image 1.
    assert_eq!(report.set_aside, vec![0, 2]);
}

#[test]
fn a_set_aside_observation_is_readmitted_under_the_margin_and_does_not_flip() {
    let (img, pt) = (vec![0u32], vec![0u32]);
    let noise = flat_noise(1.0, 1);
    let run = |options: &MismatchOptions| {
        let mut inclusion = Inclusion::everything(1, 1, 1);
        [5.1, 4.9, 5.1, 4.9, 4.5, 3.9, 4.9, 5.1]
            .iter()
            .map(|&r| {
                decide_mismatches(&[r], &img, &pt, None, &noise, &mut inclusion, options).unwrap();
                inclusion.observations[0]
            })
            .collect::<Vec<_>>()
    };
    use ObservationInclusion::{Included, Mismatch};
    assert_eq!(
        run(&MismatchOptions::default()),
        vec![Mismatch, Mismatch, Mismatch, Mismatch, Mismatch, Included, Included, Mismatch]
    );
    // With no margin the observation changes side at every step across 5σ.
    let no_margin = MismatchOptions {
        readmit_sigmas: 5.0,
        ..MismatchOptions::default()
    };
    assert_eq!(
        run(&no_margin),
        vec![Mismatch, Included, Mismatch, Included, Included, Included, Included, Mismatch]
    );
}

#[test]
fn readmission_is_reported() {
    let (img, pt) = (vec![0u32, 0], vec![0u32, 1]);
    let mut inclusion = Inclusion::everything(2, 2, 1);
    inclusion.observations = vec![ObservationInclusion::Mismatch; 2];
    let report = decide_mismatches(
        &[3.0, 4.5],
        &img,
        &pt,
        None,
        &flat_noise(1.0, 1),
        &mut inclusion,
        &MismatchOptions::default(),
    )
    .unwrap();
    assert_eq!(report.readmitted, vec![0]);
    assert!(report.set_aside.is_empty());
}

#[test]
fn a_point_with_fewer_than_two_consistent_observations_is_set_aside() {
    let obs: Vec<Obs> = vec![
        // Point 0: two of three within: kept.
        (0, 0, 0.5),
        (1, 0, 0.5),
        (2, 0, 50.0),
        // Point 1: one of three within: set aside.
        (0, 1, 0.5),
        (1, 1, 50.0),
        (2, 1, 50.0),
        // Point 2: one within, one in a stuck image, not judged: kept.
        (0, 2, 0.5),
        (4, 2, 50.0),
        // Point 3: one within, one set aside as a mismatch: set aside.
        (0, 3, 0.5),
        (1, 3, 0.5),
        // Point 4: one within, one with no valid residual: set aside.
        (0, 4, 0.5),
        (1, 4, f64::INFINITY),
        // Point 5: excluded by the caller: never tested.
        (0, 5, 50.0),
        (1, 5, 50.0),
        // Point 6: within 5 of image 3's σ of 2: kept.
        (3, 6, 7.0),
        (0, 6, 0.5),
        // Point 7: the same 7 px in image 0, whose σ is 1: set aside.
        (0, 7, 7.0),
        (1, 7, 0.5),
    ];
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(obs.len(), 8, 5);
    inclusion.images[4] = ImageClass::Stuck;
    inclusion.observations[9] = ObservationInclusion::Mismatch;
    inclusion.points[5] = PointInclusion::Excluded;
    let mut noise = flat_noise(1.0, 5);
    noise.image_sigma_px[3] = Some(2.0);
    let report = decide_tracks(
        &r,
        &img,
        &pt,
        None,
        None,
        &noise,
        &mut inclusion,
        &TrackOptions::default(),
    )
    .unwrap();
    assert_eq!(report.set_aside, vec![1, 3, 4, 7]);
    assert!(report.readmitted.is_empty());
    use PointInclusion::{Excluded, Included, Inconsistent};
    assert_eq!(
        inclusion.points,
        vec![
            Included,
            Inconsistent,
            Included,
            Inconsistent,
            Inconsistent,
            Excluded,
            Included,
            Inconsistent
        ]
    );
}

#[test]
fn a_set_aside_point_is_readmitted_under_the_margin_and_does_not_flip() {
    let (img, pt) = (vec![0u32, 1], vec![0u32, 0]);
    let noise = flat_noise(1.0, 2);
    let run = |options: &TrackOptions| {
        let mut inclusion = Inclusion::everything(2, 1, 2);
        [5.5, 4.5, 5.5, 4.5, 3.0, 4.5, 5.5]
            .iter()
            .map(|&r| {
                decide_tracks(
                    &[r, r],
                    &img,
                    &pt,
                    None,
                    None,
                    &noise,
                    &mut inclusion,
                    options,
                )
                .unwrap();
                inclusion.points[0]
            })
            .collect::<Vec<_>>()
    };
    use PointInclusion::{Included, Inconsistent};
    assert_eq!(
        run(&TrackOptions::default()),
        vec![
            Inconsistent,
            Inconsistent,
            Inconsistent,
            Inconsistent,
            Included,
            Included,
            Inconsistent
        ]
    );
    let no_margin = TrackOptions {
        readmit_sigmas: 5.0,
        ..TrackOptions::default()
    };
    assert_eq!(
        run(&no_margin),
        vec![
            Inconsistent,
            Included,
            Inconsistent,
            Included,
            Included,
            Included,
            Inconsistent
        ]
    );
}

#[test]
fn protected_observations_are_never_set_aside() {
    // The mismatch test.
    let obs: Vec<Obs> = vec![
        (0, 0, 100.0), // protected, far off: kept
        (1, 1, 100.0), // protected, set aside by hand, in a stuck image: re-admitted
        (0, 2, 100.0), // not protected: set aside
    ];
    let (r, img, pt) = split(&obs);
    let protected = [true, true, false];
    let mut inclusion = Inclusion::everything(3, 3, 2);
    inclusion.images[1] = ImageClass::Stuck;
    inclusion.observations[1] = ObservationInclusion::Mismatch;
    let report = decide_mismatches(
        &r,
        &img,
        &pt,
        Some(&protected),
        &flat_noise(1.0, 2),
        &mut inclusion,
        &MismatchOptions::default(),
    )
    .unwrap();
    assert_eq!(report.set_aside, vec![2]);
    assert_eq!(report.readmitted, vec![1]);

    // The track test.
    let obs: Vec<Obs> = vec![
        (0, 0, 100.0), // point 0's only observation, protected: kept
        (0, 1, 100.0), // point 1, set aside, holds a protected one: re-admitted
        (0, 2, 0.5),   // point 2's only observation, not protected: set aside
    ];
    let (r, img, pt) = split(&obs);
    let protected = [true, true, false];
    let mut inclusion = Inclusion::everything(3, 3, 1);
    inclusion.points[1] = PointInclusion::Inconsistent;
    let report = decide_tracks(
        &r,
        &img,
        &pt,
        Some(&protected),
        None,
        &flat_noise(1.0, 1),
        &mut inclusion,
        &TrackOptions::default(),
    )
    .unwrap();
    assert_eq!(report.set_aside, vec![2]);
    assert_eq!(report.readmitted, vec![1]);
}

#[test]
fn the_track_test_never_sets_aside_a_constrained_point() {
    // Points 0 and 1 are constrained (held or ranged: the caller owns them);
    // point 2 is not. Each has one observation far off.
    let obs: Vec<Obs> = vec![(0, 0, 100.0), (0, 1, 100.0), (0, 2, 100.0)];
    let (r, img, pt) = split(&obs);
    let constrained = [true, true, false];
    let mut inclusion = Inclusion::everything(3, 3, 1);
    inclusion.points[1] = PointInclusion::Inconsistent;
    let report = decide_tracks(
        &r,
        &img,
        &pt,
        None,
        Some(&constrained),
        &flat_noise(1.0, 1),
        &mut inclusion,
        &TrackOptions::default(),
    )
    .unwrap();
    // Point 0 stays, point 1 comes back, point 2 is set aside.
    assert_eq!(report.set_aside, vec![2]);
    assert_eq!(report.readmitted, vec![1]);
    assert_eq!(
        inclusion.points,
        [
            PointInclusion::Included,
            PointInclusion::Included,
            PointInclusion::Inconsistent
        ]
    );
    // A mask not one per point is refused.
    assert!(matches!(
        decide_tracks(
            &r,
            &img,
            &pt,
            None,
            Some(&[true]),
            &flat_noise(1.0, 1),
            &mut Inclusion::everything(3, 3, 1),
            &TrackOptions::default(),
        ),
        Err(InclusionInputError::Length { .. })
    ));
}

#[test]
fn points_at_infinity_take_part_in_every_step() {
    // σ: observations of directions are pixels like any other; the noise
    // estimate takes no mask and counts them.
    let mut obs: Vec<Obs> = Vec::new();
    // Image 0: 6 observations of finite points within the test, and 10 of
    // directions far off: stuck, since the directions count in its share.
    for k in 0..6 {
        obs.push((0, k, 0.5));
    }
    for k in 0..10 {
        obs.push((0, 6 + k, 100.0));
    }
    // Image 1: 3 of finite points and 10 of directions, all within:
    // unconstrained, since directions do not place an image.
    for k in 0..3 {
        obs.push((1, 16 + k, 0.5));
    }
    for k in 0..10 {
        obs.push((1, 6 + k, 0.5));
    }
    // Image 2: 6 finite and 10 directions, all within: fitting.
    for k in 0..6 {
        obs.push((2, 19 + k, 0.5));
    }
    for k in 0..10 {
        obs.push((2, 6 + k, 0.5));
    }
    let (r, img, pt) = split(&obs);
    let n_pt = 25;
    let at_infinity: Vec<bool> = (0..n_pt).map(|p| (6..16).contains(&p)).collect();
    let mut inclusion = Inclusion::everything(obs.len(), n_pt, 3);
    let classes = classify_images(
        &r,
        &img,
        &pt,
        Some(&at_infinity),
        &flat_noise(1.0, 3),
        &mut inclusion,
        &ImageClassOptions::default(),
    )
    .unwrap();
    assert_eq!(
        inclusion.images,
        vec![
            ImageClass::Stuck,
            ImageClass::Unconstrained,
            ImageClass::Fitting
        ]
    );
    assert_eq!(classes.observations_of_finite_points, vec![6, 3, 6]);
    assert_eq!(classes.inlier_fraction[0], 6.0 / 16.0);

    // The mismatch and track tests: a direction seen in fitting images 0 and
    // 1, one observation far off, is set aside with its mismatch; a direction
    // with two consistent observations stays.
    let obs: Vec<Obs> = vec![(0, 0, 100.0), (1, 0, 0.5), (0, 1, 0.5), (1, 1, 0.5)];
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(4, 2, 2);
    let noise = flat_noise(1.0, 2);
    let mismatches = decide_mismatches(
        &r,
        &img,
        &pt,
        None,
        &noise,
        &mut inclusion,
        &MismatchOptions::default(),
    )
    .unwrap();
    assert_eq!(mismatches.set_aside, vec![0]);
    let tracks = decide_tracks(
        &r,
        &img,
        &pt,
        None,
        None,
        &noise,
        &mut inclusion,
        &TrackOptions::default(),
    )
    .unwrap();
    assert_eq!(tracks.set_aside, vec![0]);
    assert_eq!(inclusion.points[1], PointInclusion::Included);
}

#[test]
fn with_no_valid_residual_nothing_is_judged() {
    // A solve's degenerate exit: every residual +∞.
    let obs: Vec<Obs> = (0..12).map(|k| (k % 2, k / 2, f64::INFINITY)).collect();
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(12, 6, 2);
    inclusion.images[1] = ImageClass::Stuck;
    let noise = median_noise(
        &r,
        &img,
        &pt,
        &inclusion,
        1e-4,
        &MedianNoiseOptions::default(),
    )
    .unwrap();
    assert_eq!(noise.sigma_px, None);
    assert_eq!(noise.image_sigma_px, vec![None, None]);
    assert_eq!(noise.observations, 0);
    let classes = classify_images(
        &r,
        &img,
        &pt,
        None,
        &noise,
        &mut inclusion,
        &ImageClassOptions::default(),
    )
    .unwrap();
    assert_eq!(inclusion.images, vec![ImageClass::Fitting; 2]);
    assert!(classes.inlier_fraction.iter().all(|f| f.is_nan()));
    let before = inclusion.clone();
    let mismatches = decide_mismatches(
        &r,
        &img,
        &pt,
        None,
        &noise,
        &mut inclusion,
        &MismatchOptions::default(),
    )
    .unwrap();
    let tracks = decide_tracks(
        &r,
        &img,
        &pt,
        None,
        None,
        &noise,
        &mut inclusion,
        &TrackOptions::default(),
    )
    .unwrap();
    assert_eq!(mismatches, MismatchReport::default());
    assert_eq!(tracks, TrackReport::default());
    assert_eq!(inclusion, before);
}

#[test]
fn included_observations_needs_the_observation_and_its_point() {
    let mut inclusion = Inclusion::everything(4, 2, 1);
    inclusion.observations[1] = ObservationInclusion::Mismatch;
    inclusion.points[1] = PointInclusion::Inconsistent;
    assert_eq!(
        inclusion.included_observations(&[0, 0, 1, 0]).unwrap(),
        vec![true, false, false, true]
    );
    assert!(matches!(
        inclusion.included_observations(&[0, 0, 1]),
        Err(InclusionInputError::Length { .. })
    ));
    assert_eq!(
        inclusion.included_observations(&[0, 0, 2, 0]),
        Err(InclusionInputError::PointIndex {
            observation: 2,
            point: 2,
            num_points: 2
        })
    );
}

#[test]
fn an_image_that_loses_observations_to_the_mismatch_test_recovers_them() {
    // The image sees 7 points, one more than the unconstrained minimum of 6;
    // two of its residuals are over 5σ.
    let (img, pt): (Vec<u32>, Vec<u32>) = (vec![0; 7], (0..7).collect());
    let noise = flat_noise(1.0, 1);
    let mut inclusion = Inclusion::everything(7, 7, 1);
    let round = |r: &[f64], inclusion: &mut Inclusion| {
        let classes = classify_images(
            r,
            &img,
            &pt,
            None,
            &noise,
            inclusion,
            &ImageClassOptions::default(),
        )
        .unwrap();
        let mismatches = decide_mismatches(
            r,
            &img,
            &pt,
            None,
            &noise,
            inclusion,
            &MismatchOptions::default(),
        )
        .unwrap();
        (classes, mismatches)
    };
    let far = [0.5, 0.5, 0.5, 0.5, 0.5, 10.0, 10.0];
    let (_, mismatches) = round(&far, &mut inclusion);
    assert_eq!(mismatches.set_aside, vec![5, 6]);
    // The next classification still counts the two set-aside observations:
    // the data holds 7, so the image stays fitting rather than unconstrained.
    let (classes, _) = round(&far, &mut inclusion);
    assert_eq!(classes.observations_of_finite_points, vec![7]);
    assert_eq!(inclusion.images[0], ImageClass::Fitting);
    // Once the residuals are small, the set-aside observations come back.
    let near = [0.1; 7];
    for _ in 0..3 {
        round(&near, &mut inclusion);
    }
    assert_eq!(inclusion.images[0], ImageClass::Fitting);
    assert_eq!(
        inclusion.observations,
        vec![ObservationInclusion::Included; 7]
    );
}

#[test]
fn an_image_mostly_set_aside_is_classed_by_its_data() {
    let mut obs = Vec::new();
    // Image 0: 10 observations, 8 of them set aside as mismatches and the 2
    // left within the test: fitting.
    for k in 0..10 {
        obs.push((0, k, if k < 8 { 100.0 } else { 0.5 }));
    }
    // Image 1: 10 observations, all set aside: stuck, a share of 0.
    for k in 0..10 {
        obs.push((1, 10 + k, 100.0));
    }
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(20, 20, 2);
    for o in (0..8).chain(10..20) {
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    // One observation and one point the caller excluded do not count.
    let mut with_excluded = obs.clone();
    with_excluded.push((0, 20, 0.5));
    with_excluded.push((0, 21, 0.5));
    let classes = classify_images(
        &r,
        &img,
        &pt,
        None,
        &flat_noise(1.0, 2),
        &mut inclusion,
        &ImageClassOptions::default(),
    )
    .unwrap();
    assert_eq!(classes.observations_of_finite_points, vec![10, 10]);
    assert_eq!(
        inclusion.images,
        vec![ImageClass::Fitting, ImageClass::Stuck]
    );

    let (r, img, pt) = split(&with_excluded);
    let mut inclusion = Inclusion::everything(22, 22, 2);
    for o in (0..8).chain(10..20) {
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    inclusion.observations[20] = ObservationInclusion::Excluded;
    inclusion.points[21] = PointInclusion::Excluded;
    let classes = classify_images(
        &r,
        &img,
        &pt,
        None,
        &flat_noise(1.0, 2),
        &mut inclusion,
        &ImageClassOptions::default(),
    )
    .unwrap();
    assert_eq!(classes.observations_of_finite_points, vec![10, 10]);
}

#[test]
fn an_image_mostly_set_aside_still_reads_its_own_sigma() {
    // Fitting images 0..9 at σ 0.5; image 10 with 12 observations at σ 2,
    // 9 of them set aside: 12 in the data, at the minimum of 10, so it reads
    // its own median over the 3 still included.
    let mut rng = StdRng::seed_from_u64(13);
    let mut obs = gaussian_images(&mut rng, 0, 10, 100, 0, 0.5);
    let first = obs.len();
    let residuals = [2.0, 2.5, 3.0].into_iter().chain([100.0; 9]);
    for (k, r) in residuals.enumerate() {
        obs.push((10, (first + k) as u32, r));
    }
    let (r, img, pt) = split(&obs);
    let mut inclusion = Inclusion::everything(obs.len(), n_points(&obs), 11);
    for o in first + 3..first + 12 {
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    let noise = median_noise(
        &r,
        &img,
        &pt,
        &inclusion,
        1e-4,
        &MedianNoiseOptions::default(),
    )
    .unwrap();
    assert_eq!(noise.image_observations[10], 3);
    assert_eq!(noise.image_sigma_px[10], Some(2.5 / MEDIAN_NORM_PER_SIGMA));
}

/// A valid call's arrays: two images, two points, four observations.
struct Valid {
    r: Vec<f64>,
    img: Vec<u32>,
    pt: Vec<u32>,
    inclusion: Inclusion,
    noise: MedianNoise,
}

fn valid() -> Valid {
    Valid {
        r: vec![0.5, 0.5, 0.5, 0.5],
        img: vec![0, 1, 0, 1],
        pt: vec![0, 0, 1, 1],
        inclusion: Inclusion::everything(4, 2, 2),
        noise: flat_noise(1.0, 2),
    }
}

/// Runs all four steps on `v` with default settings, the masks given, and
/// returns each one's error, checking that the two that write wrote nothing.
fn errors(
    v: &Valid,
    at_infinity: Option<&[bool]>,
    protected: Option<&[bool]>,
) -> [Option<InclusionInputError>; 4] {
    let noise = median_noise(
        &v.r,
        &v.img,
        &v.pt,
        &v.inclusion,
        1e-4,
        &MedianNoiseOptions::default(),
    )
    .err();
    let mut inclusion = v.inclusion.clone();
    let classes = classify_images(
        &v.r,
        &v.img,
        &v.pt,
        at_infinity,
        &v.noise,
        &mut inclusion,
        &ImageClassOptions::default(),
    )
    .err();
    let mismatches = decide_mismatches(
        &v.r,
        &v.img,
        &v.pt,
        protected,
        &v.noise,
        &mut inclusion,
        &MismatchOptions::default(),
    )
    .err();
    let tracks = decide_tracks(
        &v.r,
        &v.img,
        &v.pt,
        protected,
        None,
        &v.noise,
        &mut inclusion,
        &TrackOptions::default(),
    )
    .err();
    if classes.is_some() && mismatches.is_some() && tracks.is_some() {
        assert_eq!(
            inclusion, v.inclusion,
            "a refused call wrote to the inclusion"
        );
    }
    [noise, classes, mismatches, tracks]
}

#[test]
fn every_step_refuses_bad_observation_arrays() {
    // A valid call is refused by none.
    assert_eq!(errors(&valid(), None, None), [None, None, None, None]);

    let all = |v: &Valid, expected: InclusionInputError| {
        assert_eq!(
            errors(v, None, None),
            [
                Some(expected.clone()),
                Some(expected.clone()),
                Some(expected.clone()),
                Some(expected)
            ]
        );
    };
    let length = |array, len, reference, expected| InclusionInputError::Length {
        array,
        len,
        reference,
        expected,
    };

    let mut v = valid();
    v.pt.pop();
    all(&v, length("obs_pt", 3, "obs_img", 4));
    let mut v = valid();
    v.r.pop();
    all(&v, length("residual_norms", 3, "obs_img", 4));
    let mut v = valid();
    v.inclusion.observations.pop();
    all(&v, length("inclusion.observations", 3, "obs_img", 4));
    let mut v = valid();
    v.img[2] = 2;
    all(
        &v,
        InclusionInputError::ImageIndex {
            observation: 2,
            image: 2,
            num_images: 2,
        },
    );
    let mut v = valid();
    v.pt[3] = 5;
    all(
        &v,
        InclusionInputError::PointIndex {
            observation: 3,
            point: 5,
            num_points: 2,
        },
    );
    for bad in [-1.0, f64::NAN] {
        let mut v = valid();
        v.r[1] = bad;
        for e in errors(&v, None, None) {
            assert!(matches!(
                e,
                Some(InclusionInputError::ResidualNorm { observation: 1, .. })
            ));
        }
    }
}

#[test]
fn the_steps_refuse_masks_and_noise_of_the_wrong_shape() {
    let v = valid();
    let [_, classes, _, _] = errors(&v, Some(&[false]), None);
    assert_eq!(
        classes,
        Some(InclusionInputError::Length {
            array: "point_at_infinity",
            len: 1,
            reference: "inclusion.points",
            expected: 2,
        })
    );
    let [_, _, mismatches, tracks] = errors(&v, None, Some(&[false; 3]));
    let protected = Some(InclusionInputError::Length {
        array: "protected",
        len: 3,
        reference: "obs_img",
        expected: 4,
    });
    assert_eq!(mismatches, protected);
    assert_eq!(tracks, protected);

    let mut v = valid();
    v.noise.image_sigma_px.pop();
    let [noise, rest @ ..] = errors(&v, None, None);
    assert_eq!(noise, None);
    for e in rest {
        assert_eq!(
            e,
            Some(InclusionInputError::Length {
                array: "noise.image_sigma_px",
                len: 1,
                reference: "inclusion.images",
                expected: 2,
            })
        );
    }
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut v = valid();
        v.noise.sigma_px = Some(bad);
        for e in &errors(&v, None, None)[1..] {
            assert!(
                matches!(e, Some(InclusionInputError::NoiseLevel { image: None, .. })),
                "{e:?}"
            );
        }
        let mut v = valid();
        v.noise.image_sigma_px[1] = Some(bad);
        for e in &errors(&v, None, None)[1..] {
            assert!(
                matches!(
                    e,
                    Some(InclusionInputError::NoiseLevel { image: Some(1), .. })
                ),
                "{e:?}"
            );
        }
    }
}

/// The setting a refusal names, or `None` for a call that is not refused.
fn setting_of<T>(result: Result<T, InclusionInputError>) -> Option<&'static str> {
    match result {
        Err(InclusionInputError::Setting { setting, .. }) => Some(setting),
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => None,
    }
}

#[test]
fn the_steps_refuse_settings_out_of_range() {
    let v = valid();
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(
            setting_of(median_noise(
                &v.r,
                &v.img,
                &v.pt,
                &v.inclusion,
                bad,
                &MedianNoiseOptions::default()
            )),
            Some("keypoint_resolution_px")
        );
    }

    let classify = |options: ImageClassOptions| {
        let mut inclusion = v.inclusion.clone();
        let out = setting_of(classify_images(
            &v.r,
            &v.img,
            &v.pt,
            None,
            &v.noise,
            &mut inclusion,
            &options,
        ));
        if out.is_some() {
            assert_eq!(inclusion, v.inclusion);
        }
        out
    };
    let d = ImageClassOptions::default();
    for bad in [0.0, -1.0, f64::NAN] {
        assert_eq!(
            classify(ImageClassOptions {
                inlier_sigmas: bad,
                ..d
            }),
            Some("inlier_sigmas")
        );
    }
    assert_eq!(
        classify(ImageClassOptions {
            inlier_sigmas: f64::INFINITY,
            ..d
        }),
        None
    );
    for bad in [-0.1, f64::NAN, 0.7] {
        assert_eq!(
            classify(ImageClassOptions {
                stuck_fraction: bad,
                ..d
            }),
            Some(if bad == 0.7 {
                "leave_stuck_fraction"
            } else {
                "stuck_fraction"
            })
        );
    }
    for bad in [0.4, 1.1, f64::NAN] {
        assert_eq!(
            classify(ImageClassOptions {
                leave_stuck_fraction: bad,
                ..d
            }),
            Some("leave_stuck_fraction")
        );
    }
    assert_eq!(
        classify(ImageClassOptions {
            stuck_fraction: 0.0,
            leave_stuck_fraction: 1.0,
            ..d
        }),
        None
    );
    assert_eq!(
        classify(ImageClassOptions {
            min_observations: 0,
            ..d
        }),
        Some("min_observations")
    );

    let mismatch = |options: MismatchOptions| {
        let mut inclusion = v.inclusion.clone();
        setting_of(decide_mismatches(
            &v.r,
            &v.img,
            &v.pt,
            None,
            &v.noise,
            &mut inclusion,
            &options,
        ))
    };
    for bad in [0.0, -1.0, f64::NAN] {
        assert_eq!(
            mismatch(MismatchOptions {
                set_aside_sigmas: bad,
                readmit_sigmas: 1.0,
            }),
            Some("set_aside_sigmas")
        );
        assert_eq!(
            mismatch(MismatchOptions {
                readmit_sigmas: bad,
                ..MismatchOptions::default()
            }),
            Some("readmit_sigmas")
        );
    }
    assert_eq!(
        mismatch(MismatchOptions {
            readmit_sigmas: 5.5,
            ..MismatchOptions::default()
        }),
        Some("readmit_sigmas")
    );
    assert_eq!(
        mismatch(MismatchOptions {
            set_aside_sigmas: f64::INFINITY,
            readmit_sigmas: f64::INFINITY,
        }),
        None
    );

    let tracks = |options: TrackOptions| {
        let mut inclusion = v.inclusion.clone();
        setting_of(decide_tracks(
            &v.r,
            &v.img,
            &v.pt,
            None,
            None,
            &v.noise,
            &mut inclusion,
            &options,
        ))
    };
    for bad in [0.0, -1.0, f64::NAN] {
        assert_eq!(
            tracks(TrackOptions {
                inlier_sigmas: bad,
                readmit_sigmas: 1.0,
                ..TrackOptions::default()
            }),
            Some("inlier_sigmas")
        );
        assert_eq!(
            tracks(TrackOptions {
                readmit_sigmas: bad,
                ..TrackOptions::default()
            }),
            Some("readmit_sigmas")
        );
    }
    assert_eq!(
        tracks(TrackOptions {
            readmit_sigmas: 5.5,
            ..TrackOptions::default()
        }),
        Some("readmit_sigmas")
    );
}

#[test]
fn a_refusal_names_what_is_wrong() {
    let e = InclusionInputError::Setting {
        setting: "readmit_sigmas",
        value: 6.0,
        requirement: "positive and at most the bound that sets aside",
    };
    assert_eq!(
        e.to_string(),
        "readmit_sigmas is 6; it must be positive and at most the bound that sets aside"
    );
    let e = InclusionInputError::NoiseLevel {
        image: Some(3),
        value: 0.0,
    };
    assert!(e.to_string().contains("image_sigma_px[3]"));
}
