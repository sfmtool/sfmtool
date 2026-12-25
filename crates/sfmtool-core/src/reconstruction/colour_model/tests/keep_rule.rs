// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests of the rule that keeps a camera's vignetting: the significance
//! test, its outcome for a curve that is noise, for a real one, for a
//! camera in too few groups of photographs and for one with no data, and
//! the second pass that judges the terms kept again where the first dropped
//! one. See `specs/core/reconstruction/colour-model.md` § "What is kept".

use std::sync::atomic::AtomicUsize;

use super::super::calibrate::{
    calibrate_from_tiles_with, hashed_group, jackknife_groups, vignetting_reason,
    CalibrationTestOptions, Rendered, ResponseTerm, VignettingEvidence,
};
use super::super::significance::{curve_significance, f_upper_tail};
use super::super::*;
use super::response::{one_camera, shoulder, with_response};
use super::{
    calibrate_tiles, converged, demo_photographs_through, demo_recon, random_model, restricted,
    synthetic_tiles_of_brightness, vignetting, Photographs, Synthetic,
};
use crate::camera::sampler::test_pool;
use crate::progress::Progress;

/// A calibration of `rendered` with the response term fitted, and the fits
/// it ran.
fn calibrate_counting(
    rendered: &Rendered,
    image_cameras: &[u32],
    cameras: usize,
    test: CalibrationTestOptions,
) -> (ColourCalibration, usize) {
    let fits = AtomicUsize::new(0);
    let calibration = calibrate_from_tiles_with(
        rendered,
        image_cameras,
        cameras,
        &converged(),
        ResponseTerm::Fitted,
        test,
        &fits,
        &Progress::none(),
    )
    .unwrap();
    (calibration, fits.into_inner())
}

/// The groups the images `images` hash to, as a camera's photographs do where
/// it has more than eight.
fn hashed_groups_of(images: impl Iterator<Item = usize>) -> usize {
    let mut groups: Vec<usize> = images.map(hashed_group).collect();
    groups.sort_unstable();
    groups.dedup();
    groups.len()
}

/// The bits of three values, so that two readings compare exactly.
fn bits_of(values: [f32; 3]) -> [u32; 3] {
    values.map(f32::to_bits)
}

#[test]
fn the_upper_tail_of_f_is_the_tabulated_one() {
    // The 5% points of F with 3 and 1 to 5 degrees of freedom, and the 1%
    // point with 3 and 5, from the tables.
    for (f, d2, p) in [
        (215.71, 1, 0.05),
        (19.164, 2, 0.05),
        (9.2766, 3, 0.05),
        (6.5914, 4, 0.05),
        (5.4095, 5, 0.05),
        (12.060, 5, 0.01),
    ] {
        let got = f_upper_tail(f, 3, d2);
        assert!((got - p).abs() < 2e-5, "F {f} with 3 and {d2}: {got}");
    }
    // With 1 and 1 degrees of freedom the tail is `1 − (2 / π) atan(√f)`.
    let got = f_upper_tail(3.0, 1, 1);
    assert!((got - 1.0 / 3.0).abs() < 1e-12, "{got}");
    // It falls as `f` grows, from 1 at zero to 0 at infinity; a `NaN` is no
    // evidence, and neither is a negative value.
    assert_eq!(f_upper_tail(0.0, 3, 5), 1.0);
    assert_eq!(f_upper_tail(-1.0, 3, 5), 1.0);
    assert_eq!(f_upper_tail(f64::NAN, 3, 5), 1.0);
    assert_eq!(f_upper_tail(f64::INFINITY, 3, 5), 0.0);
    let tails: Vec<f64> = [0.5, 1.0, 2.0, 8.0, 50.0, 1e6]
        .iter()
        .map(|&f| f_upper_tail(f, 3, 5))
        .collect();
    assert!(tails.windows(2).all(|w| w[0] > w[1]), "{tails:?}");
    assert!(tails[0] < 1.0 && tails[5] > 0.0, "{tails:?}");
}

#[test]
fn the_significance_of_a_curve_is_hotelling_s_statistic_of_its_three_values() {
    // Six refits at plus and minus one along each channel: their mean is
    // zero, the sum of their outer products is twice the identity, and the
    // jackknife covariance is `5/6` of that, `5/3` on the diagonal.
    let refits = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let got = curve_significance([1.0, 2.0, 2.0], &refits);
    for error in got.standard_errors {
        assert!((error - (5.0_f64 / 3.0).sqrt()).abs() < 1e-12, "{got:?}");
    }
    // `T² = 9 / (5/3) = 5.4`, and `F = (6 − 3) / (3 · 5) · T² = 1.08`.
    assert!((got.f - 1.08).abs() < 1e-12, "{got:?}");
    assert_eq!(got.p, f_upper_tail(got.f, 3, 3));
    assert!(got.p > 0.3 && got.p < 0.6, "{got:?}");
    // A curve ten times as far from zero is a hundred times the statistic.
    let far = curve_significance([10.0, 20.0, 20.0], &refits);
    assert!((far.f - 108.0).abs() < 1e-9, "{far:?}");
    assert!(far.p < 0.002, "{far:?}");
    // The three values are taken together: a curve of opposite signs in two
    // channels, whose mean over the channels is zero, is as far from none.
    let chromatic = curve_significance([10.0, -20.0, 10.0], &refits);
    assert!(chromatic.f > 50.0, "{chromatic:?}");

    // A curve of zero is no evidence whatever the refits, and with refits
    // that do not vary at all any other curve is infinitely far.
    let same = [[0.5, 0.25, -0.25]; 5];
    let zero = curve_significance([0.0; 3], &same);
    assert_eq!((zero.f, zero.p), (0.0, 1.0));
    let exact = curve_significance([0.5, 0.25, -0.25], &same);
    assert_eq!((exact.f, exact.p), (f64::INFINITY, 0.0));
    assert_eq!(exact.standard_errors, [0.0; 3]);
    // Refits that vary along one channel only: a value along it is read
    // against that spread, and a value along another, which no refit moves,
    // against a millionth of it.
    let along_red: Vec<[f64; 3]> = [-2.0, -1.0, 0.0, 1.0, 2.0]
        .iter()
        .map(|&r| [r, 0.0, 0.0])
        .collect();
    let in_spread = curve_significance([1.0, 0.0, 0.0], &along_red);
    assert!(
        in_spread.f.is_finite() && in_spread.p > 0.5,
        "{in_spread:?}"
    );
    let off_spread = curve_significance([0.0, 1.0, 0.0], &along_red);
    assert!(
        off_spread.f.is_finite() && off_spread.f > 1e9 && off_spread.p < 1e-6,
        "{off_spread:?}"
    );

    // A value that is not finite, in the fit on every point or in a refit,
    // is no evidence: `F` is `NaN`, `p` is `1`, and the rule keeps nothing.
    let mut with_nan = refits;
    with_nan[2][1] = f64::NAN;
    let mut with_infinity = refits;
    with_infinity[4][0] = f64::INFINITY;
    for (values, refits) in [
        ([1.0, 2.0, 2.0], with_nan),
        ([1.0, 2.0, 2.0], with_infinity),
        ([f64::INFINITY, 2.0, 2.0], refits),
        ([1.0, f64::NAN, 2.0], refits),
        ([0.0, 0.0, 0.0], with_nan),
        ([1.0, 2.0, 2.0], [[f64::MAX, 0.0, 0.0]; 6]),
    ] {
        let got = curve_significance(values, &refits);
        assert!(got.f.is_nan() && got.p == 1.0, "{values:?}: {got:?}");
        let reason = vignetting_reason(&VignettingEvidence {
            converged: true,
            f: got.f as f32,
            p: got.p as f32,
            standard_errors_stops_rgb: got.standard_errors.map(|e| e as f32),
        });
        assert!(
            matches!(reason, Some(VignettingNotKeptReason::NotDetermined { .. })),
            "{values:?}: {reason:?}"
        );
    }
}

#[test]
fn the_vignetting_rule_takes_its_reasons_in_order() {
    let kept = VignettingEvidence {
        converged: true,
        f: 40.0,
        p: 0.001,
        standard_errors_stops_rgb: [0.02; 3],
    };
    assert_eq!(vignetting_reason(&kept), None);
    assert_eq!(VIGNETTING_MAX_P, 0.05);
    // `p` at the bar is not under it, and a `NaN` is not either; just under
    // it is.
    for (p, is_kept) in [
        (VIGNETTING_MAX_P, false),
        (f32::NAN, false),
        (1.0, false),
        (0.0499, true),
        (0.0, true),
    ] {
        let reason = vignetting_reason(&VignettingEvidence { p, ..kept });
        assert_eq!(reason.is_none(), is_kept, "p {p}: {reason:?}");
        if let Some(reason) = reason {
            let VignettingNotKeptReason::NotDetermined {
                f,
                p: reported,
                max_p,
                standard_errors_stops_rgb,
            } = reason
            else {
                panic!("{reason:?}");
            };
            assert_eq!((f, max_p), (40.0, VIGNETTING_MAX_P));
            assert_eq!(reported.to_bits(), p.to_bits());
            assert_eq!(standard_errors_stops_rgb, [0.02; 3]);
        }
    }
    // A fit that did not converge is the reason before any `p`.
    for p in [0.001, 0.5] {
        assert_eq!(
            vignetting_reason(&VignettingEvidence {
                converged: false,
                p,
                ..kept
            }),
            Some(VignettingNotKeptReason::NotConverged)
        );
    }
    for (reason, name) in [
        (VignettingNotKeptReason::NoData, "no_data"),
        (VignettingNotKeptReason::NotConverged, "not_converged"),
        (
            VignettingNotKeptReason::NotDetermined {
                f: 1.0,
                p: 0.4,
                max_p: 0.05,
                standard_errors_stops_rgb: [0.1; 3],
            },
            "not_determined",
        ),
    ] {
        assert_eq!(reason.name(), name);
    }
}

#[test]
fn a_curve_that_is_noise_is_not_kept_and_a_real_one_is_kept_as_it_was_judged() {
    // Twelve photographs of one camera in at least four groups, dim enough
    // that no texel reaches the level a response starts at, so the
    // vignetting is the one term judged.
    assert!(hashed_groups_of(0..12) >= 4);
    let spec = one_camera(300, 0.05, 9);

    // No vignetting in the photographs: the fitted curve is what the gain
    // errors leave, and it is not told from none.
    let flat = random_model(12, 0.5, 0.05, vec![CameraVignetting::default()], 3);
    let rendered = synthetic_tiles_of_brightness(&flat, &spec, 0.5);
    let (noise, fits) = calibrate_counting(&rendered, &spec.image_cameras, 1, Default::default());
    assert_eq!(noise.state, ColourCalibrationState::Calibrated);
    let Some(VignettingNotKeptReason::NotDetermined {
        f,
        p,
        max_p,
        standard_errors_stops_rgb,
    }) = noise.camera_vignetting_reasons[0]
    else {
        panic!("{:?}", noise.camera_vignetting_reasons);
    };
    // Far from the bar: `p` is several times it.
    assert!(p > 4.0 * max_p && max_p == VIGNETTING_MAX_P, "p {p}");
    assert_eq!(f, noise.camera_vignetting_f_values[0]);
    assert_eq!(p, noise.camera_vignetting_p_values[0]);
    assert_eq!(
        standard_errors_stops_rgb,
        noise.camera_vignetting_standard_errors_stops_rgb[0]
    );
    // The curve judged is within a few standard errors of zero, and the
    // model holds none.
    let judged = noise.camera_vignetting_log2_gains_at_covered_radii_rgb[0];
    for (value, error) in judged.iter().zip(standard_errors_stops_rgb) {
        assert!(error > 0.0 && value.abs() < 4.0 * error, "{judged:?}");
        assert!(value.abs() < 0.03, "{judged:?}");
    }
    let curve = noise.model.vignetting()[0];
    assert!(curve.is_zero() && curve.covered_radius > 0.5, "{curve:?}");
    // One pass: the pair of half fits with the vignetting, the fit on every
    // point and a refit per group, then the pair and the fit without it.
    assert_eq!(noise.keep_passes, 1);
    assert_eq!(fits, 2 + 1 + hashed_groups_of(0..12) + 2 + 1);
    assert!(noise.judged_fit_returned);

    // The same photographs through a falloff of 0.4 stops at the corner:
    // the curve is kept, and the model returned is the fit it was judged
    // in, so its curve at the covered radius is the value judged, to the
    // bit.
    let truth = random_model(12, 0.5, 0.05, vec![vignetting(-0.4, -0.1)], 3);
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 0.5);
    let (real, fits) = calibrate_counting(&rendered, &spec.image_cameras, 1, Default::default());
    assert_eq!(real.camera_vignetting_reasons, vec![None]);
    let p = real.camera_vignetting_p_values[0];
    assert!(p < 0.1 * VIGNETTING_MAX_P, "p {p}");
    assert!(real.camera_vignetting_f_values[0] > 50.0);
    let curve = real.model.vignetting()[0];
    assert!(!curve.is_zero());
    let returned = curve.log2_gains(curve.covered_radius);
    let judged = real.camera_vignetting_log2_gains_at_covered_radii_rgb[0];
    assert_eq!(bits_of(judged), bits_of(returned));
    assert!(real.judged_fit_returned);
    let want = truth.vignetting()[0].log2_gains(curve.covered_radius);
    for c in 0..3 {
        assert!(
            (judged[c] - want[c]).abs() < 0.03,
            "{judged:?} for {want:?}"
        );
        let error = real.camera_vignetting_standard_errors_stops_rgb[0][c];
        assert!(error > 0.0 && error < 0.05, "{error}");
    }
    // One pass, and the fit on every point is not run again.
    assert_eq!(real.keep_passes, 1);
    assert_eq!(fits, 2 + 1 + hashed_groups_of(0..12));
    // No camera had data for a response.
    assert_eq!(
        real.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NoData)]
    );
}

#[test]
fn a_term_dropped_beside_one_kept_has_the_kept_terms_judged_again_without_it() {
    // Twenty-four images of one scene by two cameras with one falloff and
    // one shoulder. Camera 1 took two of them, too few photographs for a
    // standard error of its response or for the significance of its
    // vignetting, so both of its terms are dropped; camera 0, which took the
    // other twenty-two, keeps both of its own. Terms were dropped beside
    // terms kept, so camera 0's are judged again in a fit and refits without
    // camera 1's.
    let image_cameras: Vec<u32> = (0..24).map(|image| u32::from(image < 2)).collect();
    let base = random_model(24, 0.7, 0.1, vec![vignetting(-0.4, -0.1); 2], 13);
    let truth = with_response(&base, vec![shoulder(-3.0, 255.0); 2]);
    let spec = Synthetic {
        image_sets: vec![(0..24).collect()],
        image_cameras: image_cameras.clone(),
        points: 200,
        views: 6,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        max_radius: 0.9,
        seed: 17,
    };
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 2.5);
    let (calibration, fits) = calibrate_counting(&rendered, &image_cameras, 2, Default::default());

    // Camera 1, of two photographs: not determined, with the figures of a
    // camera nothing could be read for.
    assert_eq!(
        calibration.camera_vignetting_reasons[1],
        Some(VignettingNotKeptReason::NotDetermined {
            f: 0.0,
            p: 1.0,
            max_p: VIGNETTING_MAX_P,
            standard_errors_stops_rgb: [f32::INFINITY; 3],
        })
    );
    assert_eq!(calibration.camera_vignetting_f_values[1], 0.0);
    assert_eq!(calibration.camera_vignetting_p_values[1], 1.0);
    assert_eq!(
        calibration.camera_vignetting_standard_errors_stops_rgb[1],
        [f32::INFINITY; 3]
    );
    assert!(calibration.model.vignetting()[1].is_zero());
    // The curve that was judged for it is reported all the same.
    let judged_1 = calibration.camera_vignetting_log2_gains_at_covered_radii_rgb[1];
    assert!(
        judged_1.iter().all(|v| v.is_finite() && *v < -0.1),
        "{judged_1:?}"
    );

    // Camera 0 keeps both terms, judged in the second pass: the model
    // returned is that pass's fit on every point, whose curve at the
    // covered radius is the value reported, to the bit.
    assert_eq!(calibration.camera_vignetting_reasons[0], None);
    assert_eq!(calibration.camera_response_reasons[0], None);
    let curve = calibration.model.vignetting()[0];
    assert_eq!(
        bits_of(calibration.camera_vignetting_log2_gains_at_covered_radii_rgb[0]),
        bits_of(curve.log2_gains(curve.covered_radius))
    );
    assert_eq!(calibration.keep_passes, 2);
    assert!(calibration.judged_fit_returned);
    let response = calibration.model.response()[0];
    assert_eq!(
        calibration.camera_response_z_values[0],
        response.coefficient.abs() / calibration.camera_response_coefficient_standard_errors[0]
    );
    // The fits: the two pairs of half fits, then for each pass the fit on
    // every point and a refit per group, and the pair of half fits with the
    // terms kept. The fit on every point is the second pass's.
    assert_eq!(fits, 2 + 2 + 2 * (1 + 8) + 2);
}

#[test]
fn each_photograph_of_a_camera_of_eight_or_fewer_is_a_group_of_its_own() {
    let distinct = |groups: &[usize]| {
        let mut groups = groups.to_vec();
        groups.sort_unstable();
        groups.dedup();
        groups.len()
    };
    // One camera of one to eight photographs: as many groups as
    // photographs, where the hash puts six photographs in five groups and
    // eight in six.
    for n in 1..=8 {
        let groups = jackknife_groups(&vec![0; n], &vec![5; n], 1);
        assert_eq!(distinct(&groups), n, "{groups:?}");
        assert!(groups.iter().all(|&g| g < 8), "{groups:?}");
    }
    assert_eq!((hashed_groups_of(0..6), hashed_groups_of(0..8)), (5, 6));
    // With nine photographs or more, every one is in the group its index
    // hashes to.
    for n in [9, 24] {
        let hashed: Vec<usize> = (0..n).map(hashed_group).collect();
        assert_eq!(jackknife_groups(&vec![0; n], &vec![5; n], 1), hashed);
    }
    // An image with no used view is not one of the camera's photographs: of
    // twelve images eight have one, and those are in eight groups.
    let counts = [0, 3, 1, 0, 4, 1, 5, 0, 9, 2, 0, 6];
    let groups = jackknife_groups(&[0; 12], &counts, 1);
    let used: Vec<usize> = (0..12)
        .filter(|&i| counts[i] > 0)
        .map(|i| groups[i])
        .collect();
    assert_eq!((used.len(), distinct(&used)), (8, 8), "{groups:?}");

    // Three cameras: camera 1 has ten photographs, which keep the hash of
    // their indexes; cameras 0 and 2, of three and five, have eight between
    // them, which are in eight groups, so no refit leaves out two of them.
    let cameras = [1, 0, 1, 2, 1, 2, 1, 0, 1, 2, 1, 1, 2, 1, 0, 1, 2, 1];
    let groups = jackknife_groups(&cameras, &[7; 18], 3);
    let of = |wanted: &[u32]| -> Vec<usize> {
        (0..18)
            .filter(|&i| wanted.contains(&cameras[i]))
            .map(|i| groups[i])
            .collect()
    };
    let hashed: Vec<usize> = (0..18)
        .filter(|&i| cameras[i] == 1)
        .map(hashed_group)
        .collect();
    assert_eq!((hashed.len(), of(&[1])), (10, hashed));
    assert_eq!((distinct(&of(&[0])), distinct(&of(&[2]))), (3, 5));
    assert_eq!(distinct(&of(&[0, 2])), 8, "{groups:?}");
}

#[test]
fn a_camera_of_five_photographs_beside_a_larger_one_is_read_over_five_refits() {
    // Twenty-four images of one scene by two cameras with one falloff and
    // one shoulder. Camera 1 took five of them, whose indexes hash to two
    // groups, 7 and 1: read over those two refits it would have no standard
    // error, and both of its terms would be dropped.
    let of_1 = [0, 1, 7, 16, 21];
    assert_eq!(hashed_groups_of(of_1.into_iter()), 2);
    let image_cameras: Vec<u32> = (0..24).map(|i| u32::from(of_1.contains(&i))).collect();
    let base = random_model(24, 0.7, 0.1, vec![vignetting(-0.4, -0.1); 2], 13);
    let truth = with_response(&base, vec![shoulder(-3.0, 255.0); 2]);
    let spec = Synthetic {
        image_sets: vec![(0..24).collect()],
        image_cameras: image_cameras.clone(),
        points: 200,
        views: 6,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        max_radius: 0.9,
        seed: 17,
    };
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 2.5);
    let (calibration, fits) = calibrate_counting(&rendered, &image_cameras, 2, Default::default());
    // Both cameras keep both terms, in one pass after the two pairs of half
    // fits: the fit on every point and eight refits, as for one camera.
    // Camera 1's photographs are in groups 0 to 4, and camera 0's nineteen
    // in the seven groups their indexes hash to, every one but group 1.
    let hashed_of_0 = hashed_groups_of((0..24).filter(|i| !of_1.contains(i)));
    assert_eq!(hashed_of_0, 7);
    assert_eq!(calibration.camera_vignetting_reasons, vec![None; 2]);
    assert_eq!(calibration.camera_response_reasons, vec![None; 2]);
    assert_eq!(fits, 2 + 2 + 1 + 8);
    // Each camera's `p` is read with the refits that leave out one of its
    // own photographs: five for camera 1, which leave two degrees of
    // freedom, and seven for camera 0, which leave four.
    for (camera, denominator) in [(0, 4), (1, 2)] {
        let f = calibration.camera_vignetting_f_values[camera];
        let p = calibration.camera_vignetting_p_values[camera];
        let want = f_upper_tail(f64::from(f), 3, denominator);
        assert!(
            (f64::from(p) - want).abs() < 1e-5 * want,
            "camera {camera}: F {f}, p {p} for {want}"
        );
    }
}

#[test]
fn the_standard_errors_of_a_small_camera_are_the_delete_one_photograph_jackknife_s() {
    // Six photographs of one camera, whose indexes hash to five groups. The
    // statistics are worked out here from six calibrations of the tiles
    // without one photograph, each run on its own from the identity.
    assert_eq!(hashed_groups_of(0..6), 5);
    let truth = random_model(6, 0.5, 0.05, vec![vignetting(-0.4, -0.1)], 3);
    let spec = Synthetic {
        image_sets: vec![(0..6).collect()],
        image_cameras: vec![0; 6],
        views: 4,
        ..one_camera(150, 0.05, 9)
    };
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 0.5);
    let (calibration, fits) = calibrate_counting(&rendered, &[0; 6], 1, Default::default());
    assert_eq!(fits, 2 + 1 + 6);
    assert_eq!(calibration.camera_vignetting_reasons, vec![None]);
    let cover = calibration.model.vignetting()[0].covered_radius;
    let left_out: Vec<[f64; 3]> = (0..6)
        .map(|left| {
            let kept = restricted(&rendered, |image| image != left);
            let (alone, _) = calibrate_counting(&kept, &[0; 6], 1, Default::default());
            let curve = alone.model.vignetting()[0];
            assert!(!curve.is_zero(), "without {left}");
            curve.log2_gains(cover).map(f64::from)
        })
        .collect();
    // The two fits of one set of photographs differ by where each one's
    // rounds stop and by the radius each holds its curve at, the quantile of
    // its own views. `F` divides by the covariance's smallest eigenvalue,
    // which that moves more than it moves a standard error.
    for c in 0..3 {
        let mean = left_out.iter().map(|v| v[c]).sum::<f64>() / 6.0;
        let squares: f64 = left_out.iter().map(|v| (v[c] - mean).powi(2)).sum();
        let want = (5.0 / 6.0 * squares).sqrt();
        let got = f64::from(calibration.camera_vignetting_standard_errors_stops_rgb[0][c]);
        assert!(
            (got - want).abs() < 0.02 * want,
            "channel {c}: {got} for {want}"
        );
    }
    let values = calibration.camera_vignetting_log2_gains_at_covered_radii_rgb[0];
    let want = curve_significance(values.map(f64::from), &left_out).f;
    let got = f64::from(calibration.camera_vignetting_f_values[0]);
    assert!((got / want - 1.0).abs() < 0.2, "{got} for {want}");
}

#[test]
fn a_camera_with_no_view_has_no_data_for_a_curve() {
    // Two cameras, of which the second took no image.
    let truth = random_model(12, 0.5, 0.05, vec![vignetting(-0.4, -0.1); 2], 3);
    let spec = one_camera(200, 0.03, 5);
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 0.5);
    let calibration = calibrate_tiles(&rendered, &spec.image_cameras, 2, &converged());
    assert_eq!(calibration.camera_vignetting_reasons[0], None);
    assert_eq!(
        calibration.camera_vignetting_reasons[1],
        Some(VignettingNotKeptReason::NoData)
    );
    assert!(calibration.camera_vignetting_f_values[1].is_nan());
    assert!(calibration.camera_vignetting_p_values[1].is_nan());
    for values in [
        calibration.camera_vignetting_log2_gains_at_covered_radii_rgb[1],
        calibration.camera_vignetting_standard_errors_stops_rgb[1],
    ] {
        assert!(values.iter().all(|v| v.is_nan()), "{values:?}");
    }
    let curve = calibration.model.vignetting()[1];
    assert!(curve.is_zero() && curve.covered_radius == 0.0);

    // A calibration that calibrates no image keeps nothing and reports no
    // figure: two points of six views each, on twelve images, give one view
    // of each image, which determines no record.
    let once = Synthetic {
        image_sets: vec![(0..6).collect(), (6..12).collect()],
        points: 2,
        views: 6,
        ..spec.clone()
    };
    let alone = synthetic_tiles_of_brightness(&truth, &once, 0.5);
    let nothing = calibrate_tiles(&alone, &spec.image_cameras, 2, &converged());
    assert_eq!(nothing.state, ColourCalibrationState::NotCalibrated);
    assert_eq!(
        nothing.camera_vignetting_reasons,
        vec![Some(VignettingNotKeptReason::NoData); 2]
    );
    assert!(nothing
        .camera_vignetting_p_values
        .iter()
        .all(|p| p.is_nan()));
    assert!(nothing
        .camera_vignetting_f_values
        .iter()
        .all(|f| f.is_nan()));
}

#[test]
fn a_fit_of_a_response_does_not_end_on_its_first_round() {
    // A tolerance no round fails to meet. A fit without a response ends on
    // its first round, converged. A fit that holds a response cannot: its
    // first round reads every view of a point with the same regressor, so
    // the camera's coefficient cannot move in it, and one round says
    // nothing of the response. Capped at one round, the half fits with the
    // response are therefore not converged, and the response is refused
    // for that.
    let base = random_model(12, 0.7, 0.1, vec![vignetting(-0.4, -0.1)], 41);
    let truth = with_response(&base, vec![shoulder(-1.5, 255.0)]);
    let spec = one_camera(200, 0.02, 77);
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 2.5);
    let loose = |max_rounds| ColourCalibrationOptions {
        max_rounds,
        tolerance_stops: 100.0,
        ..Default::default()
    };
    let one_round = calibrate_tiles(&rendered, &spec.image_cameras, 1, &loose(1));
    assert_eq!(
        one_round.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NotConverged)]
    );
    // The fits without a response did converge, in their one round.
    assert_eq!(one_round.state, ColourCalibrationState::Calibrated);
    assert!(one_round.converged);
    assert_eq!(one_round.rounds, 1);
    assert_ne!(
        one_round.camera_vignetting_reasons[0],
        Some(VignettingNotKeptReason::NotConverged)
    );
    // With two rounds allowed the same fits end on their second, converged.
    let two_rounds = calibrate_tiles(&rendered, &spec.image_cameras, 1, &loose(2));
    assert_ne!(
        two_rounds.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NotConverged)]
    );
}

#[test]
fn a_vignetting_not_converged_beside_a_dropped_response_is_judged_in_the_second_pass() {
    // The photographs of the test above, with its tolerance that no round
    // fails to meet. The half fits with the response end on their second
    // round, converged, and propose it. The passes' fits are capped at one
    // round: the first pass's fit on every point holds the response, so it
    // is not converged, and the response is refused for that. The
    // vignetting's fits are the same ones, but it is not dropped with the
    // response: the second pass fits it with no response, in one round,
    // converged, and keeps it.
    let base = random_model(12, 0.7, 0.1, vec![vignetting(-0.4, -0.1)], 41);
    let truth = with_response(&base, vec![shoulder(-1.5, 255.0)]);
    let spec = one_camera(200, 0.02, 77);
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 2.5);
    let loose = ColourCalibrationOptions {
        tolerance_stops: 100.0,
        ..Default::default()
    };
    let run = |term| {
        calibrate_from_tiles_with(
            &rendered,
            &spec.image_cameras,
            1,
            &loose,
            term,
            CalibrationTestOptions {
                jackknife_max_rounds: Some(1),
                ..Default::default()
            },
            &AtomicUsize::new(0),
            &Progress::none(),
        )
        .unwrap()
    };
    let calibration = run(ResponseTerm::Fitted);
    assert_eq!(
        calibration.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NotConverged)]
    );
    assert_eq!(calibration.keep_passes, 2);
    assert_eq!(calibration.camera_vignetting_reasons, vec![None]);
    let p = calibration.camera_vignetting_p_values[0];
    assert!(p < 0.1 * VIGNETTING_MAX_P, "p {p}");
    // The model is the second pass's fit on every point, with the curve
    // that pass judged and no response.
    assert!(calibration.judged_fit_returned);
    let curve = calibration.model.vignetting()[0];
    assert!(!curve.is_zero());
    assert_eq!(
        bits_of(calibration.camera_vignetting_log2_gains_at_covered_radii_rgb[0]),
        bits_of(curve.log2_gains(curve.covered_radius))
    );
    assert!(!calibration.model.response()[0].calibrated);
    // It is the vignetting the calibration without the term keeps under the
    // same cap, in its one pass.
    let without = run(ResponseTerm::Left);
    assert_eq!(without.keep_passes, 1);
    assert_eq!(without.camera_vignetting_reasons, vec![None]);
    assert_eq!(
        bits_of(without.camera_vignetting_log2_gains_at_covered_radii_rgb[0]),
        bits_of(calibration.camera_vignetting_log2_gains_at_covered_radii_rgb[0])
    );
}

#[test]
fn the_demo_scene_s_vignetting_is_kept_exactly_where_its_figures_say() {
    // The demo scene's photographs as they are, which need no correction:
    // five photographs, each in a group of its own, so the significance is
    // read with two degrees of freedom. The verdict is not asserted, since the
    // photographs' bytes differ between JPEG decoders and `F` with two
    // degrees of freedom moves with them; what is asserted is that the
    // verdict is the one the reported figures give.
    let recon = demo_recon();
    // Through the identity model every stored value is kept as it is.
    let sources = demo_photographs_through(&ColourModel::identity(5, 1));
    let photographs = Photographs::new(recon, sources);
    let calibration = calibrate_colour_model_at_views(
        recon,
        &photographs.views(),
        None,
        test_pool(),
        &ColourCalibrationOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    let (f, p) = (
        calibration.camera_vignetting_f_values[0],
        calibration.camera_vignetting_p_values[0],
    );
    assert!(
        f.is_finite() && f >= 0.0 && (0.0..=1.0).contains(&p),
        "F {f}, p {p}"
    );
    // `p` is the tail of the `F` that `f` rounds to `f32`, which lies between
    // the two values beside `f`.
    let tail = |f: f32| f_upper_tail(f64::from(f), 3, 2) as f32;
    assert!(
        (tail(f.next_up())..=tail(f.next_down())).contains(&p),
        "F {f}, p {p}"
    );
    let errors = calibration.camera_vignetting_standard_errors_stops_rgb[0];
    let judged = calibration.camera_vignetting_log2_gains_at_covered_radii_rgb[0];
    // A curve of a few hundredths of a stop at most, read to a hundredth.
    for c in 0..3 {
        assert!(errors[c] > 0.0 && errors[c] < 0.05, "{errors:?}");
        assert!(judged[c].abs() < 0.1, "{judged:?}");
    }
    let curve = calibration.model.vignetting()[0];
    let reason = calibration.camera_vignetting_reasons[0];
    if p < VIGNETTING_MAX_P {
        assert_eq!(reason, None);
        assert!(!curve.is_zero());
        assert_eq!(
            bits_of(judged),
            bits_of(curve.log2_gains(curve.covered_radius))
        );
    } else {
        assert_eq!(
            reason,
            Some(VignettingNotKeptReason::NotDetermined {
                f,
                p,
                max_p: VIGNETTING_MAX_P,
                standard_errors_stops_rgb: errors,
            })
        );
        assert!(curve.is_zero());
    }
    assert!(calibration.judged_fit_returned);
    // No camera's response is kept on these photographs, so one pass judged
    // the vignetting.
    assert!(!calibration.model.response()[0].calibrated);
}
