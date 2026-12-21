// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The consensus start on the passes' synthetic scene: a start whose points
//! were placed through mismatched observations, which the passes without it
//! do not hold, is held, and so is one most of whose residuals are
//! mismatches, through the bound read at the lower quartile; a start at the
//! scene's own solve is left within noise; held and ranged points keep their
//! coordinate and distance and are never set aside; a point holding a
//! protected observation is not read; and the setting turns it off.

use super::*;
use crate::analysis::reprojection_noise::camera_keypoint_resolution_px;
use crate::geometry::bundle_adjust::{DistanceReference, PointConstraints};
use crate::reconstruction::triangulation::points::{
    triangulate_points_through_cameras, FewObservations, ObservationSet, PointRules,
};

/// Every fourth observation of a finite point, a quarter of them, moved to a
/// pixel drawn over the frame, and every finite point then placed through all
/// its observations at the scene's poses, as growth's refill places a point:
/// a start whose points are pulled off by the mismatches.
fn contaminate(s: &mut Scene) -> Vec<usize> {
    let moved: Vec<usize> = (0..s.uv.len())
        .filter(|&o| (s.obs_pt[o] as usize) < N_FINITE && o % 4 == 1)
        .collect();
    for &o in &moved {
        s.uv[o] = [320.0 + 315.0 * jitter(o, 31), 240.0 + 235.0 * jitter(o, 32)];
    }
    let quats: Vec<f64> = s.quats.iter().flat_map(|q| [q.w, q.i, q.j, q.k]).collect();
    let trans: Vec<f64> = s.trans.iter().flat_map(|t| [t.x, t.y, t.z]).collect();
    let out = triangulate_points_through_cameras(
        std::slice::from_ref(&s.cam),
        &[0; N_IMG],
        ObservationSet {
            uv: s.uv.as_flattened(),
            obs_image: &s.obs_img,
            obs_point: &s.obs_pt,
            quats_wxyz: &quats,
            translations: &trans,
            n_tracks: s.points.len(),
        },
        Some(&s.at_infinity),
        PointRules {
            few: FewObservations::Absent,
            ..Default::default()
        },
    );
    for p in 0..N_FINITE {
        let e = out.xyzw[p];
        s.points[p] = [e[0], e[1], e[2]];
    }
    moved
}

/// Two of every three finite points with their observations in six of the
/// ten images moved to a pixel drawn over the frame, and those points then
/// placed through all their observations at the scene's poses: a start most
/// of whose residuals come from mismatches, while the untouched third of the
/// points and the directions keep theirs at the noise. Returns the points
/// moved.
fn contaminate_most(s: &mut Scene) -> Vec<usize> {
    let moved: Vec<usize> = (0..s.uv.len())
        .filter(|&o| {
            let p = s.obs_pt[o] as usize;
            p < N_FINITE && !p.is_multiple_of(3) && s.obs_img[o] % 5 < 3
        })
        .collect();
    for &o in &moved {
        s.uv[o] = [320.0 + 315.0 * jitter(o, 41), 240.0 + 235.0 * jitter(o, 42)];
    }
    let quats: Vec<f64> = s.quats.iter().flat_map(|q| [q.w, q.i, q.j, q.k]).collect();
    let trans: Vec<f64> = s.trans.iter().flat_map(|t| [t.x, t.y, t.z]).collect();
    let out = triangulate_points_through_cameras(
        std::slice::from_ref(&s.cam),
        &[0; N_IMG],
        ObservationSet {
            uv: s.uv.as_flattened(),
            obs_image: &s.obs_img,
            obs_point: &s.obs_pt,
            quats_wxyz: &quats,
            translations: &trans,
            n_tracks: s.points.len(),
        },
        Some(&s.at_infinity),
        PointRules {
            few: FewObservations::Absent,
            ..Default::default()
        },
    );
    let points: Vec<usize> = (0..N_FINITE).filter(|p| !p.is_multiple_of(3)).collect();
    for &p in &points {
        let e = out.xyzw[p];
        s.points[p] = [e[0], e[1], e[2]];
    }
    points
}

/// The residual norms of `s` at its state, and its σ at their median and at
/// their lower quartile, over every observation.
fn start_noise(s: &Scene) -> (f64, f64) {
    let intrinsics =
        ImageIntrinsicsList::new(std::slice::from_ref(&s.cam), &[0u32; N_IMG][..], &[], &[]);
    let residuals = residuals_through(
        &intrinsics,
        &s.quats,
        &s.trans,
        &s.points,
        &s.at_infinity,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
    );
    let inclusion = s.everything();
    let resolution = camera_keypoint_resolution_px(&s.cam);
    let median = median_noise(
        &residuals,
        &s.obs_img,
        &s.obs_pt,
        &inclusion,
        resolution,
        &MedianNoiseOptions::default(),
    )
    .unwrap()
    .sigma_px
    .unwrap();
    let quartile = quartile_noise(&residuals, &s.obs_img, &s.obs_pt, &inclusion, resolution);
    (median, quartile.unwrap())
}

fn without_consensus_start() -> AdjustmentPassesOptions {
    AdjustmentPassesOptions {
        consensus_start: false,
        ..AdjustmentPassesOptions::default()
    }
}

/// From a start whose points were placed through a quarter of mismatched
/// observations, the first solve without the consensus start reads σ many
/// times the noise and turns the images by degrees (one pass is enough to
/// show it, and the later ones cost most of the time); with it, σ falls
/// toward the noise before the first solve, the mismatches are set aside, and
/// the passes end on the answer the scene gives from its true state.
#[test]
fn the_consensus_start_holds_a_start_placed_through_mismatches() {
    let mut start = Scene::new();
    start.perturb();
    let moved = contaminate(&mut start);

    let mut off = start.clone();
    let out_off = passes_with(
        &mut off,
        start.everything(),
        None,
        &AdjustmentPassesOptions {
            max_passes: 1,
            ..without_consensus_start()
        },
        &Progress::none(),
    )
    .unwrap();
    assert!(out_off.consensus_start.is_none());
    // Nothing is set aside before the first solve: it is given every
    // observation.
    assert_eq!(out_off.passes[0].observations, start.uv.len());
    let truth = solved_from_truth();
    let gap_off = rotation_gap_deg(&off, &truth);
    assert!(gap_off > 5.0, "{gap_off}");

    let mut on = start.clone();
    let out = passes(&mut on);
    let c = out.consensus_start.as_ref().unwrap();
    assert!(c.start_sigma_px > 5.0, "{c:?}");
    let sigma = c.sigma_px.unwrap();
    assert!(sigma < c.start_sigma_px / 20.0, "{c:?}");
    assert!(c.bounds_px.len() >= 2, "{c:?}");
    // Nearly every moved observation is set aside before the first solve,
    // and hardly any other.
    let named = moved.iter().filter(|o| c.set_aside.contains(o)).count();
    assert!(named * 10 >= moved.len() * 9, "{named} of {}", moved.len());
    let clean = start.uv.len() - moved.len();
    let others = c.set_aside.len() - named;
    assert!(others * 100 <= clean, "{others} of {clean}");
    assert_eq!(out.passes[0].solve_sigma_px, sigma);
    assert_eq!(out.end, PassesEnd::Settled);
    let gap = rotation_gap_deg(&on, &truth);
    assert!(gap < 0.02, "{gap}");
}

/// From a start most of whose residuals are mismatches, σ at their median is
/// hundreds of times the noise, and a round at five times it, a bound most of
/// the frame is within, lowers σ by less than a tenth, which would end the
/// start there; the passes from that start turn the images by tens of
/// degrees. The residuals' lower quartile reads the untouched points' noise,
/// so the first round's bound is read in it: the points whose observations
/// were moved in most images have no consensus and are set aside, σ falls to
/// the noise before the first solve, the start goes on to a second round,
/// and the passes end near the answer the scene gives from its true state.
#[test]
fn a_start_mostly_of_mismatches_reads_its_bound_at_the_lower_quartile() {
    let mut start = Scene::new();
    let moved = contaminate_most(&mut start);
    let (median, quartile) = start_noise(&start);
    // Per axis, the noise is uniform in ±0.3 px: σ of about 0.17 px.
    let noise = NOISE_PX / 3f64.sqrt();
    assert!(median > 100.0 * noise, "{median}");
    assert!(quartile < 3.0 * noise, "{quartile}");

    let mut on = start.clone();
    let out = passes(&mut on);
    let c = out.consensus_start.as_ref().unwrap();
    assert_eq!(c.start_sigma_px, median);
    let set_aside_sigmas = MismatchOptions::default().set_aside_sigmas;
    assert_eq!(c.bounds_px[0], set_aside_sigmas * quartile);
    assert!(c.bounds_px.len() >= 2, "{c:?}");
    let sigma = c.sigma_px.unwrap();
    assert!(sigma < 2.0 * noise, "{c:?}");
    let mut aside = c.points_set_aside.clone();
    aside.sort_unstable();
    assert_eq!(aside, moved);
    assert_eq!(out.end, PassesEnd::Settled);
    let truth = solved_from_truth();
    let gap = rotation_gap_deg(&on, &truth);
    assert!(gap < 0.05, "{gap}");

    // Without the start the first solve, read in that σ, turns the images.
    let mut off = start.clone();
    passes_with(
        &mut off,
        start.everything(),
        None,
        &AdjustmentPassesOptions {
            max_passes: 1,
            ..without_consensus_start()
        },
        &Progress::none(),
    )
    .unwrap();
    let gap_off = rotation_gap_deg(&off, &truth);
    assert!(gap_off > 5.0, "{gap_off}");
}

/// The bound's noise level is the lower of the two σs, and the median's
/// where the quartile has none to read; the quartile's σ reads noise alone
/// as the median does, to within a percent, and within twice it where three
/// of every five residuals are mismatches, which the median reads at tens of
/// times it.
#[test]
fn the_bound_is_read_in_the_lower_of_the_median_and_the_lower_quartile() {
    assert_eq!(consensus_bound_sigma(2.0, Some(0.5)), 0.5);
    assert_eq!(consensus_bound_sigma(0.5, Some(2.0)), 0.5);
    assert_eq!(consensus_bound_sigma(0.5, None), 0.5);

    // Norms of a two-dimensional Gaussian of σ 1, by the inverse of the
    // Rayleigh's distribution over evenly spaced shares, then three of every
    // five replaced with norms of 50 to 450 px.
    let n = 2000;
    let noise: Vec<f64> = (0..n)
        .map(|k| (-2.0 * (1.0 - (k as f64 + 0.5) / n as f64).ln()).sqrt())
        .collect();
    let mixed: Vec<f64> = noise
        .iter()
        .enumerate()
        .map(|(k, &r)| {
            if k % 5 < 3 {
                50.0 + 400.0 * (k as f64 / n as f64)
            } else {
                r
            }
        })
        .collect();
    let obs_img = vec![0u32; n];
    let obs_pt: Vec<u32> = (0..n as u32).collect();
    let inclusion = Inclusion::everything(n, n, 1);
    let read = |r: &[f64]| {
        let median = median_noise(
            r,
            &obs_img,
            &obs_pt,
            &inclusion,
            1e-6,
            &MedianNoiseOptions::default(),
        )
        .unwrap()
        .sigma_px
        .unwrap();
        (
            median,
            quartile_noise(r, &obs_img, &obs_pt, &inclusion, 1e-6).unwrap(),
        )
    };
    let (median, quartile) = read(&noise);
    assert!(
        (median - 1.0).abs() < 0.01 && (quartile - 1.0).abs() < 0.01,
        "{median} {quartile}"
    );
    // With two of every five residuals noise, the lower quartile is that
    // noise's 62nd percentile: within twice the noise.
    let (median, quartile) = read(&mixed);
    assert!(median > 50.0, "{median}");
    assert!(quartile < 2.0, "{quartile}");
    // With nothing to read, neither has a σ.
    let mut none = Inclusion::everything(n, n, 1);
    none.images[0] = ImageClass::Stuck;
    assert_eq!(quartile_noise(&noise, &obs_img, &obs_pt, &none, 1e-6), None);
}

/// From the scene's own solve the consensus start changes the answer by less
/// than a thousandth of a degree, where the noise turns an image by about a
/// hundredth: it places each point again and sets aside nothing.
#[test]
fn a_clean_start_is_left_within_noise() {
    let truth = solved_from_truth();
    let mut on = truth.clone();
    let out_on = passes(&mut on);
    let mut off = truth.clone();
    let out_off = passes_with(
        &mut off,
        truth.everything(),
        None,
        &without_consensus_start(),
        &Progress::none(),
    )
    .unwrap();
    let c = out_on.consensus_start.as_ref().unwrap();
    assert!(
        c.set_aside.is_empty() && c.points_set_aside.is_empty(),
        "{c:?}"
    );
    // Over this scene's noise, uniform per axis, the lower quartile reads no
    // lower σ than the median, so the first bound is the median's, as
    // without the quartile.
    let (median, quartile) = start_noise(&truth);
    assert_eq!(c.start_sigma_px, median);
    assert!(quartile >= median, "{quartile} {median}");
    assert_eq!(
        c.bounds_px[0],
        MismatchOptions::default().set_aside_sigmas * median
    );
    assert_eq!(out_on.inclusion, out_off.inclusion);
    let gap = rotation_gap_deg(&on, &off);
    assert!(gap < 0.001, "{gap}");
    // The noise's own scale: the solve from the true state against the
    // scene's truth.
    let noise = rotation_gap_deg(&truth, &Scene::new());
    assert!(noise > 10.0 * gap, "{noise} against {gap}");
}

/// A held point keeps its coordinate, and neither its row nor its
/// observations are read; a ranged point is placed again at its distance and
/// keeps it. Neither is set aside, though both were placed through moved
/// observations.
#[test]
fn held_and_ranged_points_are_kept() {
    let mut s = Scene::new();
    s.perturb();
    let moved = contaminate(&mut s);
    let (held, ranged) = (5usize, 9usize);
    for p in [held, ranged] {
        assert!(moved.iter().any(|&o| s.obs_pt[o] as usize == p));
    }
    let mut constraints = PointConstraints::all_free(s.points.len());
    constraints.hold(held);
    let origin = |s: &Scene| -(s.quats[0].inverse() * s.trans[0]);
    // The true distance from image 0, which the perturbation does not move.
    let distance = (Vector3::from(s.truth_points[ranged]) - origin(&s)).norm();
    constraints.constrain_distance(ranged, distance, Some(DistanceReference::Image(0)));
    let held_row = s.points[held];
    let start = s.everything();
    let cam = s.cam.clone();
    let out = bundle_adjust_in_passes(
        &BaCameras::shared(&cam, N_IMG),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(&s.at_infinity),
        Some(&constraints),
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        None,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        start,
        &AdjustmentPassesOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    let c = out.consensus_start.as_ref().unwrap();
    assert!(c.sigma_px.is_some() && !c.set_aside.is_empty(), "{c:?}");
    assert!(!c.placed.contains(&held));
    assert!(c.set_aside.iter().all(|&o| s.obs_pt[o] as usize != held));
    assert!(c.placed.contains(&ranged));
    for p in [held, ranged] {
        assert!(!c.points_set_aside.contains(&p));
        assert_eq!(out.inclusion.points[p], PointInclusion::Included);
    }
    assert_eq!(s.points[held], held_row);
    let now = (Vector3::from(s.points[ranged]) - origin(&s)).norm();
    assert!((now - distance).abs() < 1e-9 * distance, "{now} {distance}");
}

/// A point holding an included protected observation is not read: the start
/// neither places it again nor sets aside any of its observations, though
/// the protected one was moved to a random pixel, which it sets aside
/// unprotected.
#[test]
fn a_point_with_a_protected_observation_is_not_read() {
    let mut start = Scene::new();
    start.perturb();
    let moved = contaminate(&mut start);
    let shielded = moved[10];
    let point = start.obs_pt[shielded] as usize;
    let mut protected = vec![false; start.uv.len()];
    protected[shielded] = true;
    let one_pass = AdjustmentPassesOptions {
        max_passes: 1,
        ..AdjustmentPassesOptions::default()
    };

    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        start.everything(),
        Some(&protected),
        &one_pass,
        &Progress::none(),
    )
    .unwrap();
    let c = out.consensus_start.as_ref().unwrap();
    assert!(!c.set_aside.is_empty(), "{c:?}");
    assert!(!c.placed.contains(&point), "{c:?}");
    assert!(!c.points_set_aside.contains(&point), "{c:?}");
    assert!(c.set_aside.iter().all(|&o| s.obs_pt[o] as usize != point));

    // Unprotected, the start sets the moved observation aside.
    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        start.everything(),
        None,
        &one_pass,
        &Progress::none(),
    )
    .unwrap();
    let c = out.consensus_start.as_ref().unwrap();
    assert!(c.set_aside.contains(&shielded), "{c:?}");
}

/// The consensus start reads its bound from the mismatch test's, so with
/// that test off it does not run, as with the setting off.
#[test]
fn the_consensus_start_is_off_with_the_setting_or_without_a_mismatch_bound() {
    let mut start = Scene::new();
    start.perturb();
    contaminate(&mut start);
    let unbounded = AdjustmentPassesOptions {
        mismatch: MismatchOptions {
            set_aside_sigmas: f64::INFINITY,
            ..MismatchOptions::default()
        },
        max_passes: 1,
        ..AdjustmentPassesOptions::default()
    };
    let off = AdjustmentPassesOptions {
        consensus_start: false,
        ..unbounded.clone()
    };
    let mut a = start.clone();
    let out_a = passes_with(
        &mut a,
        start.everything(),
        None,
        &unbounded,
        &Progress::none(),
    )
    .unwrap();
    let mut b = start.clone();
    let out_b = passes_with(&mut b, start.everything(), None, &off, &Progress::none()).unwrap();
    assert!(out_a.consensus_start.is_none() && out_b.consensus_start.is_none());
    assert_eq!(bits(&a), bits(&b));
}
