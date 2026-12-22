// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The plain solve, [`bundle_adjust_solve`]: its parity with a one-round
//! `(∞, s)` schedule, the observation set it is given, the guard, the
//! derived prior's second run without re-triangulation, and its refusals.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use crate::progress::Event;

/// What a case releases: the shared focal, and each image's focal scale and
/// principal-point offset under the prior `prior`.
#[derive(Clone, Copy, Default)]
struct Releases {
    opt_f: bool,
    opt_image: bool,
    prior: Option<ImagePriorOptions>,
}

/// The kernel at the one-round schedule `(∞, loss_scale)`.
fn kernel_one_round(
    s: &mut Scene,
    mask: Option<&[bool]>,
    r: Releases,
    loss_scale: f64,
    min_track: usize,
) -> BundleAdjustment {
    bundle_adjust(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        mask,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        r.opt_f,
        false,
        false,
        false,
        r.opt_image,
        r.opt_image,
        false,
        false,
        r.prior.as_ref(),
        &[BaSchedule {
            trim_px: f64::INFINITY,
            loss_scale,
        }],
        60,
        min_track,
        12,
        &Progress::none(),
    )
    .unwrap()
}

/// The plain solve over `included`, its guard sparing `guard_spared`, under
/// `progress`.
#[allow(clippy::too_many_arguments)]
fn plain_solve_with(
    s: &mut Scene,
    mask: Option<&[bool]>,
    r: Releases,
    included: &[bool],
    sigma_px: f64,
    guard_spared: Option<&[bool]>,
    options: &BundleSolveOptions,
    progress: &Progress<'_>,
) -> Result<BundleAdjustment, BaInputError> {
    bundle_adjust_solve(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        mask,
        included,
        sigma_px,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        guard_spared,
        r.opt_f,
        false,
        false,
        false,
        r.opt_image,
        r.opt_image,
        false,
        false,
        r.prior.as_ref(),
        options,
        progress,
    )
}

/// [`plain_solve_with`], reporting nothing.
fn plain_solve(
    s: &mut Scene,
    mask: Option<&[bool]>,
    r: Releases,
    included: &[bool],
    sigma_px: f64,
    options: &BundleSolveOptions,
) -> Result<BundleAdjustment, BaInputError> {
    plain_solve_with(
        s,
        mask,
        r,
        included,
        sigma_px,
        None,
        options,
        &Progress::none(),
    )
}

/// The noise level and loss scale in noise levels whose product is the loss
/// scale `LOSS_SCALE`, exactly.
const SIGMA_PX: f64 = 0.5;
const LOSS_SCALE_SIGMAS: f64 = 3.0;
const LOSS_SCALE: f64 = 1.5;

/// Two solves' whole answers, bit for bit: the poses, the points, the cameras,
/// the image adjustments, every residual norm, the representation of every
/// point, the final round and how each round ended.
fn assert_same_answer(a: &Scene, oa: &BundleAdjustment, b: &Scene, ob: &BundleAdjustment) {
    assert_eq!(pose_bits(&a.quats, &a.trans), pose_bits(&b.quats, &b.trans));
    assert_eq!(point_bits(&a.points), point_bits(&b.points));
    assert_eq!(res_bits(&oa.residual_norms), res_bits(&ob.residual_norms));
    // `{:?}` of an `f64` is the shortest text that reads back to the same
    // bits, so equal text is equal values.
    assert_eq!(format!("{:?}", oa.cameras), format!("{:?}", ob.cameras));
    assert_eq!(
        format!("{:?}", oa.image_adjustments),
        format!("{:?}", ob.image_adjustments)
    );
    assert_eq!(oa.point_at_infinity, ob.point_at_infinity);
    assert_eq!(format!("{:?}", oa.rounds), format!("{:?}", ob.rounds));
    assert_eq!(
        format!("{:?}", oa.final_round),
        format!("{:?}", ob.final_round)
    );
}

/// The parity of the plain solve over every observation with no guard and the
/// kernel's one-round `(∞, s)` schedule at a `min_track` of one, on `build`'s
/// scene. Returns the kernel's answer, for the caller to check that the case
/// solved something.
fn assert_parity(build: impl Fn() -> (Scene, Option<Vec<bool>>), r: Releases) -> BundleAdjustment {
    let (mut kernel, mask) = build();
    let out_kernel = kernel_one_round(&mut kernel, mask.as_deref(), r, LOSS_SCALE, 1);
    let (mut solve, mask) = build();
    let all = vec![true; solve.uv.len()];
    let out_solve = plain_solve(
        &mut solve,
        mask.as_deref(),
        r,
        &all,
        SIGMA_PX,
        &BundleSolveOptions::new(LOSS_SCALE_SIGMAS),
    )
    .unwrap();
    assert_same_answer(&kernel, &out_kernel, &solve, &out_solve);
    out_kernel
}

/// `make_perturbed_scene`'s poses moved again: rotations by up to 0.02 rad
/// and translations by up to 0.05, deterministically.
fn perturb_poses(s: &mut Scene) {
    for i in 1..s.quats.len() {
        let d = Vector3::new(
            0.02 * jitter(i, 41),
            0.02 * jitter(i, 42),
            0.02 * jitter(i, 43),
        );
        s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
        s.trans[i] += Vector3::new(
            0.05 * jitter(i, 44),
            0.05 * jitter(i, 45),
            0.05 * jitter(i, 46),
        );
    }
}

/// A pinhole scene from a perturbed start with the focal released, the same
/// with ten points at infinity among the points, a fisheye scene whose
/// observations reach past 90° off the axis with the focal released, and a
/// pinhole scene with each image's focal scale and principal-point offset
/// released under fixed prior widths: the plain solve is the one-round
/// schedule on each, bit for bit.
#[test]
fn plain_solve_matches_a_one_round_unbounded_schedule_bit_for_bit() {
    let start = make_perturbed_scene();
    let out = assert_parity(
        || (make_perturbed_scene(), None),
        Releases {
            opt_f: true,
            ..Releases::default()
        },
    );
    // The case solved something: the focal and the poses moved.
    assert_ne!(
        ba_focal(&out).to_bits(),
        start.cam.focal_lengths().0.to_bits()
    );
    assert_eq!(out.rounds.len(), 1);

    let out = assert_parity(
        || {
            let mut s = make_perturbed_scene();
            let ids = add_direction_tracks(&mut s, 10, 900, 0.3);
            let mask = dir_mask(&s, &ids);
            (s, Some(mask))
        },
        Releases::default(),
    );
    assert!(out.point_at_infinity.iter().any(|&d| d));

    let (fisheye, beyond_ninety) = make_fisheye_scene(6, 90);
    assert!(beyond_ninety > 0);
    let out = assert_parity(
        || {
            let (mut s, _) = make_fisheye_scene(6, 90);
            perturb_poses(&mut s);
            (s, None)
        },
        Releases {
            opt_f: true,
            ..Releases::default()
        },
    );
    assert_ne!(
        ba_focal(&out).to_bits(),
        fisheye.cam.focal_lengths().0.to_bits()
    );

    let fixed = ImagePriorOptions {
        fixed: Some(ImagePriorWidths {
            focal: 0.01,
            principal_point: 0.01,
            radial_bspline: 0.01,
            rolling_shutter: 0.01,
        }),
        ..ImagePriorOptions::default()
    };
    let out = assert_parity(
        || (make_perturbed_scene(), None),
        Releases {
            opt_image: true,
            prior: Some(fixed),
            ..Releases::default()
        },
    );
    // Fixed widths run one round, and the images' adjustments moved.
    assert_eq!(out.rounds.len(), 1);
    assert!(out.image_adjustments.iter().any(|a| !a.is_zero()));
}

/// A point observed once more, in one image, where it projects: a track the
/// kernel's `min_track` of two drops.
fn add_single_observation_point(s: &mut Scene) -> usize {
    let x = [0.3, -0.2, 0.1];
    let c = s.quats[0] * Vector3::new(x[0], x[1], x[2]) + s.trans[0];
    let (u, v) = s.cam.ray_to_pixel([c.x, c.y, c.z]).unwrap();
    let k = s.uv.len();
    s.points.push(x);
    s.uv.push([u + 0.4, v - 0.3]);
    s.obs_img.push(0);
    s.obs_pt.push((s.points.len() - 1) as u32);
    k
}

/// Over the observations a one-round `(∞, s)` schedule kept at the default
/// `min_track` of two, the plain solve is that round bit for bit: the draft's
/// form of the parity, where the kernel's track survival dropped something.
#[test]
fn plain_solve_over_the_kept_set_matches_a_round_that_dropped_a_track() {
    let build = || {
        let mut s = make_perturbed_scene();
        let k = add_single_observation_point(&mut s);
        (s, k)
    };
    let (mut kernel, lone) = build();
    let out_kernel = kernel_one_round(&mut kernel, None, Releases::default(), LOSS_SCALE, 2);
    let kept = &out_kernel.final_round.as_ref().unwrap().kept;
    // The round dropped the lone observation, and only it.
    assert!(!kept.contains(&lone));
    assert_eq!(kept.len(), kernel.uv.len() - 1);
    let mut included = vec![false; kernel.uv.len()];
    for &k in kept {
        included[k] = true;
    }
    let (mut solve, _) = build();
    let out_solve = plain_solve(
        &mut solve,
        None,
        Releases::default(),
        &included,
        SIGMA_PX,
        &BundleSolveOptions::new(LOSS_SCALE_SIGMAS),
    )
    .unwrap();
    assert_same_answer(&kernel, &out_kernel, &solve, &out_solve);
}

/// An observation left out of the solve has no say in it: corrupting it by
/// 80 px changes nothing the solve returns but that observation's own residual
/// norm, which is still reported. Included, the same corruption moves the
/// poses, so the comparison can tell.
#[test]
fn an_observation_left_out_does_not_move_the_solve() {
    let victim = 17;
    let corrupt = |s: &mut Scene| {
        s.uv[victim][0] += 80.0;
        s.uv[victim][1] -= 60.0;
    };
    let options = BundleSolveOptions::new(LOSS_SCALE_SIGMAS);
    let n_obs = make_perturbed_scene().uv.len();
    let mut left_out = vec![true; n_obs];
    left_out[victim] = false;

    let mut clean = make_perturbed_scene();
    let out_clean = plain_solve(
        &mut clean,
        None,
        Releases::default(),
        &left_out,
        SIGMA_PX,
        &options,
    )
    .unwrap();
    let mut corrupted = make_perturbed_scene();
    corrupt(&mut corrupted);
    let out_corrupted = plain_solve(
        &mut corrupted,
        None,
        Releases::default(),
        &left_out,
        SIGMA_PX,
        &options,
    )
    .unwrap();

    assert_eq!(
        pose_bits(&clean.quats, &clean.trans),
        pose_bits(&corrupted.quats, &corrupted.trans)
    );
    assert_eq!(point_bits(&clean.points), point_bits(&corrupted.points));
    assert_eq!(
        format!("{:?}", out_clean.cameras),
        format!("{:?}", out_corrupted.cameras)
    );
    let kept = &out_corrupted.final_round.as_ref().unwrap().kept;
    assert!(!kept.contains(&victim));
    assert_eq!(kept.len(), n_obs - 1);
    // Every residual norm but the victim's is the clean solve's, and the
    // victim's is reported at the size of its corruption.
    for k in (0..n_obs).filter(|&k| k != victim) {
        assert_eq!(
            out_clean.residual_norms[k].to_bits(),
            out_corrupted.residual_norms[k].to_bits()
        );
    }
    assert!(out_clean.residual_norms[victim] < 1.0);
    assert!(out_corrupted.residual_norms[victim] > 90.0);

    // Included, the corrupted observation pulls the solve.
    let mut pulled = make_perturbed_scene();
    corrupt(&mut pulled);
    plain_solve(
        &mut pulled,
        None,
        Releases::default(),
        &vec![true; n_obs],
        SIGMA_PX,
        &options,
    )
    .unwrap();
    assert_ne!(
        pose_bits(&clean.quats, &clean.trans),
        pose_bits(&pulled.quats, &pulled.trans)
    );
}

/// An observation left out of the solve is as if it were not supplied: the
/// solve over every observation but one is, bit for bit, the solve over the
/// same scene with that observation removed from the arrays, poses, points,
/// cameras and every other observation's residual norm alike. Its point's
/// inverse-depth anchor reads the given set, so the left-out observation's
/// camera does not count toward it; read over every supplied observation it
/// would, and the two solves would part.
#[test]
fn an_observation_left_out_is_as_if_it_were_removed() {
    let victim = 17;
    let base = make_perturbed_scene();
    let point = base.obs_pt[victim];
    // The point keeps observations enough to stay in the solve.
    assert!(base.obs_pt.iter().filter(|&&p| p == point).count() >= 3);
    let n_obs = base.uv.len();
    let options = BundleSolveOptions::new(LOSS_SCALE_SIGMAS);

    let mut left_out = base.clone();
    let mut included = vec![true; n_obs];
    included[victim] = false;
    let out_left_out = plain_solve(
        &mut left_out,
        None,
        Releases::default(),
        &included,
        SIGMA_PX,
        &options,
    )
    .unwrap();

    let mut removed = base.clone();
    removed.uv.remove(victim);
    removed.obs_img.remove(victim);
    removed.obs_pt.remove(victim);
    let out_removed = plain_solve(
        &mut removed,
        None,
        Releases::default(),
        &vec![true; n_obs - 1],
        SIGMA_PX,
        &options,
    )
    .unwrap();

    assert_eq!(
        pose_bits(&left_out.quats, &left_out.trans),
        pose_bits(&removed.quats, &removed.trans)
    );
    assert_eq!(point_bits(&left_out.points), point_bits(&removed.points));
    assert_eq!(
        format!("{:?}", out_left_out.cameras),
        format!("{:?}", out_removed.cameras)
    );
    let mut others = out_left_out.residual_norms.clone();
    others.remove(victim);
    assert_eq!(res_bits(&others), res_bits(&out_removed.residual_norms));
    assert_eq!(
        out_left_out.point_at_infinity,
        out_removed.point_at_infinity
    );
}

/// The guard sets aside the included observations whose residual is over it
/// at the start, and only those: the solve is the one over the given set less
/// them, bit for bit, and their residual norms are still reported.
#[test]
fn the_guard_sets_aside_what_is_over_it_at_the_start() {
    let victims = [5, 40, 101];
    let build = || {
        let mut s = make_perturbed_scene();
        for (j, &k) in victims.iter().enumerate() {
            s.uv[k][0] += 120.0 + 10.0 * j as f64;
        }
        s
    };
    // At the start the perturbed scene's residuals are under 50 px and the
    // corrupted ones' over it: the guard at 100 σ of 0.5 px parts them.
    {
        let s = build();
        let (start, _) = residual_norms_depths(
            std::slice::from_ref(&s.cam),
            &vec![0; s.quats.len()],
            &s.quats,
            &s.trans,
            &s.points,
            &vec![false; s.points.len()],
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
        );
        for (k, r) in start.iter().enumerate() {
            assert_eq!(*r >= 50.0, victims.contains(&k), "observation {k}: {r}");
        }
    }
    let n_obs = build().uv.len();
    let guarded_options = BundleSolveOptions {
        guard_sigmas: 100.0,
        ..BundleSolveOptions::new(LOSS_SCALE_SIGMAS)
    };
    let mut guarded = build();
    let out_guarded = plain_solve(
        &mut guarded,
        None,
        Releases::default(),
        &vec![true; n_obs],
        SIGMA_PX,
        &guarded_options,
    )
    .unwrap();
    let kept = &out_guarded.final_round.as_ref().unwrap().kept;
    let expected: Vec<usize> = (0..n_obs).filter(|k| !victims.contains(k)).collect();
    assert_eq!(kept, &expected);
    for &k in &victims {
        assert!(out_guarded.residual_norms[k] > 60.0);
    }

    let mut given_less = vec![true; n_obs];
    for &k in &victims {
        given_less[k] = false;
    }
    let mut excluded = build();
    let out_excluded = plain_solve(
        &mut excluded,
        None,
        Releases::default(),
        &given_less,
        SIGMA_PX,
        &BundleSolveOptions::new(LOSS_SCALE_SIGMAS),
    )
    .unwrap();
    assert_same_answer(&guarded, &out_guarded, &excluded, &out_excluded);
}

/// The guard spares what `guard_spared` marks and nothing else: a spared
/// observation over the guard is solved over at the loss scale of the
/// others, so the solve is the unguarded one over the given set less the
/// guarded observation that is not spared, bit for bit, and a spared
/// observation whose point is not finite is still left out.
#[test]
fn the_guard_spares_what_it_is_told_to_and_nothing_else() {
    let victims = [5, 40, 101];
    let lost = 17;
    let build = || {
        let mut s = make_perturbed_scene();
        for (j, &k) in victims.iter().enumerate() {
            s.uv[k][0] += 120.0 + 10.0 * j as f64;
        }
        s.points[s.obs_pt[lost] as usize] = [f64::NAN; 3];
        s
    };
    let n_obs = build().uv.len();
    let lost_point = build().obs_pt[lost];
    let mut spared = vec![false; n_obs];
    for k in [victims[0], victims[1], lost] {
        spared[k] = true;
    }
    let guarded_options = BundleSolveOptions {
        guard_sigmas: 100.0,
        ..BundleSolveOptions::new(LOSS_SCALE_SIGMAS)
    };
    let mut sparing = build();
    let out_sparing = plain_solve_with(
        &mut sparing,
        None,
        Releases::default(),
        &vec![true; n_obs],
        SIGMA_PX,
        Some(&spared),
        &guarded_options,
        &Progress::none(),
    )
    .unwrap();
    let kept = &out_sparing.final_round.as_ref().unwrap().kept;
    assert!(kept.contains(&victims[0]) && kept.contains(&victims[1]));
    assert!(!kept.contains(&victims[2]));
    assert!(kept.iter().all(|&k| build().obs_pt[k] != lost_point));

    // The same solve with no guard, given every observation but the one
    // the guard set aside: the spared ones are ordinary members of it.
    let mut given_less = vec![true; n_obs];
    given_less[victims[2]] = false;
    let mut unguarded = build();
    let out_unguarded = plain_solve(
        &mut unguarded,
        None,
        Releases::default(),
        &given_less,
        SIGMA_PX,
        &BundleSolveOptions::new(LOSS_SCALE_SIGMAS),
    )
    .unwrap();
    assert_eq!(kept, &out_unguarded.final_round.as_ref().unwrap().kept);
    assert_same_answer(&sparing, &out_sparing, &unguarded, &out_unguarded);

    // A mask with no `true` spares nothing: the guarded solve, bit for bit.
    let mut none_spared = build();
    let out_none_spared = plain_solve_with(
        &mut none_spared,
        None,
        Releases::default(),
        &vec![true; n_obs],
        SIGMA_PX,
        Some(&vec![false; n_obs]),
        &guarded_options,
        &Progress::none(),
    )
    .unwrap();
    let mut guarded = build();
    let out_guarded = plain_solve(
        &mut guarded,
        None,
        Releases::default(),
        &vec![true; n_obs],
        SIGMA_PX,
        &guarded_options,
    )
    .unwrap();
    assert_same_answer(&none_spared, &out_none_spared, &guarded, &out_guarded);
}

/// The guard spares nothing else: an observation `guard_spared` marks whose
/// point is in front of its camera but under the in-front floor, with a
/// residual that is valid, is left out as any other.
#[test]
fn a_spared_observation_under_the_in_front_floor_is_left_out() {
    let mut s = make_perturbed_scene();
    let k0 = 23;
    let (i, p) = (s.obs_img[k0] as usize, s.obs_pt[k0] as usize);
    // The point moved along its ray in image i to 1e-7 of its distance from
    // the centre: the same pixel, at a depth under the floor's 1e-6 of the
    // scene's median depth.
    let centre = -(s.quats[i].inverse() * s.trans[i]);
    let x = Vector3::from(s.points[p]);
    let near = centre + 1e-7 * (x - centre);
    s.points[p] = [near.x, near.y, near.z];
    let n_obs = s.uv.len();
    let is_dir = vec![false; s.points.len()];
    let (norms, depths) = residual_norms_depths(
        &[s.cam.clone()],
        &vec![0; s.quats.len()],
        &s.quats,
        &s.trans,
        &s.points,
        &is_dir,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
    );
    let floor = in_front_floor(&depths, &is_dir, &s.obs_pt);
    // The case this test is about: a valid residual, in front of the camera
    // and under the floor.
    assert!(norms[k0] < 10.0, "residual {}", norms[k0]);
    assert!(
        depths[k0] > 0.0 && depths[k0] < floor,
        "depth {} against {floor}",
        depths[k0]
    );

    // Every observation of the point spared, under a guard that would set
    // aside its others, now far off.
    let spared: Vec<bool> = s.obs_pt.iter().map(|&q| q as usize == p).collect();
    let out = plain_solve_with(
        &mut s,
        None,
        Releases::default(),
        &vec![true; n_obs],
        SIGMA_PX,
        Some(&spared),
        &BundleSolveOptions {
            guard_sigmas: 100.0,
            ..BundleSolveOptions::new(LOSS_SCALE_SIGMAS)
        },
        &Progress::none(),
    )
    .unwrap();
    let kept = &out.final_round.as_ref().unwrap().kept;
    assert!(!kept.contains(&k0));
    // The point's spared observations in front of their cameras are kept.
    assert!((0..n_obs).any(|k| k != k0 && spared[k] && depths[k] > floor && kept.contains(&k)));
}

/// Under a derived per-image prior the solve runs twice over one set, and
/// re-triangulates nothing between the two: a point none of whose
/// observations is given comes back as it went in. The kernel's one round
/// runs twice too, and there the same point, solved over its observations,
/// moves, so its start is not already where a solve would leave it.
#[test]
fn a_derived_prior_runs_twice_without_re_triangulating() {
    let r = Releases {
        opt_image: true,
        ..Releases::default()
    };
    let victim_point = 7u32;
    let mut s = make_perturbed_scene();
    let start_point = s.points[victim_point as usize];
    let included: Vec<bool> = s.obs_pt.iter().map(|&p| p != victim_point).collect();
    let out = plain_solve(
        &mut s,
        None,
        r,
        &included,
        SIGMA_PX,
        &BundleSolveOptions::new(LOSS_SCALE_SIGMAS),
    )
    .unwrap();
    assert_eq!(out.rounds.len(), 2);
    assert!(out.image_priors[0].as_ref().unwrap().derived);
    assert_eq!(
        point_bits(&[s.points[victim_point as usize]]),
        point_bits(&[start_point])
    );
    let expected: Vec<usize> = (0..included.len()).filter(|&k| included[k]).collect();
    assert_eq!(out.final_round.as_ref().unwrap().kept, expected);

    // The kernel's one round runs twice, and the point, solved there, moves.
    let mut k = make_perturbed_scene();
    let out_kernel = kernel_one_round(&mut k, None, r, LOSS_SCALE, 1);
    assert_eq!(out_kernel.rounds.len(), 2);
    assert_ne!(
        point_bits(&[k.points[victim_point as usize]]),
        point_bits(&[start_point])
    );
}

/// A cancelled `Progress` stops the solve before its round, and it returns
/// the state it was given, as the kernel does.
#[test]
fn a_cancelled_solve_returns_the_state_it_was_given() {
    let mut s = make_perturbed_scene();
    let start = s.clone();
    let flag = AtomicBool::new(true);
    let out = plain_solve_with(
        &mut s,
        None,
        Releases::default(),
        &vec![true; start.uv.len()],
        SIGMA_PX,
        None,
        &BundleSolveOptions::new(LOSS_SCALE_SIGMAS),
        &Progress::none().cancelled_by(&flag),
    )
    .unwrap();
    assert!(out.rounds.is_empty());
    assert!(out.final_round.is_none());
    assert_eq!(
        pose_bits(&s.quats, &s.trans),
        pose_bits(&start.quats, &start.trans)
    );
    assert_eq!(point_bits(&s.points), point_bits(&start.points));
}

/// A solve cancelled before it accepts a step hands back the state it was
/// given, bit for bit, wherever the cancel lands: before the round, or as the
/// round opens, before its first iteration. The state is chosen so that any
/// trip through the solve's own representation shows: direction rows not of
/// unit length, which the solve normalizes, free points it solves in inverse
/// depth about an anchor, and per-image focal and principal-point adjustments
/// of non-zero mean, which a round re-centres.
#[test]
fn a_solve_cancelled_before_its_first_step_moves_nothing() {
    let mut start = make_perturbed_scene();
    let n_pt = start.points.len();
    let n_img = start.quats.len();
    let mut at_infinity = vec![false; n_pt];
    for (p, dir) in at_infinity.iter_mut().enumerate().take(5) {
        *dir = true;
        start.points[p] = [0.3 * (p as f64 + 1.0), -0.2, -1.7];
    }
    let adjustments: Vec<IntrinsicAdjustment> = (0..n_img)
        .map(|i| IntrinsicAdjustment {
            focal: 0.013 * (i as f64 + 1.0),
            principal_point: [0.0031 * i as f64, -0.0017 * (i as f64 + 2.0)],
            ..IntrinsicAdjustment::default()
        })
        .collect();
    let solve = |s: &mut Scene, progress: &Progress<'_>| {
        let cameras = BaCameras {
            image_adjustments: Some(Cow::Borrowed(&adjustments)),
            ..BaCameras::shared(&s.cam, n_img)
        };
        bundle_adjust_solve(
            &cameras,
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            Some(&at_infinity),
            &vec![true; s.uv.len()],
            SIGMA_PX,
            None,
            FreePointPolicy::default(),
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            None,
            false,
            false,
            false,
            false,
            true,
            true,
            false,
            false,
            None,
            &BundleSolveOptions::new(LOSS_SCALE_SIGMAS),
            progress,
        )
        .unwrap()
    };
    let check = |s: &Scene, out: &BundleAdjustment| {
        assert_eq!(out.point_at_infinity, at_infinity);
        assert_eq!(
            pose_bits(&s.quats, &s.trans),
            pose_bits(&start.quats, &start.trans)
        );
        // The finite points, which the round holds in inverse depth, and the
        // direction rows, which the solve normalizes, each checked alone.
        assert_eq!(point_bits(&s.points[5..]), point_bits(&start.points[5..]));
        assert_eq!(point_bits(&s.points[..5]), point_bits(&start.points[..5]));
        // `{:?}` of an `f64` is the shortest text that reads back to the
        // same bits, so equal text is equal values.
        assert_eq!(format!("{:?}", out.cameras), format!("{:?}", [&start.cam]));
        assert_eq!(
            format!("{:?}", out.image_adjustments),
            format!("{adjustments:?}")
        );
    };

    // Uncancelled, the solve moves the poses and the points.
    let mut free = start.clone();
    let out = solve(&mut free, &Progress::none());
    assert!(out.final_round.is_some());
    assert_ne!(point_bits(&free.points), point_bits(&start.points));

    // Cancelled before the call: no round runs.
    let flag = AtomicBool::new(true);
    let mut s = start.clone();
    let out = solve(&mut s, &Progress::none().cancelled_by(&flag));
    assert!(out.rounds.is_empty());
    check(&s, &out);

    // Cancelled as the round opens: the round runs no iteration.
    let flag = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase: "round", .. } = event {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let mut s = start.clone();
    let out = solve(&mut s, &Progress::to(&sink).cancelled_by(&flag));
    assert_eq!(out.rounds.len(), 1);
    let round = out.rounds[0];
    assert_eq!(round.end, RoundEnd::Stopped);
    // No step was taken, so the round ends at the cost it started at.
    assert_eq!(round.cost.to_bits(), round.start_cost.to_bits());
    assert!(
        round.start_cost.is_finite() && round.start_cost > 0.0,
        "{round:?}"
    );
    check(&s, &out);
}

/// Each refusal of the plain solve's own input is an error, before anything
/// moves; a kernel refusal still comes through.
#[test]
fn the_plain_solve_refuses_bad_settings() {
    let start = make_perturbed_scene();
    let n_obs = start.uv.len();
    let all = vec![true; n_obs];
    let refuse = |included: &[bool], sigma_px: f64, options: BundleSolveOptions| {
        let mut s = start.clone();
        let err = plain_solve(
            &mut s,
            None,
            Releases::default(),
            included,
            sigma_px,
            &options,
        )
        .unwrap_err();
        assert_eq!(
            pose_bits(&s.quats, &s.trans),
            pose_bits(&start.quats, &start.trans)
        );
        assert_eq!(point_bits(&s.points), point_bits(&start.points));
        err
    };
    let ok = BundleSolveOptions::new(LOSS_SCALE_SIGMAS);

    assert_eq!(
        refuse(&all[1..], SIGMA_PX, ok),
        BaInputError::Length {
            array: "included",
            len: n_obs - 1,
            reference: "obs_img",
            expected: n_obs,
        }
    );
    for sigma_px in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        let err = refuse(&all, sigma_px, ok);
        assert!(
            matches!(err, BaInputError::SolveSetting { setting: "sigma_px", value }
                if value.to_bits() == sigma_px.to_bits()),
            "{err:?}"
        );
    }
    for loss_scale_sigmas in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let options = BundleSolveOptions {
            loss_scale_sigmas,
            ..ok
        };
        let err = refuse(&all, SIGMA_PX, options);
        assert!(
            matches!(err, BaInputError::SolveSetting { setting: "loss_scale_sigmas", value }
                if value.to_bits() == loss_scale_sigmas.to_bits()),
            "{err:?}"
        );
    }
    // Each finite, the product overflows.
    let err = refuse(&all, 1e200, BundleSolveOptions::new(1e200));
    assert_eq!(
        err,
        BaInputError::SolveSetting {
            setting: "loss scale",
            value: f64::INFINITY,
        }
    );
    for guard_sigmas in [0.0, -3.0, f64::NAN, f64::NEG_INFINITY] {
        let options = BundleSolveOptions { guard_sigmas, ..ok };
        let err = refuse(&all, SIGMA_PX, options);
        assert!(
            matches!(err, BaInputError::GuardSigmas { guard_sigmas: g }
                if g.to_bits() == guard_sigmas.to_bits()),
            "{err:?}"
        );
        assert!(err.to_string().contains("guard_sigmas"));
    }
    let mut s = start.clone();
    let err = plain_solve_with(
        &mut s,
        None,
        Releases::default(),
        &all,
        SIGMA_PX,
        Some(&all[1..]),
        &ok,
        &Progress::none(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        BaInputError::Length {
            array: "guard_spared",
            len: n_obs - 1,
            reference: "obs_img",
            expected: n_obs,
        }
    );
    assert_eq!(
        pose_bits(&s.quats, &s.trans),
        pose_bits(&start.quats, &start.trans)
    );
    // A kernel refusal: an observation naming an image past the poses.
    let mut bad = start.clone();
    bad.obs_img[3] = 99;
    let err = plain_solve(&mut bad, None, Releases::default(), &all, SIGMA_PX, &ok).unwrap_err();
    assert_eq!(
        err,
        BaInputError::ObservationImageOutOfRange {
            observation: 3,
            image: 99,
            num_images: start.quats.len(),
        }
    );
}
