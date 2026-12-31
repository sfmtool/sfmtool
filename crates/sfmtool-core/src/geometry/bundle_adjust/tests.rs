// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::camera::CameraModel;
use nalgebra::Vector6;

/// The focal of the one camera a single-camera solve returns.
fn ba_focal(out: &BundleAdjustment) -> f64 {
    out.cameras[0].focal_lengths().0
}

/// The radial coefficient of the one camera a single-camera solve returns;
/// `0.0` for a model without one.
fn ba_k1(out: &BundleAdjustment) -> f64 {
    match out.cameras[0].model {
        CameraModel::SimpleRadialFisheye {
            radial_distortion_k1,
            ..
        } => radial_distortion_k1,
        _ => 0.0,
    }
}

/// The spline coefficients of the one camera a single-camera solve returns;
/// empty for a model without a spline.
fn ba_bspline(out: &BundleAdjustment) -> Vec<f64> {
    out.cameras[0]
        .model
        .radial_spline()
        .map(|(b, _, _)| b.to_vec())
        .unwrap_or_default()
}

/// The plain solve the kernel's tests run at: a loss scale of 1 px, the
/// finest the trim schedule the kernel ran before the passes reached, with no
/// guard, 60 iterations and a degenerate exit under 12 observations. Read at
/// a noise level of one pixel ([`solve_every`]), so its loss scale and guard
/// are in pixels.
fn settings() -> BundleSolveOptions {
    BundleSolveOptions::new(1.0)
}

/// The passes at their defaults, for a test that adjusts from a start the
/// passes are for: lenses and poses far enough off that one solve over every
/// observation does not reach the answer.
fn passes() -> AdjustmentPassesOptions {
    AdjustmentPassesOptions::default()
}

/// Three plain solves in sequence, each from where the last ended, at the
/// loss scales and guards of the trim schedule the kernel ran by default
/// before the passes: 5 px under a 50 px guard, 2 px under 12 px and 1 px
/// under 4 px. A test whose start one solve at 1 px does not settle from runs
/// them, as it ran that schedule's three rounds, which also re-triangulated
/// every point between rounds; these re-triangulate nothing.
fn staged() -> Vec<BundleSolveOptions> {
    vec![
        settings_at(5.0, 50.0),
        settings_at(2.0, 12.0),
        settings_at(1.0, 4.0),
    ]
}

/// How a test adjusts: one plain solve, plain solves in sequence, or the
/// passes from every observation included. A helper takes `impl Into<Adjust>`,
/// so a test passes `&settings()`, `&staged()` or `&passes()`.
#[derive(Clone, Debug)]
enum Adjust {
    Solve(BundleSolveOptions),
    Solves(Vec<BundleSolveOptions>),
    Passes(AdjustmentPassesOptions),
}

impl From<&Vec<BundleSolveOptions>> for Adjust {
    fn from(options: &Vec<BundleSolveOptions>) -> Self {
        Adjust::Solves(options.clone())
    }
}

impl From<&BundleSolveOptions> for Adjust {
    fn from(options: &BundleSolveOptions) -> Self {
        Adjust::Solve(*options)
    }
}

impl From<&AdjustmentPassesOptions> for Adjust {
    fn from(options: &AdjustmentPassesOptions) -> Self {
        Adjust::Passes(options.clone())
    }
}

impl From<&Adjust> for Adjust {
    fn from(adjust: &Adjust) -> Self {
        adjust.clone()
    }
}

/// [`settings`] at a loss scale of `loss_px` and a guard of `guard_px`.
fn settings_at(loss_px: f64, guard_px: f64) -> BundleSolveOptions {
    BundleSolveOptions {
        loss_scale_sigmas: loss_px,
        guard_sigmas: guard_px,
        ..settings()
    }
}

/// One adjustment over every observation: [`bundle_adjust_solve`] at a noise
/// level of one pixel, so the options' loss scale and guard read in pixels,
/// with no observation spared from the guard; several of them in sequence,
/// returning the last with every solve's rounds and the radial correction
/// they moved into each spline; or [`bundle_adjust_in_passes`]
/// from every observation included, whose last solve is returned with the
/// radial correction the passes moved into each spline. Every other argument
/// is the solve's.
#[allow(clippy::too_many_arguments)]
fn solve_every(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    constraints: Option<&PointConstraints>,
    free_points: FreePointPolicy,
    protected: Option<&[bool]>,
    protected_loss_scale: f64,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    opt_image_f: bool,
    opt_image_pp: bool,
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
    image_prior: Option<&ImagePriorOptions>,
    options: impl Into<Adjust>,
    progress: &Progress<'_>,
) -> Result<BundleAdjustment, BaInputError> {
    match options.into() {
        Adjust::Solves(list) => {
            // Each solve starts from the cameras, image adjustments and
            // representations the last one returned.
            let mut cams_now: Vec<CameraIntrinsics> = cameras.cameras.to_vec();
            let mut adj_now: Option<Vec<IntrinsicAdjustment>> =
                cameras.image_adjustments.as_ref().map(|a| a.to_vec());
            let mut dirs_now: Option<Vec<bool>> = point_at_infinity.map(<[bool]>::to_vec);
            let mut rounds = Vec::new();
            let mut moved: Option<Vec<[f64; 2]>> = None;
            let mut last: Option<BundleAdjustment> = None;
            for options in &list {
                let now = BaCameras {
                    cameras: &cams_now,
                    image_camera: cameras.image_camera.clone(),
                    releases: cameras.releases,
                    image_adjustments: adj_now.as_deref().map(Cow::Borrowed),
                    rolling_shutter_scanlines: cameras.rolling_shutter_scanlines,
                    bspline_trend: cameras.bspline_trend,
                };
                let out = solve_every(
                    &now,
                    quats,
                    trans,
                    points,
                    uv,
                    obs_img,
                    obs_pt,
                    dirs_now.as_deref(),
                    constraints,
                    free_points,
                    protected,
                    protected_loss_scale,
                    opt_f,
                    opt_k1,
                    opt_bspline,
                    opt_pp,
                    opt_image_f,
                    opt_image_pp,
                    opt_image_radial_bspline,
                    opt_image_rolling_shutter,
                    image_prior,
                    options,
                    progress,
                )?;
                rounds.extend(out.rounds.iter().copied());
                moved = Some(match moved {
                    None => out.moved_radial_bspline.clone(),
                    Some(m) => m
                        .iter()
                        .zip(&out.moved_radial_bspline)
                        .map(|(a, b)| [a[0] + b[0], a[1] + b[1]])
                        .collect(),
                });
                cams_now = out.cameras.clone();
                if adj_now.is_some()
                    || opt_image_f
                    || opt_image_pp
                    || opt_image_radial_bspline
                    || opt_image_rolling_shutter
                {
                    adj_now = Some(out.image_adjustments.clone());
                }
                dirs_now = Some(out.point_at_infinity.clone());
                last = Some(out);
            }
            let mut out = last.expect("at least one solve");
            out.rounds = rounds;
            out.moved_radial_bspline = moved.expect("at least one solve");
            Ok(out)
        }
        Adjust::Solve(options) => bundle_adjust_solve(
            cameras,
            quats,
            trans,
            points,
            uv,
            obs_img,
            obs_pt,
            point_at_infinity,
            &vec![true; obs_img.len()],
            1.0,
            constraints,
            free_points,
            protected,
            protected_loss_scale,
            None,
            opt_f,
            opt_k1,
            opt_bspline,
            opt_pp,
            opt_image_f,
            opt_image_pp,
            opt_image_radial_bspline,
            opt_image_rolling_shutter,
            image_prior,
            &options,
            progress,
        ),
        Adjust::Passes(options) => {
            let inclusion = Inclusion::everything(obs_img.len(), points.len(), quats.len());
            let out = bundle_adjust_in_passes(
                cameras,
                quats,
                trans,
                points,
                uv,
                obs_img,
                obs_pt,
                point_at_infinity,
                constraints,
                free_points,
                protected,
                protected_loss_scale,
                None,
                opt_f,
                opt_k1,
                opt_bspline,
                opt_pp,
                opt_image_f,
                opt_image_pp,
                opt_image_radial_bspline,
                opt_image_rolling_shutter,
                image_prior,
                inclusion,
                &options,
                progress,
            )
            .map_err(|e| match e {
                AdjustmentPassesError::Solve(e) => e,
                e => panic!("the passes refused their settings: {e:?}"),
            })?;
            let mut solve = out.solve.expect("the passes ran a solve");
            solve.moved_radial_bspline = out.moved_radial_bspline;
            Ok(solve)
        }
    }
}

fn simple_pinhole(f: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: f,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// Deterministic pseudo-random in [-1, 1] from an index (no rand dependency).
fn jitter(i: usize, salt: u64) -> f64 {
    let mut z = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z ^= z >> 27;
    ((z % 20001) as f64 / 10000.0) - 1.0
}

/// A synthetic multi-view scene: ground-truth poses (cameras on an arc
/// looking at the origin), world points, and observations of every point in
/// every camera that sees it.
#[derive(Clone)]
struct Scene {
    cam: CameraIntrinsics,
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    points: Vec<[f64; 3]>,
    uv: Vec<[f64; 2]>,
    obs_img: Vec<u32>,
    obs_pt: Vec<u32>,
}

fn make_scene(n_img: usize, n_pt: usize) -> Scene {
    make_scene_cam(simple_pinhole(500.0), n_img, n_pt)
}

fn make_scene_cam(cam: CameraIntrinsics, n_img: usize, n_pt: usize) -> Scene {
    let mut quats = Vec::new();
    let mut trans = Vec::new();
    for i in 0..n_img {
        // Cameras on a shallow arc at radius 8, looking at the origin.
        let ang = 0.15 * (i as f64 - (n_img as f64 - 1.0) / 2.0);
        let center = Vector3::new(8.0 * ang.sin(), 0.5 * jitter(i, 11), 8.0 * ang.cos());
        // Canonical look-at: the camera looks along −Z, so its local +Z axis
        // points AWAY from the origin (along `center`).
        let r = UnitQuaternion::face_towards(&center, &Vector3::y()).inverse();
        quats.push(r);
        trans.push(-(r * center));
    }
    let mut points = Vec::new();
    for p in 0..n_pt {
        points.push([2.0 * jitter(p, 1), 2.0 * jitter(p, 2), 1.5 * jitter(p, 3)]);
    }
    let mut uv = Vec::new();
    let mut obs_img = Vec::new();
    let mut obs_pt = Vec::new();
    for (p, x) in points.iter().enumerate() {
        for i in 0..n_img {
            let c = quats[i] * Vector3::new(x[0], x[1], x[2]) + trans[i];
            if c.z >= -0.5 {
                continue;
            }
            let Some((u, v)) = cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if !(0.0..cam.width as f64).contains(&u) || !(0.0..cam.height as f64).contains(&v) {
                continue;
            }
            uv.push([u, v]);
            obs_img.push(i as u32);
            obs_pt.push(p as u32);
        }
    }
    assert!(
        uv.len() >= n_img * n_pt / 2,
        "degenerate synthetic scene: only {} observations",
        uv.len()
    );
    Scene {
        cam,
        quats,
        trans,
        points,
        uv,
        obs_img,
        obs_pt,
    }
}

fn run(s: &mut Scene, opt_f: bool, options: impl Into<Adjust>) -> BundleAdjustment {
    solve_every(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
    .unwrap()
}

/// [`run`] with a `point_at_infinity` mask and an explicit `min_obs`.
fn run_masked(
    s: &mut Scene,
    mask: &[bool],
    opt_f: bool,
    options: impl Into<Adjust>,
    min_obs: usize,
) -> BundleAdjustment {
    run_masked_with(s, mask, FreePointPolicy::default(), opt_f, options, min_obs)
}

/// [`run_masked`] under a stated [`FreePointPolicy`]: a test of what a marked
/// direction does for the whole solve passes [`FreePointPolicy::NO_CROSS`], since
/// under the default crossing a marked free point is solved in inverse depth
/// and decided at the end like any other.
fn run_masked_with(
    s: &mut Scene,
    mask: &[bool],
    free_points: FreePointPolicy,
    opt_f: bool,
    options: impl Into<Adjust>,
    min_obs: usize,
) -> BundleAdjustment {
    solve_every(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(mask),
        None,
        free_points,
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        match options.into() {
            Adjust::Solve(o) => Adjust::Solve(BundleSolveOptions {
                max_iters: 60,
                min_obs,
                ..o
            }),
            Adjust::Solves(list) => Adjust::Solves(
                list.into_iter()
                    .map(|o| BundleSolveOptions {
                        max_iters: 60,
                        min_obs,
                        ..o
                    })
                    .collect(),
            ),
            Adjust::Passes(o) => Adjust::Passes(AdjustmentPassesOptions {
                max_iters: 60,
                min_obs,
                ..o
            }),
        },
        &Progress::none(),
    )
    .unwrap()
}

/// [`run`] with a `protected` observation mask (default widening).
fn run_protected(
    s: &mut Scene,
    protected: &[bool],
    opt_f: bool,
    options: impl Into<Adjust>,
) -> BundleAdjustment {
    solve_every(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        Some(protected),
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
    .unwrap()
}

#[test]
fn perfect_data_stays_put() {
    let mut s = make_scene(6, 60);
    let q0 = s.quats.clone();
    let t0 = s.trans.clone();
    let out = run(&mut s, false, &settings());
    for k in 0..s.quats.len() {
        assert!(s.quats[k].angle_to(&q0[k]) < 1e-6, "camera {k} rotated");
        assert!((s.trans[k] - t0[k]).norm() < 1e-5, "camera {k} moved");
    }
    let max_res = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(max_res < 1e-5, "max residual {max_res}");
    assert_eq!(ba_focal(&out), 500.0);
}

#[test]
fn recovers_from_perturbed_state() {
    let mut s = make_scene(6, 60);
    let q_true = s.quats.clone();
    let t_true = s.trans.clone();
    // Perturb every pose and point (first camera held to pin the gauge —
    // with a shared camera the similarity gauge is otherwise free and the
    // absolute pose comparison below would need an alignment step).
    for i in 1..s.quats.len() {
        let d = Vector3::new(
            0.03 * jitter(i, 21),
            0.03 * jitter(i, 22),
            0.03 * jitter(i, 23),
        );
        s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
        s.trans[i] += Vector3::new(
            0.05 * jitter(i, 24),
            0.05 * jitter(i, 25),
            0.05 * jitter(i, 26),
        );
    }
    for (p, x) in s.points.iter_mut().enumerate() {
        for (c, xc) in x.iter_mut().enumerate() {
            *xc += 0.05 * jitter(p, 30 + c as u64);
        }
    }
    let out = run(&mut s, false, &settings());
    let med = {
        let mut r: Vec<f64> = out.residual_norms.clone();
        r.sort_by(|a, b| a.partial_cmp(b).unwrap());
        r[r.len() / 2]
    };
    assert!(med < 0.05, "median residual {med} px");
    // The similarity gauge is free, and how far it drifts depends on the path
    // the solve takes (in inverse depth, the default, camera 0 turns by about
    // 7e-3 rad), so the cameras are compared in camera 0's frame at the true
    // baseline from camera 0 to camera 1: rotations relative to camera 0, and
    // camera centres relative to its centre.
    let centre = |q: &UnitQuaternion<f64>, t: &Vector3<f64>| -(q.inverse() * t);
    let (c0, c0_true) = (
        centre(&s.quats[0], &s.trans[0]),
        centre(&q_true[0], &t_true[0]),
    );
    let scale = (centre(&q_true[1], &t_true[1]) - c0_true).norm()
        / (centre(&s.quats[1], &s.trans[1]) - c0).norm();
    for i in 1..s.quats.len() {
        let rel = s.quats[i] * s.quats[0].inverse();
        let rel_true = q_true[i] * q_true[0].inverse();
        let ang = rel.angle_to(&rel_true);
        assert!(ang < 5e-3, "camera {i} relative rotation err {ang} rad");
        let off = s.quats[0] * (centre(&s.quats[i], &s.trans[i]) - c0) * scale;
        let off_true = q_true[0] * (centre(&q_true[i], &t_true[i]) - c0_true);
        let terr = (off - off_true).norm();
        assert!(terr < 5e-2, "camera {i} relative centre err {terr}");
    }
}

#[test]
fn recovers_focal_started_20_percent_off() {
    let mut s = make_scene(8, 80);
    // Observations were generated at f = 500; hand the solver f = 600.
    s.cam = simple_pinhole(600.0);
    let out = run(&mut s, true, &settings());
    assert!(
        (ba_focal(&out) - 500.0).abs() < 5.0,
        "focal {} (want ~500)",
        ba_focal(&out)
    );
}

#[test]
fn junk_observations_do_not_pull_the_solution() {
    let mut s = make_scene(6, 60);
    let q_true = s.quats.clone();
    // Corrupt every 10th POINT's whole track with large per-observation
    // offsets — the bootstrap's real contamination is junk clusters (wrong
    // matches for every member), which the passes' guard and decision steps
    // set aside track-wise.
    let junk_track = |p: u32| p.is_multiple_of(10);
    for k in 0..s.uv.len() {
        if junk_track(s.obs_pt[k]) {
            s.uv[k][0] += 80.0 + 40.0 * jitter(k, 41);
            s.uv[k][1] -= 70.0 + 30.0 * jitter(k, 43);
        }
    }
    let out = run(&mut s, false, &staged());
    for (i, (q, qt)) in s.quats.iter().zip(&q_true).enumerate() {
        let ang = q.angle_to(qt);
        assert!(ang < 5e-3, "camera {i} rotation err {ang} rad");
    }
    // The clean tracks end sub-pixel; the junk tracks stay outliers.
    let mut clean: Vec<f64> = (0..s.uv.len())
        .filter(|&k| !junk_track(s.obs_pt[k]))
        .map(|k| out.residual_norms[k])
        .collect();
    clean.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!(
        clean[clean.len() / 2] < 0.1,
        "clean median {}",
        clean[clean.len() / 2]
    );
    let junk: Vec<usize> = (0..s.uv.len())
        .filter(|&k| junk_track(s.obs_pt[k]))
        .collect();
    let junk_big = junk
        .iter()
        .filter(|&&k| out.residual_norms[k] > 10.0)
        .count();
    assert!(
        junk_big * 10 >= 8 * junk.len(),
        "only {junk_big} of {} junk obs stayed large",
        junk.len()
    );
}

#[test]
fn degenerate_exit_passes_state_through() {
    let mut s = make_scene(3, 5);
    let q0 = s.quats.clone();
    // A degenerate exit no solve over every observation can clear.
    let options = BundleSolveOptions {
        min_obs: s.uv.len() + 1,
        ..settings()
    };
    let out = run(&mut s, false, &options);
    assert!(out.residual_norms.iter().all(|r| r.is_infinite()));
    for (q, q_orig) in s.quats.iter().zip(&q0) {
        assert!(q.angle_to(q_orig) < 1e-12, "state must pass through");
    }
}

#[test]
fn a_track_the_guard_starves_is_not_scored() {
    let mut s = make_scene(4, 30);
    // Perturb every point so the solve moves them, then push one point's
    // observations (except one) far off so the guard leaves it a single
    // observation to solve over: too few for the storage decision to score.
    for (p, x) in s.points.iter_mut().enumerate() {
        for (c, xc) in x.iter_mut().enumerate() {
            *xc += 0.03 * jitter(p, 60 + c as u64);
        }
    }
    let victim = s.obs_pt[0] as usize;
    let victim_before = s.points[victim];
    let mut first = true;
    for k in 0..s.uv.len() {
        if s.obs_pt[k] as usize == victim {
            if first {
                first = false;
                continue;
            }
            s.uv[k][0] += 500.0;
        }
    }
    let options = settings_at(1.0, 25.0);
    // Under the default crossing the storage decision reads only the
    // observations the final round kept, so the starved track, whose junk rays
    // the guard set aside, is not scored: it is counted and stored as the
    // solve left it, a position, rather than as a bearing through those rays.
    let out = run(&mut s, false, &options);
    assert!(
        !out.point_at_infinity[victim],
        "the starved track was stored as a bearing"
    );
    let decision = out.free_point_decision.expect("a storage decision");
    assert!(decision.decided);
    assert_eq!(
        decision.unscored, 1,
        "the starved track is the one unscored"
    );
    let moved = (0..s.points.len())
        .filter(|&p| p != victim && s.points[p] != [0.0; 3])
        .filter(|&p| {
            let d: f64 = (0..3)
                .map(|c| (s.points[p][c] - victim_before[c]).abs())
                .sum();
            d > 0.0 // touched points differ from the victim; just count them
        })
        .count();
    assert!(moved > 0);
    // The corrupted rows end as outliers; the survivor row fits.
    let bad = (0..s.uv.len())
        .filter(|&k| s.obs_pt[k] as usize == victim && out.residual_norms[k] < 25.0)
        .count();
    assert!(bad <= 1, "corrupted track kept {bad} obs under the guard");
}

#[test]
fn fisheye_solve_via_numeric_jacobian() {
    // Non-perspective models have no analytic pixel Jacobian; the solve must
    // fall back to the central difference (a zero-Jacobian regression left
    // the LM unable to move anything while the schedule's re-triangulation,
    // which the kernel no longer runs, still moved the points).
    let cam = CameraIntrinsics {
        model: CameraModel::OpenCVFisheye {
            focal_length_x: 200.0,
            focal_length_y: 200.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.05,
            radial_distortion_k2: -0.01,
            radial_distortion_k3: 0.0,
            radial_distortion_k4: 0.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    let mut s = make_scene_cam(cam, 5, 40);
    let t_true = s.trans.clone();
    for i in 0..s.trans.len() {
        s.trans[i] += Vector3::new(
            0.04 * jitter(i, 71),
            0.04 * jitter(i, 72),
            0.04 * jitter(i, 73),
        );
    }
    // The solve re-triangulates nothing, so any improvement is the LM's.
    let options = settings_at(1.0, 50.0);
    let out = run(&mut s, false, &options);
    let mut r: Vec<f64> = out.residual_norms.clone();
    r.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!(r[r.len() / 2] < 0.05, "median residual {}", r[r.len() / 2]);
    let moved = (0..s.trans.len())
        .filter(|&i| (s.trans[i] - t_true[i]).norm() < 0.02)
        .count();
    assert!(
        moved >= s.trans.len() - 1,
        "only {moved} cameras recovered toward truth"
    );
}

/// [`bundle_adjust_in_passes`] at its default settings over every
/// observation of `s`, with `mask` marking its points at infinity, under the
/// default crossing; returns the last pass's solve.
fn run_passes(s: &mut Scene, mask: Option<&[bool]>) -> BundleAdjustment {
    let inclusion = Inclusion::everything(s.uv.len(), s.points.len(), s.quats.len());
    bundle_adjust_in_passes(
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
        inclusion,
        &AdjustmentPassesOptions::default(),
        &Progress::none(),
    )
    .unwrap()
    .solve
    .expect("the passes ran a solve")
}

#[test]
fn retriangulation_readmits_nan_points() {
    let mut s = make_scene(5, 40);
    // Wipe half the points to NaN; the passes set them aside, re-create them
    // from the (posed) observations between solves, and re-admit them with
    // small residuals.
    for p in (0..s.points.len()).step_by(2) {
        s.points[p] = [f64::NAN; 3];
    }
    let out = run_passes(&mut s, None);
    for p in (0..s.points.len()).step_by(2) {
        assert!(s.points[p][0].is_finite(), "point {p} not re-admitted");
    }
    let max_res = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(max_res < 0.1, "max residual {max_res} after re-admission");
}

// ── Points at infinity ──────────────────────────────────────────────────────

/// Append far-field direction tracks (world-frame unit directions, mostly
/// along world −Z like the scenes' viewing directions), observed by exact
/// projection `ray_to_pixel(R_i · d)` — plus deterministic pixel noise of
/// amplitude `noise` — in every camera where they land in-image and in
/// front. Returns the direction rows' point indices.
fn add_direction_tracks(s: &mut Scene, n_dir: usize, salt: u64, noise: f64) -> Vec<usize> {
    let mut ids = Vec::new();
    for j in 0..n_dir {
        let d = Vector3::new(0.35 * jitter(j, salt), 0.26 * jitter(j, salt + 1), -1.0).normalize();
        let p = s.points.len();
        s.points.push([d.x, d.y, d.z]);
        let mut n_obs = 0;
        for i in 0..s.quats.len() {
            let c = s.quats[i] * d;
            if c.z >= 0.0 {
                continue;
            }
            let Some((u, v)) = s.cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if !(0.0..s.cam.width as f64).contains(&u) || !(0.0..s.cam.height as f64).contains(&v) {
                continue;
            }
            let k = s.uv.len();
            s.uv.push([
                u + noise * jitter(k, salt + 2),
                v + noise * jitter(k, salt + 3),
            ]);
            s.obs_img.push(i as u32);
            s.obs_pt.push(p as u32);
            n_obs += 1;
        }
        assert!(n_obs >= 2, "direction {j} observed only {n_obs} times");
        ids.push(p);
    }
    ids
}

fn dir_mask(s: &Scene, ids: &[usize]) -> Vec<bool> {
    let mut m = vec![false; s.points.len()];
    for &p in ids {
        m[p] = true;
    }
    m
}

fn angle_between(a: [f64; 3], b: [f64; 3]) -> f64 {
    let av = Vector3::new(a[0], a[1], a[2]).normalize();
    let bv = Vector3::new(b[0], b[1], b[2]).normalize();
    av.dot(&bv).clamp(-1.0, 1.0).acos()
}

/// A low-parallax, near-planar scene with observation noise: cameras on a
/// shallow look-at arc (so the tight central cloud stays near the principal
/// point in every view) over a thin cloud whose depth relief is ~1% of the
/// viewing distance. The finite focal signal — quadratic in the small image
/// footprint — drowns in the pixel noise, so a released focal converges
/// wherever rotation bends and translation compensations carry it; the
/// full-FOV direction tracks keep a signal well above the noise.
fn make_lowpar_scene(n_img: usize, n_pt: usize, noise: f64) -> Scene {
    let cam = simple_pinhole(500.0);
    let mut quats = Vec::new();
    let mut trans = Vec::new();
    for i in 0..n_img {
        let ang = 0.04 * (i as f64 - (n_img as f64 - 1.0) / 2.0);
        let center = Vector3::new(8.0 * ang.sin(), 0.1 * jitter(i, 11), 8.0 * ang.cos());
        let r = UnitQuaternion::face_towards(&center, &Vector3::y()).inverse();
        quats.push(r);
        trans.push(-(r * center));
    }
    let mut points = Vec::new();
    for p in 0..n_pt {
        points.push([
            1.2 * jitter(p, 121),
            0.9 * jitter(p, 122),
            0.06 * jitter(p, 123),
        ]);
    }
    let mut uv = Vec::new();
    let mut obs_img = Vec::new();
    let mut obs_pt = Vec::new();
    for (p, x) in points.iter().enumerate() {
        for i in 0..n_img {
            let c = quats[i] * Vector3::new(x[0], x[1], x[2]) + trans[i];
            if c.z >= -0.5 {
                continue;
            }
            let Some((u, v)) = cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if !(0.0..cam.width as f64).contains(&u) || !(0.0..cam.height as f64).contains(&v) {
                continue;
            }
            let k = uv.len();
            uv.push([u + noise * jitter(k, 501), v + noise * jitter(k, 502)]);
            obs_img.push(i as u32);
            obs_pt.push(p as u32);
        }
    }
    assert!(
        uv.len() >= n_img * n_pt / 2,
        "degenerate low-parallax scene: only {} observations",
        uv.len()
    );
    Scene {
        cam,
        quats,
        trans,
        points,
        uv,
        obs_img,
        obs_pt,
    }
}

/// Guards the entry point's `None` → all-`false` normalization: an absent
/// mask must build a mask the solve treats identically to one the caller
/// supplied.
#[test]
fn all_false_and_absent_masks_match_bit_for_bit() {
    let build = || {
        let mut s = make_scene(6, 60);
        for i in 1..s.quats.len() {
            let d = Vector3::new(
                0.03 * jitter(i, 21),
                0.03 * jitter(i, 22),
                0.03 * jitter(i, 23),
            );
            s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
            s.trans[i] += Vector3::new(
                0.05 * jitter(i, 24),
                0.05 * jitter(i, 25),
                0.05 * jitter(i, 26),
            );
        }
        for (p, x) in s.points.iter_mut().enumerate() {
            for (c, xc) in x.iter_mut().enumerate() {
                *xc += 0.05 * jitter(p, 30 + c as u64);
            }
        }
        s
    };
    let mut absent = build();
    let out_absent = run(&mut absent, false, &settings());
    let mut masked = build();
    let mask = vec![false; masked.points.len()];
    let out_masked = run_masked(&mut masked, &mask, false, &settings(), 12);
    assert_eq!(
        ba_focal(&out_absent).to_bits(),
        ba_focal(&out_masked).to_bits()
    );
    for (a, b) in absent.quats.iter().zip(&masked.quats) {
        for c in 0..4 {
            assert_eq!(a.coords[c].to_bits(), b.coords[c].to_bits());
        }
    }
    for (a, b) in absent.trans.iter().zip(&masked.trans) {
        for c in 0..3 {
            assert_eq!(a[c].to_bits(), b[c].to_bits());
        }
    }
    for (a, b) in absent.points.iter().zip(&masked.points) {
        for c in 0..3 {
            assert_eq!(a[c].to_bits(), b[c].to_bits());
        }
    }
    for (a, b) in out_absent
        .residual_norms
        .iter()
        .zip(&out_masked.residual_norms)
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn unobserved_direction_row_does_not_perturb_finite_results() {
    // The direction machinery must not leak into a finite solve. Appending a
    // marked direction row that no observation references exercises every
    // direction branch's guard — `normalized_dir` on input, the `cp_dir`
    // lookups, the tangent bases, the translation-support scan — while
    // changing nothing the solve is allowed to see. Every finite result must
    // come back bit-identical.
    //
    // The `min_obs` floor needs no separate finite-only test: it counts every
    // kept observation, so on a scene whose `is_dir` is all `false` (or, as here,
    // marks only an unobserved row) the count is the finite one by
    // construction, and this bit-identity assertion covers it.
    //
    // Since the finite-only kernel was folded into the solve this is the
    // load-bearing guard on that reduction: a direction branch that
    // stopped checking its flag would show up here.
    let mut plain = make_perturbed_scene();
    let out_plain = run(&mut plain, false, &settings());

    let mut extra = make_perturbed_scene();
    extra.points.push([0.0, 0.0, -1.0]);
    let mut mask = vec![false; extra.points.len()];
    *mask.last_mut().unwrap() = true;
    let out_extra = run_masked(&mut extra, &mask, false, &settings(), 12);

    // Compare only the rows the plain scene has; the appended direction is
    // unobserved, so re-estimation legitimately leaves it NaN.
    assert_eq!(
        ba_focal(&out_plain).to_bits(),
        ba_focal(&out_extra).to_bits()
    );
    for (a, b) in plain.quats.iter().zip(&extra.quats) {
        for c in 0..4 {
            assert_eq!(a.coords[c].to_bits(), b.coords[c].to_bits());
        }
    }
    for (a, b) in plain.trans.iter().zip(&extra.trans) {
        for c in 0..3 {
            assert_eq!(a[c].to_bits(), b[c].to_bits());
        }
    }
    for (p, (a, b)) in plain.points.iter().zip(&extra.points).enumerate() {
        for c in 0..3 {
            assert_eq!(a[c].to_bits(), b[c].to_bits(), "point {p} component {c}");
        }
    }
    for (a, b) in out_plain
        .residual_norms
        .iter()
        .zip(&out_extra.residual_norms)
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn direction_observations_fixpoint() {
    let mut s = make_scene(6, 40);
    let ids = add_direction_tracks(&mut s, 12, 300, 0.0);
    let mask = dir_mask(&s, &ids);
    let d_true: Vec<[f64; 3]> = ids.iter().map(|&p| s.points[p]).collect();
    let q0 = s.quats.clone();
    let t0 = s.trans.clone();
    let out = run_masked(&mut s, &mask, false, &settings(), 12);
    let max_res = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(max_res < 1e-5, "max residual {max_res}");
    for k in 0..s.quats.len() {
        assert!(s.quats[k].angle_to(&q0[k]) < 1e-6, "camera {k} rotated");
        assert!((s.trans[k] - t0[k]).norm() < 1e-5, "camera {k} moved");
    }
    for (j, &p) in ids.iter().enumerate() {
        let d = s.points[p];
        let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!((norm - 1.0).abs() < 1e-9, "direction {j} not unit: {norm}");
        let ang = angle_between(d, d_true[j]);
        assert!(ang < 1e-6, "direction {j} moved {ang} rad");
    }
}

#[test]
fn perturbed_rotations_recover_against_directions() {
    // Directions-only scene: every image observes directions exclusively, so
    // every camera centre stays where it is. Run with the floor lifted entirely
    // (`min_obs = 0`); `directions_only_scene_runs_at_default_min_obs` is the
    // same recovery at the default floor.
    let mut s = make_scene(6, 4);
    s.points.clear();
    s.uv.clear();
    s.obs_img.clear();
    s.obs_pt.clear();
    let ids = add_direction_tracks(&mut s, 25, 400, 0.0);
    let mask = dir_mask(&s, &ids);
    let q_true = s.quats.clone();
    for i in 0..s.quats.len() {
        let d = Vector3::new(
            0.015 * jitter(i, 421),
            0.015 * jitter(i, 422),
            0.015 * jitter(i, 423),
        );
        s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
    }
    let start = centres_of(&s);
    let options = settings_at(1.0, 50.0);
    // The held centre is a property of marked directions, which the
    // crossing does not keep: under it a marked free point is solved in
    // inverse depth, where a translation column is `ρ·J` rather than absent.
    let out = run_masked_with(&mut s, &mask, FreePointPolicy::NO_CROSS, false, &options, 0);
    // Nothing reads the centres, which stay where they started.
    for (i, centre) in start.iter().enumerate() {
        assert_centre_kept((&s.quats[i], &s.trans[i]), centre, &format!("image {i}"));
    }
    // Sub-pixel reprojection against the direction set.
    let max_res = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(max_res < 0.01, "max residual {max_res}");
    // Rotations recover ground truth up to the free global rotation gauge:
    // compare the gauge-invariant relative rotations R_i · R_0⁻¹.
    for i in 1..s.quats.len() {
        let rel_est = s.quats[i] * s.quats[0].inverse();
        let rel_true = q_true[i] * q_true[0].inverse();
        let ang = rel_est.angle_to(&rel_true);
        assert!(ang < 1e-4, "camera {i} relative rotation err {ang} rad");
    }
}

#[test]
fn directions_only_scene_runs_at_default_min_obs() {
    // The same recovery as `perturbed_rotations_recover_against_directions`,
    // at the DEFAULT `min_obs` floor of 12 instead of a lifted one. A
    // directions-only scene has no finite survivor at all, so the floor has to
    // count the directions for the solve to run: otherwise the round exits
    // degenerate and hands back its input with every residual `+∞`.
    let mut s = make_scene(6, 4);
    s.points.clear();
    s.uv.clear();
    s.obs_img.clear();
    s.obs_pt.clear();
    let ids = add_direction_tracks(&mut s, 25, 400, 0.0);
    let mask = dir_mask(&s, &ids);
    assert!(
        s.uv.len() >= 12,
        "scene has only {} direction observations, below the floor",
        s.uv.len()
    );
    let q_true = s.quats.clone();
    for i in 0..s.quats.len() {
        let d = Vector3::new(
            0.015 * jitter(i, 421),
            0.015 * jitter(i, 422),
            0.015 * jitter(i, 423),
        );
        s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
    }
    let options = settings_at(1.0, 50.0);
    let out = run_masked(&mut s, &mask, false, &options, 12);
    // Not the degenerate exit: the residuals are real numbers, not `+∞`.
    assert!(
        out.residual_norms.iter().all(|r| r.is_finite()),
        "degenerate exit at the default floor on a directions-only scene"
    );
    let max_res = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(max_res < 0.01, "max residual {max_res}");
    // Rotations recover ground truth up to the free global rotation gauge.
    for i in 1..s.quats.len() {
        let rel_est = s.quats[i] * s.quats[0].inverse();
        let rel_true = q_true[i] * q_true[0].inverse();
        let ang = rel_est.angle_to(&rel_true);
        assert!(ang < 1e-4, "camera {i} relative rotation err {ang} rad");
    }
}

#[test]
fn directions_carry_a_scene_whose_finite_survivors_are_below_the_floor() {
    // A mixed scene with too few finite observations to clear `min_obs` on
    // their own and plenty of directions beside them. The floor counts both,
    // so the round solves instead of exiting degenerate.
    let mut s = make_scene(6, 1);
    let n_finite = s.uv.len();
    let ids = add_direction_tracks(&mut s, 20, 700, 0.0);
    let mask = dir_mask(&s, &ids);
    assert!(
        n_finite < 12 && s.uv.len() >= 12,
        "scene is not the intended case: {n_finite} finite of {} total",
        s.uv.len()
    );
    let q_true = s.quats.clone();
    for i in 1..s.quats.len() {
        let d = Vector3::new(
            0.01 * jitter(i, 431),
            0.01 * jitter(i, 432),
            0.01 * jitter(i, 433),
        );
        s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
    }
    let options = settings_at(1.0, 50.0);
    let out = run_masked(&mut s, &mask, false, &options, 12);
    assert!(
        out.residual_norms.iter().all(|r| r.is_finite()),
        "degenerate exit with {n_finite} finite and {} total survivors",
        s.uv.len()
    );
    for i in 1..s.quats.len() {
        let rel_est = s.quats[i] * s.quats[0].inverse();
        let rel_true = q_true[i] * q_true[0].inverse();
        let ang = rel_est.angle_to(&rel_true);
        assert!(ang < 1e-3, "camera {i} relative rotation err {ang} rad");
    }
}

/// The camera centre of every image of `s`.
fn centres_of(s: &Scene) -> Vec<Vector3<f64>> {
    s.quats
        .iter()
        .zip(&s.trans)
        .map(|(q, t)| camera_centre(q, t))
        .collect()
}

/// The camera at `pose` has the centre `start`, to the rounding of the poses:
/// a solve near the origin turns a camera whose centre nothing reads at most
/// 60 times, and each turn rounds the centre by a few units in the last place
/// of its distance from the origin, about 8.
fn assert_centre_kept(
    pose: (&UnitQuaternion<f64>, &Vector3<f64>),
    start: &Vector3<f64>,
    what: &str,
) {
    let moved = (camera_centre(pose.0, pose.1) - start).norm();
    assert!(moved <= 1e-11, "{what}: the camera centre moved {moved:e}");
}

#[test]
fn an_image_of_directions_alone_turns_about_its_own_centre() {
    let mut s = make_scene(6, 40);
    // An extra image on the arc that observes only directions.
    let extra_center = Vector3::new(8.0 * 0.5f64.sin(), 0.2, 8.0 * 0.5f64.cos());
    let extra_r = UnitQuaternion::face_towards(&extra_center, &Vector3::y()).inverse();
    s.quats.push(extra_r);
    s.trans.push(-(extra_r * extra_center));
    let extra = s.quats.len() - 1;
    let ids = add_direction_tracks(&mut s, 15, 500, 0.0);
    assert!(
        s.obs_img.iter().any(|&i| i as usize == extra),
        "extra image observes no direction"
    );
    let mask = dir_mask(&s, &ids);
    let q_true = s.quats.clone();
    // Perturb the extra image's pose; the rotation must refine back while the
    // centre, which directions do not read, stays where it started.
    s.quats[extra] =
        UnitQuaternion::from_scaled_axis(Vector3::new(0.01, -0.008, 0.006)) * s.quats[extra];
    s.trans[extra] += Vector3::new(0.3, -0.2, 0.1);
    let start = camera_centre(&s.quats[extra], &s.trans[extra]);
    let init_ang =
        (s.quats[extra] * s.quats[0].inverse()).angle_to(&(q_true[extra] * q_true[0].inverse()));
    // Single round: no re-estimation, so the directions stay anchored by the
    // six true-pose images while the extra image's rotation is pulled back.
    let options = settings_at(1.0, 50.0);
    // Marked directions held as directions (see
    // `perturbed_rotations_recover_against_directions`).
    let out = run_masked_with(
        &mut s,
        &mask,
        FreePointPolicy::NO_CROSS,
        false,
        &options,
        12,
    );
    assert_centre_kept((&s.quats[extra], &s.trans[extra]), &start, "extra");
    // The solve's global rotation gauge is free (a rotation of the world moves
    // every pose and leaves every residual unchanged), so compare the
    // gauge-invariant relative rotation against image 0.
    let ang =
        (s.quats[extra] * s.quats[0].inverse()).angle_to(&(q_true[extra] * q_true[0].inverse()));
    assert!(
        ang < 1e-6 && ang < init_ang,
        "extra relative rotation err {ang} rad (started {init_ang})"
    );
    // Its direction observations end fit.
    for k in 0..s.uv.len() {
        if s.obs_img[k] as usize == extra {
            assert!(out.residual_norms[k] < 0.01, "extra obs {k} residual");
        }
    }
}

#[test]
fn nan_direction_reborn_as_mean_back_rotated_ray() {
    let mut s = make_scene(5, 40);
    let ids = add_direction_tracks(&mut s, 8, 600, 0.0);
    let victim = ids[3];
    let d_true = s.points[victim];
    let n_victim_obs = s.obs_pt.iter().filter(|&&p| p as usize == victim).count();
    assert!(n_victim_obs >= 2);
    s.points[victim] = [f64::NAN; 3];
    let mask = dir_mask(&s, &ids);
    // The passes set the NaN direction aside, re-estimate it between solves
    // and re-admit it.
    let out = run_passes(&mut s, Some(&mask));
    let d = s.points[victim];
    assert!(d[0].is_finite(), "direction not re-admitted");
    let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-9,
        "reborn direction not unit: {norm}"
    );
    // Reborn as the normalized mean of the back-rotated observation rays at
    // the (fixpoint) rotations — which is the true direction here.
    let mut sum = Vector3::zeros();
    for k in 0..s.uv.len() {
        if s.obs_pt[k] as usize != victim {
            continue;
        }
        let i = s.obs_img[k] as usize;
        let ray = s.cam.pixel_to_ray(s.uv[k][0], s.uv[k][1]).unwrap();
        sum += s.quats[i].inverse() * Vector3::new(ray[0], ray[1], ray[2]);
    }
    let expected = (sum / n_victim_obs as f64).normalize();
    assert!(
        angle_between(d, [expected.x, expected.y, expected.z]) < 1e-6,
        "reborn direction differs from the mean back-rotated ray"
    );
    assert!(
        angle_between(d, d_true) < 1e-6,
        "reborn direction off truth"
    );
    // Its observations participate thereafter: they end with small residuals.
    for k in 0..s.uv.len() {
        if s.obs_pt[k] as usize == victim {
            assert!(out.residual_norms[k] < 0.1, "victim obs {k} residual");
        }
    }
}

#[test]
fn directions_lock_rotations_for_focal_release() {
    // The load-bearing coupling test: on a noisy low-parallax near-planar
    // scene a wrong focal converges wrong under opt_f (rotation bends and
    // translation compensations absorb it within the noise), and far-field
    // direction tracks — which pin rotations without touching the
    // translation side — recover it.
    let options = settings_at(2.0, 300.0);
    // Precondition: finite-only opt_f from f = 650 lands far from 500.
    let mut plain = make_lowpar_scene(6, 80, 0.3);
    plain.cam = simple_pinhole(650.0);
    let out_plain = solve_every(
        &BaCameras::shared(&plain.cam, plain.quats.len()),
        &mut plain.quats,
        &mut plain.trans,
        &mut plain.points,
        &plain.uv,
        &plain.obs_img,
        &plain.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &BundleSolveOptions {
            max_iters: 150,
            ..options
        },
        &Progress::none(),
    )
    .unwrap();
    assert!(
        (ba_focal(&out_plain) - 500.0).abs() > 25.0,
        "precondition failed: finite-only opt_f recovered f = {} (true 500)",
        ba_focal(&out_plain)
    );
    // With far-field direction tracks (same pixel noise) the same solve
    // recovers the focal to within the noise floor.
    let mut s = make_lowpar_scene(6, 80, 0.3);
    let ids = add_direction_tracks(&mut s, 20, 700, 0.3);
    let mask = dir_mask(&s, &ids);
    s.cam = simple_pinhole(650.0);
    let out = solve_every(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(&mask),
        None,
        FreePointPolicy::NO_CROSS,
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &BundleSolveOptions {
            max_iters: 150,
            ..options
        },
        &Progress::none(),
    )
    .unwrap();
    assert!(
        (ba_focal(&out) - 500.0).abs() < 5.0,
        "focal {} with directions (want ~500; finite-only gave {})",
        ba_focal(&out),
        ba_focal(&out_plain)
    );
    // Under the default crossing the far tracks are free points in inverse
    // depth, which hold the rotations less firmly than marked directions do,
    // since each can take a small depth: the focal lands about 8 px off rather
    // than within the noise, still most of the way from the finite-only one.
    let mut crossed = make_lowpar_scene(6, 80, 0.3);
    let ids = add_direction_tracks(&mut crossed, 20, 700, 0.3);
    let mask = dir_mask(&crossed, &ids);
    crossed.cam = simple_pinhole(650.0);
    let out_crossed = solve_every(
        &BaCameras::shared(&crossed.cam, crossed.quats.len()),
        &mut crossed.quats,
        &mut crossed.trans,
        &mut crossed.points,
        &crossed.uv,
        &crossed.obs_img,
        &crossed.obs_pt,
        Some(&mask),
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &BundleSolveOptions {
            max_iters: 150,
            ..options
        },
        &Progress::none(),
    )
    .unwrap();
    assert!(
        (ba_focal(&out_crossed) - 500.0).abs() < 12.0,
        "focal {} with far tracks crossing (want ~500; finite-only gave {})",
        ba_focal(&out_crossed),
        ba_focal(&out_plain)
    );
}

// ── Protected observations ──────────────────────────────────────────────────

/// The perturbed scene of `recovers_from_perturbed_state`, rebuilt
/// deterministically (for bit-for-bit comparisons across runs).
fn make_perturbed_scene() -> Scene {
    let mut s = make_scene(6, 60);
    for i in 1..s.quats.len() {
        let d = Vector3::new(
            0.03 * jitter(i, 21),
            0.03 * jitter(i, 22),
            0.03 * jitter(i, 23),
        );
        s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
        s.trans[i] += Vector3::new(
            0.05 * jitter(i, 24),
            0.05 * jitter(i, 25),
            0.05 * jitter(i, 26),
        );
    }
    for (p, x) in s.points.iter_mut().enumerate() {
        for (c, xc) in x.iter_mut().enumerate() {
            *xc += 0.05 * jitter(p, 30 + c as u64);
        }
    }
    s
}

fn assert_bitwise_equal(a: &Scene, oa: &BundleAdjustment, b: &Scene, ob: &BundleAdjustment) {
    assert_eq!(ba_focal(oa).to_bits(), ba_focal(ob).to_bits());
    for (qa, qb) in a.quats.iter().zip(&b.quats) {
        for c in 0..4 {
            assert_eq!(qa.coords[c].to_bits(), qb.coords[c].to_bits());
        }
    }
    for (ta, tb) in a.trans.iter().zip(&b.trans) {
        for c in 0..3 {
            assert_eq!(ta[c].to_bits(), tb[c].to_bits());
        }
    }
    for (pa, pb) in a.points.iter().zip(&b.points) {
        for c in 0..3 {
            assert_eq!(pa[c].to_bits(), pb[c].to_bits());
        }
    }
    for (ra, rb) in oa.residual_norms.iter().zip(&ob.residual_norms) {
        assert_eq!(ra.to_bits(), rb.to_bits());
    }
}

#[test]
fn protected_absent_and_all_false_match_bit_for_bit() {
    let mut absent = make_perturbed_scene();
    let out_absent = run(&mut absent, false, &settings());
    let mut masked = make_perturbed_scene();
    let prot = vec![false; masked.uv.len()];
    let out_masked = run_protected(&mut masked, &prot, false, &settings());
    assert_bitwise_equal(&absent, &out_absent, &masked, &out_masked);
}

#[test]
fn protected_all_false_with_infinity_mask_matches_bit_for_bit() {
    // The mixed (points-at-infinity) path with an all-false protection mask
    // must reproduce the protection-free mixed path bit for bit.
    let build = || {
        let mut s = make_perturbed_scene();
        let ids = add_direction_tracks(&mut s, 10, 900, 0.0);
        let mask = dir_mask(&s, &ids);
        (s, mask)
    };
    let (mut plain, mask_a) = build();
    let out_plain = run_masked(&mut plain, &mask_a, false, &settings(), 12);
    let (mut prot, mask_b) = build();
    let out_prot = solve_every(
        &BaCameras::shared(&prot.cam, prot.quats.len()),
        &mut prot.quats,
        &mut prot.trans,
        &mut prot.points,
        &prot.uv,
        &prot.obs_img,
        &prot.obs_pt,
        Some(&mask_b),
        None,
        FreePointPolicy::default(),
        Some(&vec![false; prot.uv.len()]),
        DEFAULT_PROTECTED_LOSS_SCALE,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &settings(),
        &Progress::none(),
    )
    .unwrap();
    assert_bitwise_equal(&plain, &out_plain, &prot, &out_prot);
}

#[test]
fn protected_observations_pass_the_guard_unprotected_are_set_aside() {
    // Two tracks corrupted identically with large mutually inconsistent
    // offsets (zero-mean: a consistent component would simply be absorbed by
    // the track's free point); the protected one stays in the solve set (its
    // point moves under the LM), the unprotected one is set aside whole by the
    // guard (its point passes through bit-identical).
    let corrupt = corrupt_track_incoherent;
    let mut s = make_scene(6, 60);
    let victim_a = s.obs_pt[0] as usize;
    let victim_b = s
        .obs_pt
        .iter()
        .map(|&p| p as usize)
        .find(|&p| p != victim_a)
        .unwrap();
    corrupt(&mut s, victim_a);
    corrupt(&mut s, victim_b);
    let a_before = s.points[victim_a];
    let b_before = s.points[victim_b];
    let prot: Vec<bool> = s.obs_pt.iter().map(|&p| p as usize == victim_a).collect();
    let options = settings_at(1.0, 25.0);
    let out = run_protected(&mut s, &prot, false, &options);
    assert_eq!(
        s.points[victim_b], b_before,
        "unprotected corrupted track must be set aside (point untouched)"
    );
    assert_ne!(
        s.points[victim_a], a_before,
        "protected corrupted track must stay in the solve (point moves)"
    );
    // Bounded influence, asserted in residual space (parameters can wander
    // the scene's soft modes — the free similarity gauge and the arc's
    // bas-relief-like bend — at near-zero cost, so they are not the
    // measure): the junk stays far from fitted (pulled toward, never
    // dominated) and the clean majority still fits to ~a pixel. The pull is
    // real — soft-L1 saturates the clean data's resistance too, so a bend
    // that trades a few clean pixels for hundreds of junk pixels is by
    // design — but a dominating junk track would drive its own residuals
    // toward zero and the clean median far past a pixel.
    let mut clean: Vec<f64> = (0..s.uv.len())
        .filter(|&k| {
            let p = s.obs_pt[k] as usize;
            p != victim_a && p != victim_b
        })
        .map(|k| out.residual_norms[k])
        .collect();
    clean.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let clean_med = clean[clean.len() / 2];
    assert!(clean_med < 1.0, "clean median residual {clean_med}");
    let junk_max = (0..s.uv.len())
        .filter(|&k| s.obs_pt[k] as usize == victim_a)
        .map(|k| out.residual_norms[k])
        .fold(0.0f64, f64::max);
    assert!(
        junk_max > 100.0,
        "protected junk got fitted (max residual {junk_max}) — it must not dominate"
    );
}

/// Corrupt every observation of one track with large, mutually inconsistent,
/// zero-mean pixel offsets (±120–200 px, no common component the track's
/// free point could absorb).
fn corrupt_track_incoherent(s: &mut Scene, victim: usize) {
    for k in 0..s.uv.len() {
        if s.obs_pt[k] as usize == victim {
            let sx = if jitter(k, 85) > 0.0 { 1.0 } else { -1.0 };
            let sy = if jitter(k, 86) > 0.0 { 1.0 } else { -1.0 };
            s.uv[k][0] += sx * (160.0 + 40.0 * jitter(k, 81));
            s.uv[k][1] += sy * (160.0 + 40.0 * jitter(k, 83));
        }
    }
}

#[test]
fn protected_observations_pass_the_guard_from_a_perturbed_start() {
    // From a perturbed start, under a 50 px guard, an unprotected
    // inconsistently-corrupted track is set aside, so protecting it is the
    // only difference between the two runs: if the protected observations
    // were dropped, the runs would be bit-identical.
    let corrupt = corrupt_track_incoherent;
    let build = || {
        let mut s = make_perturbed_scene();
        let victim = s.obs_pt[0] as usize;
        corrupt(&mut s, victim);
        (s, victim)
    };
    let options = settings_at(1.0, 50.0);
    let (mut plain, victim) = build();
    let out_plain = run(&mut plain, false, &options);
    let (mut prot_scene, _) = build();
    let prot: Vec<bool> = prot_scene
        .obs_pt
        .iter()
        .map(|&p| p as usize == victim)
        .collect();
    let out_prot = run_protected(&mut prot_scene, &prot, false, &options);
    // The corrupted observations are outliers in the unprotected run …
    let victim_obs: Vec<usize> = (0..plain.uv.len())
        .filter(|&k| plain.obs_pt[k] as usize == victim)
        .collect();
    for &k in &victim_obs {
        assert!(
            out_plain.residual_norms[k] > 12.0,
            "obs {k} unexpectedly consistent ({}) — corruption too tame",
            out_plain.residual_norms[k]
        );
    }
    // … so protection is the only difference; the runs must diverge.
    let diverged = plain
        .points
        .iter()
        .zip(&prot_scene.points)
        .any(|(a, b)| a != b)
        || plain
            .quats
            .iter()
            .zip(&prot_scene.quats)
            .any(|(a, b)| a.coords != b.coords);
    assert!(
        diverged,
        "protected observations left no trace on the solve (dropped somewhere?)"
    );
    // And the protected point ends pulled toward its (inconsistent)
    // observations: strictly smaller residuals than the unprotected run's.
    let sum =
        |out: &BundleAdjustment| -> f64 { victim_obs.iter().map(|&k| out.residual_norms[k]).sum() };
    assert!(
        sum(&out_prot) < sum(&out_plain),
        "protected track not pulled ({} vs {})",
        sum(&out_prot),
        sum(&out_plain)
    );
}

#[test]
fn protected_direction_observation_composes_with_infinity_mask() {
    // A protected corrupted direction observation stays in the solve
    // (composability smoke: both masks apply, no special casing).
    let build = || {
        let mut s = make_scene(6, 40);
        let ids = add_direction_tracks(&mut s, 8, 950, 0.0);
        let mask = dir_mask(&s, &ids);
        // Corrupt one direction observation far past the guard.
        let victim = ids[2];
        let k = (0..s.uv.len())
            .find(|&k| s.obs_pt[k] as usize == victim)
            .unwrap();
        s.uv[k][0] += 120.0;
        s.uv[k][1] -= 90.0;
        (s, mask, victim, k)
    };
    let options = settings_at(1.0, 25.0);
    // Both runs hold the marked directions as directions. Under the default
    // crossing the storage decision re-fits a bearing over every observation
    // of its track, the one set aside included, so the unprotected direction
    // would carry the corrupted observation's pull too.
    //
    // Unprotected: the guard sets the corrupted observation aside; the direction stays
    // at the truth its clean observations pin.
    let (mut plain, mask, victim, _k) = build();
    let d_true = plain.points[victim];
    run_masked_with(
        &mut plain,
        &mask,
        FreePointPolicy::NO_CROSS,
        false,
        &options,
        12,
    );
    assert!(
        angle_between(plain.points[victim], d_true) < 1e-9,
        "unprotected corrupted direction obs must be set aside"
    );
    // Protected: it stays in the solve and pulls the direction off truth.
    let (mut s, mask, victim, k) = build();
    let mut prot = vec![false; s.uv.len()];
    prot[k] = true;
    let out = solve_every(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(&mask),
        None,
        FreePointPolicy::NO_CROSS,
        Some(&prot),
        DEFAULT_PROTECTED_LOSS_SCALE,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &options,
        &Progress::none(),
    )
    .unwrap();
    assert!(
        angle_between(s.points[victim], d_true) > 1e-6,
        "protected corrupted direction obs left no trace"
    );
    let norm = {
        let d = s.points[victim];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    };
    assert!((norm - 1.0).abs() < 1e-9, "direction not unit: {norm}");
    assert!(out.residual_norms[k].is_finite());
}

/// A drifted-gauge scene: two internally rigid camera fragments (halves of
/// the standard arc) whose local tracks live entirely inside one half, tied
/// together only by a small minority (~2% of observations) of long-range
/// tracks observed by every camera. The second half — cameras and its local
/// points together — is drifted by a similarity (rotation + scale), which
/// leaves every local observation exactly consistent (a similarity applied
/// to a whole fragment is pure gauge for its own tracks) while the
/// long-range observations in the drifted half carry large corrective
/// residuals toward the true relative gauge. This is the drifted-merge
/// regime the protection exists for: the local majority cannot constrain
/// the fragments' relative similarity at all, and the only corrective
/// signal is the long-range minority whose residuals look like outliers.
struct DriftScene {
    s: Scene,
    true_centers: Vec<Vector3<f64>>,
    long_obs: Vec<usize>,
}

fn make_drifted_scene(theta: f64, sigma: f64) -> DriftScene {
    let n_img = 8usize;
    let n_local = 250usize;
    // Three non-collinear shared points: the minimum that makes the
    // fragments' relative similarity rigid (two leave a residual 1-DOF
    // family that fits every observation without recovering the gauge).
    let n_long = 3usize;
    let cam = simple_pinhole(500.0);
    // Ground-truth poses: the standard shallow arc; halves 0..4 and 4..8.
    let mut quats = Vec::new();
    let mut trans = Vec::new();
    let mut true_centers = Vec::new();
    for i in 0..n_img {
        let ang = 0.15 * (i as f64 - (n_img as f64 - 1.0) / 2.0);
        let center = Vector3::new(8.0 * ang.sin(), 0.5 * jitter(i, 11), 8.0 * ang.cos());
        let r = UnitQuaternion::face_towards(&center, &Vector3::y()).inverse();
        quats.push(r);
        trans.push(-(r * center));
        true_centers.push(center);
    }
    // Local windows of 3 consecutive cameras, never crossing the halves:
    // (0,1,2), (1,2,3) in the first half; (4,5,6), (5,6,7) in the second.
    let windows = [[0usize, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7]];
    let mut points = Vec::new();
    for p in 0..n_local {
        points.push([2.0 * jitter(p, 1), 2.0 * jitter(p, 2), 1.5 * jitter(p, 3)]);
    }
    // The long-range points are placed deliberately: well off the drift's
    // rotation axis (Y) so the rotation moves them tangentially — strong
    // pixel signal in every camera (a point near the axis, or one displaced
    // along the viewing ray, drifts almost invisibly).
    points.push([2.2, 0.3, 1.2]);
    points.push([-1.8, -0.4, 1.4]);
    points.push([0.6, 1.4, -1.6]);
    assert_eq!(points.len(), n_local + n_long);
    let mut uv = Vec::new();
    let mut obs_img = Vec::new();
    let mut obs_pt = Vec::new();
    let mut long_obs = Vec::new();
    for (p, x) in points.iter().enumerate() {
        let cams: Vec<usize> = if p < n_local {
            windows[p % windows.len()].to_vec()
        } else {
            (0..n_img).collect()
        };
        for i in cams {
            let c = quats[i] * Vector3::new(x[0], x[1], x[2]) + trans[i];
            if c.z >= -0.5 {
                continue;
            }
            let Some((u, v)) = cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if !(0.0..cam.width as f64).contains(&u) || !(0.0..cam.height as f64).contains(&v) {
                continue;
            }
            if p >= n_local {
                long_obs.push(uv.len());
            }
            uv.push([u, v]);
            obs_img.push(i as u32);
            obs_pt.push(p as u32);
        }
    }
    let n_obs = uv.len();
    assert!(
        long_obs.len() * 100 >= n_obs && long_obs.len() * 25 <= n_obs,
        "long-range fraction off: {} of {n_obs}",
        long_obs.len()
    );
    // Drift the second half — cameras and its local points — by one
    // similarity: X' = s·Rd·X + b, R' = R·Rdᵀ, t' = s·t − R'·b (the
    // camera-frame point scales, so every intra-half reprojection is
    // untouched). The vertical offset `b` guarantees a strong pixel residual
    // in every camera (rotation about Y and scale about the origin can both
    // move a particular point nearly along some camera's viewing ray).
    // Long-range points stay at truth: their first-half observations remain
    // consistent, their second-half observations carry the corrective
    // residual.
    let rd = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), theta);
    let s_drift = 1.0 + sigma;
    let b = Vector3::new(0.0, 1.5, 0.0);
    for i in n_img / 2..n_img {
        let r_new = quats[i] * rd.inverse();
        trans[i] = s_drift * trans[i] - r_new * b;
        quats[i] = r_new;
    }
    for (p, x) in points.iter_mut().enumerate() {
        let in_second_half = p < n_local && windows[p % windows.len()][0] >= n_img / 2;
        if in_second_half {
            let w = s_drift * (rd * Vector3::new(x[0], x[1], x[2])) + b;
            *x = [w.x, w.y, w.z];
        }
    }
    DriftScene {
        s: Scene {
            cam,
            quats,
            trans,
            points,
            uv,
            obs_img,
            obs_pt,
        },
        true_centers,
        long_obs,
    }
}

/// RMS distance between the estimated camera centers and truth after a
/// least-squares similarity alignment (the gauge is free; only the residual
/// deformation counts).
fn aligned_center_rms(s: &Scene, true_centers: &[Vector3<f64>]) -> f64 {
    use crate::analysis::alignment::{estimate_alignment, AlignmentParams};
    let est: Vec<f64> = s
        .quats
        .iter()
        .zip(&s.trans)
        .flat_map(|(q, t)| {
            let c = -(q.inverse() * t);
            [c.x, c.y, c.z]
        })
        .collect();
    let tgt: Vec<f64> = true_centers.iter().flat_map(|c| [c.x, c.y, c.z]).collect();
    let n = true_centers.len();
    let xf = estimate_alignment(&est, &tgt, n, AlignmentParams::default()).unwrap();
    let r = xf.rotation.to_rotation_matrix();
    let mut sum = 0.0;
    for (i, c_true) in true_centers.iter().enumerate() {
        let src = Vector3::new(est[3 * i], est[3 * i + 1], est[3 * i + 2]);
        let mapped = xf.scale * (r * src) + xf.translation;
        sum += (mapped - c_true).norm_squared();
    }
    (sum / n as f64).sqrt()
}

#[test]
fn protected_long_range_observations_correct_a_drifted_gauge() {
    // The load-bearing test: a reconstruction drifted into a wrong
    // rotation/scale gauge whose local observations are self-consistent.
    // The ~2% minority of long-range observations carries the corrective
    // signal — but their large residuals are exactly what the guard
    // classifies as outliers, so the unprotected BA silently removes the
    // correction and re-converges inside the drift. Protecting them keeps
    // the pull (at bounded influence) and moves the solution measurably
    // toward the true gauge.
    const GUARD_PX: f64 = 50.0;
    let run_ba = |s: &mut Scene, prot: Option<&[bool]>| -> BundleAdjustment {
        solve_every(
            &BaCameras::shared(&s.cam, s.quats.len()),
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            None,
            None,
            FreePointPolicy::default(),
            prot,
            DEFAULT_PROTECTED_LOSS_SCALE,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            None,
            &BundleSolveOptions {
                max_iters: 150,
                ..settings_at(1.0, GUARD_PX)
            },
            &Progress::none(),
        )
        .unwrap()
    };
    let drift = || make_drifted_scene(0.8, 0.5);

    // Precondition: the drift is real, and every drifted-half long-range
    // observation starts beyond the guard — the corrective signal is exactly
    // what the unprotected guard sets aside.
    let init = drift();
    let rms_init = aligned_center_rms(&init.s, &init.true_centers);
    assert!(rms_init > 0.2, "drift too tame: initial rms {rms_init}");
    let (init_norms, _) = residual_norms_depths(
        std::slice::from_ref(&init.s.cam),
        &vec![0; init.s.quats.len()],
        &init.s.quats,
        &init.s.trans,
        &init.s.points,
        &vec![false; init.s.points.len()],
        &init.s.uv,
        &init.s.obs_img,
        &init.s.obs_pt,
    );
    for &k in &init.long_obs {
        if init.s.obs_img[k] as usize >= 4 {
            assert!(
                init_norms[k] > GUARD_PX,
                "drifted long-range obs {k} starts at {} px — under the guard",
                init_norms[k]
            );
        }
    }

    // Unprotected: the guard sets the long-range observations aside and the BA
    // re-converges inside the drift gauge.
    let mut plain = drift();
    let out_plain = run_ba(&mut plain.s, None);
    let rms_plain = aligned_center_rms(&plain.s, &plain.true_centers);
    let plain_long_trimmed = plain
        .long_obs
        .iter()
        .filter(|&&k| out_plain.residual_norms[k] > 4.0)
        .count();
    assert!(
        plain_long_trimmed * 3 > plain.long_obs.len(),
        "long-range obs unexpectedly consistent without protection \
         ({plain_long_trimmed} of {} beyond 4 px)",
        plain.long_obs.len()
    );
    assert!(
        rms_plain > 0.5 * rms_init,
        "unprotected BA left the drift gauge on its own (rms {rms_plain} vs init {rms_init})"
    );

    // Protected: the same solve moves measurably toward the true gauge.
    let mut prot_scene = drift();
    let prot: Vec<bool> = {
        let mut m = vec![false; prot_scene.s.uv.len()];
        for &k in &prot_scene.long_obs {
            m[k] = true;
        }
        m
    };
    let out_prot = run_ba(&mut prot_scene.s, Some(&prot));
    let rms_prot = aligned_center_rms(&prot_scene.s, &prot_scene.true_centers);
    // Margin, not bitwise: the protected run must land an order of magnitude
    // closer to the true gauge (measured: ~1e-9 vs an unprotected fixpoint
    // at the full drift, ~0.87).
    assert!(
        rms_prot < 0.1 * rms_plain && rms_prot < 0.05,
        "protection did not correct the gauge: rms {rms_prot} (unprotected {rms_plain}, \
         init {rms_init})"
    );
    // The retained long-range observations end far better fit than the set
    // aside ones did.
    let mean_long = |out: &BundleAdjustment, obs: &[usize]| -> f64 {
        obs.iter().map(|&k| out.residual_norms[k]).sum::<f64>() / obs.len() as f64
    };
    let long_prot = mean_long(&out_prot, &prot_scene.long_obs);
    let long_plain = mean_long(&out_plain, &plain.long_obs);
    assert!(
        long_prot < 0.5 * long_plain,
        "protected long-range residuals not reduced ({long_prot} vs {long_plain})"
    );
}

#[test]
fn untouched_images_pass_through() {
    let mut s = make_scene(6, 60);
    // Add an extra image and point never referenced by an observation.
    let spare_q = UnitQuaternion::from_scaled_axis(Vector3::new(0.7, -0.3, 0.2));
    let spare_t = Vector3::new(1.0, 2.0, 3.0);
    s.quats.push(spare_q);
    s.trans.push(spare_t);
    let n_pt_before = s.points.len();
    s.points.push([7.0, 8.0, 9.0]);
    // The solve re-triangulates nothing, so untouched points also pass through.
    run(&mut s, false, &settings());
    let last = s.quats.len() - 1;
    assert!(s.quats[last].angle_to(&spare_q) < 1e-15);
    assert!((s.trans[last] - spare_t).norm() < 1e-15);
    assert_eq!(s.points[n_pt_before], [7.0, 8.0, 9.0]);
}

// ── Model-genericity: fixed equidistant-fisheye intrinsics past 90° ────────
//
// Phase 1 of the fisheye-seed campaign (`scripts/notes-fisheye-seed.md`) runs
// this kernel with FIXED `SimpleRadialFisheye { k1 = 0 }` intrinsics. Two
// distinct pinhole assumptions could bite there, and the tests below pin
// both:
//
//   * the projection/Jacobian path — analytic for this model (it shares the
//     equidistant closed form), with `RadialFisheye` standing in below for
//     the central-difference fallback the rest of the family still takes;
//   * a round's in-front test. Until the model-aware measure landed it
//     compared the canonical depth `−z_cam` against a positive floor, which
//     DISCARDS every observation at `θ ≥ 90°` — the whole periphery of a
//     >180° capture, i.e. exactly the part that carries the model
//     information.

/// The Phase-1 fisheye-seed camera: equidistant `θ = r/f`, `k1 = 0`.
fn equidistant_seed(f: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadialFisheye {
            focal_length: f,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

/// A wide-FOV multi-view scene: cameras on an arc around a point cloud that
/// SURROUNDS them, so a large share of every image's observations sit past
/// 90° off-axis. Returns the scene and the number of `z_cam > 0`
/// observations.
fn make_fisheye_scene(n_img: usize, n_pt: usize) -> (Scene, usize) {
    make_fisheye_scene_for(equidistant_seed(130.0), n_img, n_pt)
}

/// The same `θ = r/f` map as a `RadialFisheye` with both coefficients zero:
/// identical projections, but `supports_pixel_jacobian()` is false, so the
/// kernel central-differences `ray_to_pixel` instead of linearizing
/// analytically. This is the fallback path the multi-coefficient fisheye
/// family takes, carried by a camera whose exact answer is known.
fn equidistant_legacy(f: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::RadialFisheye {
            focal_length: f,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
            radial_distortion_k2: 0.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

/// The same map as a native `SimpleFisheye`: identical projections, and
/// like `SimpleRadialFisheye` it carries an analytic pixel Jacobian.
fn equidistant_native(f: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: f,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

/// [`make_fisheye_scene`] under an arbitrary equidistant camera.
fn make_fisheye_scene_for(cam: CameraIntrinsics, n_img: usize, n_pt: usize) -> (Scene, usize) {
    let mut quats = Vec::new();
    let mut trans = Vec::new();
    for i in 0..n_img {
        let ang = 0.25 * (i as f64 - (n_img as f64 - 1.0) / 2.0);
        let center = Vector3::new(1.2 * ang.sin(), 0.3 * jitter(i, 11), 1.2 * ang.cos());
        let r = UnitQuaternion::face_towards(&center, &Vector3::y()).inverse();
        quats.push(r);
        trans.push(-(r * center));
    }
    // Points on a shell of radius ~6 about the origin: the rig sits inside
    // it, so each camera images a hemisphere-plus of them.
    let mut points = Vec::new();
    for p in 0..n_pt {
        let theta = std::f64::consts::PI * (0.15 + 0.7 * (p as f64) / (n_pt as f64 - 1.0));
        let phi = 2.399_963 * p as f64;
        let rad = 6.0 + 1.5 * jitter(p, 3);
        points.push([
            rad * theta.sin() * phi.cos(),
            rad * theta.cos(),
            rad * theta.sin() * phi.sin(),
        ]);
    }
    // Observations first, then keep only the points at least two images see
    // (a one-view track would be re-estimated to NaN by the passes, which has
    // nothing to do with the camera model).
    let mut per_pt: Vec<Vec<(u32, [f64; 2], bool)>> = vec![Vec::new(); points.len()];
    for (p, x) in points.iter().enumerate() {
        for i in 0..n_img {
            let c = quats[i] * Vector3::new(x[0], x[1], x[2]) + trans[i];
            let Some((u, v)) = cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            // Keep the image circle out to θ = 105° (a 210° lens).
            if (u - 240.0).hypot(v - 240.0) > 130.0 * 105.0_f64.to_radians() {
                continue;
            }
            per_pt[p].push((i as u32, [u, v], c.z > 0.0));
        }
    }
    let mut kept_points = Vec::new();
    let mut uv = Vec::new();
    let mut obs_img = Vec::new();
    let mut obs_pt = Vec::new();
    let mut n_behind = 0usize;
    for (p, obs) in per_pt.iter().enumerate() {
        if obs.len() < 2 {
            continue;
        }
        let cp = kept_points.len() as u32;
        kept_points.push(points[p]);
        for &(i, px, behind) in obs {
            n_behind += behind as usize;
            uv.push(px);
            obs_img.push(i);
            obs_pt.push(cp);
        }
    }
    (
        Scene {
            cam,
            quats,
            trans,
            points: kept_points,
            uv,
            obs_img,
            obs_pt,
        },
        n_behind,
    )
}

#[test]
fn fixed_fisheye_intrinsics_keep_observations_past_ninety_degrees() {
    let (s, n_behind) = make_fisheye_scene(6, 90);
    assert!(
        n_behind >= 50,
        "scene is not wide enough: {n_behind}/{} past 90°",
        s.uv.len()
    );
    // The test a round applies, evaluated at the ground-truth state.
    let (norms, depths) = residual_norms_depths(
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
    let is_dir = vec![false; s.points.len()];
    let floor = in_front_floor(&depths, &is_dir, &s.obs_pt);
    let kept = (0..s.uv.len())
        .filter(|&k| norms[k] < 50.0 && depths[k] > floor)
        .count();
    assert_eq!(
        kept,
        s.uv.len(),
        "the in-front gate dropped {} of {} exact fisheye observations",
        s.uv.len() - kept,
        s.uv.len()
    );
    // And the counterfactual that motivates the model-aware measure: the
    // perspective family's `−z_cam` would have thrown the whole θ ≥ 90° band
    // away at the very first round.
    let mut dropped_by_z = 0usize;
    for k in 0..s.uv.len() {
        let x = s.points[s.obs_pt[k] as usize];
        let i = s.obs_img[k] as usize;
        let c = s.quats[i] * Vector3::new(x[0], x[1], x[2]) + s.trans[i];
        if -c.z <= floor {
            dropped_by_z += 1;
        }
    }
    assert!(
        dropped_by_z >= n_behind,
        "the `−z_cam` measure must drop at least the backward-of-image-plane \
         band ({dropped_by_z} < {n_behind})"
    );
}

#[test]
fn with_no_guard_an_observation_whose_projection_fails_is_left_out() {
    // `θ_d = θ·(1 − θ²)` folds at `θ = 1` rad, so a ray 70° off the axis is in
    // front of this ray-path camera and has no pixel: its residual is the
    // invalid one, which a solve with no guard must not let through.
    let cam = CameraIntrinsics {
        model: CameraModel::SimpleRadialFisheye {
            focal_length: 130.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            radial_distortion_k1: -1.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    let quats = vec![UnitQuaternion::identity(); 2];
    let trans = vec![Vector3::zeros(), Vector3::new(0.2, 0.0, 0.0)];
    let theta = 70.0_f64.to_radians();
    let n_pt = 20;
    let points: Vec<[f64; 3]> = (0..n_pt)
        .map(|p| {
            let phi = std::f64::consts::TAU * p as f64 / n_pt as f64;
            [
                5.0 * theta.sin() * phi.cos(),
                5.0 * theta.sin() * phi.sin(),
                -5.0 * theta.cos(),
            ]
        })
        .collect();
    let mut s = Scene {
        cam,
        quats,
        trans,
        points,
        uv: vec![[240.0, 240.0]; 2 * n_pt],
        obs_img: (0..2 * n_pt).map(|k| (k % 2) as u32).collect(),
        obs_pt: (0..2 * n_pt).map(|k| (k / 2) as u32).collect(),
    };
    for k in 0..s.uv.len() {
        let x = s.points[s.obs_pt[k] as usize];
        let i = s.obs_img[k] as usize;
        let c = s.quats[i] * Vector3::new(x[0], x[1], x[2]) + s.trans[i];
        assert!(s.cam.ray_to_pixel([c.x, c.y, c.z]).is_none());
    }
    let unbounded = settings_at(1.0, f64::INFINITY);
    let out = run_masked_with(
        &mut s,
        &vec![false; n_pt],
        FreePointPolicy::CROSS,
        false,
        &unbounded,
        12,
    );
    // Every observation left out, so the round exits degenerate under
    // `min_obs`, which is the one way a crossing solve decides nothing.
    assert!(out.free_point_decision.is_none());
    assert!(out.residual_norms.iter().all(|r| *r == f64::INFINITY));
}

#[test]
fn fixed_fisheye_intrinsics_converge_from_a_perturbed_state() {
    let (mut s, _) = make_fisheye_scene(6, 90);
    let truth_pts = s.points.clone();
    let truth_q = s.quats.clone();
    for (i, q) in s.quats.iter_mut().enumerate() {
        *q = UnitQuaternion::from_scaled_axis(Vector3::new(
            0.01 * jitter(i, 21),
            0.01 * jitter(i, 22),
            0.01 * jitter(i, 23),
        )) * *q;
    }
    for (p, x) in s.points.iter_mut().enumerate() {
        for (c, v) in x.iter_mut().enumerate() {
            *v += 0.05 * jitter(p * 3 + c, 31);
        }
    }
    let out = run(&mut s, false, &settings());
    assert_eq!(ba_focal(&out), 130.0, "fixed intrinsics must not move");
    let finite = out.residual_norms.iter().filter(|r| r.is_finite()).count();
    assert_eq!(
        finite,
        out.residual_norms.len(),
        "some observations ended outside the model domain"
    );
    let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(worst < 0.5, "worst reprojection {worst} px after BA");
    // Structure and rotations came back to the planted values (the gauge is
    // fixed by the unmoved translations of the perturbation-free init).
    for (p, x) in s.points.iter().enumerate() {
        let d = (0..3)
            .map(|c| (x[c] - truth_pts[p][c]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(d < 0.05, "point {p} off by {d}");
    }
    for (i, q) in s.quats.iter().enumerate() {
        assert!(q.angle_to(&truth_q[i]) < 5e-3, "image {i} rotation");
    }
}

// ── Analytic vs central-difference Jacobian on the same fisheye scene ──────
//
// `SimpleFisheye` and `RadialFisheye { k1 = k2 = 0 }` parameterize the
// same `θ = r/f` map, so the two arms differ ONLY in how each Gauss–Newton
// step is linearized: the first from the closed-form pixel Jacobian, the
// second from a central difference of `ray_to_pixel` (four extra projections
// per observation per linearization).

/// The two arms must converge to the same reconstruction from the same
/// perturbed start.
///
/// Poses agree to `1e-9` rad / `1e-9` in translation and points to `1e-8`
/// world units — three or more orders inside the `5e-3` rad / `0.05` accuracy
/// each arm is separately asserted to reach against the planted truth, and
/// far below the scene's own sub-pixel residual floor. The residual is a
/// difference of linearizations, not of models: the projections agree to
/// `1e-12` px before either solve starts, asserted below.
#[test]
fn fisheye_analytic_and_central_difference_bundles_agree() {
    let (mut legacy, n_behind) = make_fisheye_scene_for(equidistant_legacy(130.0), 6, 90);
    let (mut native, _) = make_fisheye_scene_for(equidistant_native(130.0), 6, 90);
    assert!(n_behind >= 50, "scene is not wide enough: {n_behind}");
    // The arms take different paths through `project_with_jac`.
    assert!(!legacy.cam.model.supports_pixel_jacobian());
    assert!(native.cam.model.supports_pixel_jacobian());
    // …but describe the same camera: identical observations to start from.
    assert_eq!(legacy.uv.len(), native.uv.len());
    for (a, b) in legacy.uv.iter().zip(native.uv.iter()) {
        assert!(
            (a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12,
            "the two representations disagree on a projection: {a:?} vs {b:?}"
        );
    }

    let perturb = |s: &mut Scene| {
        for (i, q) in s.quats.iter_mut().enumerate() {
            *q = UnitQuaternion::from_scaled_axis(Vector3::new(
                0.01 * jitter(i, 21),
                0.01 * jitter(i, 22),
                0.01 * jitter(i, 23),
            )) * *q;
        }
        for (p, x) in s.points.iter_mut().enumerate() {
            for (c, v) in x.iter_mut().enumerate() {
                *v += 0.05 * jitter(p * 3 + c, 31);
            }
        }
    };
    perturb(&mut legacy);
    perturb(&mut native);

    let out_l = run(&mut legacy, false, &settings());
    let out_n = run(&mut native, false, &settings());

    assert_eq!(ba_focal(&out_l), 130.0);
    assert_eq!(ba_focal(&out_n), 130.0);
    for (i, (a, b)) in legacy.quats.iter().zip(native.quats.iter()).enumerate() {
        assert!(
            a.angle_to(b) < 1e-9,
            "image {i} rotation split {}",
            a.angle_to(b)
        );
        let dt = (legacy.trans[i] - native.trans[i]).norm();
        assert!(dt < 1e-9, "image {i} translation split {dt}");
    }
    for (p, (a, b)) in legacy.points.iter().zip(native.points.iter()).enumerate() {
        let d = (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>().sqrt();
        assert!(d < 1e-8, "point {p} split {d}");
    }
    let worst = out_n.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(
        worst < 0.5,
        "worst reprojection {worst} px under the analytic path"
    );
}

// ── Focal release under the equidistant model ─────────────────────────────
//
// `opt_f` admits exactly the two single-focal, distortion-free models (the
// gate in `solve_rounds`). The tests below pin the three things that claim
// rests on: the analytic focal column is exact for `SimpleFisheye`
// INCLUDING past θ = 90°, a released focal actually recovers a planted one
// there, and every other model still holds its focal fixed rather than taking
// a half-modeled step.

/// `∂(u, v)/∂f` as this kernel computes it, against a central difference of
/// the projection, over the whole equidistant field including the periphery.
///
/// The column is `(u − cx)/f` because `f` multiplies a distorted coordinate
/// that never reads it (`x_d = θ·û`, `θ = atan2(ρ, rz)`). That claim is what
/// is measured here, at the same rays a >180° capture actually produces.
#[test]
fn equidistant_focal_column_matches_a_central_difference() {
    let f0 = 130.0;
    let cam = equidistant_native(f0);
    let (cx, cy) = cam.principal_point();
    let h = 1e-4 * f0;
    let cam_p = equidistant_native(f0 + h);
    let cam_m = equidistant_native(f0 - h);
    let mut worst: f64 = 0.0;
    let mut n_past_90 = 0usize;
    // θ from near-axis out to 170°, five azimuths, three ray scales (the
    // projection is scale-invariant, the derivative must be too).
    for ti in 0..18 {
        let theta = (5.0 + 10.0 * ti as f64).to_radians();
        for ai in 0..5 {
            let az = 2.0 * std::f64::consts::PI * ai as f64 / 5.0;
            for &scale in &[0.35_f64, 1.0, 7.5] {
                // Optical-frame direction at (θ, az) → canonical via
                // S = diag(1, −1, −1).
                let opt = Vector3::new(theta.sin() * az.cos(), theta.sin() * az.sin(), theta.cos());
                let r = [scale * opt.x, -scale * opt.y, -scale * opt.z];
                if theta > std::f64::consts::FRAC_PI_2 {
                    n_past_90 += 1;
                }
                let (u, v) = cam.ray_to_pixel(r).expect("equidistant is total");
                let (up, vp) = cam_p.ray_to_pixel(r).unwrap();
                let (um, vm) = cam_m.ray_to_pixel(r).unwrap();
                let (fd_u, fd_v) = ((up - um) / (2.0 * h), (vp - vm) / (2.0 * h));
                // The kernel's column, verbatim.
                let (col_u, col_v) = ((u - cx) / f0, (v - cy) / f0);
                // Relative to the column's own magnitude (it grows with θ);
                // the absolute floor keeps the near-axis rays meaningful.
                let denom = col_u.abs().max(col_v.abs()).max(1e-3);
                worst = worst
                    .max((col_u - fd_u).abs() / denom)
                    .max((col_v - fd_v).abs() / denom);
            }
        }
    }
    assert!(n_past_90 >= 100, "not enough periphery: {n_past_90}");
    // A central difference of an exactly-linear function is exact to rounding;
    // the bar is the difference quotient's own cancellation noise, not a
    // truncation allowance.
    assert!(
        worst < 1e-9,
        "analytic focal column vs central difference: worst relative error {worst}"
    );
}

/// Free-focal BA under `SimpleFisheye` recovers a planted focal from a
/// start several percent off, on a scene whose periphery is past 90°.
#[test]
fn equidistant_opt_f_recovers_a_perturbed_focal() {
    let f_true = 130.0;
    let (mut s, n_behind) = make_fisheye_scene_for(equidistant_native(f_true), 8, 140);
    assert!(
        n_behind >= 50,
        "scene is not wide enough: {n_behind}/{} past 90°",
        s.uv.len()
    );
    // The observations were generated at 130; hand the solver 118.3 (−9%).
    let f_start = 118.3;
    s.cam = equidistant_native(f_start);
    // The focal trades against the scene scale, so the solve needs the
    // structure to move with it: perturb depths, not just the focal.
    for x in s.points.iter_mut() {
        for v in x.iter_mut() {
            *v *= f_start / f_true;
        }
    }
    for t in s.trans.iter_mut() {
        *t *= f_start / f_true;
    }
    let out = run(&mut s, true, &settings());
    let err = (ba_focal(&out) - f_true).abs() / f_true;
    assert!(
        err < 0.01,
        "released focal {} from a {:.1}% start (want {f_true})",
        ba_focal(&out),
        100.0 * (f_start / f_true - 1.0)
    );
    // …and it converged, not just drifted: the fit is sub-pixel.
    let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(
        worst < 0.5,
        "worst reprojection {worst} px after the release"
    );
}

/// The gauge tests, re-derived against `SimpleFisheye`: `opt_f = false`
/// holds the focal EXACTLY, and the release is what moves it.
#[test]
fn equidistant_fixed_focal_holds_exactly() {
    let f0 = 130.0;
    let (mut fixed, _) = make_fisheye_scene_for(equidistant_native(f0), 6, 90);
    let (mut freed, _) = make_fisheye_scene_for(equidistant_native(f0), 6, 90);
    // Same wrong start in both arms.
    let off = 0.94 * f0;
    for s in [&mut fixed, &mut freed] {
        s.cam = equidistant_native(off);
        for x in s.points.iter_mut() {
            for v in x.iter_mut() {
                *v *= off / f0;
            }
        }
        for t in s.trans.iter_mut() {
            *t *= off / f0;
        }
    }
    let out_fixed = run(&mut fixed, false, &settings());
    assert_eq!(
        ba_focal(&out_fixed).to_bits(),
        off.to_bits(),
        "a fixed-focal equidistant solve moved the focal to {}",
        ba_focal(&out_fixed)
    );
    let out_freed = run(&mut freed, true, &settings());
    assert!(
        (ba_focal(&out_freed) - f0).abs() < (off - f0).abs() / 2.0,
        "the release did not close on the planted focal: {} (start {off}, true {f0})",
        ba_focal(&out_freed)
    );
}

/// The multi-coefficient fisheye family is NOT released: its `∂u/∂f` is not
/// `(u − cx)/f` (the coefficients act on a `θ` recovered from `r/f`), so the
/// core degrades `opt_f` to a fixed-focal solve rather than stepping a
/// half-modeled focal. The release admits the two one-coefficient models
/// only.
#[test]
fn polynomial_fisheye_still_holds_its_focal_under_opt_f() {
    let f0 = 130.0;
    let (mut s, _) = make_fisheye_scene_for(equidistant_legacy(f0), 6, 90);
    let off = 0.94 * f0;
    s.cam = equidistant_legacy(off);
    for x in s.points.iter_mut() {
        for v in x.iter_mut() {
            *v *= off / f0;
        }
    }
    for t in s.trans.iter_mut() {
        *t *= off / f0;
    }
    let out = run(&mut s, true, &settings());
    assert_eq!(
        ba_focal(&out).to_bits(),
        off.to_bits(),
        "RadialFisheye took a focal step under opt_f: {}",
        ba_focal(&out)
    );
}

// ── The `k1` release: `opt_k1` under SIMPLE_RADIAL_FISHEYE ─────────────────
//
// A real fisheye's `r(θ)` is not exactly `f·θ`. Held to the equidistant map,
// the adjustment buys the leftover θ³ curvature back with GEOMETRY — a finite
// dome that pulls sky and horizon off infinity. Releasing the one radial
// coefficient gives that residual field a parameter to land on. These tests
// pin the release's claims: the `∂/∂k1` column is exact, a planted curvature
// comes back (focal fixed and co-released), a truly equidistant scene stays
// at `k1 = 0`, direction rows carry the column too, and every other model
// degrades instead of taking a half-modeled step.

/// A `SIMPLE_RADIAL_FISHEYE` on the same 480² frame as the equidistant
/// scenes above.
fn radial_fisheye(f: f64, k1: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadialFisheye {
            focal_length: f,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            radial_distortion_k1: k1,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

/// [`run`] with both shared-camera releases.
fn run_k1(
    s: &mut Scene,
    opt_f: bool,
    opt_k1: bool,
    options: impl Into<Adjust>,
) -> BundleAdjustment {
    solve_every(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        opt_k1,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
    .unwrap()
}

/// [`run_k1`] with a `point_at_infinity` mask.
fn run_k1_masked(
    s: &mut Scene,
    mask: &[bool],
    opt_f: bool,
    opt_k1: bool,
    options: impl Into<Adjust>,
) -> BundleAdjustment {
    solve_every(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(mask),
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        opt_k1,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
    .unwrap()
}

/// `∂(u, v)/∂k1` as the kernel computes it, against a central difference of
/// the projection in `k1`, over the whole field including past 90°.
///
/// The column is `f·θ³·û` because `k1` enters as `θ_d = θ·(1 + k1·θ²)` with
/// `θ` read off the ray, never off a pixel radius — so, like the focal
/// column, it is the derivative of an exactly-linear dependence and a central
/// difference must reproduce it to rounding.
#[test]
fn k1_column_matches_a_central_difference() {
    let f = 130.0;
    let h = 1e-3;
    let mut worst: f64 = 0.0;
    let mut n_past_90 = 0usize;
    for &k1_0 in &[0.0f64, 0.03, -0.02] {
        let cam_p = radial_fisheye(f, k1_0 + h);
        let cam_m = radial_fisheye(f, k1_0 - h);
        for ti in 0..18 {
            let theta = (5.0 + 10.0 * ti as f64).to_radians();
            for ai in 0..5 {
                let az = 2.0 * std::f64::consts::PI * ai as f64 / 5.0;
                for &scale in &[0.35_f64, 1.0, 7.5] {
                    // Optical-frame direction at (θ, az) → canonical via
                    // S = diag(1, −1, −1).
                    let opt =
                        Vector3::new(theta.sin() * az.cos(), theta.sin() * az.sin(), theta.cos());
                    let r = [scale * opt.x, -scale * opt.y, -scale * opt.z];
                    if theta > std::f64::consts::FRAC_PI_2 {
                        n_past_90 += 1;
                    }
                    let (up, vp) = cam_p.ray_to_pixel(r).unwrap();
                    let (um, vm) = cam_m.ray_to_pixel(r).unwrap();
                    let (fd_u, fd_v) = ((up - um) / (2.0 * h), (vp - vm) / (2.0 * h));
                    // The kernel's column, verbatim.
                    let (col_u, col_v) = k1_column(f, Vector3::new(r[0], r[1], r[2]));
                    let denom = col_u.abs().max(col_v.abs()).max(1e-3);
                    worst = worst
                        .max((col_u - fd_u).abs() / denom)
                        .max((col_v - fd_v).abs() / denom);
                }
            }
        }
    }
    assert!(n_past_90 >= 100, "not enough periphery: {n_past_90}");
    assert!(
        worst < 1e-9,
        "analytic k1 column vs central difference: worst relative error {worst}"
    );
}

/// The column is scale-invariant in the ray (the projection is), and exactly
/// zero on the optical axis where `θ³·û → 0`.
#[test]
fn k1_column_is_scale_invariant_and_vanishes_on_axis() {
    let f = 130.0;
    let p = Vector3::new(0.4, -0.3, -0.6);
    let (a_u, a_v) = k1_column(f, p);
    for s in [0.2f64, 3.0, 100.0] {
        let (b_u, b_v) = k1_column(f, p * s);
        assert!((a_u - b_u).abs() < 1e-12 && (a_v - b_v).abs() < 1e-12);
    }
    assert_eq!(k1_column(f, Vector3::new(0.0, 0.0, -2.0)), (0.0, 0.0));
}

/// A scene shot through a curved lens, handed to the solver as an equidistant
/// one (`k1 = 0`): the release recovers the planted curvature and the fit
/// comes back sub-pixel.
#[test]
fn opt_k1_recovers_a_planted_curvature() {
    let f = 130.0;
    for &k1_true in &[0.02f64, -0.02] {
        let (mut s, n_behind) = make_fisheye_scene_for(radial_fisheye(f, k1_true), 8, 140);
        assert!(n_behind >= 50, "scene is not wide enough: {n_behind}");
        // Hand the solver the same focal but no curvature at all.
        s.cam = radial_fisheye(f, 0.0);
        let out = run_k1(&mut s, false, true, &settings());
        assert_eq!(
            ba_focal(&out).to_bits(),
            f.to_bits(),
            "the focal was not fixed"
        );
        let err = (ba_k1(&out) - k1_true).abs() / k1_true.abs();
        assert!(
            err < 0.1,
            "released k1 {} from a 0.0 start (want {k1_true})",
            ba_k1(&out)
        );
        let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
        assert!(
            worst < 0.5,
            "worst reprojection {worst} px after the release"
        );
    }
}

/// The staged release the callers actually run: focal and curvature together,
/// from a focal several percent off and no curvature.
#[test]
fn opt_f_and_opt_k1_recover_together() {
    let f_true = 130.0;
    let k1_true = 0.025;
    let (mut s, _) = make_fisheye_scene_for(radial_fisheye(f_true, k1_true), 8, 140);
    let f_start = 124.0;
    s.cam = radial_fisheye(f_start, 0.0);
    // The focal trades against the scene scale: move the structure with it.
    for x in s.points.iter_mut() {
        for v in x.iter_mut() {
            *v *= f_start / f_true;
        }
    }
    for t in s.trans.iter_mut() {
        *t *= f_start / f_true;
    }
    let out = run_k1(&mut s, true, true, &settings());
    let f_err = (ba_focal(&out) - f_true).abs() / f_true;
    let k_err = (ba_k1(&out) - k1_true).abs() / k1_true;
    assert!(
        f_err < 0.01 && k_err < 0.15,
        "co-released (f, k1) = ({}, {}) from ({f_start}, 0.0), want ({f_true}, {k1_true})",
        ba_focal(&out),
        ba_k1(&out)
    );
    let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(worst < 0.5, "worst reprojection {worst} px");
}

/// The fixed point that matters for the promotion
/// SIMPLE_FISHEYE → SIMPLE_RADIAL_FISHEYE(k1 = 0): on a scene that
/// really is equidistant, releasing `k1` leaves it at zero and leaves the
/// geometry where it was.
#[test]
fn opt_k1_holds_at_zero_on_an_equidistant_scene() {
    let f = 130.0;
    let (mut released, _) = make_fisheye_scene_for(radial_fisheye(f, 0.0), 8, 140);
    let mut fixed = released.clone();
    // A perturbed start, so both arms have real work to do.
    let perturb = |s: &mut Scene| {
        for (i, q) in s.quats.iter_mut().enumerate() {
            *q = UnitQuaternion::from_scaled_axis(Vector3::new(
                0.01 * jitter(i, 21),
                0.01 * jitter(i, 22),
                0.01 * jitter(i, 23),
            )) * *q;
        }
        for (p, x) in s.points.iter_mut().enumerate() {
            for (c, v) in x.iter_mut().enumerate() {
                *v += 0.05 * jitter(p * 3 + c, 31);
            }
        }
    };
    perturb(&mut released);
    perturb(&mut fixed);
    let out_r = run_k1(&mut released, false, true, &settings());
    let out_f = run_k1(&mut fixed, false, false, &settings());
    assert_eq!(
        ba_k1(&out_f).to_bits(),
        0.0f64.to_bits(),
        "unreleased k1 moved"
    );
    assert!(
        ba_k1(&out_r).abs() < 1e-4,
        "the released k1 walked off zero on an equidistant scene: {}",
        ba_k1(&out_r)
    );
    // …and the reconstruction is the same one, not a curvature-for-geometry
    // trade that happens to end near zero.
    for (i, (a, b)) in released.quats.iter().zip(fixed.quats.iter()).enumerate() {
        assert!(a.angle_to(b) < 1e-4, "image {i} rotation split");
    }
    for (p, (a, b)) in released.points.iter().zip(fixed.points.iter()).enumerate() {
        let d = (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>().sqrt();
        assert!(d < 1e-3, "point {p} split {d}");
    }
}

/// Every other model degrades: `opt_k1` is the radial model's release alone, and
/// the core never takes a half-modeled step (the binding rejects these loudly
/// before they get here).
#[test]
fn opt_k1_is_gated_on_the_radial_fisheye_model() {
    let f = 130.0;
    // SIMPLE_FISHEYE has no k1 at all: the release is dropped, and the
    // solve is bit for bit the one without it.
    let (mut released, _) = make_fisheye_scene_for(equidistant_native(f), 6, 90);
    let mut plain = released.clone();
    let out_r = run_k1(&mut released, true, true, &settings());
    let out_p = run_k1(&mut plain, true, false, &settings());
    assert_eq!(ba_k1(&out_r).to_bits(), 0.0f64.to_bits());
    assert_bitwise_equal(&released, &out_r, &plain, &out_p);
    // The multi-coefficient family holds BOTH parameters: its k1 is not
    // reachable through this column, and its focal is not `(u − cx)/f`.
    let (mut s, _) = make_fisheye_scene_for(equidistant_legacy(f), 6, 90);
    let off = 0.94 * f;
    s.cam = equidistant_legacy(off);
    let out = run_k1(&mut s, true, true, &settings());
    assert_eq!(ba_focal(&out).to_bits(), off.to_bits());
    assert_eq!(ba_k1(&out).to_bits(), 0.0f64.to_bits());
    // A pinhole scene the same way (the release is a fisheye one).
    let mut ph = make_scene(6, 60);
    let out_ph = run_k1(&mut ph, true, true, &settings());
    assert_eq!(ba_k1(&out_ph).to_bits(), 0.0f64.to_bits());
}

/// The step guard: `θ_d = θ·(1 + k1·θ²)` must stay strictly increasing over
/// the field the observations occupy, or the projection folds — two incidence
/// angles onto one pixel radius, and `pixel_to_ray` picking the wrong branch.
#[test]
fn k1_step_guard_rejects_a_folded_map() {
    let f = 130.0;
    // A 480² frame at f = 130 images out to r ≈ 240 px ⇔ θ ≈ 1.85 rad.
    let field_r = 240.0;
    // Positive curvature never folds, at any magnitude.
    assert!(k1_step_admissible(f, 0.0, field_r));
    assert!(k1_step_admissible(f, 5.0, field_r));
    // A fold beyond θ = π is beyond every physical ray.
    assert!(k1_step_admissible(f, -0.03, field_r));
    // A fold inside the imaged field is not admissible…
    assert!(!k1_step_admissible(f, -0.2, field_r));
    // …but the very same k1 is, for a camera whose field stops short of it
    // (the guard reads the data, not a constant).
    assert!(k1_step_admissible(f, -0.2, 90.0));
    // Non-finite steps never pass.
    assert!(!k1_step_admissible(f, f64::NAN, field_r));
    assert!(!k1_step_admissible(f, f64::NEG_INFINITY, field_r));
    // And the boundary is where the derivation says: the peak imaged radius
    // is (2/3)·f·θ_fold.
    let k1 = -0.1f64;
    let theta_fold = 1.0 / (-3.0 * k1).sqrt();
    let peak = (2.0 / 3.0) * f * theta_fold;
    assert!(k1_step_admissible(f, k1, peak * 0.999));
    assert!(!k1_step_admissible(f, k1, peak * 1.001));
}

/// End to end, a released solve never lands on a folded map.
#[test]
fn released_k1_stays_admissible() {
    let f = 130.0;
    let (mut s, _) = make_fisheye_scene_for(radial_fisheye(f, -0.02), 8, 140);
    s.cam = radial_fisheye(f, 0.0);
    let out = run_k1(&mut s, true, true, &settings());
    let (cx, cy) = s.cam.principal_point();
    let field_r =
        s.uv.iter()
            .map(|p| (p[0] - cx).hypot(p[1] - cy))
            .fold(0.0f64, f64::max);
    assert!(
        k1_step_admissible(ba_focal(&out), ba_k1(&out), field_r),
        "the solve returned a folded map: k1 = {} at f = {}",
        ba_k1(&out),
        ba_focal(&out)
    );
}

/// Direction rows carry the `k1` release. A point at infinity projects through
/// the very same map, so `∂/∂k1` applies to it unchanged — and where the finite
/// cloud sits near the axis (no θ³ signal), the far field is the only thing
/// that can recover the curvature.
#[test]
fn directions_participate_in_the_k1_release() {
    let f = 130.0;
    let k1_true = 0.03;
    let cam_true = radial_fisheye(f, k1_true);

    // A near-axis finite cloud in front of an arc of cameras: enough to
    // satisfy the finite-survivor floor, far too little curvature signal to
    // fit k1 from.
    let n_img = 8;
    let mut quats = Vec::new();
    let mut trans = Vec::new();
    for i in 0..n_img {
        let ang = 0.12 * (i as f64 - (n_img as f64 - 1.0) / 2.0);
        let center = Vector3::new(ang.sin(), 0.2 * jitter(i, 11), ang.cos() + 6.0);
        let r = UnitQuaternion::face_towards(&center, &Vector3::y()).inverse();
        quats.push(r);
        trans.push(-(r * center));
    }
    let mut points: Vec<[f64; 3]> = Vec::new();
    for p in 0..40 {
        points.push([0.6 * jitter(p, 5), 0.6 * jitter(p, 6), 0.4 * jitter(p, 7)]);
    }
    let n_finite = points.len();
    // Far-field directions spread over the whole 210° field, out to θ = 105°.
    let mut dir_ids = Vec::new();
    for j in 0..60 {
        let theta = (25.0 + 80.0 * (j as f64) / 59.0f64).to_radians();
        let phi = 2.399_963 * j as f64;
        let d = Vector3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            -theta.cos(),
        );
        dir_ids.push(points.len());
        points.push([d.x, d.y, d.z]);
    }
    let mut uv = Vec::new();
    let mut obs_img = Vec::new();
    let mut obs_pt = Vec::new();
    for (p, x) in points.iter().enumerate() {
        let is_dir = p >= n_finite;
        for i in 0..n_img {
            let xv = Vector3::new(x[0], x[1], x[2]);
            let c = if is_dir {
                quats[i] * xv
            } else {
                quats[i] * xv + trans[i]
            };
            let Some((u, v)) = cam_true.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if (u - 240.0).hypot(v - 240.0) > f * 105.0_f64.to_radians() {
                continue;
            }
            uv.push([u, v]);
            obs_img.push(i as u32);
            obs_pt.push(p as u32);
        }
    }
    let scene = Scene {
        cam: radial_fisheye(f, 0.0),
        quats,
        trans,
        points,
        uv,
        obs_img,
        obs_pt,
    };
    let mask = dir_mask(&scene, &dir_ids);

    // With the directions in the solve, the release recovers the curvature.
    let mut with_dirs = scene.clone();
    let out = run_k1_masked(&mut with_dirs, &mask, false, true, &staged());
    let err = (ba_k1(&out) - k1_true).abs() / k1_true;
    assert!(
        err < 0.15,
        "k1 {} from the direction rows (want {k1_true})",
        ba_k1(&out)
    );

    // The control: drop every direction observation and the near-axis finite
    // cloud alone cannot see the curvature.
    let mut finite_only = scene.clone();
    let keep: Vec<usize> = (0..finite_only.obs_pt.len())
        .filter(|&k| (finite_only.obs_pt[k] as usize) < n_finite)
        .collect();
    finite_only.uv = keep.iter().map(|&k| finite_only.uv[k]).collect();
    finite_only.obs_img = keep.iter().map(|&k| finite_only.obs_img[k]).collect();
    finite_only.obs_pt = keep.iter().map(|&k| finite_only.obs_pt[k]).collect();
    let out_finite = run_k1(&mut finite_only, false, true, &staged());
    let err_finite = (ba_k1(&out_finite) - k1_true).abs() / k1_true;
    assert!(
        err_finite > 3.0 * err,
        "the near-axis control recovered k1 too well ({} vs {}) - the test no \
         longer isolates the direction rows",
        ba_k1(&out_finite),
        ba_k1(&out)
    );
}

// ── The spline release: opt_bspline under SFMTOOL_FISHEYE ───────────────────

use crate::camera::distortion::bspline::{
    delta as bspline_delta, delta_and_deriv as bspline_delta_deriv,
};

/// Spline-domain end used by the spline-release scenes: slightly beyond the
/// 105° image circle, so the outermost observations sit inside the basis.
const THETA_MAX: f64 = 2.0;

/// A flattening 8-coefficient spline (the Phase A fixture): monotone on
/// `[0, THETA_MAX]`, ~9 px of rim correction at `f = 130`.
const PLANTED_BSPLINE: [f64; 8] = [-0.001, -0.004, -0.01, -0.02, -0.03, -0.05, -0.07, -0.09];

fn sfmtool_fisheye(f: f64, bspline: &[f64]) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SfmtoolFisheye {
            focal_length: f,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            bspline_theta_max: THETA_MAX,
            bspline: bspline.to_vec(),
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

/// [`run`] with the focal and spline releases, under the default trend
/// regularization.
fn run_bspline(
    s: &mut Scene,
    opt_f: bool,
    opt_bspline: bool,
    options: impl Into<Adjust>,
) -> BundleAdjustment {
    run_bspline_trend(
        s,
        opt_f,
        opt_bspline,
        options,
        Some(SplineTrendOptions::default()),
    )
}

/// [`run_bspline`] under the trend regularization `trend`, `None` for off.
fn run_bspline_trend(
    s: &mut Scene,
    opt_f: bool,
    opt_bspline: bool,
    options: impl Into<Adjust>,
    trend: Option<SplineTrendOptions>,
) -> BundleAdjustment {
    solve_every(
        &BaCameras {
            bspline_trend: trend,
            ..BaCameras::shared(&s.cam, s.quats.len())
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        false,
        opt_bspline,
        false,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
    .unwrap()
}

/// [`run_bspline_trend`] with a `point_at_infinity` mask.
fn run_bspline_masked_trend(
    s: &mut Scene,
    mask: &[bool],
    opt_f: bool,
    opt_bspline: bool,
    options: impl Into<Adjust>,
    trend: Option<SplineTrendOptions>,
) -> BundleAdjustment {
    solve_every(
        &BaCameras {
            bspline_trend: trend,
            ..BaCameras::shared(&s.cam, s.quats.len())
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(mask),
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        false,
        opt_bspline,
        false,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
    .unwrap()
}

/// Largest composite-map discrepancy `f·|δ_a(θ) − δ_b(θ)|` in pixels over
/// `[lo, hi]` — the "compare the map, not the coefficients" metric.
fn worst_map_err_px(f: f64, a: &[f64], b: &[f64], lo: f64, hi: f64) -> f64 {
    (0..=200)
        .map(|s| {
            let theta = lo + (hi - lo) * s as f64 / 200.0;
            f * (bspline_delta(a, THETA_MAX, theta) - bspline_delta(b, THETA_MAX, theta)).abs()
        })
        .fold(0.0f64, f64::max)
}

/// Largest difference in pixels between two `SFMTOOL_FISHEYE` maps' radii,
/// `f_a·(θ + δ_a(θ))` against `f_b·(θ + δ_b(θ))`, over `θ ∈ [lo, hi]`: the
/// pixel map itself, so a focal traded against the spline costs nothing where
/// the map is the same.
fn fisheye_map_px(f_a: f64, a: &[f64], f_b: f64, b: &[f64], lo: f64, hi: f64) -> f64 {
    (0..=200)
        .map(|s| {
            let theta = lo + (hi - lo) * s as f64 / 200.0;
            (f_a * (theta + bspline_delta(a, THETA_MAX, theta))
                - f_b * (theta + bspline_delta(b, THETA_MAX, theta)))
            .abs()
        })
        .fold(0.0f64, f64::max)
}

/// The keypoint noise of the noisy recovery tests, px, and their draws. The
/// far-field and focal-and-spline scenes take a third of it (see their tests).
const RECOVERY_NOISE_PX: f64 = 0.3;
const RECOVERY_SEEDS: [u64; 3] = [3, 7, 11];

/// The trend settings every noisy recovery test runs both of: the default
/// and off.
const TREND_ON_OFF: [Option<SplineTrendOptions>; 2] = [
    Some(SplineTrendOptions {
        support_weight: 1e-2,
        cubic: true,
    }),
    None,
];

/// The noisy recovery check: for each of [`RECOVERY_SEEDS`], the scene
/// `build` gives with `noise` px of keypoint noise, released under
/// each of [`TREND_ON_OFF`] (`opt_f` with the spline; `mask` the directions,
/// if any), and `error` read off the result must be at most `bound`. Every
/// value is in the failure message, labelled by draw and setting. Each
/// caller's bound sits under the error of a release that recovers nothing
/// (the zero spline it starts from), so the check fails on one.
fn assert_noisy_recovery(
    build: impl Fn() -> (Scene, Option<Vec<bool>>),
    noise: f64,
    opt_f: bool,
    bound: f64,
    error: impl Fn(&BundleAdjustment) -> f64,
) {
    let mut seen = Vec::new();
    for seed in RECOVERY_SEEDS {
        for trend in TREND_ON_OFF {
            let (mut s, mask) = build();
            add_noise(&mut s, noise, seed);
            let out = match &mask {
                Some(m) => run_bspline_masked_trend(&mut s, m, opt_f, true, &staged(), trend),
                None => run_bspline_trend(&mut s, opt_f, true, &staged(), trend),
            };
            seen.push((seed, trend.is_some(), error(&out)));
        }
    }
    assert!(
        seen.iter().all(|&(_, _, e)| e <= bound),
        "(seed, trend on, px) past {bound} px: {seen:?}"
    );
}

/// `∂(u, v)/∂cᵢ` as the kernel computes it, against a central difference of
/// the projection in each coefficient, over the whole field including past
/// 90°.
///
/// The columns are `f·Bᵢ(θ)·û` inside the domain, and
/// `f·(Bᵢ(θ_max) + B'ᵢ(θ_max)·(θ − θ_max))·û` on the linear tail, because every
/// coefficient enters as `θ_d = θ + Σ cᵢ·Bᵢ(θ)` with `θ` read off the ray,
/// never off a pixel radius — the projection is exactly LINEAR in each
/// coefficient on both branches, so a central difference must reproduce the
/// column to rounding (the same bar as the k1 column's).
#[test]
fn bspline_columns_match_a_central_difference() {
    let f = 130.0;
    let h = 1e-3;
    let n = PLANTED_BSPLINE.len();
    let mut worst: f64 = 0.0;
    let mut n_past_90 = 0usize;
    let mut n_past_seam = 0usize;
    for ti in 0..17 {
        let theta = (5.0 + 10.0 * ti as f64).to_radians();
        for ai in 0..5 {
            let az = 2.0 * std::f64::consts::PI * ai as f64 / 5.0;
            for &scale in &[0.35_f64, 1.0, 7.5] {
                // Optical-frame direction at (θ, az) → canonical via
                // S = diag(1, −1, −1).
                let opt = Vector3::new(theta.sin() * az.cos(), theta.sin() * az.sin(), theta.cos());
                let r = [scale * opt.x, -scale * opt.y, -scale * opt.z];
                if theta > std::f64::consts::FRAC_PI_2 {
                    n_past_90 += 1;
                }
                if theta > THETA_MAX {
                    n_past_seam += 1;
                }
                // The kernel's columns, assembled per coefficient.
                let (first, cols) = bspline_columns(
                    f,
                    n,
                    THETA_MAX,
                    SplineRadial::IncidenceAngle,
                    Vector3::new(r[0], r[1], r[2]),
                );
                let mut full = vec![[0.0f64; 2]; n];
                for (j, col) in cols.iter().enumerate() {
                    let fi = first + j;
                    if fi >= 2 {
                        full[fi - 2] = *col;
                    }
                }
                // Relative to the sample's largest column: an out-of-support
                // coefficient's column is exactly zero, and dividing the
                // central difference's pixel-rounding noise by a per-column
                // magnitude would measure the noise floor, not the column.
                let denom = full
                    .iter()
                    .flatten()
                    .fold(0.0f64, |m, c| m.max(c.abs()))
                    .max(1e-3);
                for (i, col) in full.iter().enumerate() {
                    let mut cp = PLANTED_BSPLINE;
                    cp[i] += h;
                    let mut cm = PLANTED_BSPLINE;
                    cm[i] -= h;
                    let (up, vp) = sfmtool_fisheye(f, &cp).ray_to_pixel(r).unwrap();
                    let (um, vm) = sfmtool_fisheye(f, &cm).ray_to_pixel(r).unwrap();
                    let (fd_u, fd_v) = ((up - um) / (2.0 * h), (vp - vm) / (2.0 * h));
                    worst = worst
                        .max((col[0] - fd_u).abs() / denom)
                        .max((col[1] - fd_v).abs() / denom);
                }
            }
        }
    }
    assert!(n_past_90 >= 100, "not enough periphery: {n_past_90}");
    assert!(n_past_seam >= 30, "linear tail thin: {n_past_seam}");
    assert!(
        worst < 1e-9,
        "analytic spline columns vs central difference: worst relative error {worst}"
    );
}

/// A scene shot through a flattening lens, handed to the solver with a zero
/// spline: the release recovers the planted coefficients — coefficient-wise
/// and, what actually matters, composite-map-wise — and the fit comes back
/// sub-pixel. The exact recovery runs with the trend regularization off: the
/// observations are noise-free, so the thinly reached outer coefficients'
/// data are exact and the trend would move them off it. With 0.3 px of noise,
/// the release with the trend on and off both keep the map within 2 px over
/// the field (measured 0.66 to 1.55 px), where the zero spline it starts from
/// is 8.52 px off.
#[test]
fn opt_bspline_recovers_a_planted_spline() {
    let f = 130.0;
    let (mut s, n_behind) = make_fisheye_scene_for(sfmtool_fisheye(f, &PLANTED_BSPLINE), 8, 140);
    assert!(n_behind >= 50, "scene is not wide enough: {n_behind}");
    s.cam = sfmtool_fisheye(f, &[0.0; 8]);
    let out = run_bspline_trend(&mut s, false, true, &staged(), None);
    assert_eq!(
        ba_focal(&out).to_bits(),
        f.to_bits(),
        "the focal was not fixed"
    );
    let map_err = worst_map_err_px(f, &ba_bspline(&out), &PLANTED_BSPLINE, 0.05, 1.85);
    assert!(
        map_err < 0.3,
        "recovered composite map off by {map_err} px (spline {:?})",
        ba_bspline(&out)
    );
    for (i, (c, t)) in ba_bspline(&out).iter().zip(&PLANTED_BSPLINE).enumerate() {
        assert!(
            (c - t).abs() < 0.01,
            "coefficient {i}: {c} (want {t}; full spline {:?})",
            ba_bspline(&out)
        );
    }
    let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(
        worst < 0.5,
        "worst reprojection {worst} px after the release"
    );
    assert_noisy_recovery(
        || {
            let (mut s, _) = make_fisheye_scene_for(sfmtool_fisheye(f, &PLANTED_BSPLINE), 8, 140);
            s.cam = sfmtool_fisheye(f, &[0.0; 8]);
            (s, None)
        },
        RECOVERY_NOISE_PX,
        false,
        2.0,
        |out| fisheye_map_px(f, &ba_bspline(out), f, &PLANTED_BSPLINE, 0.05, 1.85),
    );
}

/// The staged release the callers actually run: focal and spline together,
/// from a focal several percent off and no spline. The pixel map comes back:
/// the focal and the spline trade against each other, so the map
/// `f·(θ + δ(θ))` is what the data fix, not either part.
#[test]
fn opt_f_and_opt_bspline_recover_together() {
    let f_true = 130.0;
    let (mut s, _) = make_fisheye_scene_for(sfmtool_fisheye(f_true, &PLANTED_BSPLINE), 8, 140);
    let f_start = 124.0;
    s.cam = sfmtool_fisheye(f_start, &[0.0; 8]);
    // The focal trades against the scene scale: move the structure with it.
    for x in s.points.iter_mut() {
        for v in x.iter_mut() {
            *v *= f_start / f_true;
        }
    }
    for t in s.trans.iter_mut() {
        *t *= f_start / f_true;
    }
    let out = run_bspline(&mut s, true, true, &settings());
    let map_err = fisheye_map_px(
        ba_focal(&out),
        &ba_bspline(&out),
        f_true,
        &PLANTED_BSPLINE,
        0.05,
        1.85,
    );
    assert!(
        map_err < 0.1,
        "co-released f = {} (want {f_true}), composite map off by {map_err} px ({:?})",
        ba_focal(&out),
        ba_bspline(&out)
    );
    let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(worst < 0.5, "worst reprojection {worst} px");
}

/// The fixed point that matters for the promotion
/// SIMPLE_FISHEYE → SFMTOOL_FISHEYE(zero spline): on a scene that
/// really is equidistant, releasing the spline leaves it at zero and leaves
/// the geometry where it was.
#[test]
fn opt_bspline_holds_at_zero_on_an_equidistant_scene() {
    let f = 130.0;
    let (mut released, _) = make_fisheye_scene_for(sfmtool_fisheye(f, &[0.0; 8]), 8, 140);
    let mut fixed = released.clone();
    // A perturbed start, so both arms have real work to do.
    let perturb = |s: &mut Scene| {
        for (i, q) in s.quats.iter_mut().enumerate() {
            *q = UnitQuaternion::from_scaled_axis(Vector3::new(
                0.01 * jitter(i, 21),
                0.01 * jitter(i, 22),
                0.01 * jitter(i, 23),
            )) * *q;
        }
        for (p, x) in s.points.iter_mut().enumerate() {
            for (c, v) in x.iter_mut().enumerate() {
                *v += 0.05 * jitter(p * 3 + c, 31);
            }
        }
    };
    perturb(&mut released);
    perturb(&mut fixed);
    let out_r = run_bspline(&mut released, false, true, &settings());
    let out_f = run_bspline(&mut fixed, false, false, &settings());
    for (i, c) in ba_bspline(&out_f).iter().enumerate() {
        assert_eq!(c.to_bits(), 0.0f64.to_bits(), "unreleased c{i} moved");
    }
    let held = worst_map_err_px(f, &ba_bspline(&out_r), &[0.0; 8], 0.05, 1.85);
    assert!(
        held < 0.1,
        "the released spline walked off zero on an equidistant scene by \
         {held} px ({:?})",
        ba_bspline(&out_r)
    );
    // …and the reconstruction is the same one, not a spline-for-geometry
    // trade that happens to end near zero.
    for (i, (a, b)) in released.quats.iter().zip(fixed.quats.iter()).enumerate() {
        assert!(a.angle_to(b) < 1e-4, "image {i} rotation split");
    }
    for (p, (a, b)) in released.points.iter().zip(fixed.points.iter()).enumerate() {
        let d = (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>().sqrt();
        assert!(d < 1e-3, "point {p} split {d}");
    }
}

/// Every other model degrades: `opt_bspline` is the spline model's release
/// alone, and the core never takes a half-modeled step (the binding rejects
/// these loudly before they get here) — nor does it release a spline too
/// short to define the spline.
#[test]
fn opt_bspline_is_gated_on_the_sfmtool_fisheye_model() {
    let f = 130.0;
    // SIMPLE_FISHEYE has no spline at all: the release is dropped, and
    // the solve is bit for bit the one without it.
    let (mut released, _) = make_fisheye_scene_for(equidistant_native(f), 6, 90);
    let mut plain = released.clone();
    let out_r = run_bspline(&mut released, true, true, &settings());
    let out_p = run_bspline(&mut plain, true, false, &settings());
    assert!(ba_bspline(&out_r).is_empty());
    assert_bitwise_equal(&released, &out_r, &plain, &out_p);
    // SIMPLE_RADIAL_FISHEYE carries a k1, not a spline: same degrade.
    let (mut srf_r, _) = make_fisheye_scene_for(radial_fisheye(f, 0.02), 6, 90);
    let mut srf_p = srf_r.clone();
    let out_r = run_bspline(&mut srf_r, true, true, &settings());
    let out_p = run_bspline(&mut srf_p, true, false, &settings());
    assert!(ba_bspline(&out_r).is_empty());
    assert_bitwise_equal(&srf_r, &out_r, &srf_p, &out_p);
    // The converse: SFMTOOL_FISHEYE carries no k1, so `opt_k1` degrades on
    // it the same way (the two releases are naturally exclusive).
    let (mut k1_r, _) = make_fisheye_scene_for(sfmtool_fisheye(f, &PLANTED_BSPLINE), 6, 90);
    let mut k1_p = k1_r.clone();
    let out_r = run_k1(&mut k1_r, true, true, &settings());
    let out_p = run_k1(&mut k1_p, true, false, &settings());
    assert_eq!(ba_k1(&out_r).to_bits(), 0.0f64.to_bits());
    assert_bitwise_equal(&k1_r, &out_r, &k1_p, &out_p);
    // A coefficient vector too short to define the spline (the identity map)
    // carries nothing to release: same silent degrade, and the input comes back.
    let (mut empty_r, _) = make_fisheye_scene_for(sfmtool_fisheye(f, &[]), 6, 90);
    let mut empty_p = empty_r.clone();
    let out_r = run_bspline(&mut empty_r, true, true, &settings());
    let out_p = run_bspline(&mut empty_p, true, false, &settings());
    assert!(ba_bspline(&out_r).is_empty());
    assert_bitwise_equal(&empty_r, &out_r, &empty_p, &out_p);
}

/// The step guard: `θ_d = θ + δ(θ)` must stay strictly increasing over the
/// spline's whole domain **and** its linear tail, or the projection folds — two
/// incidence angles onto one pixel radius, and `pixel_to_ray`'s Newton solve
/// losing its bracket.
#[test]
fn bspline_step_guard_rejects_a_folded_spline() {
    // The identity and the (gently flattening) planted spline pass.
    assert!(bspline_step_admissible(&[0.0; 8], THETA_MAX));
    assert!(bspline_step_admissible(&PLANTED_BSPLINE, THETA_MAX));
    // A steep drop mid-domain folds the map: with interior knot spans of
    // 2/7, a −0.4 step between adjacent coefficients puts δ' ≈ −1.4 < −1.
    let folded = [0.0, 0.0, 0.0, -0.4, -0.8, -0.8, -0.8, -0.8];
    assert!(!bspline_step_admissible(&folded, THETA_MAX));
    // A fold in the outermost span is rejected too: the guard covers the
    // whole domain, not just where this round's data happens to sit, because
    // the accepted spline is persisted into the camera and its Newton
    // inverse needs the global bracket. It also drags the tail's slope
    // `1 + δ'(θ_max)` negative, which would fold the extrapolation as well.
    let rim_folded = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5];
    assert!(!bspline_step_admissible(&rim_folded, THETA_MAX));
    assert!(
        1.0 + bspline_delta_deriv(&rim_folded, THETA_MAX, THETA_MAX).1 <= 0.0,
        "rim fixture no longer folds the tail"
    );
    // Non-finite steps never pass.
    let mut bad = PLANTED_BSPLINE;
    bad[3] = f64::NAN;
    assert!(!bspline_step_admissible(&bad, THETA_MAX));
    bad[3] = f64::NEG_INFINITY;
    assert!(!bspline_step_admissible(&bad, THETA_MAX));
}

/// End to end, a released solve never lands on a folded spline.
#[test]
fn released_bspline_stays_admissible() {
    let f = 130.0;
    let (mut s, _) = make_fisheye_scene_for(sfmtool_fisheye(f, &PLANTED_BSPLINE), 8, 140);
    s.cam = sfmtool_fisheye(f, &[0.0; 8]);
    let out = run_bspline(&mut s, true, true, &settings());
    assert!(
        bspline_is_monotone(&ba_bspline(&out), THETA_MAX, THETA_MAX),
        "the solve returned a folded spline: {:?} at f = {}",
        ba_bspline(&out),
        ba_focal(&out)
    );
}

/// How far each coefficient `i ≥ first` of `c` is from the straight line
/// through `c[first − 2]` and `c[first − 1]`: the largest second difference
/// `|c_{i−2} − 2c_{i−1} + cᵢ|` from `first` on, which is zero when the
/// coefficients from `first − 2` on are linear in their index.
fn off_linear_continuation(c: &[f64], first: usize) -> f64 {
    (first..c.len())
        .map(|i| (c[i - 2] - 2.0 * c[i - 1] + c[i]).abs())
        .fold(0.0, f64::max)
}

/// Coefficients whose basis spans no surviving observation reaches have
/// exactly-zero data columns, and with the trend regularization off the
/// spline penalty alone places them: past the outermost supported coefficient
/// they continue the supported ones in a straight line, whatever they started
/// at. With the trend on (the default) they follow the trend instead, and the
/// supported coefficients still recover the map over the field and the
/// sentinels are still left.
#[test]
fn unsupported_bspline_tail_continues_the_supported_coefficients() {
    let f = 130.0;
    // Sentinels in the outermost two coefficients. Coefficient `i`'s basis
    // span starts at θ = 2(i − 1)/7, so `c5`, `c6` and `c7` are invisible
    // below θ = 8/7 ≈ 1.14.
    let sentinels = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.017, -0.008];
    // A capture through the planted spline imaged only out to θ ≈ 1 rad
    // (≈ 57°): short of the support of the last three coefficients.
    let (full, _) = make_fisheye_scene_for(sfmtool_fisheye(f, &PLANTED_BSPLINE), 8, 140);
    let mut s = Scene {
        cam: sfmtool_fisheye(f, &sentinels),
        quats: full.quats.clone(),
        trans: full.trans.clone(),
        points: full.points.clone(),
        uv: Vec::new(),
        obs_img: Vec::new(),
        obs_pt: Vec::new(),
    };
    for k in 0..full.uv.len() {
        let r = (full.uv[k][0] - 240.0).hypot(full.uv[k][1] - 240.0);
        if r <= f * 1.0 {
            s.uv.push(full.uv[k]);
            s.obs_img.push(full.obs_img[k]);
            s.obs_pt.push(full.obs_pt[k]);
        }
    }
    assert!(s.uv.len() >= 100, "narrow scene too small: {}", s.uv.len());
    let start = s.clone();
    let out = run_bspline_trend(&mut s, false, true, &settings(), None);
    // The solve is not degenerate…
    let finite = out.residual_norms.iter().filter(|r| r.is_finite()).count();
    assert!(
        finite >= 100,
        "solve degenerated: {finite} finite residuals"
    );
    // …the supported coefficients recover the planted map over the field…
    let c = ba_bspline(&out);
    let inner_err = worst_map_err_px(f, &c, &PLANTED_BSPLINE, 0.05, 1.0);
    assert!(
        inner_err < 0.2,
        "supported coefficients drifted by {inner_err} px: {c:?}"
    );
    // …and the unsupported outer ones continue `c3` and `c4` in a straight
    // line, leaving the sentinels.
    let off = off_linear_continuation(&c, 5);
    assert!(off < 1e-6, "tail off the continuation by {off}: {c:?}");
    assert!((c[6] - sentinels[6]).abs() > 0.01, "{c:?}");
    let mut s = start;
    let out = run_bspline(&mut s, false, true, &settings());
    let c = ba_bspline(&out);
    let inner_err = worst_map_err_px(f, &c, &PLANTED_BSPLINE, 0.05, 1.0);
    assert!(
        inner_err < 0.2,
        "trend on: drifted by {inner_err} px: {c:?}"
    );
    assert!((c[6] - sentinels[6]).abs() > 0.01, "trend on: {c:?}");
}

/// The released spline's second-difference penalty is exactly quadratic, so its
/// contribution to the gradient (`Jᵀr` for a cost of `Σ r²`) is half the
/// central difference of its cost in each coefficient, and its contribution to
/// the curvature is half the second difference, to rounding. Nothing outside
/// the spline block is touched.
#[test]
fn spline_penalty_matches_differences_of_its_cost() {
    let n = PLANTED_BSPLINE.len();
    let slot = 5;
    let d = slot + n + 3;
    // Every interior coefficient has its row; none reaches the gauge pair.
    let p = SplinePenalty::for_round(0, slot, n, 130.0, 400).unwrap();
    assert_eq!(p.rows(), 1..n - 1);
    assert_eq!(p.scale, smoothing_weight(800, n) * 130.0 * 130.0);
    let c = PLANTED_BSPLINE;
    let mut h = DMatrix::<f64>::zeros(d, d);
    let mut g = DVector::<f64>::zeros(d);
    p.accumulate(&c, &mut h, &mut g);
    let step = 1e-3;
    let at = |di: Option<(usize, f64)>, dj: Option<(usize, f64)>| {
        let mut cc = c;
        for (i, v) in di.into_iter().chain(dj) {
            cc[i] += v;
        }
        p.cost(&cc)
    };
    let tol = 1e-9 * p.scale;
    for i in 0..n {
        let fd_g = (at(Some((i, step)), None) - at(Some((i, -step)), None)) / (4.0 * step);
        assert!(
            (g[slot + i] - fd_g).abs() < tol,
            "gradient of c{i}: {} vs {fd_g}",
            g[slot + i]
        );
        for j in 0..n {
            let fd_h = (at(Some((i, step)), Some((j, step)))
                - at(Some((i, step)), Some((j, -step)))
                - at(Some((i, -step)), Some((j, step)))
                + at(Some((i, -step)), Some((j, -step))))
                / (8.0 * step * step);
            assert!(
                (h[(slot + i, slot + j)] - fd_h).abs() < 1e-6 * p.scale,
                "curvature of (c{i}, c{j}): {} vs {fd_h}",
                h[(slot + i, slot + j)]
            );
        }
    }
    // The end coefficients are each in one row.
    assert_eq!(h[(slot, slot)], p.scale);
    assert_eq!(h[(slot + n - 1, slot + n - 1)], p.scale);
    for k in (0..slot).chain(slot + n..d) {
        assert_eq!(g[k], 0.0);
        assert!(h.row(k).iter().all(|&v| v == 0.0));
    }
    // A zero spline has zero penalty and zero penalty gradient.
    let mut g0 = DVector::<f64>::zeros(d);
    let mut h0 = DMatrix::<f64>::zeros(d, d);
    p.accumulate(&[0.0; 8], &mut h0, &mut g0);
    assert_eq!(p.cost(&[0.0; 8]), 0.0);
    assert!(g0.iter().all(|&v| v == 0.0));
    // A spline with no interior coefficient takes no penalty.
    assert!(SplinePenalty::for_round(0, slot, 2, 130.0, 400).is_none());
    assert_eq!(
        SplinePenalty::for_round(0, slot, 3, 130.0, 400)
            .unwrap()
            .rows(),
        1..2
    );
}

/// A released spline moves in a linearization where at least two of its
/// coefficients have data support, and is held where fewer do.
#[test]
fn a_spline_moves_only_with_two_supported_coefficients() {
    assert!(!spline_anchored(&[]));
    assert!(!spline_anchored(&[0.0; 6]));
    assert!(!spline_anchored(&[0.0, 0.0, 0.0, 0.0, 0.0, 3.0]));
    assert!(spline_anchored(&[0.0, 0.0, 0.0, 0.0, 1e-12, 3.0]));
    assert!(spline_anchored(&[2.0, 5.0, 0.0, 0.0, 0.0, 0.0]));
}

/// The fisheye far-field scene: a near-axis finite cloud in front of an arc of
/// cameras, and 60 directions spread out to θ = 105°, imaged noise-free
/// through [`PLANTED_BSPLINE`] at `f = 130`; the camera starts with a zero
/// spline. Returns the scene, its direction mask and the finite point count.
fn fisheye_direction_scene() -> (Scene, Vec<bool>, usize) {
    let f = 130.0;
    let cam_true = sfmtool_fisheye(f, &PLANTED_BSPLINE);

    // A near-axis finite cloud in front of an arc of cameras: enough to
    // satisfy the finite-survivor floor, far too little periphery to fit the
    // spline from.
    let n_img = 8;
    let mut quats = Vec::new();
    let mut trans = Vec::new();
    for i in 0..n_img {
        let ang = 0.12 * (i as f64 - (n_img as f64 - 1.0) / 2.0);
        let center = Vector3::new(ang.sin(), 0.2 * jitter(i, 11), ang.cos() + 6.0);
        let r = UnitQuaternion::face_towards(&center, &Vector3::y()).inverse();
        quats.push(r);
        trans.push(-(r * center));
    }
    let mut points: Vec<[f64; 3]> = Vec::new();
    for p in 0..40 {
        points.push([0.6 * jitter(p, 5), 0.6 * jitter(p, 6), 0.4 * jitter(p, 7)]);
    }
    let n_finite = points.len();
    // Far-field directions spread over the whole 210° field, out to θ = 105°.
    let mut dir_ids = Vec::new();
    for j in 0..60 {
        let theta = (25.0 + 80.0 * (j as f64) / 59.0f64).to_radians();
        let phi = 2.399_963 * j as f64;
        let d = Vector3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            -theta.cos(),
        );
        dir_ids.push(points.len());
        points.push([d.x, d.y, d.z]);
    }
    let mut uv = Vec::new();
    let mut obs_img = Vec::new();
    let mut obs_pt = Vec::new();
    for (p, x) in points.iter().enumerate() {
        let is_dir = p >= n_finite;
        for i in 0..n_img {
            let xv = Vector3::new(x[0], x[1], x[2]);
            let c = if is_dir {
                quats[i] * xv
            } else {
                quats[i] * xv + trans[i]
            };
            let Some((u, v)) = cam_true.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if (u - 240.0).hypot(v - 240.0) > f * 105.0_f64.to_radians() {
                continue;
            }
            uv.push([u, v]);
            obs_img.push(i as u32);
            obs_pt.push(p as u32);
        }
    }
    let scene = Scene {
        cam: sfmtool_fisheye(f, &[0.0; 8]),
        quats,
        trans,
        points,
        uv,
        obs_img,
        obs_pt,
    };
    let mask = dir_mask(&scene, &dir_ids);
    (scene, mask, n_finite)
}

/// Direction rows carry the spline release. A point at infinity projects
/// through the very same map, so `∂/∂cᵢ` applies to it unchanged — and where
/// the finite cloud sits near the axis (no basis signal), the far field is the
/// only thing that can recover the spline. The noise-free recovery and its
/// control run with the trend regularization off, whose pull would move the
/// exact, thinly reached outer coefficients. With 0.1 px of noise both
/// settings keep the map within 3 px over the directions' field: measured 0.90
/// to 1.31 px off and 1.49 to 2.03 px on, where the zero spline is 6.56 px
/// off. At 0.3 px a trend-off draw comes within 0.2 px of the zero spline, so
/// this scene's noise is a third of the planted scenes'.
#[test]
fn directions_participate_in_the_bspline_release() {
    let f = 130.0;
    let (scene, mask, n_finite) = fisheye_direction_scene();

    // With the directions in the solve, the release recovers the composite map.
    let mut with_dirs = scene.clone();
    let out = run_bspline_masked_trend(&mut with_dirs, &mask, false, true, &staged(), None);
    let err = worst_map_err_px(f, &ba_bspline(&out), &PLANTED_BSPLINE, 0.5, 1.7);
    assert!(
        err < 1.0,
        "composite map off by {err} px from the direction rows ({:?})",
        ba_bspline(&out)
    );

    // The control: drop every direction observation and the near-axis finite
    // cloud alone cannot see the spline.
    let mut finite_only = scene.clone();
    let keep: Vec<usize> = (0..finite_only.obs_pt.len())
        .filter(|&k| (finite_only.obs_pt[k] as usize) < n_finite)
        .collect();
    finite_only.uv = keep.iter().map(|&k| finite_only.uv[k]).collect();
    finite_only.obs_img = keep.iter().map(|&k| finite_only.obs_img[k]).collect();
    finite_only.obs_pt = keep.iter().map(|&k| finite_only.obs_pt[k]).collect();
    let out_finite = run_bspline_trend(&mut finite_only, false, true, &staged(), None);
    let err_finite = worst_map_err_px(f, &ba_bspline(&out_finite), &PLANTED_BSPLINE, 0.5, 1.7);
    assert!(
        err_finite > 3.0 * err,
        "the near-axis control recovered the spline too well ({err_finite} \
         vs {err} px) - the test no longer isolates the direction rows"
    );
    assert_noisy_recovery(
        || {
            let (s, mask, _) = fisheye_direction_scene();
            (s, Some(mask))
        },
        RECOVERY_NOISE_PX / 3.0,
        false,
        3.0,
        |out| fisheye_map_px(f, &ba_bspline(out), f, &PLANTED_BSPLINE, 0.5, 1.7),
    );
}

// ── The spline release on SFMTOOL_PINHOLE ───────────────────────────────────

/// Spline-domain end used by the pinhole spline-release scenes: just beyond the
/// image circle the scene generator keeps, so the outermost observations sit
/// inside the basis.
const RHO_MAX: f64 = 0.85;

/// Largest normalized image-plane radius the pinhole scenes admit — a
/// circular acceptance, so every azimuth reaches the same `ρ` and no
/// coefficient's support is corner-only.
const RHO_LIMIT: f64 = 0.82;

/// A gently expanding 6-coefficient spline: monotone on `[0, RHO_MAX]`, ~12 px
/// of rim correction at `f = 250`.
const PLANTED_PINHOLE_BSPLINE: [f64; 6] = [0.002, 0.007, 0.014, 0.024, 0.036, 0.05];

fn sfmtool_pinhole(f: f64, bspline: &[f64]) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SfmtoolPinhole {
            focal_length: f,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            bspline_rho_max: RHO_MAX,
            bspline: bspline.to_vec(),
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

fn simple_pinhole_at(f: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: f,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

/// A perspective scene wide enough that every spline coefficient has
/// observation support: cameras on a shallow arc inside a shell of points,
/// keeping observations inside the circular field `ρ ≤ RHO_LIMIT`. Returns the
/// scene and the number of observations past `ρ = 0.4`, where the spline is
/// the only thing that can explain the residual.
fn make_pinhole_scene_for(cam: CameraIntrinsics, n_img: usize, n_pt: usize) -> (Scene, usize) {
    let f = cam.focal_lengths().0;
    let mut quats = Vec::new();
    let mut trans = Vec::new();
    for i in 0..n_img {
        let ang = 0.25 * (i as f64 - (n_img as f64 - 1.0) / 2.0);
        let center = Vector3::new(1.2 * ang.sin(), 0.3 * jitter(i, 11), 1.2 * ang.cos());
        let r = UnitQuaternion::face_towards(&center, &Vector3::y()).inverse();
        quats.push(r);
        trans.push(-(r * center));
    }
    let mut points = Vec::new();
    for p in 0..n_pt {
        let theta = std::f64::consts::PI * (0.15 + 0.7 * (p as f64) / (n_pt as f64 - 1.0));
        let phi = 2.399_963 * p as f64;
        let rad = 6.0 + 1.5 * jitter(p, 3);
        points.push([
            rad * theta.sin() * phi.cos(),
            rad * theta.cos(),
            rad * theta.sin() * phi.sin(),
        ]);
    }
    let mut per_pt: Vec<Vec<(u32, [f64; 2], bool)>> = vec![Vec::new(); points.len()];
    for (p, x) in points.iter().enumerate() {
        for i in 0..n_img {
            let c = quats[i] * Vector3::new(x[0], x[1], x[2]) + trans[i];
            let Some((u, v)) = cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            let r = (u - 240.0).hypot(v - 240.0);
            if r > f * RHO_LIMIT {
                continue;
            }
            per_pt[p].push((i as u32, [u, v], r > f * 0.4));
        }
    }
    let mut kept_points = Vec::new();
    let mut uv = Vec::new();
    let mut obs_img = Vec::new();
    let mut obs_pt = Vec::new();
    let mut n_wide = 0usize;
    for (p, obs) in per_pt.iter().enumerate() {
        if obs.len() < 2 {
            continue;
        }
        let cp = kept_points.len() as u32;
        kept_points.push(points[p]);
        for &(i, px, wide) in obs {
            n_wide += wide as usize;
            uv.push(px);
            obs_img.push(i);
            obs_pt.push(cp);
        }
    }
    (
        Scene {
            cam,
            quats,
            trans,
            points: kept_points,
            uv,
            obs_img,
            obs_pt,
        },
        n_wide,
    )
}

/// The pinhole counterpart of [`fisheye_map_px`]: `f·(ρ + δ(ρ))` over
/// `ρ ∈ [lo, hi]`.
fn pinhole_map_px(f_a: f64, a: &[f64], f_b: f64, b: &[f64], lo: f64, hi: f64) -> f64 {
    (0..=200)
        .map(|s| {
            let rho = lo + (hi - lo) * s as f64 / 200.0;
            (f_a * (rho + bspline_delta(a, RHO_MAX, rho))
                - f_b * (rho + bspline_delta(b, RHO_MAX, rho)))
            .abs()
        })
        .fold(0.0f64, f64::max)
}

/// [`pinhole_map_px`] free of the pinhole's focal–depth trade: the smallest,
/// over a rescaling `s` of the truth's radial coordinate within ±15%, of the
/// largest `|r_a(ρ) − r_b(s·ρ)|` over `ρ ∈ [lo, hi]`, with
/// `r = f·(ρ + δ(ρ))`. A scene whose depth along the axis trades against the
/// focal images the same pixels through `r_b(s·ρ)` for some `s`, so this is
/// the error the pixels can see.
fn pinhole_map_px_scale_free(f_a: f64, a: &[f64], f_b: f64, b: &[f64], lo: f64, hi: f64) -> f64 {
    let r = |f: f64, c: &[f64], rho: f64| f * (rho + bspline_delta(c, RHO_MAX, rho));
    let worst = |scale: f64| {
        (0..=100)
            .map(|k| {
                let rho = lo + (hi - lo) * k as f64 / 100.0;
                (r(f_a, a, rho) - r(f_b, b, scale * rho)).abs()
            })
            .fold(0.0f64, f64::max)
    };
    (0..=3000)
        .map(|k| worst(0.85 + 0.3 * k as f64 / 3000.0))
        .fold(f64::INFINITY, f64::min)
}

/// The largest departure, in pixels over `[lo, hi]`, of one radial map from
/// another once the best-fitting linear term `k·x` is taken out of their
/// difference: the shape of the map, which neither a focal nor the focal's
/// trade with the scene's depth changes. `r_a` and `r_b` read the two maps at
/// a radial coordinate `x`.
fn map_shape_px(r_a: impl Fn(f64) -> f64, r_b: impl Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
    let xs: Vec<f64> = (0..=200)
        .map(|k| lo + (hi - lo) * k as f64 / 200.0)
        .collect();
    let d: Vec<f64> = xs.iter().map(|&x| r_a(x) - r_b(x)).collect();
    let k =
        xs.iter().zip(&d).map(|(x, d)| x * d).sum::<f64>() / xs.iter().map(|x| x * x).sum::<f64>();
    xs.iter()
        .zip(&d)
        .map(|(x, d)| (d - k * x).abs())
        .fold(0.0f64, f64::max)
}

/// [`map_shape_px`] of two `SFMTOOL_PINHOLE` maps `f·(ρ + δ(ρ))`.
fn pinhole_shape_px(f_a: f64, a: &[f64], f_b: f64, b: &[f64], lo: f64, hi: f64) -> f64 {
    map_shape_px(
        |x| f_a * (x + bspline_delta(a, RHO_MAX, x)),
        |x| f_b * (x + bspline_delta(b, RHO_MAX, x)),
        lo,
        hi,
    )
}

/// [`map_shape_px`] of two `SFMTOOL_FISHEYE` maps `f·(θ + δ(θ))`.
fn fisheye_shape_px(f_a: f64, a: &[f64], f_b: f64, b: &[f64], lo: f64, hi: f64) -> f64 {
    map_shape_px(
        |x| f_a * (x + bspline_delta(a, THETA_MAX, x)),
        |x| f_b * (x + bspline_delta(b, THETA_MAX, x)),
        lo,
        hi,
    )
}

/// The composite-map metric on the pinhole's radial coordinate: the largest
/// `f·|δ_a(ρ) − δ_b(ρ)|` in pixels over `[lo, hi]`.
fn pinhole_map_err_px(f: f64, a: &[f64], b: &[f64], lo: f64, hi: f64) -> f64 {
    (0..=200)
        .map(|s| {
            let rho = lo + (hi - lo) * s as f64 / 200.0;
            f * (bspline_delta(a, RHO_MAX, rho) - bspline_delta(b, RHO_MAX, rho)).abs()
        })
        .fold(0.0f64, f64::max)
}

/// `∂(u, v)/∂cᵢ` for the pinhole model as the kernel computes it, against a
/// central difference of the projection in each coefficient.
///
/// The columns are `f·Bᵢ(ρ)·û` because every coefficient enters as
/// `ρ_d = ρ + Σ cᵢ·Bᵢ(ρ)` with `ρ = ρ_xy/rz` read off the ray, never off a
/// pixel radius — the projection is exactly LINEAR in each coefficient, so a
/// central difference must reproduce the column to rounding.
#[test]
fn pinhole_bspline_columns_match_a_central_difference() {
    let f = 250.0;
    let h = 1e-3;
    let n = PLANTED_PINHOLE_BSPLINE.len();
    let mut worst: f64 = 0.0;
    let mut n_past_seam = 0usize;
    for ti in 0..17 {
        let rho = 0.02 + 0.07 * ti as f64; // out to ρ = 1.14, past ρ_max
        for ai in 0..5 {
            let az = 2.0 * std::f64::consts::PI * ai as f64 / 5.0;
            for &scale in &[0.35_f64, 1.0, 7.5] {
                // Optical-frame direction at (ρ, az) → canonical via
                // S = diag(1, −1, −1).
                let theta = rho.atan();
                let opt = Vector3::new(theta.sin() * az.cos(), theta.sin() * az.sin(), theta.cos());
                let r = [scale * opt.x, -scale * opt.y, -scale * opt.z];
                if rho > RHO_MAX {
                    n_past_seam += 1;
                }
                let (first, cols) = bspline_columns(
                    f,
                    n,
                    RHO_MAX,
                    SplineRadial::ImagePlaneRadius,
                    Vector3::new(r[0], r[1], r[2]),
                );
                let mut full = vec![[0.0f64; 2]; n];
                for (j, col) in cols.iter().enumerate() {
                    let fi = first + j;
                    if fi >= 2 {
                        full[fi - 2] = *col;
                    }
                }
                let denom = full
                    .iter()
                    .flatten()
                    .fold(0.0f64, |m, c| m.max(c.abs()))
                    .max(1e-3);
                for (i, col) in full.iter().enumerate() {
                    let mut cp = PLANTED_PINHOLE_BSPLINE;
                    cp[i] += h;
                    let mut cm = PLANTED_PINHOLE_BSPLINE;
                    cm[i] -= h;
                    let (up, vp) = sfmtool_pinhole(f, &cp).ray_to_pixel(r).unwrap();
                    let (um, vm) = sfmtool_pinhole(f, &cm).ray_to_pixel(r).unwrap();
                    let (fd_u, fd_v) = ((up - um) / (2.0 * h), (vp - vm) / (2.0 * h));
                    worst = worst
                        .max((col[0] - fd_u).abs() / denom)
                        .max((col[1] - fd_v).abs() / denom);
                }
            }
        }
    }
    assert!(n_past_seam >= 45, "linear tail thin: {n_past_seam}");
    assert!(
        worst < 1e-9,
        "analytic spline columns vs central difference: worst relative error {worst}"
    );
}

/// A scene shot through an expanding lens, handed to the solver with a zero
/// spline: the release recovers the planted coefficients — composite-map-wise
/// above all — and the fit comes back sub-pixel. The exact recovery runs with
/// the trend regularization off, since the noise-free outer coefficients'
/// data are exact. With 0.3 px of noise both settings keep the map's shape
/// (the map less its best-fitting linear term, which the focal–depth trade
/// moves) within 1.0 px over the field: measured 0.25 to 0.49 px off and 0.36
/// to 0.58 px on, the trend's cost here, where the zero spline is 3.03 px
/// off.
#[test]
fn opt_bspline_recovers_a_planted_pinhole_spline() {
    let f = 250.0;
    let (mut s, n_wide) =
        make_pinhole_scene_for(sfmtool_pinhole(f, &PLANTED_PINHOLE_BSPLINE), 10, 500);
    assert!(n_wide >= 100, "scene is not wide enough: {n_wide}");
    s.cam = sfmtool_pinhole(f, &[0.0; 6]);
    let out = run_bspline_trend(&mut s, false, true, &settings(), None);
    assert_eq!(
        ba_focal(&out).to_bits(),
        f.to_bits(),
        "the focal was not fixed"
    );
    let map_err = pinhole_map_err_px(f, &ba_bspline(&out), &PLANTED_PINHOLE_BSPLINE, 0.05, 0.8);
    assert!(
        map_err < 0.3,
        "recovered composite map off by {map_err} px (spline {:?})",
        ba_bspline(&out)
    );
    for (i, (c, t)) in ba_bspline(&out)
        .iter()
        .zip(&PLANTED_PINHOLE_BSPLINE)
        .enumerate()
    {
        assert!(
            (c - t).abs() < 0.01,
            "coefficient {i}: {c} (want {t}; full spline {:?})",
            ba_bspline(&out)
        );
    }
    let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(
        worst < 0.5,
        "worst reprojection {worst} px after the release"
    );
    assert_noisy_recovery(
        || {
            let (mut s, _) =
                make_pinhole_scene_for(sfmtool_pinhole(f, &PLANTED_PINHOLE_BSPLINE), 10, 500);
            s.cam = sfmtool_pinhole(f, &[0.0; 6]);
            (s, None)
        },
        RECOVERY_NOISE_PX,
        false,
        1.0,
        |out| pinhole_shape_px(f, &ba_bspline(out), f, &PLANTED_PINHOLE_BSPLINE, 0.05, 0.8),
    );
}

/// The staged release the callers actually run: focal and spline together,
/// from a focal several percent off and no spline. The exact recovery of the
/// focal runs with the trend regularization off: noise-free data pin down the
/// nearly unobservable trade of the focal, the scene's depth and the spline,
/// and the trend moves it (to 263 against 250). With 0.1 px of noise both
/// settings keep the map's shape (the map less its best-fitting linear term,
/// which neither the focal nor its trade with the depth changes) within
/// 2.5 px: measured 0.12 to 0.92 px off and 1.26 to 2.06 px on, where a
/// release that holds the spline at zero and moves only the focal is 3.03 px
/// off. The trend recovers only part of this scene's spline (its focal ends at
/// 242.9 to 263.0), which leaves the bound 0.44 px over the worst draw and
/// 0.53 px under the zero spline; at 0.3 px the trend-on release comes within
/// 0.2 px of the zero spline's shape error, and no bound separates them.
#[test]
fn opt_f_and_opt_bspline_recover_together_on_a_pinhole() {
    let f_true = 250.0;
    let (mut s, _) =
        make_pinhole_scene_for(sfmtool_pinhole(f_true, &PLANTED_PINHOLE_BSPLINE), 10, 500);
    let f_start = 238.0;
    s.cam = sfmtool_pinhole(f_start, &[0.0; 6]);
    // The focal trades against the scene scale: move the structure with it.
    for x in s.points.iter_mut() {
        for v in x.iter_mut() {
            *v *= f_start / f_true;
        }
    }
    for t in s.trans.iter_mut() {
        *t *= f_start / f_true;
    }
    let out = run_bspline_trend(&mut s, true, true, &settings(), None);
    let f_err = (ba_focal(&out) - f_true).abs() / f_true;
    let map_err = pinhole_map_err_px(
        f_true,
        &ba_bspline(&out),
        &PLANTED_PINHOLE_BSPLINE,
        0.05,
        0.8,
    );
    assert!(
        f_err < 0.01 && map_err < 0.5,
        "co-released f = {} (want {f_true}), composite map off by {map_err} px ({:?})",
        ba_focal(&out),
        ba_bspline(&out)
    );
    let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(worst < 0.5, "worst reprojection {worst} px");
    assert_noisy_recovery(
        || {
            let (mut s, _) =
                make_pinhole_scene_for(sfmtool_pinhole(f_true, &PLANTED_PINHOLE_BSPLINE), 10, 500);
            s.cam = sfmtool_pinhole(f_start, &[0.0; 6]);
            scale_structure(&mut s, f_start / f_true);
            (s, None)
        },
        RECOVERY_NOISE_PX / 3.0,
        true,
        2.5,
        |out| {
            pinhole_shape_px(
                ba_focal(out),
                &ba_bspline(out),
                f_true,
                &PLANTED_PINHOLE_BSPLINE,
                0.05,
                0.8,
            )
        },
    );
}

/// The fixed point that matters for the promotion
/// SIMPLE_PINHOLE → SFMTOOL_PINHOLE(zero spline): on a scene that really is a
/// pinhole, releasing the spline leaves it at zero and leaves the geometry
/// where it was.
#[test]
fn opt_bspline_holds_at_zero_on_a_pinhole_scene() {
    let f = 250.0;
    let (mut released, _) = make_pinhole_scene_for(sfmtool_pinhole(f, &[0.0; 6]), 10, 500);
    let mut fixed = released.clone();
    // A perturbed start, so both arms have real work to do.
    let perturb = |s: &mut Scene| {
        for (i, q) in s.quats.iter_mut().enumerate() {
            *q = UnitQuaternion::from_scaled_axis(Vector3::new(
                0.01 * jitter(i, 21),
                0.01 * jitter(i, 22),
                0.01 * jitter(i, 23),
            )) * *q;
        }
        for (p, x) in s.points.iter_mut().enumerate() {
            for (c, v) in x.iter_mut().enumerate() {
                *v += 0.05 * jitter(p * 3 + c, 31);
            }
        }
    };
    perturb(&mut released);
    perturb(&mut fixed);
    let out_r = run_bspline(&mut released, false, true, &settings());
    let out_f = run_bspline(&mut fixed, false, false, &settings());
    for (i, c) in ba_bspline(&out_f).iter().enumerate() {
        assert_eq!(c.to_bits(), 0.0f64.to_bits(), "unreleased c{i} moved");
    }
    let held = pinhole_map_err_px(f, &ba_bspline(&out_r), &[0.0; 6], 0.05, 0.8);
    assert!(
        held < 0.1,
        "the released spline walked off zero on a pinhole scene by {held} px ({:?})",
        ba_bspline(&out_r)
    );
    // …and the reconstruction is the same one, not a spline-for-geometry
    // trade that happens to end near zero.
    for (i, (a, b)) in released.quats.iter().zip(fixed.quats.iter()).enumerate() {
        assert!(a.angle_to(b) < 1e-4, "image {i} rotation split");
    }
    for (p, (a, b)) in released.points.iter().zip(fixed.points.iter()).enumerate() {
        let d = (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>().sqrt();
        assert!(d < 1e-3, "point {p} split {d}");
    }
}

/// The focal release admits the model: its dimensionless spline rides on the
/// ray's own `ρ`, so `∂(u, v)/∂f = (u − cx)/f` stays exact and a wrong focal
/// is recovered with the spline fixed.
#[test]
fn opt_f_is_admitted_on_the_spline_pinhole() {
    let f_true = 250.0;
    let (mut s, _) =
        make_pinhole_scene_for(sfmtool_pinhole(f_true, &PLANTED_PINHOLE_BSPLINE), 10, 500);
    let f_start = 232.0;
    s.cam = sfmtool_pinhole(f_start, &PLANTED_PINHOLE_BSPLINE);
    for x in s.points.iter_mut() {
        for v in x.iter_mut() {
            *v *= f_start / f_true;
        }
    }
    for t in s.trans.iter_mut() {
        *t *= f_start / f_true;
    }
    let out = run_bspline(&mut s, true, false, &settings());
    let err = (ba_focal(&out) - f_true).abs() / f_true;
    assert!(
        err < 0.005,
        "released focal {} (want {f_true})",
        ba_focal(&out)
    );
    // The spline came back untouched: `opt_bspline` was not requested.
    for (i, (c, t)) in ba_bspline(&out)
        .iter()
        .zip(&PLANTED_PINHOLE_BSPLINE)
        .enumerate()
    {
        assert_eq!(c.to_bits(), t.to_bits(), "unreleased c{i} moved");
    }
}

/// The gates on the pinhole model: `opt_k1` has nothing to move on it, a
/// spline too short to define carries nothing to release, and SIMPLE_PINHOLE
/// has no spline at all. All three degrade to the solve without the release, bit
/// for bit.
#[test]
fn the_releases_are_gated_on_the_spline_pinhole_too() {
    let f = 250.0;
    let (mut k1_r, _) =
        make_pinhole_scene_for(sfmtool_pinhole(f, &PLANTED_PINHOLE_BSPLINE), 6, 250);
    let mut k1_p = k1_r.clone();
    let out_r = run_k1(&mut k1_r, true, true, &settings());
    let out_p = run_k1(&mut k1_p, true, false, &settings());
    assert_eq!(ba_k1(&out_r).to_bits(), 0.0f64.to_bits());
    assert_bitwise_equal(&k1_r, &out_r, &k1_p, &out_p);

    let (mut empty_r, _) = make_pinhole_scene_for(sfmtool_pinhole(f, &[]), 6, 250);
    let mut empty_p = empty_r.clone();
    let out_r = run_bspline(&mut empty_r, true, true, &settings());
    let out_p = run_bspline(&mut empty_p, true, false, &settings());
    assert!(ba_bspline(&out_r).is_empty());
    assert_bitwise_equal(&empty_r, &out_r, &empty_p, &out_p);

    let (mut plain_r, _) = make_pinhole_scene_for(simple_pinhole_at(f), 6, 250);
    let mut plain_p = plain_r.clone();
    let out_r = run_bspline(&mut plain_r, true, true, &settings());
    let out_p = run_bspline(&mut plain_p, true, false, &settings());
    assert!(ba_bspline(&out_r).is_empty());
    assert_bitwise_equal(&plain_r, &out_r, &plain_p, &out_p);
}

/// The step guard on the pinhole's domain: `ρ_d = ρ + δ(ρ)` must stay strictly
/// increasing over `[0, ρ_max]`, and a released solve never lands on a spline
/// that is not.
#[test]
fn pinhole_bspline_step_guard_rejects_a_folded_spline() {
    assert!(bspline_step_admissible(&[0.0; 6], RHO_MAX));
    assert!(bspline_step_admissible(&PLANTED_PINHOLE_BSPLINE, RHO_MAX));
    // With interior knot spans of 0.17, a −0.2 step between adjacent
    // coefficients puts δ' well below −1.
    let folded = [0.0, 0.0, -0.2, -0.4, -0.6, -0.8];
    assert!(!bspline_step_admissible(&folded, RHO_MAX));
    // A fold in the outermost span is rejected too.
    let rim_folded = [0.0, 0.0, 0.0, 0.0, 0.0, -0.3];
    assert!(!bspline_step_admissible(&rim_folded, RHO_MAX));
    let mut bad = PLANTED_PINHOLE_BSPLINE;
    bad[3] = f64::NAN;
    assert!(!bspline_step_admissible(&bad, RHO_MAX));

    let f = 250.0;
    let (mut s, _) = make_pinhole_scene_for(sfmtool_pinhole(f, &PLANTED_PINHOLE_BSPLINE), 10, 500);
    s.cam = sfmtool_pinhole(f, &[0.0; 6]);
    let out = run_bspline(&mut s, true, true, &settings());
    assert!(
        bspline_is_monotone(&ba_bspline(&out), RHO_MAX, RHO_MAX),
        "the solve returned a folded spline: {:?} at f = {}",
        ba_bspline(&out),
        ba_focal(&out)
    );
}

/// The pinhole's half of the unsupported-tail contract: with the trend
/// regularization off, coefficients whose basis spans no surviving
/// observation reaches continue the supported ones in a straight line,
/// whatever they started at. With the trend on (the default) the supported
/// coefficients still recover the map over the field and the sentinels are
/// still left.
#[test]
fn unsupported_pinhole_bspline_tail_continues_the_supported_coefficients() {
    let f = 250.0;
    // Sentinels in the outermost two coefficients. With 6 coefficients on
    // `[0, 0.85]` the interior knots sit every 0.17, and those two slots'
    // basis support starts at ρ = 0.51 and ρ = 0.68: invisible below 0.51.
    let sentinels = [0.0, 0.0, 0.0, 0.0, 0.017, -0.008];
    // A perspective capture cropped to ρ ≤ 0.45, a knot span short of the
    // nearer sentinel's support.
    const FIELD: f64 = 0.45;
    let (full, _) = make_pinhole_scene_for(sfmtool_pinhole(f, &PLANTED_PINHOLE_BSPLINE), 10, 500);
    let mut s = Scene {
        cam: sfmtool_pinhole(f, &sentinels),
        quats: full.quats.clone(),
        trans: full.trans.clone(),
        points: full.points.clone(),
        uv: Vec::new(),
        obs_img: Vec::new(),
        obs_pt: Vec::new(),
    };
    for k in 0..full.uv.len() {
        let r = (full.uv[k][0] - 240.0).hypot(full.uv[k][1] - 240.0);
        if r <= f * FIELD {
            s.uv.push(full.uv[k]);
            s.obs_img.push(full.obs_img[k]);
            s.obs_pt.push(full.obs_pt[k]);
        }
    }
    assert!(s.uv.len() >= 100, "narrow scene too small: {}", s.uv.len());
    let start = s.clone();
    let out = run_bspline_trend(&mut s, false, true, &settings(), None);
    // The solve is not degenerate…
    let finite = out.residual_norms.iter().filter(|r| r.is_finite()).count();
    assert!(
        finite >= 100,
        "solve degenerated: {finite} finite residuals"
    );
    // …the supported coefficients recover the planted map over the field…
    let c = ba_bspline(&out);
    let inner_err = pinhole_map_err_px(f, &c, &PLANTED_PINHOLE_BSPLINE, 0.02, FIELD);
    assert!(
        inner_err < 0.2,
        "supported coefficients drifted by {inner_err} px: {c:?}"
    );
    // …and the unsupported outer ones continue `c2` and `c3` in a straight
    // line, leaving the sentinels.
    let off = off_linear_continuation(&c, 4);
    assert!(off < 1e-6, "tail off the continuation by {off}: {c:?}");
    assert!((c[4] - sentinels[4]).abs() > 0.01, "{c:?}");
    let mut s = start;
    let out = run_bspline(&mut s, false, true, &settings());
    let c = ba_bspline(&out);
    let inner_err = pinhole_map_err_px(f, &c, &PLANTED_PINHOLE_BSPLINE, 0.02, FIELD);
    assert!(
        inner_err < 0.2,
        "trend on: drifted by {inner_err} px: {c:?}"
    );
    assert!((c[5] - sentinels[5]).abs() > 0.01, "trend on: {c:?}");
}

/// A pinhole scene through `truth` with every observation whose pixel radius
/// is outside `keep(ρ)` dropped, the radius read as `f·ρ`. The truth's
/// distortion moves the band edges in `ρ`, so an edge that must clear a basis
/// span needs a margin for it.
fn pinhole_scene_within(truth: &CameraIntrinsics, keep: impl Fn(f64) -> bool) -> Scene {
    let f = truth.focal_lengths().0;
    let (full, _) = make_pinhole_scene_for(truth.clone(), 10, 500);
    let mut s = Scene {
        cam: truth.clone(),
        quats: full.quats.clone(),
        trans: full.trans.clone(),
        points: full.points.clone(),
        uv: Vec::new(),
        obs_img: Vec::new(),
        obs_pt: Vec::new(),
    };
    for k in 0..full.uv.len() {
        let rho = (full.uv[k][0] - 240.0).hypot(full.uv[k][1] - 240.0) / f;
        if keep(rho) {
            s.uv.push(full.uv[k]);
            s.obs_img.push(full.obs_img[k]);
            s.obs_pt.push(full.obs_pt[k]);
        }
    }
    assert!(s.uv.len() >= 100, "scene too small: {}", s.uv.len());
    s
}

/// With the trend regularization off, an unsupported coefficient between
/// supported ones is placed by the penalty as the smoothest curve through its
/// neighbours: the fourth difference centred on it vanishes, so it is the
/// cubic through the two coefficients on each side. With the trend on (the
/// default) it follows the trend the supported coefficients fit instead, and
/// still leaves its start for the truth: 0.00724 against 0.008, where the
/// cubic gives 0.00792.
#[test]
fn an_unsupported_interior_coefficient_interpolates_its_neighbours() {
    let f = 250.0;
    // 10 coefficients on `[0, 0.85]`, knots every h = 0.85/9. Coefficient
    // `i`'s basis span is `[(i − 1)h, (i + 3)h)`, so a gap over
    // `[3h, 7h)` leaves `c4` alone without support. The band's outer edge has
    // a wider margin because the truth expands the pixel radius by about 2%
    // there, so an observation just inside `c4`'s span images past `7h`; with
    // a margin of 0.01 those observations stayed and gave `c4` support.
    let h = RHO_MAX / 9.0;
    let mut start = [0.0; 10];
    start[4] = 0.03;
    assert!(bspline_is_monotone(&start, RHO_MAX, RHO_MAX));
    // A gently expanding truth, so the interpolation is not just zero.
    let truth: Vec<f64> = (0..10).map(|i| 0.0005 * (i * i) as f64).collect();
    let mut s = pinhole_scene_within(&sfmtool_pinhole(f, &truth), |rho| {
        !(3.0 * h - 0.01..7.0 * h + 0.04).contains(&rho)
    });
    s.cam = sfmtool_pinhole(f, &start);
    let scene = s.clone();
    let out = run_bspline_trend(&mut s, false, true, &staged(), None);
    let c = ba_bspline(&out);
    let cubic = (-c[2] + 4.0 * c[3] + 4.0 * c[5] - c[6]) / 6.0;
    assert!(
        (c[4] - cubic).abs() < 1e-6,
        "c4 {} against {cubic}: {c:?}",
        c[4]
    );
    assert!((c[4] - start[4]).abs() > 0.01, "{c:?}");
    let mut s = scene;
    let on = ba_bspline(&run_bspline(&mut s, false, true, &staged()));
    assert!(
        (on[4] - truth[4]).abs() < 1e-3,
        "trend on: c4 {} (truth {}): {on:?}",
        on[4],
        truth[4]
    );
}

/// With the trend regularization off, a continuation of the supported
/// coefficients that would fold the spline is a step the guard holds: the
/// solve returns a monotone spline short of the straight-line continuation
/// the penalty asks for. With the trend on (the default) the spline comes
/// back monotone too.
#[test]
fn an_unsupported_tail_that_would_fold_is_held() {
    let f = 250.0;
    // The data reach `c0`–`c3` (a field cropped at ρ = 0.45, as in the
    // unsupported-tail test above), whose dip continues in a straight line
    // to a folded spline; the truth bends back to zero past the data.
    let truth = [0.0, 0.0, 0.0, -0.1, 0.0, 0.0];
    assert!(bspline_is_monotone(&truth, RHO_MAX, RHO_MAX));
    let mut continued = truth;
    continued[4] = 2.0 * truth[3] - truth[2];
    continued[5] = 3.0 * truth[3] - 2.0 * truth[2];
    assert!(!bspline_is_monotone(&continued, RHO_MAX, RHO_MAX));
    let mut s = pinhole_scene_within(&sfmtool_pinhole(f, &truth), |rho| rho <= 0.45);
    let scene = s.clone();
    let out = run_bspline_trend(&mut s, false, true, &settings(), None);
    let c = ba_bspline(&out);
    assert!(bspline_is_monotone(&c, RHO_MAX, RHO_MAX), "{c:?}");
    assert!(off_linear_continuation(&c, 4) > 0.01, "{c:?}");
    // The guard holds the first steps only while they are long: with more
    // damping they pass it, and the tail bends from the truth's zero towards
    // the line. A round that ends on held steps that leave the cost level
    // leaves the last coefficient at zero and the cost at its start, 0.370. The
    // solve ends at one of two splines by the last bits of its start, at a last
    // coefficient of -0.156 and a cost of 0.083 or at -0.206 and 0.067.
    let round = &out.rounds[0];
    assert_eq!(round.end, RoundEnd::SettledAtGuard);
    assert!(c[5] < -0.015, "{c:?}");
    assert!(round.cost < 0.5 * round.start_cost, "{round:?}");
    let mut s = scene;
    let on = ba_bspline(&run_bspline(&mut s, false, true, &settings()));
    assert!(
        bspline_is_monotone(&on, RHO_MAX, RHO_MAX),
        "trend on: {on:?}"
    );
}

/// The pinhole far-field scene: a near-axis finite cloud and 60 directions
/// out to [`RHO_LIMIT`], imaged noise-free through
/// [`PLANTED_PINHOLE_BSPLINE`] at `f = 250`; the camera starts with a zero
/// spline. Returns the scene, its direction mask and the finite point count.
fn pinhole_direction_scene() -> (Scene, Vec<bool>, usize) {
    let f = 250.0;
    let cam_true = sfmtool_pinhole(f, &PLANTED_PINHOLE_BSPLINE);

    // A near-axis finite cloud in front of an arc of cameras: enough to
    // satisfy the finite-survivor floor, far too little field to fit the
    // spline from.
    let n_img = 8;
    let mut quats = Vec::new();
    let mut trans = Vec::new();
    for i in 0..n_img {
        let ang = 0.12 * (i as f64 - (n_img as f64 - 1.0) / 2.0);
        let center = Vector3::new(ang.sin(), 0.2 * jitter(i, 11), ang.cos() + 6.0);
        let r = UnitQuaternion::face_towards(&center, &Vector3::y()).inverse();
        quats.push(r);
        trans.push(-(r * center));
    }
    let mut points: Vec<[f64; 3]> = Vec::new();
    for p in 0..40 {
        points.push([0.4 * jitter(p, 5), 0.4 * jitter(p, 6), 0.4 * jitter(p, 7)]);
    }
    let n_finite = points.len();
    // Far-field directions spread over the field the spline actually shapes,
    // ρ = 0.15 out to the RHO_LIMIT rim.
    let mut dir_ids = Vec::new();
    for j in 0..60 {
        let rho = 0.15 + (RHO_LIMIT - 0.15) * (j as f64) / 59.0;
        let theta = rho.atan();
        let phi = 2.399_963 * j as f64;
        let d = Vector3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            -theta.cos(),
        );
        dir_ids.push(points.len());
        points.push([d.x, d.y, d.z]);
    }
    let mut uv = Vec::new();
    let mut obs_img = Vec::new();
    let mut obs_pt = Vec::new();
    for (p, x) in points.iter().enumerate() {
        let is_dir = p >= n_finite;
        for i in 0..n_img {
            let xv = Vector3::new(x[0], x[1], x[2]);
            let c = if is_dir {
                quats[i] * xv
            } else {
                quats[i] * xv + trans[i]
            };
            let Some((u, v)) = cam_true.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if (u - 240.0).hypot(v - 240.0) > f * RHO_LIMIT {
                continue;
            }
            uv.push([u, v]);
            obs_img.push(i as u32);
            obs_pt.push(p as u32);
        }
    }
    let scene = Scene {
        cam: sfmtool_pinhole(f, &[0.0; 6]),
        quats,
        trans,
        points,
        uv,
        obs_img,
        obs_pt,
    };
    let mask = dir_mask(&scene, &dir_ids);
    (scene, mask, n_finite)
}

/// Direction rows carry the pinhole's spline release. A point at infinity
/// projects through the very same map, so `∂/∂cᵢ` applies to it unchanged, and
/// where the finite cloud sits near the axis (no basis signal) the far field
/// is the only thing that can recover the spline. The noise-free recovery and
/// its control run with the trend regularization off, whose pull would move
/// the exact, thinly reached outermost coefficient. With 0.1 px of noise both
/// settings keep the map, free of the focal–depth trade, within 1.4 px over
/// the directions' field: measured 0.18 to 0.38 px off and 0.81 to 1.12 px on,
/// where the zero spline is 1.58 px off. The trend recovers only part of this
/// scene's spline, which leaves the bound 0.28 px over the worst draw and
/// 0.18 px under the zero spline.
#[test]
fn directions_participate_in_the_pinhole_bspline_release() {
    let f = 250.0;
    let (scene, mask, n_finite) = pinhole_direction_scene();

    // With the directions in the solve, the release recovers the composite map.
    let mut with_dirs = scene.clone();
    let out = run_bspline_masked_trend(&mut with_dirs, &mask, false, true, &settings(), None);
    let err = pinhole_map_err_px(
        f,
        &ba_bspline(&out),
        &PLANTED_PINHOLE_BSPLINE,
        0.15,
        RHO_LIMIT,
    );
    eprintln!("[pinhole-dir-release] direction rows recovered to {err:.3e} px");
    assert!(
        err < 1.0,
        "composite map off by {err} px from the direction rows ({:?})",
        ba_bspline(&out)
    );

    // The control: drop every direction observation and the near-axis finite
    // cloud alone cannot see the spline.
    let mut finite_only = scene.clone();
    let keep: Vec<usize> = (0..finite_only.obs_pt.len())
        .filter(|&k| (finite_only.obs_pt[k] as usize) < n_finite)
        .collect();
    finite_only.uv = keep.iter().map(|&k| finite_only.uv[k]).collect();
    finite_only.obs_img = keep.iter().map(|&k| finite_only.obs_img[k]).collect();
    finite_only.obs_pt = keep.iter().map(|&k| finite_only.obs_pt[k]).collect();
    let out_finite = run_bspline_trend(&mut finite_only, false, true, &settings(), None);
    let err_finite = pinhole_map_err_px(
        f,
        &ba_bspline(&out_finite),
        &PLANTED_PINHOLE_BSPLINE,
        0.15,
        RHO_LIMIT,
    );
    eprintln!("[pinhole-dir-release] the finite-only control landed at {err_finite:.3e} px");
    assert!(
        err_finite > 3.0 * err,
        "the near-axis control recovered the spline too well ({err_finite} \
         vs {err} px) - the test no longer isolates the direction rows"
    );
    assert_noisy_recovery(
        || {
            let (s, mask, _) = pinhole_direction_scene();
            (s, Some(mask))
        },
        RECOVERY_NOISE_PX / 3.0,
        false,
        1.4,
        |out| {
            pinhole_map_px_scale_free(
                f,
                &ba_bspline(out),
                f,
                &PLANTED_PINHOLE_BSPLINE,
                0.15,
                RHO_LIMIT,
            )
        },
    );
}

// ── Point constraints: free crossing, ranged points, held points ───────────

/// The bit patterns of a point array, so a parity assertion survives `NaN`.
fn point_bits(points: &[[f64; 3]]) -> Vec<[u64; 3]> {
    points
        .iter()
        .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
        .collect()
}

/// The bit patterns of a pose array, likewise.
fn pose_bits(quats: &[UnitQuaternion<f64>], trans: &[Vector3<f64>]) -> Vec<[u64; 7]> {
    quats
        .iter()
        .zip(trans)
        .map(|(q, t)| {
            [
                q.w.to_bits(),
                q.i.to_bits(),
                q.j.to_bits(),
                q.k.to_bits(),
                t.x.to_bits(),
                t.y.to_bits(),
                t.z.to_bits(),
            ]
        })
        .collect()
}

/// The bit patterns of a residual array.
fn res_bits(res: &[f64]) -> Vec<u64> {
    res.iter().map(|r| r.to_bits()).collect()
}

/// [`run`] over the whole point-constraint surface.
#[allow(clippy::too_many_arguments)]
fn run_constrained(
    s: &mut Scene,
    mask: Option<&[bool]>,
    cons: Option<&PointConstraints>,
    free_points: FreePointPolicy,
    protected: Option<&[bool]>,
    opt_f: bool,
    options: impl Into<Adjust>,
) -> BundleAdjustment {
    solve_every(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        mask,
        cons,
        free_points,
        protected,
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
    .unwrap()
}

/// One far track at `distance` along −Z from the world origin, observed by
/// every image that images it.
fn add_far_track(s: &mut Scene, distance: f64, noise: f64, salt: u64) -> usize {
    let x = [0.0, 0.0, -distance];
    let p = s.points.len();
    s.points.push(x);
    let mut n = 0;
    for i in 0..s.quats.len() {
        let c = s.quats[i] * Vector3::new(x[0], x[1], x[2]) + s.trans[i];
        if c.z >= -0.5 {
            continue;
        }
        let Some((u, v)) = s.cam.ray_to_pixel([c.x, c.y, c.z]) else {
            continue;
        };
        if !(0.0..s.cam.width as f64).contains(&u) || !(0.0..s.cam.height as f64).contains(&v) {
            continue;
        }
        let k = s.uv.len();
        s.uv.push([u + noise * jitter(k, salt), v + noise * jitter(k, salt + 1)]);
        s.obs_img.push(i as u32);
        s.obs_pt.push(p as u32);
        n += 1;
    }
    assert!(n >= 2, "far track observed only {n} times");
    p
}

/// Absent constraints and an all-free [`PointConstraints`] are the same solve to
/// the bit with the crossing off, on a fixture that mixes finite points, directions and protected
/// observations: the parity the switch's off position is stated against.
#[test]
fn constraints_off_reproduce_the_unconstrained_kernel() {
    let build = || {
        let mut s = make_scene(6, 40);
        let ids = add_direction_tracks(&mut s, 8, 77, 0.2);
        let mask = dir_mask(&s, &ids);
        for i in 1..s.quats.len() {
            let d = Vector3::new(
                0.02 * jitter(i, 401),
                0.02 * jitter(i, 402),
                0.02 * jitter(i, 403),
            );
            s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
            s.trans[i] += Vector3::new(
                0.04 * jitter(i, 404),
                0.04 * jitter(i, 405),
                0.04 * jitter(i, 406),
            );
        }
        let mut prot = vec![false; s.uv.len()];
        for k in (0..s.uv.len()).step_by(37) {
            prot[k] = true;
        }
        (s, mask, prot)
    };
    let (mut a, mask_a, prot_a) = build();
    let out_a = run_constrained(
        &mut a,
        Some(&mask_a),
        None,
        FreePointPolicy::NO_CROSS,
        Some(&prot_a),
        true,
        &settings(),
    );
    let (mut b, mask_b, prot_b) = build();
    let cons = PointConstraints::all_free(b.points.len());
    let out_b = run_constrained(
        &mut b,
        Some(&mask_b),
        Some(&cons),
        FreePointPolicy { cross: false },
        Some(&prot_b),
        true,
        &settings(),
    );
    assert_eq!(pose_bits(&a.quats, &a.trans), pose_bits(&b.quats, &b.trans));
    assert_eq!(point_bits(&a.points), point_bits(&b.points));
    assert_eq!(ba_focal(&out_a).to_bits(), ba_focal(&out_b).to_bits());
    assert_eq!(ba_k1(&out_a).to_bits(), ba_k1(&out_b).to_bits());
    assert_eq!(ba_bspline(&out_a), ba_bspline(&out_b));
    assert_eq!(
        res_bits(&out_a.residual_norms),
        res_bits(&out_b.residual_norms)
    );
    assert_eq!(out_a.point_at_infinity, mask_a);
    assert_eq!(out_a.point_at_infinity, out_b.point_at_infinity);
    assert!(out_a.free_point_decision.is_none() && out_b.free_point_decision.is_none());
}

/// Three cameras on a short arc, for the ranged-point Jacobian check.
fn fd_poses() -> (Vec<UnitQuaternion<f64>>, Vec<Vector3<f64>>) {
    let mut quats = Vec::new();
    let mut trans = Vec::new();
    for i in 0..3 {
        let ang = 0.2 * (i as f64 - 1.0);
        let center = Vector3::new(6.0 * ang.sin(), 0.3 * (i as f64), 6.0 * ang.cos());
        let r = UnitQuaternion::face_towards(&center, &Vector3::y()).inverse();
        quats.push(r);
        trans.push(-(r * center));
    }
    (quats, trans)
}

/// The point each camera of [`fd_poses`] turns about, in its own frame: two
/// points off the optical axis, and the centre of the third camera.
fn fd_pivots() -> Vec<Vector3<f64>> {
    vec![
        Vector3::new(0.7, -0.4, 5.0),
        Vector3::new(-1.3, 0.9, 3.0),
        Vector3::zeros(),
    ]
}

/// One case of the ranged-point Jacobian check: the analytic blocks of every
/// observation, assembled into a dense Jacobian, against a central difference
/// of the residual vector they claim to differentiate.
///
/// The parameter vector is the reduced camera system's own, `[f, k1, cx, cy, six per
/// image]` with the point's three slots appended, and the perturbations are
/// applied exactly as an accepted step applies them: [`step_pose_about`], and
/// `normalize(d + B(d)·δ)` for the direction the distance carries.
fn check_ranged_jacobian(refs: &[usize], observers: &[usize], what: &str) {
    let cam = simple_pinhole(500.0);
    let (quats, trans) = fd_poses();
    let pivots = fd_pivots();
    let n_im = quats.len();
    let d_sys = 4 + 6 * n_im;
    let mean_centre = |q: &[UnitQuaternion<f64>], t: &[Vector3<f64>]| {
        let mut o = Vector3::zeros();
        for &k in refs {
            o += camera_centre(&q[k], &t[k]);
        }
        o / refs.len() as f64
    };
    // The landmark, and the distance and direction that carry it.
    let world = Vector3::new(0.35, -0.2, 0.4);
    let origin0 = mean_centre(&quats, &trans);
    let distance = (world - origin0).norm();
    let d0 = (world - origin0) / distance;
    let (b1, b2) = tangent_basis(&d0);
    // Observed pixels, offset so the residual is not identically zero.
    let uv: Vec<[f64; 2]> = observers
        .iter()
        .map(|&i| {
            let p = quats[i] * world + trans[i];
            let (u, v) = cam.ray_to_pixel([p.x, p.y, p.z]).expect("in domain");
            [u + 1.3, v - 0.7]
        })
        .collect();
    let n_obs = observers.len();

    // The residual vector as a function of the whole parameter vector.
    let residuals = |delta: &[f64]| -> Vec<f64> {
        let mut qq = quats.clone();
        let mut tt = trans.clone();
        for i in 0..n_im {
            let o = 4 + 6 * i;
            let step = Vector6::from_column_slice(&delta[o..o + 6]);
            (qq[i], tt[i]) = step_pose_about(&pivots[i], &quats[i], &trans[i], &step);
        }
        let dd = (d0 + b1 * delta[d_sys] + b2 * delta[d_sys + 1]).normalize();
        let x = mean_centre(&qq, &tt) + distance * dd;
        let mut out = Vec::with_capacity(2 * n_obs);
        for (n, &i) in observers.iter().enumerate() {
            let p = qq[i] * x + tt[i];
            let (u, v) = cam.ray_to_pixel([p.x, p.y, p.z]).expect("in domain");
            out.push(u - uv[n][0]);
            out.push(v - uv[n][1]);
        }
        out
    };

    // The analytic blocks, at a loss scale wide enough that the robust
    // weighting is the identity to well inside the difference's own noise.
    let s2 = 1e18;
    let origin = DistanceOrigin {
        live: refs.to_vec(),
        fixed_sum: Vector3::zeros(),
        inv_k: 1.0 / refs.len() as f64,
        distance,
    };
    let xp = [origin0 + distance * d0];
    let (cx, cy) = cam.principal_point();
    let analytic = cam.model.supports_pixel_jacobian();
    let lens = LinLens {
        cam: &cam,
        analytic,
        cx,
        cy,
        f: 500.0,
        f_image: 500.0,
        m: f64::from(cam.width.min(cam.height)),
        opt_f: false,
        opt_k1: false,
        opt_bspline: false,
        opt_pp: false,
        opt_image_f: false,
        opt_image_pp: false,
        opt_image_radial_bspline: false,
        opt_image_rolling_shutter: false,
        scanlines: None,
        rho_max: 0.0,
        n_coeffs: 0,
        d_max: 0.0,
        radial: SplineRadial::IncidenceAngle,
        slot0: 0,
    };
    let st = LinState {
        lenses: std::slice::from_ref(&lens),
        ci_cam: &vec![0; n_im],
        q: &quats,
        t: &trans,
        pivots: &pivots,
        xp: &xp,
        bases: &[(b1, b2)],
        cp_dir: &[false],
        cp_held: &[false],
        cp_origin: &[Some(origin)],
        cp_inverse: &[],
        inv_depth: &[],
        uv: &uv,
        n_shared: 4,
        img_cols: 6,
    };
    let mut jac = vec![vec![0.0f64; d_sys + 3]; 2 * n_obs];
    for (n, &i) in observers.iter().enumerate() {
        let b = observation_blocks::<BASE_CAM_COLS>(&st, n, i, 0, s2);
        for row in 0..2 {
            for (c, &ic) in b.idx.iter().enumerate() {
                jac[2 * n + row][ic] += b.cam_j[(row, c)];
            }
            for &(ic, col) in &b.ref_cols {
                jac[2 * n + row][ic] += col[row];
            }
            for c in 0..3 {
                jac[2 * n + row][d_sys + c] += b.pt_j[(row, c)];
            }
        }
    }

    // Every column against a central difference. The four lens slots carry no
    // released parameter here and are exactly zero.
    let h = 1e-6;
    for col in 4..d_sys + 3 {
        let mut plus = vec![0.0; d_sys + 3];
        let mut minus = vec![0.0; d_sys + 3];
        plus[col] = h;
        minus[col] = -h;
        let rp = residuals(&plus);
        let rm = residuals(&minus);
        for row in 0..2 * n_obs {
            let fd = (rp[row] - rm[row]) / (2.0 * h);
            let got = jac[row][col];
            assert!(
                (got - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "{what}: J[{row}][{col}] = {got}, difference {fd}"
            );
        }
    }
}

#[test]
fn ranged_jacobian_matches_a_difference_of_the_residual() {
    // The reference is a camera no observation of the point is taken from.
    check_ranged_jacobian(&[2], &[0, 1], "reference apart from the observers");
    // The reference is one of the observing cameras, so one camera block
    // carries both contributions.
    check_ranged_jacobian(&[0], &[0, 1, 2], "reference among the observers");
    // The reference is the mean of two camera centres.
    check_ranged_jacobian(&[0, 1], &[0, 1, 2], "mean of two references");
}

/// The crossing switch on.
const CROSS: FreePointPolicy = FreePointPolicy { cross: true };

/// Add deterministic pixel noise of amplitude `amp` (uniform on `[-amp, amp]`
/// per axis, so a per-axis RMS of `amp / √3`) to every observation.
fn add_noise(s: &mut Scene, amp: f64, salt: u64) {
    for (k, px) in s.uv.iter_mut().enumerate() {
        px[0] += amp * jitter(k, salt);
        px[1] += amp * jitter(k, salt + 1);
    }
}

/// A free track started as a direction whose rays ask for a depth comes back
/// finite, and one whose rays do not, at the noise the adjustment measures,
/// comes back a direction; the reported representation is the one the returned
/// row carries.
#[test]
fn free_points_cross_in_both_directions() {
    // A near cloud started at infinity, each at its direction from the world
    // origin: wide rays, so the passes place every one of them finite again
    // (one solve from that start moves them in inverse depth to wrong
    // positions, the first 8.3 units off).
    let mut s = make_scene(6, 40);
    let truth = s.points.clone();
    let mut mask = vec![false; s.points.len()];
    for p in (0..s.points.len()).step_by(5) {
        mask[p] = true;
        let n = (truth[p][0].powi(2) + truth[p][1].powi(2) + truth[p][2].powi(2)).sqrt();
        s.points[p] = [truth[p][0] / n, truth[p][1] / n, truth[p][2] / n];
    }
    let out = run_constrained(&mut s, Some(&mask), None, CROSS, None, false, &passes());
    for p in (0..truth.len()).step_by(5) {
        assert!(
            !out.point_at_infinity[p],
            "point {p} stayed a direction with its rays wide open"
        );
        let err = (Vector3::new(s.points[p][0], s.points[p][1], s.points[p][2])
            - Vector3::new(truth[p][0], truth[p][1], truth[p][2]))
        .norm();
        assert!(err < 0.05, "point {p} crossed to a wrong position ({err})");
    }

    // A far track started finite, in a capture with a third of a pixel of
    // noise: its parallax across the arc is about a tenth of a pixel, which
    // that noise explains, so the storage decision reads it as a bearing. (On
    // exact pixels the measured level is the keypoint resolution, and any
    // parallax at all is a depth.)
    let mut t = make_scene(6, 40);
    let far = add_far_track(&mut t, 20000.0, 0.0, 909);
    add_noise(&mut t, 0.5, 910);
    let out = run_constrained(&mut t, None, None, CROSS, None, false, &settings());
    assert!(
        out.point_at_infinity[far],
        "the far track stayed finite inside the measured noise"
    );
    let n = Vector3::new(t.points[far][0], t.points[far][1], t.points[far][2]).norm();
    assert!(
        (n - 1.0).abs() < 1e-12,
        "a reported direction came back as a position of norm {n}"
    );
    for p in 0..40 {
        assert!(
            !out.point_at_infinity[p],
            "near point {p} left the finite set"
        );
    }
    let decision = out.free_point_decision.expect("a storage decision");
    assert!(decision.decided && decision.converged);
    assert_eq!(
        (decision.to_finite, decision.to_direction),
        (0, 1),
        "only the far track crosses"
    );
}

/// Ten cameras on the arc of [`make_scene`] over 300 points: enough structure
/// that a single far track cannot bend the poses toward the representation it
/// carries, so its verdict reads its own rays. (Over the six cameras and forty
/// points of [`make_scene`], a solve bends the poses by up to half a degree
/// to fit a far track as whichever of a point or a direction it was given, and
/// the verdict then reads that bend rather than the track's own rays.)
fn make_dense_scene() -> Scene {
    make_scene_cam(simple_pinhole(500.0), 10, 300)
}

/// The crossing boundary is the measured noise: the same far track is finite
/// in a quiet capture and a bearing in a noisy one, from either starting
/// representation.
#[test]
fn the_crossing_boundary_moves_with_the_measured_noise() {
    // A track 3000 units out across this arc scores about 350 at 0.09 px of
    // noise and about 14 at 0.76 px, either side of the threshold of 25.
    let ends_a_direction = |amp: f64, start_direction: bool| -> (bool, f64) {
        let mut s = make_dense_scene();
        let far = add_far_track(&mut s, 3000.0, 0.0, 313);
        add_noise(&mut s, amp, 314);
        let mut mask = vec![false; s.points.len()];
        if start_direction {
            mask[far] = true;
            s.points[far] = [0.0, 0.0, -1.0];
        }
        let out = run_constrained(&mut s, Some(&mask), None, CROSS, None, false, &settings());
        let sigma = out
            .free_point_decision
            .and_then(|d| d.sigma_px)
            .expect("finite observations kept");
        (out.point_at_infinity[far], sigma)
    };
    for start_direction in [false, true] {
        let (quiet, quiet_sigma) = ends_a_direction(0.17, start_direction);
        let (noisy, noisy_sigma) = ends_a_direction(1.4, start_direction);
        // The level is measured from the residuals, so it follows the noise put
        // in (a per-axis RMS of amp/√3, less what the fit absorbs).
        assert!(
            (0.08..0.1).contains(&quiet_sigma) && (0.7..0.81).contains(&noisy_sigma),
            "measured {quiet_sigma} and {noisy_sigma} px"
        );
        assert!(!quiet, "the track should be finite at {quiet_sigma} px");
        assert!(noisy, "the track should be a bearing at {noisy_sigma} px");
    }
}

/// The two cameras of [`two_camera_scene`].
fn two_cameras() -> [CameraIntrinsics; 2] {
    [simple_pinhole(500.0), simple_pinhole(650.0)]
}

/// [`make_scene`] with three far tracks, the second half of its images taken
/// through a longer lens, and pixel noise: what a crossing round is checked
/// against by hand.
fn two_camera_scene(amp: f64) -> (Scene, Vec<u32>, Vec<usize>) {
    let mut s = make_scene(6, 40);
    let far = vec![
        add_far_track(&mut s, 20000.0, 0.0, 51),
        add_far_track(&mut s, 1500.0, 0.0, 52),
        add_far_track(&mut s, 150.0, 0.0, 53),
    ];
    let cams = two_cameras();
    let image_camera: Vec<u32> = (0..s.quats.len() as u32).map(|i| i / 3).collect();
    for k in 0..s.uv.len() {
        let i = s.obs_img[k] as usize;
        let x = s.points[s.obs_pt[k] as usize];
        let c = s.quats[i] * Vector3::new(x[0], x[1], x[2]) + s.trans[i];
        let (u, v) = cams[image_camera[i] as usize]
            .ray_to_pixel([c.x, c.y, c.z])
            .expect("in domain");
        s.uv[k] = [u, v];
    }
    add_noise(&mut s, amp, 77);
    (s, image_camera, far)
}

/// The storage decision's noise level is the gated RMS of the final round's
/// kept residuals of finite points at the state the solve ended at, and its
/// verdicts are the point-or-bearing test's on each track's rays at that level,
/// each ray weighted through the camera of its own image.
#[test]
fn the_storage_decision_measures_its_noise_and_decides_on_the_test() {
    let (mut s, image_camera, far) = two_camera_scene(0.6);
    // One mismatched keypoint, which the gate leaves out of the level.
    let bad = 17;
    s.uv[bad][0] += 40.0;
    let start = s.clone();
    let cams = two_cameras();
    // One round with no iterations and no guard: the round solves nothing, so
    // the state the decision reads is the input state and every observation is
    // kept.
    let options = settings_at(1.0, 1e9);
    let out = solve_every(
        &BaCameras {
            cameras: &cams,
            image_camera: image_camera.as_slice().into(),
            releases: None,
            image_adjustments: None,
            rolling_shutter_scanlines: None,
            bspline_trend: Some(SplineTrendOptions::default()),
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        CROSS,
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &BundleSolveOptions {
            max_iters: 0,
            ..options
        },
        &Progress::none(),
    )
    .unwrap();

    // The level by hand: residual components per camera, each camera's gated
    // at 30 robust spreads, and the RMS of what passes.
    let n_obs = start.uv.len();
    let mut comps: Vec<Vec<f64>> = vec![Vec::new(); 2];
    let mut res = Vec::with_capacity(n_obs);
    for k in 0..n_obs {
        let i = start.obs_img[k] as usize;
        let j = image_camera[i] as usize;
        let x = start.points[start.obs_pt[k] as usize];
        let c = start.quats[i] * Vector3::new(x[0], x[1], x[2]) + start.trans[i];
        let (u, v) = cams[j].ray_to_pixel([c.x, c.y, c.z]).expect("in domain");
        let r = [u - start.uv[k][0], v - start.uv[k][1]];
        comps[j].extend_from_slice(&[r[0].abs(), r[1].abs()]);
        res.push((j, r));
    }
    let limit: Vec<f64> = comps
        .iter_mut()
        .map(|c| {
            c.sort_by(f64::total_cmp);
            let m = c.len() / 2;
            let median = if c.len() % 2 == 1 {
                c[m]
            } else {
                0.5 * (c[m - 1] + c[m])
            };
            30.0 * 1.482_602_218_505_602 * median
        })
        .collect();
    let (mut sum, mut n, mut outliers) = (0.0, 0usize, 0usize);
    for (j, r) in &res {
        let e2 = r[0] * r[0] + r[1] * r[1];
        if e2 > limit[*j] * limit[*j] {
            outliers += 1;
        } else {
            sum += e2;
            n += 1;
        }
    }
    let sigma = (sum / (2 * n) as f64).sqrt();
    let round = out.free_point_decision.expect("a storage decision");
    assert!(round.decided);
    assert!(
        !round.converged,
        "a round with no iterations has not converged"
    );
    assert_eq!(outliers, 1, "the mismatched keypoint is past the gate");
    assert_eq!(
        round.outlier_count, 1,
        "the mismatched keypoint is gated out"
    );
    assert_eq!(round.observation_count, n_obs - 1);
    assert_eq!(round.unscored, 0, "every track keeps its observations");
    let got = round.sigma_px.expect("a measured level");
    assert!(
        (got - sigma).abs() <= 1e-12 * sigma,
        "measured {got}, by hand {sigma}"
    );

    // The verdicts by hand: each track's rays through its own camera, weighted
    // at that level, scored, and read at the default threshold.
    use crate::reconstruction::triangulation::{
        bearing_score, is_finite, observed_ray, DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD,
    };
    let mut want_dirs = 0;
    for p in 0..start.points.len() {
        let (mut dirs, mut centres, mut weights) = (Vec::new(), Vec::new(), Vec::new());
        for k in (0..n_obs).filter(|&k| start.obs_pt[k] as usize == p) {
            let i = start.obs_img[k] as usize;
            let cam = &cams[image_camera[i] as usize];
            let r = observed_ray(cam, &start.quats[i], start.uv[k], sigma).expect("a ray");
            dirs.push(r.dir);
            centres.push(nalgebra::Point3::from(camera_centre(
                &start.quats[i],
                &start.trans[i],
            )));
            weights.push(r.weight);
        }
        let score = bearing_score(&dirs, &centres, &weights)
            .unwrap()
            .expect("a score");
        let bearing = !is_finite(&score, DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD);
        assert_eq!(
            out.point_at_infinity[p], bearing,
            "point {p}: score {}, bound {}",
            score.depth_score, score.midpoint_bound
        );
        if bearing {
            want_dirs += 1;
            let b = score.bearing;
            let row = Vector3::new(s.points[p][0], s.points[p][1], s.points[p][2]);
            assert!(
                (row - b).norm() < 1e-12,
                "point {p} is not the bearing the test fits"
            );
        }
    }
    assert_eq!(round.to_direction, want_dirs);
    assert_eq!(round.to_finite, 0);
    // The fixture spans both verdicts: the farthest track is a bearing and the
    // nearest of the three is a point.
    assert!(out.point_at_infinity[far[0]]);
    assert!(!out.point_at_infinity[far[2]]);
}

/// A solve that keeps no observation of a finite point has no noise level to
/// read the test at and decides nothing: every free point is stored as the
/// solve left it, and directions without parallax stay directions.
#[test]
fn a_solve_with_no_finite_observation_decides_nothing() {
    let mut s = make_scene(6, 0);
    let ids = add_direction_tracks(&mut s, 12, 31, 0.0);
    let mask = dir_mask(&s, &ids);
    let out = run_constrained(&mut s, Some(&mask), None, CROSS, None, false, &settings());
    let decision = out.free_point_decision.expect("a decision record");
    assert_eq!(decision.sigma_px, None);
    assert!(!decision.decided);
    assert_eq!((decision.to_finite, decision.to_direction), (0, 0));
    assert_eq!(decision.unscored, 0, "nothing is scored without a level");
    assert_eq!(out.point_at_infinity, mask);
}

/// The storage decision reads only the observations the final round kept. A
/// far track with one outlier, which the guard sets aside, is stored as the
/// same bearing as the track with that observation left out. A 20 px shift
/// across the baseline, which no depth explains, would pull the bearing fitted
/// over every observation off by about 7e-3 rad, and a 100 px shift would flip
/// the verdict to finite; read over the kept observations, neither does.
#[test]
fn a_set_aside_observation_changes_neither_the_verdict_nor_the_stored_bearing() {
    const GUARD_PX: f64 = 12.0;
    let mut base = make_scene(6, 40);
    add_noise(&mut base, 0.3, 91);
    let far = add_far_track(&mut base, 20000.0, 0.3, 92);
    let bad = (0..base.uv.len())
        .find(|&k| base.obs_pt[k] as usize == far)
        .expect("the far track is observed");
    let mut clean = base.clone();
    clean.uv.remove(bad);
    clean.obs_img.remove(bad);
    clean.obs_pt.remove(bad);
    let out_clean = run_constrained(
        &mut clean,
        None,
        None,
        CROSS,
        None,
        false,
        &settings_at(1.0, GUARD_PX),
    );
    assert!(
        out_clean.point_at_infinity[far],
        "the far track should be a bearing without the outlier"
    );
    let want = in_first_camera(&clean, far, &out_clean);
    for shift in [[0.0, 20.0], [80.0, -60.0]] {
        let mut s = base.clone();
        s.uv[bad][0] += shift[0];
        s.uv[bad][1] += shift[1];
        let out = run_constrained(
            &mut s,
            None,
            None,
            CROSS,
            None,
            false,
            &settings_at(1.0, GUARD_PX),
        );
        assert!(
            out.residual_norms[bad] > GUARD_PX,
            "the outlier {shift:?} should be set aside: {} px",
            out.residual_norms[bad]
        );
        assert!(
            out.point_at_infinity[far],
            "the set-aside outlier {shift:?} flipped the verdict"
        );
        let got = in_first_camera(&s, far, &out);
        let off = got.angle(&want);
        assert!(
            off < 1e-6,
            "the set-aside outlier {shift:?} moved the stored bearing by {off} rad"
        );
        let decision = out.free_point_decision.expect("a storage decision");
        assert_eq!(decision.to_direction, 1, "only the far track is a bearing");
        assert_eq!(decision.unscored, 0);
    }
}

/// Point `p` of a solved scene in the frame of its first camera: a position as
/// that camera sees it, or a direction rotated into it. Two solves of one scene
/// can end in gauges a small rotation apart, and this is what they agree on.
fn in_first_camera(s: &Scene, p: usize, out: &BundleAdjustment) -> Vector3<f64> {
    let x = Vector3::from(s.points[p]);
    if out.point_at_infinity[p] {
        s.quats[0] * x
    } else {
        s.quats[0] * x + s.trans[0]
    }
}

/// A track whose score sits near the threshold ends with the same verdict from
/// either starting representation: the solve moves it between near and
/// infinity within a round, so the representation it is handed in with no
/// longer pulls the poses toward itself.
#[test]
fn a_borderline_verdict_does_not_depend_on_the_starting_representation() {
    let mut verdicts = Vec::new();
    // Distances whose score at 0.76 px runs from about 60 to about 8.
    for (n, far_at) in [1000.0, 1300.0, 1500.0, 1600.0, 2000.0, 2500.0, 3200.0]
        .into_iter()
        .enumerate()
    {
        let run = |start_direction: bool| {
            let mut s = make_dense_scene();
            let far = add_far_track(&mut s, far_at, 0.0, 700 + n as u64);
            add_noise(&mut s, 1.4, 800 + n as u64);
            let mut mask = vec![false; s.points.len()];
            if start_direction {
                mask[far] = true;
                s.points[far] = [0.0, 0.0, -1.0];
            }
            let out = run_constrained(&mut s, Some(&mask), None, CROSS, None, false, &settings());
            (out.point_at_infinity[far], in_first_camera(&s, far, &out))
        };
        let (from_point, a) = run(false);
        let (from_direction, b) = run(true);
        assert_eq!(
            from_point, from_direction,
            "the track at {far_at} kept the representation it started with"
        );
        if from_point {
            assert!(
                angle_between(a.into(), b.into()) < 2e-5,
                "the track at {far_at} ended at bearings {a} and {b}"
            );
        } else {
            assert!(
                (a - b).norm() < 1e-4 * a.norm(),
                "the track at {far_at} ended at {a} and {b}"
            );
        }
        verdicts.push(from_point);
    }
    // The sweep spans the threshold.
    assert!(verdicts.contains(&true) && verdicts.contains(&false));
}

/// From rough poses the solve settles every near point finite and every far
/// track a bearing, and decides at the level its final round measures. With
/// two iterations the solve does not converge: the decision is still taken, at
/// a level the unconverged poses inflate, the near points still end finite and
/// nothing is left `NaN`, and the decision says the solve did not converge. (At
/// that state a far track whose rays the poses do not yet bring to one bearing
/// can read as a depth, which is why the far tracks are asserted only at the
/// converged end.)
#[test]
fn a_rough_start_settles_and_reports_whether_it_converged() {
    for max_iters in [2, 60] {
        let mut s = make_scene(8, 60);
        let far: Vec<usize> = (0..3)
            .map(|j| add_far_track(&mut s, 20000.0 + 1000.0 * j as f64, 0.0, 60 + j))
            .collect();
        add_noise(&mut s, 0.5, 61);
        for i in 1..s.quats.len() {
            let d = Vector3::new(
                0.01 * jitter(i, 62),
                0.01 * jitter(i, 63),
                0.01 * jitter(i, 64),
            );
            s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
            s.trans[i] += Vector3::new(
                0.05 * jitter(i, 65),
                0.05 * jitter(i, 66),
                0.05 * jitter(i, 67),
            );
        }
        let out = solve_every(
            &BaCameras::shared(&s.cam, s.quats.len()),
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            None,
            None,
            CROSS,
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            None,
            &BundleSolveOptions {
                max_iters,
                ..settings()
            },
            &Progress::none(),
        )
        .unwrap();
        let decision = out.free_point_decision.expect("a storage decision");
        assert!(decision.decided);
        assert_eq!(
            decision.converged,
            max_iters == 60,
            "{max_iters} iterations"
        );
        assert!(decision.sigma_px.is_some_and(|s| s.is_finite() && s > 0.0));
        assert!(s.points.iter().flatten().all(|c| c.is_finite()));
        for p in 0..60 {
            assert!(
                !out.point_at_infinity[p],
                "{max_iters} iterations: near point {p} became a bearing"
            );
        }
        if max_iters == 60 {
            for &p in &far {
                assert!(out.point_at_infinity[p], "far track {p} stayed finite");
            }
        }
    }
}

/// A far track started at a wrong depth converges to the same verdict, and
/// the same bearing or point, as the same track started as a direction: a
/// bearing far inside the measured noise, and a point whose rays carry a depth
/// well above it.
#[test]
fn a_far_point_from_a_wrong_depth_reaches_the_verdict_a_direction_does() {
    let run = |distance: f64, amp: f64, start: Option<f64>| {
        let mut s = make_dense_scene();
        let far = add_far_track(&mut s, distance, 0.0, 31);
        add_noise(&mut s, amp, 32);
        let mut mask = vec![false; s.points.len()];
        match start {
            // A wrong depth along the right line of sight.
            Some(depth) => s.points[far] = [0.0, 0.0, -depth],
            None => {
                mask[far] = true;
                s.points[far] = [0.0, 0.0, -1.0];
            }
        }
        let out = run_constrained(&mut s, Some(&mask), None, CROSS, None, false, &settings());
        (out.point_at_infinity[far], in_first_camera(&s, far, &out))
    };
    // A bearing: 20,000 units out in 0.76 px of noise, started 100 units out
    // (a near point) and at infinity.
    let (dir_a, a) = run(20000.0, 1.4, Some(100.0));
    let (dir_b, b) = run(20000.0, 1.4, None);
    assert!(dir_a && dir_b, "the far track should end a bearing");
    assert!(
        angle_between(a.into(), b.into()) < 2e-5,
        "bearings {a} and {b} differ"
    );
    // A point: 1,000 units out in 0.09 px of noise, started ten times too far
    // and at infinity.
    let (dir_a, a) = run(1000.0, 0.17, Some(10000.0));
    let (dir_b, b) = run(1000.0, 0.17, None);
    assert!(!dir_a && !dir_b, "the track should end a point");
    assert!(
        (a - b).norm() < 1e-4 * a.norm(),
        "points {a} and {b} differ"
    );
    assert!(
        (a.norm() - 1000.0).abs() < 100.0,
        "the point ended {} units out",
        a.norm()
    );
}

/// The analytic blocks of an observation of a point in inverse depth, assembled
/// into a dense Jacobian, match a central difference of the residual vector in
/// every pose slot and in `(δ₁, δ₂, δρ)`, at a finite inverse depth and at
/// `ρ = 0`, where the difference reads both sides of the bound.
#[test]
fn inverse_depth_jacobian_matches_a_difference_of_the_residual() {
    let cam = simple_pinhole(500.0);
    let (quats, trans) = fd_poses();
    let pivots = fd_pivots();
    let n_im = quats.len();
    let d_sys = 4 + 6 * n_im;
    let mut anchor = Vector3::zeros();
    for i in 0..n_im {
        anchor += camera_centre(&quats[i], &trans[i]);
    }
    anchor /= n_im as f64;
    let world = Vector3::new(0.35, -0.2, 0.4);
    let toward = (world - anchor).normalize();
    for (u0, rho0, what) in [
        (
            toward,
            1.0 / (world - anchor).norm(),
            "a finite inverse depth",
        ),
        (toward, 0.0, "the bound"),
    ] {
        let (b1, b2) = tangent_basis(&u0);
        let project = |q: &[UnitQuaternion<f64>], t: &[Vector3<f64>], u: &Vector3<f64>, rho| {
            (0..n_im)
                .map(|i| {
                    let p = inverse_depth_ray(&q[i], &t[i], u, rho, &anchor);
                    cam.ray_to_pixel([p.x, p.y, p.z]).expect("in domain")
                })
                .collect::<Vec<_>>()
        };
        // Observed pixels, offset so the residual is not identically zero.
        let uv: Vec<[f64; 2]> = project(&quats, &trans, &u0, rho0)
            .into_iter()
            .map(|(u, v)| [u + 1.3, v - 0.7])
            .collect();
        let residuals = |delta: &[f64]| -> Vec<f64> {
            let mut qq = quats.clone();
            let mut tt = trans.clone();
            for i in 0..n_im {
                let o = 4 + 6 * i;
                let step = Vector6::from_column_slice(&delta[o..o + 6]);
                (qq[i], tt[i]) = step_pose_about(&pivots[i], &quats[i], &trans[i], &step);
            }
            let u = (u0 + b1 * delta[d_sys] + b2 * delta[d_sys + 1]).normalize();
            let rho = rho0 + delta[d_sys + 2];
            project(&qq, &tt, &u, rho)
                .into_iter()
                .zip(&uv)
                .flat_map(|((u, v), o)| [u - o[0], v - o[1]])
                .collect()
        };
        let (cx, cy) = cam.principal_point();
        let lens = LinLens {
            cam: &cam,
            analytic: cam.model.supports_pixel_jacobian(),
            cx,
            cy,
            f: 500.0,
            f_image: 500.0,
            m: f64::from(cam.width.min(cam.height)),
            opt_f: false,
            opt_k1: false,
            opt_bspline: false,
            opt_pp: false,
            opt_image_f: false,
            opt_image_pp: false,
            opt_image_radial_bspline: false,
            opt_image_rolling_shutter: false,
            scanlines: None,
            rho_max: 0.0,
            n_coeffs: 0,
            d_max: 0.0,
            radial: SplineRadial::IncidenceAngle,
            slot0: 0,
        };
        let st = LinState {
            lenses: std::slice::from_ref(&lens),
            ci_cam: &vec![0; n_im],
            q: &quats,
            t: &trans,
            pivots: &pivots,
            xp: &[u0],
            bases: &[(b1, b2)],
            cp_dir: &[false],
            cp_held: &[false],
            cp_origin: &[None],
            cp_inverse: &[Some(anchor)],
            inv_depth: &[rho0],
            uv: &uv,
            n_shared: 4,
            img_cols: 6,
        };
        let mut jac = vec![vec![0.0f64; d_sys + 3]; 2 * n_im];
        for i in 0..n_im {
            let b = observation_blocks::<BASE_CAM_COLS>(&st, i, i, 0, 1e18);
            for row in 0..2 {
                for (c, &ic) in b.idx.iter().enumerate() {
                    jac[2 * i + row][ic] += b.cam_j[(row, c)];
                }
                for c in 0..3 {
                    jac[2 * i + row][d_sys + c] += b.pt_j[(row, c)];
                }
            }
        }
        let h = 1e-6;
        for col in 4..d_sys + 3 {
            let mut plus = vec![0.0; d_sys + 3];
            let mut minus = vec![0.0; d_sys + 3];
            plus[col] = h;
            minus[col] = -h;
            let rp = residuals(&plus);
            let rm = residuals(&minus);
            for row in 0..2 * n_im {
                let fd = (rp[row] - rm[row]) / (2.0 * h);
                let got = jac[row][col];
                assert!(
                    (got - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                    "{what}: J[{row}][{col}] = {got}, difference {fd}"
                );
            }
        }
        // At the bound the translation columns vanish, as a direction's do.
        if rho0 == 0.0 {
            for (row, r) in jac.iter().enumerate() {
                let i = row / 2;
                for c in 0..3 {
                    assert_eq!(r[4 + 6 * i + 3 + c], 0.0, "translation column at ρ = 0");
                }
            }
        }
    }
}

/// A track whose rays diverge, so that the inverse depth that fits them best
/// is negative (a point behind the cameras), comes out of a round's solve at
/// the bound: a direction in front of every camera that observes it, whether
/// it went in at a finite depth or at infinity. (The solve also asserts, in a
/// debug build, that no accepted inverse depth is ever negative.)
#[test]
fn an_inverse_depth_stops_at_zero() {
    let cam = simple_pinhole(500.0);
    for start_direction in [false, true] {
        let mut s = make_scene(6, 40);
        // Rays from each camera away from a point 2,000 units behind the arc:
        // about 1.5 px of divergence across it.
        let behind = Vector3::new(0.0, 0.0, 2008.0);
        let p = s.points.len();
        for i in 0..s.quats.len() {
            let c = camera_centre(&s.quats[i], &s.trans[i]);
            let d = s.quats[i] * (c - behind).normalize();
            let (u, v) = cam.ray_to_pixel([d.x, d.y, d.z]).expect("in domain");
            s.uv.push([u, v]);
            s.obs_img.push(i as u32);
            s.obs_pt.push(p as u32);
        }
        let mut is_dir = vec![false; p + 1];
        if start_direction {
            s.points.push([0.0, 0.0, -1.0]);
            is_dir[p] = true;
        } else {
            s.points.push([0.0, 0.0, -500.0]);
        }
        let cons = Constraints::all_free(p + 1);
        let anchors = free_point_anchors(
            &s.quats,
            &s.trans,
            &s.obs_img,
            &s.obs_pt,
            &vec![true; s.uv.len()],
            &cons,
            p + 1,
        );
        let mut lenses = vec![Lens::new(
            &cam, None, false, false, false, false, false, false, false, false,
        )];
        let kept: Vec<usize> = (0..s.uv.len()).collect();
        solve_lm::<BASE_CAM_COLS>(
            &mut lenses,
            &[0; 6],
            &mut [],
            None,
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &mut is_dir,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            &kept,
            &cons,
            Some(&anchors),
            1.0,
            60,
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            &Progress::none(),
        );
        assert!(
            is_dir[p],
            "the diverging track came back a position (from a direction: {start_direction})"
        );
        let d = Vector3::from(s.points[p]);
        assert!((d.norm() - 1.0).abs() < 1e-12);
        for i in 0..s.quats.len() {
            assert!((s.quats[i] * d).z < 0.0, "the bearing is behind camera {i}");
        }
        for (q, &dir) in is_dir.iter().enumerate().take(40) {
            assert!(!dir, "near point {q} reached infinity");
        }
    }
}

/// A held point's coordinate comes back to the bit, and its observations still
/// carry residuals.
#[test]
fn held_points_keep_their_coordinates_and_their_residuals() {
    let mut s = make_scene(6, 40);
    for i in 1..s.quats.len() {
        s.quats[i] = UnitQuaternion::from_scaled_axis(Vector3::new(
            0.02 * jitter(i, 601),
            0.02 * jitter(i, 602),
            0.02 * jitter(i, 603),
        )) * s.quats[i];
    }
    let mut cons = PointConstraints::all_free(s.points.len());
    let held: Vec<usize> = (0..s.points.len()).step_by(4).collect();
    for &p in &held {
        cons.hold(p);
    }
    let before = point_bits(&s.points);
    let out = run_constrained(
        &mut s,
        None,
        Some(&cons),
        FreePointPolicy::default(),
        None,
        false,
        &settings(),
    );
    let after = point_bits(&s.points);
    for &p in &held {
        assert_eq!(before[p], after[p], "held point {p} moved");
    }
    assert!(
        (0..s.points.len())
            .any(|p| cons.constraint[p] != PointConstraint::Held && before[p] != after[p]),
        "no free point moved, so the fixture proves nothing"
    );
    for k in 0..s.uv.len() {
        if held.contains(&(s.obs_pt[k] as usize)) {
            assert!(
                out.residual_norms[k].is_finite() && out.residual_norms[k] < 5.0,
                "held observation {k} has residual {}",
                out.residual_norms[k]
            );
        }
    }
}

/// An image whose only finite evidence is one held point solves its
/// translation; with the same landmark a direction, nothing carries a
/// translation Jacobian and the camera keeps its centre.
#[test]
fn one_held_finite_point_moves_a_camera_centre() {
    // Every track of the scene is a far-field direction except one landmark,
    // which every image sees.
    let build = || {
        let mut s = make_scene(4, 4);
        s.points.clear();
        s.uv.clear();
        s.obs_img.clear();
        s.obs_pt.clear();
        let ids = add_direction_tracks(&mut s, 24, 555, 0.0);
        let landmark = [0.4, -0.3, 0.6];
        let p = s.points.len();
        s.points.push(landmark);
        for i in 0..s.quats.len() {
            let c = s.quats[i] * Vector3::new(landmark[0], landmark[1], landmark[2]) + s.trans[i];
            let (u, v) = s.cam.ray_to_pixel([c.x, c.y, c.z]).expect("in domain");
            s.uv.push([u, v]);
            s.obs_img.push(i as u32);
            s.obs_pt.push(p as u32);
        }
        let mut mask = dir_mask(&s, &ids);
        mask.resize(s.points.len(), false);
        // Move one image off its truth so there is something to solve.
        s.trans[1] += Vector3::new(0.05, -0.04, 0.03);
        (s, mask, p)
    };

    let (mut held_scene, mask, p) = build();
    let mut cons = PointConstraints::all_free(held_scene.points.len());
    cons.hold(p);
    let before = centres_of(&held_scene)[1];
    let out = run_constrained(
        &mut held_scene,
        Some(&mask),
        Some(&cons),
        FreePointPolicy::default(),
        None,
        false,
        &settings(),
    );
    assert!(
        (centres_of(&held_scene)[1] - before).norm() > 1e-3,
        "the camera kept its centre with a held finite point in view"
    );
    let res: Vec<f64> = (0..held_scene.uv.len())
        .filter(|&k| held_scene.obs_pt[k] as usize == p && held_scene.obs_img[k] == 1)
        .map(|k| out.residual_norms[k])
        .collect();
    assert!(
        !res.is_empty() && res.iter().all(|r| *r < 0.5),
        "the held landmark reprojects at {res:?} px in the moved image"
    );

    // The control: the same landmark as a direction carries no translation
    // Jacobian, so the camera keeps its centre.
    let (mut dir_scene, mut all_dirs, p) = build();
    all_dirs[p] = true;
    let mut cons = PointConstraints::all_free(dir_scene.points.len());
    cons.hold(p);
    let before = centres_of(&dir_scene)[1];
    run_constrained(
        &mut dir_scene,
        Some(&all_dirs),
        Some(&cons),
        FreePointPolicy::default(),
        None,
        false,
        &settings(),
    );
    assert_centre_kept(
        (&dir_scene.quats[1], &dir_scene.trans[1]),
        &before,
        "an all-direction image",
    );
}

/// A ranged point at an infinite distance is the same solve to the bit as a
/// marked direction the solve keeps as one, which is a marked direction with
/// the crossing off: under the default crossing a marked free point is solved
/// in inverse depth and decided, where the ranged one stays a direction.
#[test]
fn an_infinite_distance_reproduces_a_marked_direction() {
    let build = || {
        let mut s = make_scene(6, 30);
        let ids = add_direction_tracks(&mut s, 10, 121, 0.2);
        for i in 1..s.quats.len() {
            s.quats[i] = UnitQuaternion::from_scaled_axis(Vector3::new(
                0.02 * jitter(i, 701),
                0.02 * jitter(i, 702),
                0.02 * jitter(i, 703),
            )) * s.quats[i];
        }
        let mask = dir_mask(&s, &ids);
        (s, mask, ids)
    };
    let (mut a, mask_a, _) = build();
    let out_a = run_constrained(
        &mut a,
        Some(&mask_a),
        None,
        FreePointPolicy::NO_CROSS,
        None,
        false,
        &settings(),
    );
    let (mut b, _, ids) = build();
    let mut cons = PointConstraints::all_free(b.points.len());
    for &p in &ids {
        cons.constrain_distance(p, f64::INFINITY, None);
    }
    let out_b = run_constrained(
        &mut b,
        None,
        Some(&cons),
        FreePointPolicy::NO_CROSS,
        None,
        false,
        &settings(),
    );
    assert_eq!(pose_bits(&a.quats, &a.trans), pose_bits(&b.quats, &b.trans));
    assert_eq!(point_bits(&a.points), point_bits(&b.points));
    assert_eq!(out_a.point_at_infinity, out_b.point_at_infinity);
    assert_eq!(
        res_bits(&out_a.residual_norms),
        res_bits(&out_b.residual_norms)
    );
}

/// A ranged point comes back at exactly its distance from the reference, read
/// at the pose the solve settled the reference camera on.
#[test]
fn a_ranged_point_sits_at_its_range_from_the_reference() {
    let centre = |q: &UnitQuaternion<f64>, t: &Vector3<f64>| -(q.inverse() * t);
    let mut s = make_scene(6, 40);
    let p = 7;
    let distance = (Vector3::new(s.points[p][0], s.points[p][1], s.points[p][2])
        - centre(&s.quats[0], &s.trans[0]))
    .norm();
    let mut cons = PointConstraints::all_free(s.points.len());
    cons.constrain_distance(p, distance, Some(DistanceReference::Image(0)));
    // Start the landmark somewhere else entirely.
    s.points[p] = [
        s.points[p][0] * 1.4 + 0.2,
        s.points[p][1] * 1.4,
        s.points[p][2] * 1.4,
    ];
    for i in 1..s.quats.len() {
        s.trans[i] += Vector3::new(0.02, -0.01, 0.03);
    }
    run_constrained(
        &mut s,
        None,
        Some(&cons),
        FreePointPolicy::default(),
        None,
        false,
        &settings(),
    );
    let got = (Vector3::new(s.points[p][0], s.points[p][1], s.points[p][2])
        - centre(&s.quats[0], &s.trans[0]))
    .norm();
    assert!(
        (got - distance).abs() <= 1e-9 * distance,
        "the ranged point came back at {got}, not {distance}"
    );
}

/// A landmark started at a wrong direction but its true distance converges to the
/// true direction, where the same track free converges to a wrong depth.
///
/// The bearing is read in the reference camera's own frame, which is what the
/// observations see and the only gauge-free statement available: a distance in
/// world units fights the adjustment's free scale gauge, so a solve carrying
/// one moves the whole reconstruction under it, which is the point of ranging
/// a point, not an artifact.
#[test]
fn a_true_distance_recovers_a_direction_a_free_point_cannot() {
    let centre = |q: &UnitQuaternion<f64>, t: &Vector3<f64>| -(q.inverse() * t);
    let build = || {
        let mut s = make_scene(6, 40);
        let far = add_far_track(&mut s, 3000.0, 1.5, 4242);
        let o = centre(&s.quats[0], &s.trans[0]);
        let truth = Vector3::new(s.points[far][0], s.points[far][1], s.points[far][2]);
        let distance = (truth - o).norm();
        let d_true = (truth - o) / distance;
        // The bearing camera 0 sees, which no gauge motion changes.
        let seen = (s.quats[0] * truth + s.trans[0]).normalize();
        // Start two degrees off in the bearing, at the right distance.
        let (b1, _) = tangent_basis(&d_true);
        let d_start = (d_true + b1 * 2.0f64.to_radians().tan()).normalize();
        let start = o + distance * d_start;
        s.points[far] = [start.x, start.y, start.z];
        (s, far, distance, seen)
    };

    let (mut ranged, far, distance, seen) = build();
    let mut cons = PointConstraints::all_free(ranged.points.len());
    cons.constrain_distance(far, distance, Some(DistanceReference::Image(0)));
    run_constrained(
        &mut ranged,
        None,
        Some(&cons),
        FreePointPolicy::default(),
        None,
        false,
        &settings(),
    );
    let x = Vector3::new(
        ranged.points[far][0],
        ranged.points[far][1],
        ranged.points[far][2],
    );
    let ang = (ranged.quats[0] * x + ranged.trans[0])
        .normalize()
        .dot(&seen)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    assert!(
        ang < 0.1,
        "the ranged landmark ended {ang}° off its bearing"
    );
    let got = (x - centre(&ranged.quats[0], &ranged.trans[0])).norm();
    assert!(
        (got - distance).abs() <= 1e-9 * distance,
        "the ranged landmark left its distance ({got} for {distance})"
    );

    let (mut free, far, distance, _) = build();
    let before = centre(&free.quats[0], &free.trans[0]);
    run_constrained(
        &mut free,
        None,
        None,
        FreePointPolicy::default(),
        None,
        false,
        &settings(),
    );
    let after = centre(&free.quats[0], &free.trans[0]);
    assert!(
        (after - before).norm() < 0.05,
        "the free solve moved its gauge, so the depths below are not comparable"
    );
    let free_distance = (Vector3::new(
        free.points[far][0],
        free.points[far][1],
        free.points[far][2],
    ) - after)
        .norm();
    let rel = (free_distance - distance).abs() / distance;
    assert!(
        rel > 0.15,
        "the free landmark recovered its depth ({free_distance} vs {distance}), \
         so the contrast the distance is for is not in this fixture"
    );
}

// ── Several cameras ─────────────────────────────────────────────────────────

/// A two-focal perspective camera: the `PINHOLE` of the two-model scene, whose
/// focal no release reaches.
fn pinhole_xy(fx: f64, fy: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: fx,
            focal_length_y: fy,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// A `SIMPLE_PINHOLE` with its own principal point.
fn simple_pinhole_pp(f: f64, cx: f64, cy: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: f,
            principal_point_x: cx,
            principal_point_y: cy,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// An `OPENCV_FISHEYE`, a model no release reaches, with enough distortion that
/// reading its pixels through a pinhole lands them many pixels off.
fn opencv_fisheye(f: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::OpenCVFisheye {
            focal_length_x: f,
            focal_length_y: f * 1.002,
            principal_point_x: 330.0,
            principal_point_y: 236.0,
            radial_distortion_k1: 0.05,
            radial_distortion_k2: -0.01,
            radial_distortion_k3: 0.002,
            radial_distortion_k4: 0.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// [`make_scene_cam`]'s arc and cloud with image `i` taken through
/// `cams[image_camera[i]]`, every observation the exact projection through its
/// own image's camera. The scene's `cam` is the first camera; a run over
/// several cameras reads `cams` instead.
fn make_scene_cams(cams: &[CameraIntrinsics], image_camera: &[u32], n_pt: usize) -> Scene {
    let n_img = image_camera.len();
    let mut s = make_scene_cam(cams[0].clone(), n_img, n_pt);
    s.uv.clear();
    s.obs_img.clear();
    s.obs_pt.clear();
    for (p, x) in s.points.iter().enumerate() {
        for i in 0..n_img {
            let cam = &cams[image_camera[i] as usize];
            let c = s.quats[i] * Vector3::new(x[0], x[1], x[2]) + s.trans[i];
            if c.z >= -0.5 {
                continue;
            }
            let Some((u, v)) = cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if !(0.0..cam.width as f64).contains(&u) || !(0.0..cam.height as f64).contains(&v) {
                continue;
            }
            s.uv.push([u, v]);
            s.obs_img.push(i as u32);
            s.obs_pt.push(p as u32);
        }
    }
    s
}

/// Every pose but the first and every point nudged off the truth, as in
/// [`make_perturbed_scene`].
fn perturb_scene(s: &mut Scene) {
    for i in 1..s.quats.len() {
        let d = Vector3::new(
            0.03 * jitter(i, 21),
            0.03 * jitter(i, 22),
            0.03 * jitter(i, 23),
        );
        s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
        s.trans[i] += Vector3::new(
            0.05 * jitter(i, 24),
            0.05 * jitter(i, 25),
            0.05 * jitter(i, 26),
        );
    }
    for (p, x) in s.points.iter_mut().enumerate() {
        for (c, xc) in x.iter_mut().enumerate() {
            *xc += 0.05 * jitter(p, 30 + c as u64);
        }
    }
}

/// [`run`] over a camera list and a per-image camera column, with every
/// release the caller asks for.
#[allow(clippy::too_many_arguments)]
fn run_cameras(
    s: &mut Scene,
    cams: &[CameraIntrinsics],
    image_camera: &[u32],
    mask: Option<&[bool]>,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    options: impl Into<Adjust>,
) -> BundleAdjustment {
    try_run_cameras(
        s,
        cams,
        image_camera,
        mask,
        opt_f,
        opt_k1,
        opt_bspline,
        options,
    )
    .unwrap()
}

/// [`run_cameras`], returning what the solve returns.
#[allow(clippy::too_many_arguments)]
fn try_run_cameras(
    s: &mut Scene,
    cams: &[CameraIntrinsics],
    image_camera: &[u32],
    mask: Option<&[bool]>,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    options: impl Into<Adjust>,
) -> Result<BundleAdjustment, BaInputError> {
    solve_every(
        &BaCameras {
            cameras: cams,
            image_camera: image_camera.into(),
            releases: None,
            image_adjustments: None,
            rolling_shutter_scanlines: None,
            bspline_trend: Some(SplineTrendOptions::default()),
        },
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
        opt_f,
        opt_k1,
        opt_bspline,
        false,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
}

/// The share of observations whose final residual is under `px`.
fn share_under(out: &BundleAdjustment, px: f64) -> f64 {
    let n = out.residual_norms.iter().filter(|&&r| r < px).count();
    n as f64 / out.residual_norms.len() as f64
}

/// Two cameras compared parameter for parameter, as bit patterns: `Debug`
/// prints the shortest decimal that reads back to the same `f64`, so two
/// equal strings are two equal sets of bits.
fn same_camera_bits(a: &CameraIntrinsics, b: &CameraIntrinsics) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

/// A scene run through `BaCameras::shared` and through an explicit one-entry
/// camera list is the same solve to the bit, under the focal release.
#[test]
fn an_explicit_one_camera_list_is_the_shared_camera() {
    let mut a = make_perturbed_scene();
    let mut b = a.clone();
    let oa = run(&mut a, true, &settings());
    let n_img = b.quats.len();
    let cams = [b.cam.clone()];
    let ob = run_cameras(
        &mut b,
        &cams,
        &vec![0; n_img],
        None,
        true,
        false,
        false,
        &settings(),
    );
    assert_bitwise_equal(&a, &oa, &b, &ob);
    assert!(same_camera_bits(&oa.cameras[0], &ob.cameras[0]));
}

/// A `PINHOLE` and an `OPENCV_FISHEYE` in one solve, images from each, from
/// perturbed poses and points: every observation read through its own lens
/// converges to sub-pixel. The same scene with every image read through the
/// pinhole does not, which is what shows each observation is read through its
/// own camera rather than through the first.
#[test]
fn two_cameras_of_different_models_each_read_through_their_own_lens() {
    let cams = [pinhole_xy(500.0, 503.0), opencv_fisheye(420.0)];
    let image_camera: Vec<u32> = (0..8).map(|i| (i % 2) as u32).collect();
    let mut s = make_scene_cams(&cams, &image_camera, 80);
    let q_true = s.quats.clone();
    perturb_scene(&mut s);
    let mut wrong = s.clone();

    let out = run_cameras(
        &mut s,
        &cams,
        &image_camera,
        None,
        false,
        false,
        false,
        &settings(),
    );
    assert!(
        share_under(&out, 0.1) > 0.99,
        "{} of the observations under 0.1 px",
        share_under(&out, 0.1)
    );
    // Rotations relative to image 0, which the free gauge does not move.
    for i in 1..s.quats.len() {
        let got = s.quats[i] * s.quats[0].inverse();
        let want = q_true[i] * q_true[0].inverse();
        let ang = got.angle_to(&want);
        assert!(ang < 1e-3, "image {i} relative rotation err {ang} rad");
    }
    // Neither model admits a release, and nothing was asked for: both cameras
    // come back as they went in.
    for (solved, input) in out.cameras.iter().zip(&cams) {
        assert!(same_camera_bits(solved, input));
    }

    let out_wrong = run_cameras(
        &mut wrong,
        &cams,
        &vec![0; image_camera.len()],
        None,
        false,
        false,
        false,
        &settings(),
    );
    assert!(
        share_under(&out_wrong, 0.5) < 0.9,
        "the fisheye's pixels fit through the pinhole: {} under 0.5 px",
        share_under(&out_wrong, 0.5)
    );
}

/// Two releasable cameras with different planted focals, both started several
/// percent off, each recover their own under `opt_f`. With one releasable and
/// one not, the releasable one moves and the other comes back bit for bit.
#[test]
fn opt_f_releases_each_camera_its_own_focal() {
    let truth = [
        simple_pinhole_pp(500.0, 320.0, 240.0),
        simple_pinhole_pp(620.0, 327.0, 235.0),
    ];
    let image_camera: Vec<u32> = (0..10).map(|i| (i % 2) as u32).collect();
    let base = make_scene_cams(&truth, &image_camera, 100);

    let mut s = base.clone();
    let started = [
        simple_pinhole_pp(500.0 * 1.05, 320.0, 240.0),
        simple_pinhole_pp(620.0 * 0.96, 327.0, 235.0),
    ];
    let out = run_cameras(
        &mut s,
        &started,
        &image_camera,
        None,
        true,
        false,
        false,
        &settings(),
    );
    for (j, want) in [500.0, 620.0].into_iter().enumerate() {
        let got = out.cameras[j].focal_lengths().0;
        assert!(
            (got - want).abs() / want < 0.01,
            "camera {j}: focal {got} (want {want})"
        );
    }

    let mut s = base.clone();
    let mixed = [
        simple_pinhole_pp(500.0 * 1.05, 320.0, 240.0),
        pinhole_xy(620.0 * 0.96, 620.0 * 0.96),
    ];
    let out = run_cameras(
        &mut s,
        &mixed,
        &image_camera,
        None,
        true,
        false,
        false,
        &settings(),
    );
    let moved = out.cameras[0].focal_lengths().0;
    assert!(
        (moved - 500.0 * 1.05).abs() > 5.0,
        "the releasable camera's focal did not move ({moved})"
    );
    assert!(
        same_camera_bits(&out.cameras[1], &mixed[1]),
        "the PINHOLE camera moved: {:?}",
        out.cameras[1]
    );
}

/// An observation's lens columns land only in its own camera's block: cameras
/// no image uses come back bit for bit under every release, whatever their
/// models admit, while the camera the images do use is solved.
#[test]
fn a_camera_with_no_observations_comes_back_bit_for_bit() {
    let mut s = make_perturbed_scene();
    let cams = [
        simple_pinhole(500.0 * 1.03),
        radial_fisheye(130.0, 0.02),
        sfmtool_fisheye(130.0, &PLANTED_BSPLINE),
    ];
    let image_camera = vec![0; s.quats.len()];
    let out = run_cameras(
        &mut s,
        &cams,
        &image_camera,
        None,
        true,
        true,
        true,
        &settings(),
    );
    assert!(same_camera_bits(&out.cameras[1], &cams[1]));
    assert!(same_camera_bits(&out.cameras[2], &cams[2]));
    let f = out.cameras[0].focal_lengths().0;
    assert!((f - 500.0).abs() < 5.0, "the used camera's focal {f}");
    assert!(
        share_under(&out, 0.1) > 0.99,
        "{} of the observations under 0.1 px",
        share_under(&out, 0.1)
    );
}

/// [`make_fisheye_scene_for`]'s rig and shell with image `i` taken through
/// `cams[image_camera[i]]`, keeping each camera's image circle out to 105°.
fn make_fisheye_scene_cams(cams: &[CameraIntrinsics], image_camera: &[u32], n_pt: usize) -> Scene {
    let n_img = image_camera.len();
    let (base, _) = make_fisheye_scene_for(cams[0].clone(), n_img, 2);
    let mut points = Vec::new();
    for p in 0..n_pt {
        let theta = std::f64::consts::PI * (0.15 + 0.7 * (p as f64) / (n_pt as f64 - 1.0));
        let phi = 2.399_963 * p as f64;
        let rad = 6.0 + 1.5 * jitter(p, 3);
        points.push([
            rad * theta.sin() * phi.cos(),
            rad * theta.cos(),
            rad * theta.sin() * phi.sin(),
        ]);
    }
    let mut s = Scene {
        points: Vec::new(),
        uv: Vec::new(),
        obs_img: Vec::new(),
        obs_pt: Vec::new(),
        ..base
    };
    for x in &points {
        let mut obs = Vec::new();
        for i in 0..n_img {
            let cam = &cams[image_camera[i] as usize];
            let c = s.quats[i] * Vector3::new(x[0], x[1], x[2]) + s.trans[i];
            let Some((u, v)) = cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            let (cx, cy) = cam.principal_point();
            if (u - cx).hypot(v - cy) > cam.focal_lengths().0 * 105.0_f64.to_radians() {
                continue;
            }
            obs.push((i as u32, [u, v]));
        }
        if obs.len() < 2 {
            continue;
        }
        let p = s.points.len() as u32;
        s.points.push(*x);
        for (i, px) in obs {
            s.uv.push(px);
            s.obs_img.push(i);
            s.obs_pt.push(p);
        }
    }
    s
}

/// One solve that releases a `k1` on one camera and a spline on another: each
/// observation's distortion columns go to its own camera, including the spline
/// instantiation's coefficient-less slots, which point at the observing
/// camera's own `k1` slot, released here on the first camera, and must add
/// nothing to it.
#[test]
fn a_k1_and_a_spline_are_released_on_two_cameras_in_one_solve() {
    let f = 130.0;
    let k1_true = 0.02;
    let truth = [
        radial_fisheye(f, k1_true),
        sfmtool_fisheye(f, &PLANTED_BSPLINE),
    ];
    let image_camera: Vec<u32> = (0..12).map(|i| (i % 2) as u32).collect();
    let mut s = make_fisheye_scene_cams(&truth, &image_camera, 200);
    let started = [radial_fisheye(f, 0.0), sfmtool_fisheye(f, &[0.0; 8])];
    let out = run_cameras(
        &mut s,
        &started,
        &image_camera,
        None,
        false,
        true,
        true,
        &settings(),
    );
    let k1 = match out.cameras[0].model {
        CameraModel::SimpleRadialFisheye {
            radial_distortion_k1,
            ..
        } => radial_distortion_k1,
        _ => unreachable!(),
    };
    assert!(
        (k1 - k1_true).abs() / k1_true < 0.1,
        "released k1 {k1} (want {k1_true})"
    );
    let spline = out.cameras[1]
        .model
        .radial_spline()
        .map(|(b, _, _)| b.to_vec())
        .unwrap();
    let map_err = worst_map_err_px(f, &spline, &PLANTED_BSPLINE, 0.05, 1.8);
    assert!(
        map_err < 0.5,
        "recovered spline map off by {map_err} px ({spline:?})"
    );
    assert!(
        share_under(&out, 0.5) > 0.99,
        "{} of the observations under 0.5 px",
        share_under(&out, 0.5)
    );
}

/// A direction a wide fisheye sees at `θ = 100°` is in front: a round keeps
/// it and it pins the rotation of an image whose only observations are such
/// directions. On a perspective camera a direction behind the image plane is
/// still left out.
#[test]
fn directions_past_ninety_degrees_are_kept_on_a_wide_fisheye() {
    let f = 130.0;
    let (mut s, _) = make_fisheye_scene_for(equidistant_native(f), 6, 90);
    let k = 2usize;
    // Image k keeps no finite observation, so its rotation rests on the
    // directions alone.
    let keep: Vec<bool> = s.obs_img.iter().map(|&i| i as usize != k).collect();
    let rows: Vec<usize> = (0..keep.len()).filter(|&r| keep[r]).collect();
    s.uv = rows.iter().map(|&r| s.uv[r]).collect();
    s.obs_img = rows.iter().map(|&r| s.obs_img[r]).collect();
    s.obs_pt = rows.iter().map(|&r| s.obs_pt[r]).collect();
    let n_finite = s.points.len();
    let rk_inv = s.quats[k].inverse();
    let mut past_ninety = Vec::new();
    for a in 0..12 {
        let phi = std::f64::consts::TAU * a as f64 / 12.0;
        let theta = 100.0_f64.to_radians();
        // Optical frame (+Z forward) to canonical (−Z forward): S = diag(1, −1, −1).
        let ray = Vector3::new(
            theta.sin() * phi.cos(),
            -(theta.sin() * phi.sin()),
            -theta.cos(),
        );
        let d = rk_inv * ray;
        let p = s.points.len() as u32;
        let mut seen = 0;
        for i in 0..s.quats.len() {
            let c = s.quats[i] * d;
            let Some((u, v)) = s.cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if (u - 240.0).hypot(v - 240.0) > f * 105.0_f64.to_radians() {
                continue;
            }
            if i == k {
                past_ninety.push(s.uv.len());
            }
            s.uv.push([u, v]);
            s.obs_img.push(i as u32);
            s.obs_pt.push(p);
            seen += 1;
        }
        assert!(seen >= 2, "direction {a} is seen {seen} times");
        s.points.push([d.x, d.y, d.z]);
    }
    assert_eq!(
        past_ninety.len(),
        12,
        "image {k} does not see every direction"
    );
    let mut mask = vec![false; n_finite];
    mask.resize(s.points.len(), true);

    // At the truth a round keeps every one of image k's observations.
    let (norms, depths) = residual_norms_depths(
        std::slice::from_ref(&s.cam),
        &vec![0; s.quats.len()],
        &s.quats,
        &s.trans,
        &s.points,
        &mask,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
    );
    for &row in &past_ninety {
        assert!(depths[row] > 0.0 && norms[row] < 1e-6, "row {row} left out");
    }

    // Image k's rotation, knocked off, comes back on the directions.
    // Were they left out, image k would have no observation and its pose would
    // pass through untouched.
    let q_true = s.quats[k];
    s.quats[k] = UnitQuaternion::from_scaled_axis(Vector3::new(0.01, -0.02, 0.015)) * q_true;
    let start = s.quats[k].angle_to(&q_true);
    let out = run_masked(&mut s, &mask, false, &settings(), 12);
    let err = s.quats[k].angle_to(&q_true);
    assert!(
        err < 0.05 * start,
        "image {k} rotation off by {err} rad from a {start} rad start"
    );
    for &row in &past_ninety {
        assert!(
            out.residual_norms[row] < 0.2,
            "row {row} ends at {} px",
            out.residual_norms[row]
        );
    }

    // A perspective camera: a direction straight behind image 0 projects
    // nowhere and has a non-positive in-front measure, so the round leaves it out.
    let p = make_scene(6, 20);
    let behind = p.quats[0].inverse() * Vector3::new(0.0, 0.0, 1.0);
    let (norms, depths) = residual_norms_depths(
        std::slice::from_ref(&p.cam),
        &[0; 6],
        &p.quats,
        &p.trans,
        &[[behind.x, behind.y, behind.z]],
        &[true],
        &[[320.0, 240.0]],
        &[0],
        &[0],
    );
    assert!(depths[0] <= 0.0, "in-front measure {}", depths[0]);
    assert_eq!(norms[0], INVALID_RESIDUAL);
}

/// The shape checks on a camera list: an index past the list, a column of the
/// wrong length, and an empty list are caller errors, refused before the
/// state moves.
#[test]
fn an_image_camera_index_past_the_list_is_refused() {
    let mut s = make_scene(4, 20);
    let cams = [s.cam.clone()];
    let start = (s.quats.clone(), s.trans.clone(), s.points.clone());
    let out = try_run_cameras(
        &mut s,
        &cams,
        &[0, 1, 0, 0],
        None,
        false,
        false,
        false,
        &settings(),
    );
    assert_eq!(
        out.unwrap_err(),
        BaInputError::CameraIndexOutOfRange {
            image: 1,
            camera: 1,
            num_cameras: 1,
        }
    );
    assert_eq!((s.quats, s.trans, s.points), start);
}

#[test]
fn an_image_camera_column_of_the_wrong_length_is_refused() {
    let mut s = make_scene(4, 20);
    let cams = [s.cam.clone()];
    let out = try_run_cameras(
        &mut s,
        &cams,
        &[0, 0, 0],
        None,
        false,
        false,
        false,
        &settings(),
    );
    assert_eq!(
        out.unwrap_err(),
        BaInputError::Length {
            array: "image_camera",
            len: 3,
            reference: "quats",
            expected: 4,
        }
    );
}

#[test]
fn an_empty_camera_list_is_refused() {
    let mut s = make_scene(4, 20);
    let out = try_run_cameras(
        &mut s,
        &[],
        &[0, 0, 0, 0],
        None,
        false,
        false,
        false,
        &settings(),
    );
    assert_eq!(out.unwrap_err(), BaInputError::NoCamera);
}

/// The observation and per-point arrays: a length that differs from what it
/// is parallel to, an index past the images or the points, and a constraint
/// the solve cannot honour are refused before the state moves.
#[test]
fn observation_and_point_arrays_out_of_shape_are_refused() {
    let base = make_scene(4, 20);
    let cams = [base.cam.clone()];
    let n_pt = base.points.len();
    let solve = |s: &mut Scene,
                 mask: Option<&[bool]>,
                 constraints: Option<&PointConstraints>,
                 protected: Option<&[bool]>| {
        solve_every(
            &BaCameras::shared(&cams[0], s.quats.len()),
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            mask,
            constraints,
            FreePointPolicy::default(),
            protected,
            DEFAULT_PROTECTED_LOSS_SCALE,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            None,
            &settings(),
            &Progress::none(),
        )
    };

    let mut s = base.clone();
    s.trans.pop();
    assert_eq!(
        solve(&mut s, None, None, None).unwrap_err(),
        BaInputError::Length {
            array: "trans",
            len: 3,
            reference: "quats",
            expected: 4,
        }
    );

    let mut s = base.clone();
    s.uv.pop();
    let n_obs = s.obs_img.len();
    assert_eq!(
        solve(&mut s, None, None, None).unwrap_err(),
        BaInputError::Length {
            array: "uv",
            len: n_obs - 1,
            reference: "obs_img",
            expected: n_obs,
        }
    );

    let mut s = base.clone();
    s.obs_pt.pop();
    assert!(matches!(
        solve(&mut s, None, None, None).unwrap_err(),
        BaInputError::Length {
            array: "obs_pt",
            ..
        }
    ));

    let mut s = base.clone();
    assert!(matches!(
        solve(&mut s, None, None, Some(&[true])).unwrap_err(),
        BaInputError::Length {
            array: "protected",
            ..
        }
    ));
    assert!(matches!(
        solve(&mut s, Some(&[false]), None, None).unwrap_err(),
        BaInputError::Length {
            array: "point_at_infinity",
            ..
        }
    ));

    let mut s = base.clone();
    s.obs_img[3] = 4;
    assert_eq!(
        solve(&mut s, None, None, None).unwrap_err(),
        BaInputError::ObservationImageOutOfRange {
            observation: 3,
            image: 4,
            num_images: 4,
        }
    );

    let mut s = base.clone();
    s.obs_pt[5] = n_pt as u32;
    assert_eq!(
        solve(&mut s, None, None, None).unwrap_err(),
        BaInputError::ObservationPointOutOfRange {
            observation: 5,
            point: n_pt as u32,
            num_points: n_pt,
        }
    );

    let mut s = base.clone();
    let start = (s.quats.clone(), s.trans.clone(), s.points.clone());
    let mut constraints = PointConstraints::all_free(n_pt);
    constraints.constrain_distance(2, -1.0, Some(DistanceReference::Image(0)));
    assert_eq!(
        solve(&mut s, None, Some(&constraints), None).unwrap_err(),
        BaInputError::PointConstraint(PointConstraintsError::NotADistance {
            point: 2,
            distance: -1.0,
        })
    );
    constraints.constrain_distance(2, 5.0, None);
    assert!(matches!(
        solve(&mut s, None, Some(&constraints), None).unwrap_err(),
        BaInputError::PointConstraint(PointConstraintsError::NoReference { point: 2, .. })
    ));
    constraints.constrain_distance(2, 5.0, Some(DistanceReference::ImageMean(Vec::new())));
    assert_eq!(
        solve(&mut s, None, Some(&constraints), None).unwrap_err(),
        BaInputError::PointConstraint(PointConstraintsError::EmptyReference { point: 2 })
    );
    constraints.constrain_distance(2, 5.0, Some(DistanceReference::Image(4)));
    assert_eq!(
        solve(&mut s, None, Some(&constraints), None).unwrap_err(),
        BaInputError::PointConstraint(PointConstraintsError::ReferenceOutOfRange {
            point: 2,
            image: 4,
            image_count: 4,
        })
    );
    constraints.constraint.pop();
    assert!(matches!(
        solve(&mut s, None, Some(&constraints), None).unwrap_err(),
        BaInputError::Length {
            array: "constraints.constraint",
            ..
        }
    ));
    assert_eq!((s.quats, s.trans, s.points), start);
}

/// One track at `distance` along a direction off the axis, observed exactly by
/// every image that images it: a point whose rays carry a depth at a fraction
/// of a pixel of noise and none at a few pixels.
fn add_mid_track(s: &mut Scene, distance: f64, j: usize) -> usize {
    let x = [
        0.25 * distance * jitter(j, 901),
        0.2 * distance * jitter(j, 902),
        -distance,
    ];
    let p = s.points.len();
    s.points.push(x);
    for i in 0..s.quats.len() {
        let c = s.quats[i] * Vector3::new(x[0], x[1], x[2]) + s.trans[i];
        if c.z >= -0.5 {
            continue;
        }
        let Some((u, v)) = s.cam.ray_to_pixel([c.x, c.y, c.z]) else {
            continue;
        };
        if !(0.0..s.cam.width as f64).contains(&u) || !(0.0..s.cam.height as f64).contains(&v) {
            continue;
        }
        s.uv.push([u, v]);
        s.obs_img.push(i as u32);
        s.obs_pt.push(p as u32);
    }
    p
}

/// A solve that stops on its iteration budget far from convergence does not
/// make points with a depth directions: the solve carries them in inverse
/// depth, and only its end decides how they are stored. With the budget to
/// converge the result is the same.
/// (Under the crossing between rounds that this replaced, the first
/// re-estimation of the three-iteration solve made at least 25 of the thirty
/// mid points directions at a level more than five times the converged one.)
#[test]
fn an_unconverged_round_keeps_points_with_depth() {
    let run = |max_iters: usize| {
        let mut s = make_scene(8, 60);
        // Thirty points 250 to 395 units out: a depth score in the hundreds
        // at a quarter of a pixel, and about one at three pixels.
        let mid: Vec<usize> = (0..30)
            .map(|j| add_mid_track(&mut s, 250.0 + 5.0 * j as f64, j))
            .collect();
        add_noise(&mut s, 0.5, 61);
        for i in 1..s.quats.len() {
            let d = Vector3::new(
                0.1 * jitter(i, 62),
                0.1 * jitter(i, 63),
                0.1 * jitter(i, 64),
            );
            s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
            s.trans[i] += Vector3::new(
                0.2 * jitter(i, 65),
                0.2 * jitter(i, 66),
                0.2 * jitter(i, 67),
            );
        }
        let out = solve_every(
            &BaCameras::shared(&s.cam, s.quats.len()),
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            None,
            None,
            CROSS,
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            None,
            &staged()
                .into_iter()
                .chain([settings_at(1.0, 4.0); 3])
                .map(|o| BundleSolveOptions { max_iters, ..o })
                .collect::<Vec<_>>(),
            &Progress::none(),
        )
        .unwrap();
        (out, mid)
    };
    for max_iters in [3, 60] {
        let (out, mid) = run(max_iters);
        let decision = out.free_point_decision.expect("a storage decision");
        assert!(decision.decided);
        assert_eq!(
            decision.to_direction, 0,
            "{max_iters} iterations: {decision:?}"
        );
        for &p in &mid {
            assert!(
                !out.point_at_infinity[p],
                "{max_iters} iterations: mid point {p} ended a direction"
            );
        }
        for p in 0..60 {
            assert!(
                !out.point_at_infinity[p],
                "{max_iters} iterations: near point {p} ended a direction"
            );
        }
    }
}

/// The fixture of [`crossing_off_matches_its_recorded_output`]:
/// finite points, directions, a far track, pixel noise, perturbed poses,
/// protected observations, a held point and a ranged one.
fn crossing_off_fixture() -> (Scene, Vec<bool>, Vec<bool>, PointConstraints) {
    let mut s = make_scene(6, 40);
    let ids = add_direction_tracks(&mut s, 8, 77, 0.2);
    add_far_track(&mut s, 1500.0, 0.0, 78);
    add_noise(&mut s, 0.3, 79);
    let mask = dir_mask(&s, &ids);
    for i in 1..s.quats.len() {
        let d = Vector3::new(
            0.02 * jitter(i, 401),
            0.02 * jitter(i, 402),
            0.02 * jitter(i, 403),
        );
        s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
        s.trans[i] += Vector3::new(
            0.04 * jitter(i, 404),
            0.04 * jitter(i, 405),
            0.04 * jitter(i, 406),
        );
    }
    let mut prot = vec![false; s.uv.len()];
    for k in (0..s.uv.len()).step_by(37) {
        prot[k] = true;
    }
    let mut cons = PointConstraints::all_free(s.points.len());
    cons.hold(3);
    let c0 = camera_centre(&s.quats[0], &s.trans[0]);
    let x5 = Vector3::new(s.points[5][0], s.points[5][1], s.points[5][2]);
    cons.constrain_distance(5, (x5 - c0).norm(), Some(DistanceReference::Image(0)));
    (s, mask, prot, cons)
}

/// With the crossing off ([`FreePointPolicy::NO_CROSS`]), the solve on
/// [`crossing_off_fixture`] (released focal, directions, protected, held and
/// ranged points) gives the sums below, recorded from it, so that any change to
/// what the kernel computes with the crossing off shows here. They are compared
/// to a relative `1e-12` rather than to the bit so that a platform's `libm`
/// rounding a transcendental differently in its last place does not fail the
/// test, which a change to the solve would do by many orders more.
#[test]
fn crossing_off_matches_its_recorded_output() {
    let (mut s, mask, prot, cons) = crossing_off_fixture();
    let out = run_constrained(
        &mut s,
        Some(&mask),
        Some(&cons),
        FreePointPolicy::NO_CROSS,
        Some(&prot),
        true,
        &settings(),
    );
    let points: f64 = s.points.iter().flatten().filter(|v| v.is_finite()).sum();
    let quats: f64 = s
        .quats
        .iter()
        .map(|q| q.w + 2.0 * q.i + 3.0 * q.j + 4.0 * q.k)
        .sum();
    let trans: f64 = s.trans.iter().map(|t| t.x + 2.0 * t.y + 3.0 * t.z).sum();
    let res: f64 = out.residual_norms.iter().filter(|r| r.is_finite()).sum();
    let got = [points, quats, trans, res, ba_focal(&out)];
    let want = [
        -1.954_310_874_188_656_3e3,
        5.915_807_506_427_151,
        -1.440_353_166_599_755_4e2,
        5.669_449_677_167_189e1,
        4.999_239_100_435_084_4e2,
    ];
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs(),
            "sum {k}: {g:e} against {w:e}"
        );
    }
    assert_eq!(out.point_at_infinity, mask);
    assert!(out.free_point_decision.is_none());
}

// ── The in-front floor and the world's scale ───────────────────────────────

/// `s` with the world scaled by `k`: every finite point and every translation
/// times `k`, so each camera centre and each camera-frame point is `k` times
/// what it was and every projection is unchanged. Directions keep their rows.
fn scaled_scene(s: &Scene, mask: &[bool], k: f64) -> Scene {
    let mut out = s.clone();
    for (p, row) in out.points.iter_mut().enumerate() {
        if !mask[p] {
            *row = [k * row[0], k * row[1], k * row[2]];
        }
    }
    for t in &mut out.trans {
        *t *= k;
    }
    out
}

/// The fixture of [`the_adjustment_does_not_depend_on_the_world_scale`]: the
/// arc scene with pixel noise, perturbed poses, a few directions and a far
/// track, so the round's selection and, under the crossing, the storage
/// decision both have work to do.
fn scale_fixture() -> (Scene, Vec<bool>) {
    let mut s = make_scene(6, 40);
    let ids = add_direction_tracks(&mut s, 6, 91, 0.2);
    add_far_track(&mut s, 1500.0, 0.0, 92);
    add_noise(&mut s, 0.3, 93);
    let mask = dir_mask(&s, &ids);
    for i in 1..s.quats.len() {
        let d = Vector3::new(
            0.01 * jitter(i, 501),
            0.01 * jitter(i, 502),
            0.01 * jitter(i, 503),
        );
        s.quats[i] = UnitQuaternion::from_scaled_axis(d) * s.quats[i];
        s.trans[i] += Vector3::new(
            0.03 * jitter(i, 504),
            0.03 * jitter(i, 505),
            0.03 * jitter(i, 506),
        );
    }
    (s, mask)
}

/// Scaling the world changes nothing the adjustment reports, under either
/// policy: the same observations survive (the same residuals, to round-off),
/// the same focal, the same representations and the same storage decision,
/// and poses and points that are the unscaled answer times the scale. At
/// `×0.01` the scene's depths are about `0.08`, under the `0.5` that an
/// in-front floor of `1e-3·f` at `f = 500` would put under them: that floor
/// left out every finite observation and left the solve at its degenerate exit.
#[test]
fn the_adjustment_does_not_depend_on_the_world_scale() {
    let (base, mask) = scale_fixture();
    for policy in [CROSS, FreePointPolicy::NO_CROSS] {
        let mut reference = base.clone();
        let want = run_constrained(
            &mut reference,
            Some(&mask),
            None,
            policy,
            None,
            true,
            &settings(),
        );
        assert!(
            want.residual_norms.iter().all(|r| r.is_finite()),
            "{policy:?}: the unscaled solve lost an observation"
        );
        for k in [0.01, 10.0, 1000.0] {
            let mut s = scaled_scene(&base, &mask, k);
            let got = run_constrained(&mut s, Some(&mask), None, policy, None, true, &settings());
            let tag = format!("{policy:?} at x{k}");
            assert_eq!(got.point_at_infinity, want.point_at_infinity, "{tag}");
            match (&got.free_point_decision, &want.free_point_decision) {
                (Some(g), Some(w)) => {
                    assert_eq!(
                        (g.to_finite, g.to_direction, g.decided),
                        (w.to_finite, w.to_direction, w.decided),
                        "{tag}"
                    );
                }
                (None, None) => {}
                (g, w) => panic!("{tag}: decision {g:?} against {w:?}"),
            }
            let (fg, fw) = (ba_focal(&got), ba_focal(&want));
            assert!(
                (fg - fw).abs() <= 1e-7 * fw,
                "{tag}: focal {fg} against {fw}"
            );
            for (r, (g, w)) in got
                .residual_norms
                .iter()
                .zip(&want.residual_norms)
                .enumerate()
            {
                assert!(
                    (g - w).abs() <= 1e-6,
                    "{tag}: residual {r}: {g} against {w}"
                );
            }
            // Poses and points are compared in camera 0's frame, which takes
            // out the rotation and translation of the world: the adjustment
            // leaves those free, and the solve's stopping point along them
            // moves with round-off, which scaling the world changes. The
            // scale of the world is free too, and it is compared, against `k`,
            // to the same tolerance as everything else.
            let frame =
                |q: &[UnitQuaternion<f64>], t: &[Vector3<f64>], x: Vector3<f64>| q[0] * x + t[0];
            let mut worst_rot = 0.0f64;
            let mut worst_pos = 0.0f64;
            for i in 0..s.quats.len() {
                let g = s.quats[i] * s.quats[0].inverse();
                let w = reference.quats[i] * reference.quats[0].inverse();
                worst_rot = worst_rot.max(g.angle_to(&w));
                let g = frame(&s.quats, &s.trans, camera_centre(&s.quats[i], &s.trans[i])) / k;
                let w = frame(
                    &reference.quats,
                    &reference.trans,
                    camera_centre(&reference.quats[i], &reference.trans[i]),
                );
                worst_pos = worst_pos.max((g - w).norm() / w.norm().max(1.0));
            }
            for (p, (g, w)) in s.points.iter().zip(&reference.points).enumerate() {
                let g = Vector3::new(g[0], g[1], g[2]);
                let w = Vector3::new(w[0], w[1], w[2]);
                let (g, w) = if got.point_at_infinity[p] {
                    (s.quats[0] * g, reference.quats[0] * w)
                } else {
                    (
                        frame(&s.quats, &s.trans, g) / k,
                        frame(&reference.quats, &reference.trans, w),
                    )
                };
                worst_pos = worst_pos.max((g - w).norm() / w.norm().max(1.0));
            }
            // Positions get the looser bound: the far track's depth is the
            // least constrained coordinate in the scene, and where the solve
            // stops along it moves by a few parts in 1e7 at `x1000`.
            assert!(worst_rot <= 1e-9, "{tag}: rotation {worst_rot:e}");
            assert!(worst_pos <= 1e-6, "{tag}: position {worst_pos:e}");
        }
    }
}

/// One camera-0 observation of each of `points`, at its exact projection,
/// read through a round's test at the scene's own state: whether the test
/// keeps each. The scene's own observations set the scale.
fn in_front_gate(s: &Scene, points: &[Vector3<f64>]) -> Vec<bool> {
    let mut all_points = s.points.clone();
    let mut uv = s.uv.clone();
    let mut obs_img = s.obs_img.clone();
    let mut obs_pt = s.obs_pt.clone();
    let mut probe = Vec::new();
    for x in points {
        let c = s.quats[0] * x + s.trans[0];
        // The exact projection where the model has one; the principal point
        // for a point behind the camera, which has none.
        let px = s
            .cam
            .ray_to_pixel([c.x, c.y, c.z])
            .map_or([320.0, 240.0], |(u, v)| [u, v]);
        probe.push(uv.len());
        all_points.push([x.x, x.y, x.z]);
        uv.push(px);
        obs_img.push(0);
        obs_pt.push(all_points.len() as u32 - 1);
    }
    let is_dir = vec![false; all_points.len()];
    let (norms, depths) = residual_norms_depths(
        std::slice::from_ref(&s.cam),
        &vec![0; s.quats.len()],
        &s.quats,
        &s.trans,
        &all_points,
        &is_dir,
        &uv,
        &obs_img,
        &obs_pt,
    );
    let floor = in_front_floor(&depths, &is_dir, &obs_pt);
    probe
        .iter()
        .map(|&k| norms[k] < 1.0 && depths[k] > floor)
        .collect()
}

/// The floor is the shared median of the positive in-front measures of finite
/// points: an even count averages the two middle measures, and directions,
/// measures at or behind zero and non-finite ones are left out.
#[test]
fn the_in_front_floor_is_a_fraction_of_the_median_measure() {
    let depths = [4.0, 1.0, -5.0, 3.0, f64::NAN, 2.0, 100.0];
    let is_dir = [false, false, false, false, false, false, true];
    let obs_pt: Vec<u32> = (0..7).collect();
    let floor = in_front_floor(&depths, &is_dir, &obs_pt);
    assert_eq!(floor, IN_FRONT_FLOOR_FRACTION * 2.5);
    assert_eq!(in_front_floor(&[-1.0], &[false], &[0]), 0.0);
}

/// The floor still does its job: a point on a camera's centre, a billionth of
/// the scene's median depth in front of it, is left out, and so is one behind
/// it; a point a thousandth of the median depth in front, which is a position
/// and not a singularity, is kept. The verdicts are the same at every world
/// scale.
#[test]
fn the_in_front_floor_leaves_out_a_camera_centre_and_keeps_a_near_point() {
    let base = make_scene(6, 40);
    let mask = vec![false; base.points.len()];
    for k in [0.01, 1.0, 10.0, 1000.0] {
        let s = scaled_scene(&base, &mask, k);
        let centre = camera_centre(&s.quats[0], &s.trans[0]);
        // Camera 0's viewing direction in the world, a little off its axis so
        // the probes are not all on the principal point.
        let ahead = s.quats[0].inverse() * Vector3::new(0.05, -0.03, -1.0).normalize();
        // The arc scene's median depth is about 8, the cameras' radius.
        let median = 8.0 * k;
        let gate = in_front_gate(
            &s,
            &[
                centre + ahead * (1e-9 * median),
                centre - ahead * (1e-3 * median),
                centre + ahead * (1e-3 * median),
            ],
        );
        assert_eq!(gate, [false, false, true], "at x{k}");
    }
}

/// The arc scene at its exact state plus one point at `range` along a ray of
/// camera 0, observed by cameras 0 and 1 at its exact projections, camera 1's
/// moved 2 px so that solving the point moves it. Run with the crossing off:
/// whether the solve kept the camera-0 observation, and the result's residual
/// for the camera-1 one.
fn solve_with_a_point_near_camera_0(range: f64) -> (bool, f64) {
    let mut s = make_scene(6, 40);
    let centre = camera_centre(&s.quats[0], &s.trans[0]);
    let ahead = s.quats[0].inverse() * Vector3::new(0.05, -0.03, -1.0).normalize();
    let x = centre + ahead * range;
    let p = s.points.len();
    s.points.push([x.x, x.y, x.z]);
    let (k0, mut k1) = (s.uv.len(), 0);
    for i in [0usize, 1] {
        let c = s.quats[i] * x + s.trans[i];
        let (u, v) = s
            .cam
            .ray_to_pixel([c.x, c.y, c.z])
            .expect("the point is in front of cameras 0 and 1");
        let shift = if i == 1 { 2.0 } else { 0.0 };
        k1 = s.uv.len();
        s.uv.push([u + shift, v]);
        s.obs_img.push(i as u32);
        s.obs_pt.push(p as u32);
    }
    let out = run_constrained(
        &mut s,
        None,
        None,
        FreePointPolicy::NO_CROSS,
        None,
        false,
        &settings_at(1.0, 8.0),
    );
    let kept = &out.final_round.expect("a round ran").kept;
    (kept.contains(&k0), out.residual_norms[k1])
}

/// Through the whole solve: a point a billionth of the scene's median depth
/// (about 8) in front of camera 0's centre has that observation left out by
/// the in-front floor. The same point a thousandth of the median depth out
/// keeps it, and is solved, which takes its camera-1 residual to nothing.
#[test]
fn the_in_front_floor_leaves_out_an_observation_on_a_camera_centre() {
    let (kept, _) = solve_with_a_point_near_camera_0(1e-9 * 8.0);
    assert!(!kept, "the observation on the centre was solved over");
    let (kept, residual) = solve_with_a_point_near_camera_0(1e-3 * 8.0);
    assert!(kept, "the near observation was left out");
    assert!(
        residual < 0.1,
        "the near point was not solved: camera-1 residual {residual}"
    );
}

/// A scene of `n_img` arc cameras and one free track, seen by every camera, for
/// calling the between-round re-estimation directly: the track's keypoints are
/// the projections of `x` (a position, or a direction where `dir`), with
/// `offsets[i]` pixels added to image `i`'s.
fn one_track(n_img: usize, x: [f64; 3], dir: bool, offsets: &[[f64; 2]]) -> Scene {
    let mut s = make_scene(n_img, 0);
    s.points.push(x);
    for (i, offset) in offsets.iter().enumerate().take(n_img) {
        let v = Vector3::from(x);
        let c = if dir {
            s.quats[i] * v
        } else {
            s.quats[i] * v + s.trans[i]
        };
        let (u, w) = s.cam.ray_to_pixel([c.x, c.y, c.z]).expect("in view");
        s.uv.push([u + offset[0], w + offset[1]]);
        s.obs_img.push(i as u32);
        s.obs_pt.push(0);
    }
    s
}

/// [`reestimate_points`] under the crossing on a [`Scene`]'s state, with the
/// point handed in at `row` (a direction where `dir`); the row and the
/// representation it starts the next round with.
fn reestimate(
    s: &Scene,
    row: [f64; 3],
    dir: bool,
    trim_px: f64,
    min_track: usize,
) -> ([f64; 3], bool) {
    let mut points = vec![row];
    let mut is_dir = vec![dir];
    reestimate_points(
        std::slice::from_ref(&s.cam),
        &vec![0; s.quats.len()],
        &s.quats,
        &s.trans,
        &mut points,
        &mut is_dir,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        &Constraints::all_free(1),
        Some(trim_px),
        min_track,
    );
    (points[0], is_dir[0])
}

/// Each observation's residual norm with the track at `row`.
fn track_residuals(s: &Scene, row: [f64; 3], dir: bool) -> Vec<f64> {
    residual_norms_depths(
        std::slice::from_ref(&s.cam),
        &vec![0; s.quats.len()],
        &s.quats,
        &s.trans,
        &[row],
        &[dir],
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
    )
    .0
}

/// A rough start can leave a position whose every starting state puts most of
/// its track past the re-estimation's bound (the passes' mismatch bound). The
/// mean ray then costs least by reprojecting one observation under the bound,
/// which is too few for the track test to re-admit the point, so taking it
/// would hand the caller a direction the test never read. The position
/// stands; with a `min_track` of one the same ray is taken.
#[test]
fn a_change_of_representation_needs_min_track_observations_under_the_bound() {
    // A far direction, its keypoints pushed 30 px apart in alternating
    // directions in every image but the first.
    let d = Vector3::new(0.05, -0.04, -1.0).normalize();
    let offsets = [
        [0.0, 0.0],
        [30.0, 0.0],
        [-30.0, 0.0],
        [0.0, 30.0],
        [0.0, -30.0],
    ];
    let s = one_track(5, [d.x, d.y, d.z], true, &offsets);
    // The position the last round left, a little in front of the cameras,
    // where every observation reprojects past the bound.
    let here = [0.6, 0.5, 2.0];
    let trim = 12.0;
    let capped = |r: &[f64]| r.iter().map(|x| x.min(trim).powi(2)).sum::<f64>();
    let now = track_residuals(&s, here, false);
    assert!(now.iter().all(|&r| r > trim), "residuals here {now:?}");
    let ray = Vector3::new(0.0, 0.0, 0.0)
        + (0..5)
            .map(|i| {
                let r = s.cam.pixel_to_ray(s.uv[i][0], s.uv[i][1]).unwrap();
                s.quats[i].inverse() * Vector3::new(r[0], r[1], r[2]).normalize()
            })
            .sum::<Vector3<f64>>();
    let ray = ray.normalize();
    let at_ray = track_residuals(&s, [ray.x, ray.y, ray.z], true);
    assert!(
        capped(&at_ray) < capped(&now),
        "the mean ray should cost less"
    );
    assert_eq!(
        at_ray.iter().filter(|&&r| r < trim).count(),
        1,
        "residuals at the mean ray {at_ray:?}"
    );

    let (row, dir) = reestimate(&s, here, false, trim, 2);
    assert!(!dir, "the position became a direction on one observation");
    if row != here {
        // The midpoint is the other state a position can move to.
        assert!(row.iter().all(|v| v.is_finite()));
    }
    let (_, dir) = reestimate(&s, here, false, trim, 1);
    assert!(dir, "with a min_track of one the mean ray is taken");
}

/// The re-estimation's choice reads each residual capped at its bound, not at
/// a fraction of it: a state whose every observation sits a few pixels out
/// beats one that fits all but one observation exactly and the last a bound's
/// width out, though a cap a quarter of the bound, or of a pixel, would choose
/// the other.
#[test]
fn the_re_estimation_caps_residuals_at_its_bound() {
    // About 4 px a residual against a quarter-trim cap; about 1.3 px against
    // a 1 px cap.
    for (n, outlier, shift, trim) in [(6, 24.0, 0.0615, 12.0), (12, 15.0, 0.02, 12.0)] {
        let x = [0.2, -0.1, 0.3];
        let mut offsets = vec![[0.0, 0.0]; n];
        offsets[0] = [outlier, 0.0];
        let s = one_track(n, x, false, &offsets);
        // The midpoint, taken from no estimate.
        let (mid, mid_dir) = reestimate(&s, [f64::NAN; 3], false, trim, 2);
        assert!(!mid_dir);
        // The state the last round left: the point moved across the arc.
        let here = [x[0], x[1] + shift, x[2]];
        let capped = |r: &[f64], cap: f64| r.iter().map(|v| v.min(cap).powi(2)).sum::<f64>();
        let now = track_residuals(&s, here, false);
        let at_mid = track_residuals(&s, mid, false);
        assert!(
            capped(&now, trim) < capped(&at_mid, trim),
            "n {n}: here {now:?}, midpoint {at_mid:?}"
        );
        let other_cap = if n == 6 { trim / 4.0 } else { 1.0 };
        assert!(
            capped(&at_mid, other_cap) < capped(&now, other_cap),
            "n {n}: here {now:?}, midpoint {at_mid:?} at a cap of {other_cap}"
        );
        let (row, dir) = reestimate(&s, here, false, trim, 2);
        assert_eq!((row, dir), (here, false), "n {n}: the midpoint was taken");
    }
}

/// A point the decision cannot score is stored in the representation the
/// caller handed it in, not one the rounds left it in: here a position handed
/// in that the rounds left a direction comes back the position, and is counted
/// as unscored.
#[test]
fn an_unscored_point_keeps_the_representation_it_was_handed_in() {
    let s = make_scene(6, 1);
    let handed_in = s.points[0];
    let mut points = vec![[0.0, 0.0, -1.0]];
    let mut is_dir = vec![true];
    let unscored = decide_free_points(
        std::slice::from_ref(&s.cam),
        &vec![0; s.quats.len()],
        &s.quats,
        &s.trans,
        &mut points,
        &mut is_dir,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        &[],
        &Constraints::all_free(1),
        0.5,
        &[handed_in],
        &[false],
    );
    assert_eq!(unscored, vec![true]);
    assert_eq!((points[0], is_dir[0]), (handed_in, false));

    // And the other way: a direction handed in that the rounds left a
    // position comes back the direction.
    let handed_in = [0.0, 0.6, -0.8];
    let mut points = vec![s.points[0]];
    let mut is_dir = vec![false];
    let unscored = decide_free_points(
        std::slice::from_ref(&s.cam),
        &vec![0; s.quats.len()],
        &s.quats,
        &s.trans,
        &mut points,
        &mut is_dir,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        &[],
        &Constraints::all_free(1),
        0.5,
        &[handed_in],
        &[true],
    );
    assert_eq!(unscored, vec![true]);
    assert_eq!((points[0], is_dir[0]), (handed_in, true));
}

/// The guard on a change of representation covers the midpoint as well as the
/// mean ray: a direction whose midpoint, a position, costs least by bringing
/// one of five observations under the bound stays a direction, and becomes the
/// midpoint with a `min_track` of one.
#[test]
fn a_midpoint_in_the_other_representation_needs_min_track_observations_too() {
    let offsets = [
        [0.0, 0.0],
        [20.0, 0.0],
        [-20.0, 0.0],
        [0.0, 20.0],
        [0.0, -20.0],
    ];
    let s = one_track(5, [0.3, -0.2, 5.0], false, &offsets);
    let trim = 12.0;
    // The direction the last round left, far off every ray.
    let here = [0.6, 0.6, -0.5];
    let capped = |r: &[f64]| r.iter().map(|x| x.min(trim).powi(2)).sum::<f64>();
    let (mid, mid_dir) = reestimate(&s, [f64::NAN; 3], true, trim, 2);
    assert!(!mid_dir, "the midpoint should be a position");
    let at_mid = track_residuals(&s, mid, false);
    let now = track_residuals(&s, here, true);
    assert!(capped(&at_mid) < capped(&now), "{at_mid:?} against {now:?}");
    assert_eq!(
        at_mid.iter().filter(|&&r| r < trim).count(),
        1,
        "{at_mid:?}"
    );

    let (row, dir) = reestimate(&s, here, true, trim, 2);
    assert!(dir, "the direction became a position on one observation");
    assert_eq!(row, here);
    let (row, dir) = reestimate(&s, here, true, trim, 1);
    assert!(!dir, "with a min_track of one the midpoint is taken");
    assert_eq!(row, mid);
}

/// The kernel's progress names the unscored points after the decision's
/// counts, and says nothing of them when there are none.
#[test]
fn the_progress_line_counts_the_unscored_points() {
    let lines = |s: &mut Scene| {
        let said = std::sync::Mutex::new(Vec::new());
        let sink = |event: crate::progress::Event<'_>| {
            if let crate::progress::Event::Message { text, .. } = event {
                said.lock().unwrap().push(text.to_string());
            }
        };
        solve_every(
            &BaCameras::shared(&s.cam, s.quats.len()),
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            None,
            None,
            CROSS,
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            None,
            &settings_at(1.0, 25.0),
            &Progress::to(&sink),
        )
        .unwrap();
        said.into_inner().unwrap()
    };
    let mut clean = make_scene(4, 30);
    let said = lines(&mut clean);
    let line = said
        .iter()
        .find(|t| t.starts_with("free points decided at noise "))
        .expect("the decision line");
    assert!(!line.contains("not scored"), "{line}");
    // One track the guard leaves a single kept observation of, as in
    // `a_track_the_guard_starves_is_not_scored`.
    let mut s = make_scene(4, 30);
    let victim = s.obs_pt[0] as usize;
    for k in 1..s.uv.len() {
        if s.obs_pt[k] as usize == victim {
            s.uv[k][0] += 500.0;
        }
    }
    let said = lines(&mut s);
    let line = said
        .iter()
        .find(|t| t.starts_with("free points decided at noise "))
        .expect("the decision line");
    assert!(
        line.contains(" to directions, 1 not scored: too few kept observations"),
        "{line}"
    );
}

/// The focal release set is pinned for every registered model, so a change to
/// it is a deliberate edit to this list as well.
#[test]
fn focal_is_releasable_is_pinned_for_every_model() {
    const RELEASABLE: &[&str] = &[
        "SIMPLE_PINHOLE",
        "SIMPLE_FISHEYE",
        "SIMPLE_RADIAL_FISHEYE",
        "SFMTOOL_FISHEYE",
        "SFMTOOL_PINHOLE",
    ];
    for cam in crate::camera::intrinsics::tests::all_cameras() {
        let name = cam.model_name();
        assert_eq!(
            focal_is_releasable(&cam.model),
            RELEASABLE.contains(&name),
            "{name}"
        );
    }
}

// ── The held-distortion retry at the step guard ─────────────────────────────

/// Folds back every observation of the images `imgs` take whose pixel radius
/// about `(240, 240)` is past `r0`: radius `r` goes to `r0 − 1.5·(r − r0)`. No
/// monotone lens images a scene that way, so a distortion fitted to these
/// observations folds, and its full step crosses the guard.
fn fold_the_rim(s: &mut Scene, imgs: impl Fn(u32) -> bool, r0: f64) {
    for (px, &i) in s.uv.iter_mut().zip(&s.obs_img) {
        let (dx, dy) = (px[0] - 240.0, px[1] - 240.0);
        let r = dx.hypot(dy);
        if imgs(i) && r > r0 {
            let k = (r0 - 1.5 * (r - r0)) / r;
            *px = [240.0 + k * dx, 240.0 + k * dy];
        }
    }
}

/// One plain least-squares round (no guard, a loss scale far above every
/// residual) over `cams`, with the focal and the distortion released, and the
/// messages the solve said.
fn run_at_the_guard(
    s: &mut Scene,
    cams: &[CameraIntrinsics],
    image_camera: &[u32],
    max_iters: usize,
) -> (BundleAdjustment, Vec<String>) {
    let said = std::sync::Mutex::new(Vec::new());
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Message { text, .. } = event {
            said.lock().unwrap().push(text.to_string());
        }
    };
    let out = solve_every(
        &BaCameras {
            cameras: cams,
            image_camera: image_camera.into(),
            releases: None,
            image_adjustments: None,
            rolling_shutter_scanlines: None,
            bspline_trend: Some(SplineTrendOptions::default()),
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        CROSS,
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        true,
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        &BundleSolveOptions {
            max_iters,
            ..settings_at(1e4, 1e6)
        },
        &Progress::to(&sink),
    )
    .unwrap();
    (out, said.into_inner().unwrap())
}

/// The spline coefficients of camera `j` of a solve.
fn spline_of(out: &BundleAdjustment, j: usize) -> Vec<f64> {
    out.cameras[j]
        .model
        .radial_spline()
        .map(|(b, _, _)| b.to_vec())
        .unwrap()
}

/// Whether any pose of `s` differs from `quats`/`trans`.
fn poses_moved(s: &Scene, quats: &[UnitQuaternion<f64>], trans: &[Vector3<f64>]) -> bool {
    pose_bits(&s.quats, &s.trans) != pose_bits(quats, trans)
}

/// A first iteration whose full step folds the spline takes the step again at
/// the same damping with the spline held: the spline comes back bit for bit,
/// and the focal and the poses moved. Raising the damping until the spline
/// step fits instead, as the guard did before the retry, moves the spline.
#[test]
fn an_inadmissible_spline_step_is_retried_with_the_spline_held() {
    let f = 130.0;
    let cam = sfmtool_fisheye(f, &[0.0; 8]);
    let (mut s, _) = make_fisheye_scene_for(cam.clone(), 8, 140);
    fold_the_rim(&mut s, |_| true, 170.0);
    perturb_scene(&mut s);
    let (quats, trans) = (s.quats.clone(), s.trans.clone());
    let image_camera = vec![0u32; s.quats.len()];
    let (out, _) = run_at_the_guard(&mut s, std::slice::from_ref(&cam), &image_camera, 1);
    assert_eq!(
        res_bits(&spline_of(&out, 0)),
        res_bits(&[0.0; 8]),
        "the spline moved: {:?}",
        spline_of(&out, 0)
    );
    assert!(poses_moved(&s, &quats, &trans), "the poses did not move");
    assert_ne!(ba_focal(&out), f, "the focal did not move");
}

/// Of two cameras, only the one whose spline step folds is held: the other
/// camera's spline moves in the same step.
#[test]
fn only_the_camera_whose_spline_folds_is_held() {
    let f = 130.0;
    let cams = [sfmtool_fisheye(f, &[0.0; 8]), sfmtool_fisheye(f, &[0.0; 8])];
    let image_camera: Vec<u32> = (0..12).map(|i| (i % 2) as u32).collect();
    // The second camera images through the planted spline, so its own step has
    // somewhere to go.
    let truth = [
        sfmtool_fisheye(f, &[0.0; 8]),
        sfmtool_fisheye(f, &PLANTED_BSPLINE),
    ];
    let mut s = make_fisheye_scene_cams(&truth, &image_camera, 200);
    fold_the_rim(&mut s, |i| i % 2 == 0, 170.0);
    perturb_scene(&mut s);
    let (out, _) = run_at_the_guard(&mut s, &cams, &image_camera, 1);
    assert_eq!(
        res_bits(&spline_of(&out, 0)),
        res_bits(&[0.0; 8]),
        "the folding camera's spline moved: {:?}",
        spline_of(&out, 0)
    );
    assert!(
        spline_of(&out, 1).iter().any(|&c| c != 0.0),
        "the other camera's spline did not move"
    );
}

/// The same retry holds a `k1` whose step folds the imaged field.
#[test]
fn an_inadmissible_k1_step_is_retried_with_k1_held() {
    let f = 130.0;
    let cam = radial_fisheye(f, 0.0);
    let (mut s, _) = make_fisheye_scene_for(cam.clone(), 8, 140);
    fold_the_rim(&mut s, |_| true, 170.0);
    perturb_scene(&mut s);
    let (quats, trans) = (s.quats.clone(), s.trans.clone());
    let image_camera = vec![0u32; s.quats.len()];
    let (out, _) = run_at_the_guard(&mut s, std::slice::from_ref(&cam), &image_camera, 1);
    assert_eq!(
        ba_k1(&out).to_bits(),
        0.0f64.to_bits(),
        "k1 moved: {}",
        ba_k1(&out)
    );
    assert!(poses_moved(&s, &quats, &trans), "the poses did not move");
    assert_ne!(ba_focal(&out), f, "the focal did not move");
}

/// A round whose poses and points settle while the spline is held at its step
/// guard is not reported as converged, and the progress stream names the held
/// camera, both at the round and in the decision line. Within the round's
/// budget, 200 iterations, 181 of 200 starts drawn as this one is settle; the
/// others run out of iterations.
#[test]
fn a_round_settled_at_the_guard_is_not_converged() {
    let f = 130.0;
    let cam = sfmtool_fisheye(f, &[0.0; 8]);
    let (mut s, _) = make_fisheye_scene_for(cam.clone(), 8, 140);
    fold_the_rim(&mut s, |_| true, 170.0);
    perturb_scene(&mut s);
    let image_camera = vec![0u32; s.quats.len()];
    let (out, said) = run_at_the_guard(&mut s, std::slice::from_ref(&cam), &image_camera, 200);
    let decision = out.free_point_decision.expect("a decision");
    assert!(!decision.converged, "{decision:?}");
    assert_eq!(out.rounds.len(), 1);
    assert_eq!(out.rounds[0].end, RoundEnd::SettledAtGuard);
    assert!(
        said.iter().any(|t| t
            .starts_with("the round settled with a distortion held at its step guard: camera 0 (spline end slope ")),
        "{said:?}"
    );
    assert!(
        said.iter()
            .any(|t| t.starts_with("free points decided at noise ")
                && t.ends_with(
                    "; the final round settled with a distortion held at its step guard"
                )),
        "{said:?}"
    );
    // The retry never returns a folded spline.
    assert!(bspline_is_monotone(&ba_bspline(&out), THETA_MAX, THETA_MAX));
}

/// The result tells a round that settled at the guard from one that ran out
/// of iterations and from one that converged: the folded-rim round cut off
/// after one iteration is `Stopped`, and the same scene unfolded, its focal
/// and spline released, converges.
#[test]
fn round_reports_tell_a_round_at_the_guard_from_one_out_of_iterations() {
    let f = 130.0;
    let cam = sfmtool_fisheye(f, &[0.0; 8]);
    let (mut s, _) = make_fisheye_scene_for(cam.clone(), 8, 140);
    let mut folded = s.clone();
    fold_the_rim(&mut folded, |_| true, 170.0);
    perturb_scene(&mut folded);
    let image_camera = vec![0u32; s.quats.len()];
    let (out, _) = run_at_the_guard(&mut folded, std::slice::from_ref(&cam), &image_camera, 1);
    assert_eq!(out.rounds.len(), 1);
    let round = out.rounds[0];
    assert_eq!(round.end, RoundEnd::Stopped);
    // The perturbed scene's one iteration took a step, which lowered the cost.
    assert!(
        round.cost.is_finite() && round.cost < round.start_cost,
        "{round:?}"
    );
    let (out, _) = run_at_the_guard(&mut s, std::slice::from_ref(&cam), &image_camera, 60);
    assert_eq!(out.rounds.len(), 1);
    let round = out.rounds[0];
    assert_eq!(round.end, RoundEnd::Converged);
    // The scene is exact, so the converged round starts and ends at a cost
    // of zero to rounding; it kept observations, and weighed no per-image
    // prior, since no camera releases a per-image parameter.
    assert!(
        round.start_cost < 1e-9 && round.cost <= round.start_cost,
        "{round:?}"
    );
    assert!(
        round.kept_observations > 0 && round.kept_observations <= s.uv.len(),
        "{round:?}"
    );
    assert_eq!(round.sigma_px, None);
}

// ── A released spline's weakly supported tail ───────────────────────────────

/// Domain end of the tail fixture's spline. The pinhole scenes keep
/// observations out to `ρ = RHO_LIMIT`, which with 20 coefficients is inside
/// the last knot span, as on the reconstruction this case was found on.
const TAIL_RHO_MAX: f64 = 0.835;

/// The tail fixture's coefficient count.
const TAIL_N: usize = 20;

/// Where the last knot span starts: the last coefficient's basis function is
/// zero below it.
const TAIL_LAST_SPAN: f64 = TAIL_RHO_MAX * (TAIL_N - 2) as f64 / (TAIL_N - 1) as f64;

/// The starting tail: the last three coefficients of the reconstruction this
/// case was found on, monotone, with an end slope of 5.61 here.
const TAIL_WILD: [f64; 3] = [0.0163, -0.0075, 0.0601];

/// A 20-coefficient `SFMTOOL_PINHOLE` on the pinhole scenes' 480 × 480 frame,
/// its domain ending at [`TAIL_RHO_MAX`].
fn tail_pinhole(f: f64, bspline: &[f64]) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SfmtoolPinhole {
            focal_length: f,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            bspline_rho_max: TAIL_RHO_MAX,
            bspline: bspline.to_vec(),
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    }
}

/// The tail fixture: a pinhole scene of 10 images and `n_pt` points through a
/// lens with no distortion (`f = 250`), whose observations thin out toward the
/// domain end, the last four knot spans holding at most 1, 3, 12 and 30 of
/// them from the end, with ±0.3 px of noise drawn from `salt`. The scene's
/// camera carries [`TAIL_WILD`] as its last three coefficients, and the poses
/// and points are settled with that lens held by one plain solve.
fn tail_scene(n_pt: usize, salt: u64) -> Scene {
    let f = 250.0;
    let (mut s, _) = make_pinhole_scene_for(tail_pinhole(f, &[0.0; TAIL_N]), 10, n_pt);
    // The truth has no distortion, so a pixel radius is `f·ρ`.
    const CAPS: [usize; 4] = [1, 3, 12, 30];
    let span = TAIL_RHO_MAX / (TAIL_N - 1) as f64;
    let mut count = [0usize; CAPS.len()];
    let kept: Vec<usize> = (0..s.uv.len())
        .filter(|&k| {
            let rho = (s.uv[k][0] - 240.0).hypot(s.uv[k][1] - 240.0) / f;
            let from_end = ((TAIL_RHO_MAX - rho) / span).floor() as usize;
            if from_end >= CAPS.len() {
                return true;
            }
            count[from_end] += 1;
            count[from_end] <= CAPS[from_end]
        })
        .collect();
    assert!(
        count.iter().zip(CAPS).all(|(&c, cap)| c >= cap),
        "{count:?}"
    );
    s.uv = kept.iter().map(|&k| s.uv[k]).collect();
    s.obs_img = kept.iter().map(|&k| s.obs_img[k]).collect();
    s.obs_pt = kept.iter().map(|&k| s.obs_pt[k]).collect();
    add_noise(&mut s, 0.3, salt);
    let mut wild = [0.0; TAIL_N];
    wild[TAIL_N - 3..].copy_from_slice(&TAIL_WILD);
    assert!(bspline_is_monotone(&wild, TAIL_RHO_MAX, TAIL_RHO_MAX));
    s.cam = tail_pinhole(f, &wild);
    run_bspline(&mut s, false, false, &settings());
    s
}

/// The median of a solve's finite residual norms, in pixels.
fn median_residual(out: &BundleAdjustment) -> f64 {
    let mut r: Vec<f64> = out
        .residual_norms
        .iter()
        .copied()
        .filter(|r| r.is_finite())
        .collect();
    r.sort_by(f64::total_cmp);
    r[r.len() / 2]
}

/// The tail fixture's end slope `1 + δ'(d_max)`, where the spline meets the
/// monotonicity limit at 0.
fn tail_end_slope(bspline: &[f64]) -> f64 {
    1.0 + bspline_delta_deriv(bspline, TAIL_RHO_MAX, TAIL_RHO_MAX).1
}

/// The largest normalized radius `ρ` at which the scene's current poses and
/// points place an observation.
fn outermost_rho(s: &Scene) -> f64 {
    s.obs_img
        .iter()
        .zip(&s.obs_pt)
        .map(|(&i, &p)| {
            let x = s.points[p as usize];
            let c = s.quats[i as usize] * Vector3::new(x[0], x[1], x[2]) + s.trans[i as usize];
            c.x.hypot(c.y) / c.z.abs()
        })
        .fold(0.0, f64::max)
}

/// A spline coefficient that gains support within a round is held by its
/// penalty row, which it has from the round's start. Here no observation
/// reaches the last span at the start, and the round's first step carries one
/// into it, whose column at the edge of the span is tiny against its
/// neighbours'. Released with that column and no row to hold it, the last
/// coefficient goes from 0.0601 to 14.08 in the second step, and to 32,152 by
/// the end of the round.
#[test]
fn a_coefficient_that_gains_support_within_a_round_stays_bounded() {
    let mut s = tail_scene(1000, 101);
    let start = outermost_rho(&s);
    assert!(
        start < TAIL_LAST_SPAN,
        "the last span has support: ρ {start}"
    );
    // Two iterations at a 5 px loss scale under a 50 px guard: the first step
    // carries the observation into the last span, and the second is where
    // the last coefficient would move.
    let out = solve_every(
        &BaCameras::shared(&s.cam, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        true,
        false,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        &BundleSolveOptions {
            max_iters: 2,
            ..settings_at(5.0, 50.0)
        },
        &Progress::none(),
    )
    .unwrap();
    let end = outermost_rho(&s);
    assert!(
        end > TAIL_LAST_SPAN,
        "no observation reached the last span: ρ {end}"
    );
    let spline = ba_bspline(&out);
    assert_ne!(spline[TAIL_N - 1], TAIL_WILD[2], "the tail did not move");
    assert!(spline[TAIL_N - 1].abs() <= 0.25, "{spline:?}");
}

/// A released spline whose last coefficients only a few observations reach,
/// started from a monotone tail with an end slope of 5.61, comes back bounded,
/// without a worse median, and not reported converged at its monotonicity
/// limit, across several noise draws and two scene sizes.
///
/// The scene is the case found on a real reconstruction, scaled down
/// ([`tail_scene`]). Each run releases the focal and the spline in one solve
/// from the settled scene, and compares the median with a
/// held adjustment from the same scene. The code does not guarantee an end
/// slope near 1 on this family, and the test asserts only that the wild start
/// does not survive: the one observation in the last span pulls the end slope
/// to between 0.0024 and 0.42 on some draws, and where no observation reaches
/// the last span the tail continues its supported neighbours, at end slopes
/// from 0.0053 to 3.16 (see
/// `specs/core/geometry/bundle-adjustment-measurements.md`).
#[test]
fn a_released_spline_tail_with_little_support_stays_bounded() {
    // 1000 points, seeds 101 and 199: the last coefficient ran away, to
    // 32,152 and 69,425, when a coefficient that gained support within a
    // round was released at once with no penalty row. 1500 points, seeds 77
    // and 509: without the tail regularization and the
    // held-distortion retry the release ended at an end slope of 0.000 and
    // reported converged.
    for (n_pt, salt) in [(1000, 101), (1000, 199), (1500, 77), (1500, 509)] {
        let mut s = tail_scene(n_pt, salt);
        let held = run_bspline(&mut s.clone(), false, false, &settings());
        let before = median_residual(&held);
        let released = run_bspline(&mut s, true, true, &settings());
        let after = median_residual(&released);
        let spline = ba_bspline(&released);
        let end_slope = tail_end_slope(&spline);
        let converged = released.free_point_decision.expect("a decision").converged;
        let case = format!(
            "{n_pt} points, seed {salt}: tail {:?}",
            &spline[TAIL_N - 3..]
        );

        assert!(
            bspline_is_monotone(&spline, TAIL_RHO_MAX, TAIL_RHO_MAX),
            "{case}"
        );
        // Bounded. The true lens has no distortion, and the focal comes back
        // up to 15% off, which the spline absorbs as `δ ≈ (f_true/f − 1)·ρ`,
        // a coefficient of up to about 0.13; 0.25 is twice that. The largest
        // over 60 runs (20 seeds at 1000, 1500 and 2000 points) is 0.112.
        assert!(
            spline.iter().all(|c| c.abs() <= 0.25),
            "{case}: a coefficient past 0.25"
        );
        // The release does not unsettle the poses and points: over the same
        // 60 runs the median rises by at most 0.0004 px, at a noise level near
        // 0.16 px.
        assert!(
            after <= before + 0.005,
            "{case}: median {before:.4} px held, {after:.4} px released"
        );
        // A round that ends at the limit is not reported as converged.
        assert!(
            !(converged && end_slope < 0.05),
            "{case}: converged with the end slope at {end_slope:.4}"
        );
        // The wild start does not survive: a last coefficient no observation
        // reaches continues its neighbours rather than keeping its start. Over
        // the 60 runs the largest end slope is 3.16 (1500 points, seed 23, a
        // continuation), against 5.61 at the start and up to 9.3 while such a
        // coefficient kept its starting value.
        assert!(end_slope < 4.0, "{case}: end slope {end_slope:.4}");
    }
}

// ── The principal-point release ─────────────────────────────────────────────

/// [`run`] with the principal-point release stated, from a camera `start`
/// other than the one the scene's observations were made through.
fn run_pp(
    s: &mut Scene,
    start: &CameraIntrinsics,
    opt_f: bool,
    opt_pp: bool,
    options: impl Into<Adjust>,
) -> BundleAdjustment {
    solve_every(
        &BaCameras::shared(start, s.quats.len()),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        false,
        false,
        opt_pp,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
    .unwrap()
}

/// A `SIMPLE_PINHOLE` of 640×480 whose horizontal field is `field_deg`, with
/// its principal point at `(cx, cy)`.
fn pinhole_with_field(field_deg: f64, cx: f64, cy: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 320.0 / (field_deg.to_radians() / 2.0).tan(),
            principal_point_x: cx,
            principal_point_y: cy,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// A scene whose points fill `cam`'s field from the arc of images
/// [`make_scene_cam`] uses: the points spread across the field the camera's
/// focal gives at the arc's radius, so the observations reach the image's
/// edges, where a principal-point shift and a rotation differ most.
fn scene_filling_field(cam: CameraIntrinsics, n_img: usize, n_pt: usize) -> Scene {
    let f = cam.focal_lengths().0;
    let (half_w, half_h) = (
        8.0 * f64::from(cam.width) / 2.0 / f,
        8.0 * f64::from(cam.height) / 2.0 / f,
    );
    // The arc of poses, taken from the default scene.
    let mut s = make_scene(n_img, 60);
    s.cam = cam.clone();
    s.points = (0..n_pt)
        .map(|p| {
            [
                0.9 * half_w * jitter(p, 1),
                0.9 * half_h * jitter(p, 2),
                0.15 * half_w * jitter(p, 3),
            ]
        })
        .collect();
    s.uv.clear();
    s.obs_img.clear();
    s.obs_pt.clear();
    for (p, x) in s.points.iter().enumerate() {
        for i in 0..n_img {
            let c = s.quats[i] * Vector3::new(x[0], x[1], x[2]) + s.trans[i];
            let Some((u, v)) = cam.ray_to_pixel([c.x, c.y, c.z]) else {
                continue;
            };
            if !(0.0..f64::from(cam.width)).contains(&u)
                || !(0.0..f64::from(cam.height)).contains(&v)
            {
                continue;
            }
            s.uv.push([u, v]);
            s.obs_img.push(i as u32);
            s.obs_pt.push(p as u32);
        }
    }
    assert!(
        s.uv.len() >= n_img * n_pt / 2,
        "degenerate synthetic scene: only {} observations",
        s.uv.len()
    );
    s
}

/// Make every observation of `s` again, through the camera `camera_of` names
/// for its image, at the scene's own poses and points, keeping each wherever
/// it lands.
fn reproject<'a>(s: &mut Scene, camera_of: impl Fn(usize) -> &'a CameraIntrinsics) {
    for k in 0..s.uv.len() {
        let (i, p) = (s.obs_img[k] as usize, s.obs_pt[k] as usize);
        let x = s.points[p];
        let c = s.quats[i] * Vector3::new(x[0], x[1], x[2]) + s.trans[i];
        let (u, v) = camera_of(i)
            .ray_to_pixel([c.x, c.y, c.z])
            .expect("in front");
        s.uv[k] = [u, v];
    }
}

/// The median of the finite entries of `values`.
fn median_of(values: &[f64]) -> f64 {
    let mut v: Vec<f64> = values.iter().copied().filter(|r| r.is_finite()).collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
fn principal_point_columns_match_a_central_difference_on_every_model() {
    // One image at the identity pose and one point in front of it, off the
    // axis, projected through every model with the release on.
    let point = Vector3::new(0.3, -0.2, -5.0);
    let h = 1e-4;
    for cam in crate::camera::intrinsics::tests::all_cameras() {
        let name = cam.model_name();
        // Only a panorama has no principal point to release.
        assert_eq!(
            principal_point_is_releasable(&cam.model),
            name != "EQUIRECTANGULAR"
        );
        if !principal_point_is_releasable(&cam.model) {
            continue;
        }
        let (cx, cy) = cam.principal_point();
        let (u0, v0) = cam
            .ray_to_pixel([point.x, point.y, point.z])
            .expect("in domain");
        let lens = LinLens {
            cam: &cam,
            analytic: cam.model.supports_pixel_jacobian(),
            cx,
            cy,
            f: cam.focal_lengths().0,
            f_image: cam.focal_lengths().0,
            m: f64::from(cam.width.min(cam.height)),
            opt_f: false,
            opt_k1: false,
            opt_bspline: false,
            opt_pp: true,
            opt_image_f: false,
            opt_image_pp: false,
            opt_image_radial_bspline: false,
            opt_image_rolling_shutter: false,
            scanlines: None,
            rho_max: 0.0,
            n_coeffs: 0,
            d_max: 0.0,
            radial: SplineRadial::IncidenceAngle,
            slot0: 0,
        };
        let st = LinState {
            lenses: std::slice::from_ref(&lens),
            ci_cam: &[0],
            q: &[UnitQuaternion::identity()],
            t: &[Vector3::zeros()],
            pivots: &[Vector3::zeros()],
            xp: &[point],
            bases: &[(Vector3::zeros(), Vector3::zeros())],
            cp_dir: &[false],
            cp_held: &[false],
            cp_origin: &[None],
            cp_inverse: &[],
            inv_depth: &[],
            uv: &[[u0 + 0.5, v0 - 0.5]],
            n_shared: lens_block_width(0),
            img_cols: 6,
        };
        // A loss scale wide enough that the robust weighting is the identity.
        let b = observation_blocks::<BASE_PP_CAM_COLS>(&st, 0, 0, 0, 1e18);
        let pp_c = BASE_PP_CAM_COLS - 8;
        assert_eq!(b.idx[pp_c], pp_slot(0), "{name}: the cx column's slot");
        assert_eq!(
            b.idx[pp_c + 1],
            pp_slot(0) + 1,
            "{name}: the cy column's slot"
        );
        for (axis, col) in [(0usize, pp_c), (1, pp_c + 1)] {
            let shifted = |d: f64| {
                let (sx, sy) = if axis == 0 { (d, 0.0) } else { (0.0, d) };
                cam.with_principal_point(cx + sx, cy + sy)
                    .ray_to_pixel([point.x, point.y, point.z])
                    .expect("in domain")
            };
            let (up, vp) = shifted(h);
            let (um, vm) = shifted(-h);
            let fd = [(up - um) / (2.0 * h), (vp - vm) / (2.0 * h)];
            for (row, want) in fd.iter().enumerate() {
                let got = b.cam_j[(row, col)];
                assert!(
                    (got - want).abs() <= 1e-6,
                    "{name}: column {col}, row {row} is {got}, the difference {want}"
                );
            }
        }
    }
}

#[test]
fn a_planted_principal_point_is_recovered_on_a_wide_field() {
    // A 60° field with no distortion. The observations are made through a
    // principal point 2% of the width right of centre, noise-free, and the
    // solve starts from the centre with the focal held at its true value.
    let truth = pinhole_with_field(60.0, 320.0 + 0.02 * 640.0, 240.0);
    let start = pinhole_with_field(60.0, 320.0, 240.0);
    let mut s = scene_filling_field(truth, 8, 120);
    let out = run_pp(&mut s, &start, false, true, &settings());
    let (cx, cy) = out.cameras[0].principal_point();
    assert!(
        (cx - 332.8).abs() < 0.05 && (cy - 240.0).abs() < 0.05,
        "principal point ({cx}, {cy}), planted at (332.8, 240)"
    );
    let worst = out.residual_norms.iter().copied().fold(0.0f64, f64::max);
    assert!(worst < 1e-3, "largest residual {worst} px");
    // The focal was not released, and comes back as it went in.
    assert_eq!(out.cameras[0].focal_lengths(), start.focal_lengths());
}

#[test]
fn a_narrow_field_keeps_the_principal_point_on_the_image() {
    // A 5° field: a principal-point shift and a rotation of every camera move
    // the image almost alike, so the data barely determine the principal
    // point. The solve still converges, keeps the principal point on the
    // image, and fits no worse than with the principal point held. It asserts
    // no recovery, which the data cannot support.
    let truth = pinhole_with_field(5.0, 320.0 + 0.02 * 640.0, 240.0);
    let start = pinhole_with_field(5.0, 320.0, 240.0);
    let scene = scene_filling_field(truth, 8, 120);
    let held = run_pp(&mut scene.clone(), &start, false, false, &staged());
    let released = run_pp(&mut scene.clone(), &start, false, true, &staged());
    let decision = released.free_point_decision.expect("crossing on");
    assert!(decision.converged, "the final round did not converge");
    let (cx, cy) = released.cameras[0].principal_point();
    assert!(
        (0.0..=640.0).contains(&cx) && (0.0..=480.0).contains(&cy),
        "principal point ({cx}, {cy}) off the image"
    );
    let (m_held, m_released) = (
        median_of(&held.residual_norms),
        median_of(&released.residual_norms),
    );
    assert!(
        m_released <= m_held,
        "median {m_released} px released, {m_held} px held"
    );
}

#[test]
fn a_principal_point_step_off_the_sensor_is_rejected() {
    // The guard itself: finite and on the image, its edges included.
    assert!(pp_step_admissible(0.0, 0.0, 640, 480));
    assert!(pp_step_admissible(640.0, 480.0, 640, 480));
    assert!(!pp_step_admissible(-0.001, 240.0, 640, 480));
    assert!(!pp_step_admissible(320.0, 480.001, 640, 480));
    assert!(!pp_step_admissible(f64::NAN, 240.0, 640, 480));
    assert!(!pp_step_admissible(320.0, f64::INFINITY, 640, 480));
    // And in a solve: observations made through a principal point left of the
    // image pull the solve toward it, every step that would cross the edge is
    // rejected, and the solve ends with the principal point still on the
    // image.
    let truth = pinhole_with_field(60.0, -40.0, 240.0);
    let start = pinhole_with_field(60.0, 10.0, 240.0);
    // The scene is laid out through a centred camera, so that it fills the
    // field, and observed through the truth.
    let mut s = scene_filling_field(pinhole_with_field(60.0, 320.0, 240.0), 8, 120);
    reproject(&mut s, |_| &truth);
    let out = run_pp(&mut s, &start, false, true, &staged());
    let (cx, cy) = out.cameras[0].principal_point();
    assert!(
        (0.0..10.0).contains(&cx) && (0.0..=480.0).contains(&cy),
        "principal point ({cx}, {cy})"
    );
}

#[test]
fn releasing_the_principal_point_needs_no_focal_and_narrows_per_camera() {
    // Two cameras, alternate images each, both starting at the centre:
    // camera 0's images are observed through the centre, camera 1's through a
    // principal point 2% of the width right of it. Every flag is on, and only
    // camera 1's release has the principal point.
    let start = pinhole_with_field(60.0, 320.0, 240.0);
    let shifted = pinhole_with_field(60.0, 332.8, 240.0);
    let mut s = scene_filling_field(start.clone(), 8, 120);
    reproject(&mut s, |i| if i % 2 == 1 { &shifted } else { &start });
    let cameras = [start.clone(), start.clone()];
    let image_camera: Vec<u32> = (0..s.quats.len()).map(|i| (i % 2) as u32).collect();
    let releases = [
        CameraRelease::HELD,
        CameraRelease {
            principal_point: true,
            ..CameraRelease::HELD
        },
    ];
    let out = solve_every(
        &BaCameras {
            cameras: &cameras,
            image_camera: image_camera.as_slice().into(),
            releases: Some(&releases),
            image_adjustments: None,
            rolling_shutter_scanlines: None,
            bspline_trend: Some(SplineTrendOptions::default()),
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        true,
        true,
        true,
        true,
        false,
        false,
        false,
        false,
        None,
        &settings(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.cameras[0], start, "camera 0 is held");
    let (cx, _) = out.cameras[1].principal_point();
    assert!(
        (cx - 332.8).abs() < 1.0,
        "camera 1's principal point is at {cx}, planted at 332.8"
    );
    assert_eq!(
        out.cameras[1].focal_lengths(),
        start.focal_lengths(),
        "camera 1's focal is not released"
    );
}

// ── The principal point released beside a k1 or a spline ───────────────────

/// [`run`] with every release stated, from a camera `start` other than the
/// one the scene's observations were made through.
fn run_released(
    s: &mut Scene,
    start: &CameraIntrinsics,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
) -> BundleAdjustment {
    run_released_trend(
        s,
        start,
        opt_f,
        opt_k1,
        opt_bspline,
        opt_pp,
        Some(SplineTrendOptions::default()),
    )
}

/// [`run_released`] under the trend regularization `trend`, `None` for off.
fn run_released_trend(
    s: &mut Scene,
    start: &CameraIntrinsics,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    trend: Option<SplineTrendOptions>,
) -> BundleAdjustment {
    solve_every(
        &BaCameras {
            bspline_trend: trend,
            ..BaCameras::shared(start, s.quats.len())
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        opt_f,
        opt_k1,
        opt_bspline,
        opt_pp,
        false,
        false,
        false,
        false,
        None,
        &staged(),
        &Progress::none(),
    )
    .unwrap()
}

/// Scale a scene's points and translations by `k`, which leaves every
/// observation where it is. The tests below scale by the start focal's ratio
/// to the true one, as the focal-and-spline tests above do.
fn scale_structure(s: &mut Scene, k: f64) {
    for x in s.points.iter_mut() {
        for v in x.iter_mut() {
            *v *= k;
        }
    }
    for t in s.trans.iter_mut() {
        *t *= k;
    }
}

/// The principal point the scenes below are observed through: 6 px right of
/// and 4 px above the centre of their 480×480 image.
const PLANTED_PP: (f64, f64) = (246.0, 236.0);

/// Assert that `out`'s one camera has its principal point at [`PLANTED_PP`]
/// within `tol` pixels.
fn assert_planted_pp(out: &BundleAdjustment, tol: f64, what: &str) {
    let (cx, cy) = out.cameras[0].principal_point();
    assert!(
        (cx - PLANTED_PP.0).abs() < tol && (cy - PLANTED_PP.1).abs() < tol,
        "{what}: principal point ({cx}, {cy}), planted at {PLANTED_PP:?}"
    );
}

#[test]
fn opt_f_opt_k1_and_opt_pp_recover_together() {
    // SIMPLE_RADIAL_FISHEYE observed through a curved lens and an off-centre
    // principal point, noise-free; the solve starts from a focal 5% short,
    // no curvature and the centre.
    let (f_true, k1_true) = (130.0, 0.025);
    let truth = radial_fisheye(f_true, k1_true).with_principal_point(PLANTED_PP.0, PLANTED_PP.1);
    let (mut s, n_behind) = make_fisheye_scene_for(truth, 8, 140);
    assert!(n_behind >= 50, "scene is not wide enough: {n_behind}");
    let f_start = 124.0;
    scale_structure(&mut s, f_start / f_true);
    let start = radial_fisheye(f_start, 0.0);
    let out = run_released(&mut s, &start, true, true, false, true);
    assert_planted_pp(&out, 0.01, "f + k1 + pp");
    let f_err = (ba_focal(&out) - f_true).abs() / f_true;
    let k_err = (ba_k1(&out) - k1_true).abs() / k1_true;
    assert!(
        f_err < 1e-3 && k_err < 1e-2,
        "co-released (f, k1) = ({}, {}), want ({f_true}, {k1_true})",
        ba_focal(&out),
        ba_k1(&out)
    );
    let worst = out.residual_norms.iter().copied().fold(0.0f64, f64::max);
    assert!(worst < 1e-3, "largest residual {worst} px");
}

#[test]
fn opt_f_opt_bspline_and_opt_pp_recover_together_on_a_pinhole() {
    // SFMTOOL_PINHOLE observed through an expanding spline and an off-centre
    // principal point, noise-free; the solve starts from a focal 5% short, a
    // zero spline and the centre. The trend regularization is off: the exact
    // recovery is this test's subject, and on noise-free data the trend moves
    // the nearly unobservable focal–depth–spline trade, and the principal
    // point with it, by 0.12 px.
    let f_true = 250.0;
    let truth = sfmtool_pinhole(f_true, &PLANTED_PINHOLE_BSPLINE)
        .with_principal_point(PLANTED_PP.0, PLANTED_PP.1);
    let (mut s, n_wide) = make_pinhole_scene_for(truth, 10, 500);
    assert!(n_wide >= 100, "scene is not wide enough: {n_wide}");
    let f_start = 238.0;
    scale_structure(&mut s, f_start / f_true);
    let start = sfmtool_pinhole(f_start, &[0.0; 6]);
    let out = run_released_trend(&mut s, &start, true, false, true, true, None);
    assert_planted_pp(&out, 0.01, "f + spline + pp");
    let f_err = (ba_focal(&out) - f_true).abs() / f_true;
    let map_err = pinhole_map_err_px(
        f_true,
        &ba_bspline(&out),
        &PLANTED_PINHOLE_BSPLINE,
        0.05,
        0.8,
    );
    assert!(
        f_err < 1e-3 && map_err < 0.05,
        "co-released f = {} (want {f_true}), composite map off by {map_err} px ({:?})",
        ba_focal(&out),
        ba_bspline(&out)
    );
    let worst = out.residual_norms.iter().copied().fold(0.0f64, f64::max);
    assert!(worst < 1e-3, "largest residual {worst} px");
}

#[test]
fn opt_f_opt_bspline_and_opt_pp_recover_together_on_a_fisheye() {
    // The same on SFMTOOL_FISHEYE, past 90° included, with the trend
    // regularization off for the same reason: with it on, the principal point
    // still comes back within 0.01 px, but the pixel map lands 0.071 px off.
    let f_true = 130.0;
    let truth =
        sfmtool_fisheye(f_true, &PLANTED_BSPLINE).with_principal_point(PLANTED_PP.0, PLANTED_PP.1);
    let (mut s, n_behind) = make_fisheye_scene_for(truth, 8, 140);
    assert!(n_behind >= 50, "scene is not wide enough: {n_behind}");
    let f_start = 124.0;
    scale_structure(&mut s, f_start / f_true);
    let start = sfmtool_fisheye(f_start, &[0.0; 8]);
    let out = run_released_trend(&mut s, &start, true, false, true, true, None);
    assert_planted_pp(&out, 0.01, "f + spline + pp");
    // The pixel map, which the focal and the spline trade within.
    let map_err = fisheye_map_px(
        ba_focal(&out),
        &ba_bspline(&out),
        f_true,
        &PLANTED_BSPLINE,
        0.05,
        1.85,
    );
    assert!(
        map_err < 0.05,
        "co-released f = {} (want {f_true}), composite map off by {map_err} px ({:?})",
        ba_focal(&out),
        ba_bspline(&out)
    );
    let worst = out.residual_norms.iter().copied().fold(0.0f64, f64::max);
    assert!(worst < 1e-3, "largest residual {worst} px");
}

/// One lens parameter a release can free.
#[derive(Clone, Copy, Debug)]
enum LensParam {
    F,
    K1,
    Coef(usize),
    Cx,
    Cy,
}

/// `cam` with the parameter `p` moved by `d`.
fn nudged(cam: &CameraIntrinsics, p: LensParam, d: f64) -> CameraIntrinsics {
    let (cx, cy) = cam.principal_point();
    let mut c = cam.clone();
    match (&mut c.model, p) {
        (_, LensParam::Cx) => return cam.with_principal_point(cx + d, cy),
        (_, LensParam::Cy) => return cam.with_principal_point(cx, cy + d),
        (
            CameraModel::SimpleRadialFisheye { focal_length, .. }
            | CameraModel::SfmtoolPinhole { focal_length, .. }
            | CameraModel::SfmtoolFisheye { focal_length, .. },
            LensParam::F,
        ) => *focal_length += d,
        (
            CameraModel::SimpleRadialFisheye {
                radial_distortion_k1,
                ..
            },
            LensParam::K1,
        ) => *radial_distortion_k1 += d,
        (
            CameraModel::SfmtoolPinhole { bspline, .. }
            | CameraModel::SfmtoolFisheye { bspline, .. },
            LensParam::Coef(i),
        ) => bspline[i] += d,
        (model, p) => panic!("{p:?} is not a parameter of {model:?}"),
    }
    c
}

/// Every lens column of the `CAM_COLS`-wide observation blocks, scattered
/// into the reduced system's lens slots through the block's own `idx`, against
/// a central difference of the projection in the parameter each slot carries.
///
/// Each of `cams` is its own camera with every release its model admits on,
/// the principal point's included, so the lens blocks are laid out
/// `[f, k1, c0..cN-1, cx, cy]` one after another. Camera `j` observes one
/// point at each incidence angle (degrees) in `thetas_deg[j]`, from one image
/// at the identity pose. A slot outside the observation's own camera's block,
/// and a slot of that block no release of its model fills, must carry exactly
/// nothing.
///
/// Image `j` carries the intrinsic adjustment `adjustments[j]`: its
/// observations are projected through camera `j` with it applied, as the solve
/// reads an adjusted image, while the parameters differenced are camera `j`'s
/// shared ones.
fn check_released_lens_columns<const CAM_COLS: usize>(
    cams: &[CameraIntrinsics],
    adjustments: &[IntrinsicAdjustment],
    scanlines: &[Option<RollingShutterScanlines>],
    thetas_deg: &[&[f64]],
) {
    let images: Vec<CameraIntrinsics> = cams
        .iter()
        .zip(adjustments)
        .zip(scanlines)
        .map(|((cam, a), &s)| cam.with_adjustment(a, s))
        .collect();
    let lin: Vec<LinLens> = {
        let mut slot0 = 0;
        cams.iter()
            .zip(&images)
            .map(|(cam, image)| {
                let (cx, cy) = image.principal_point();
                let spline = cam.model.radial_spline();
                let (n_coeffs, d_max, radial) = match spline {
                    Some((c, d_max, radial)) => (c.len(), d_max, radial),
                    None => (0, 0.0, SplineRadial::IncidenceAngle),
                };
                let lens = LinLens {
                    cam: image,
                    analytic: cam.model.supports_pixel_jacobian(),
                    cx,
                    cy,
                    f: cam.focal_lengths().0,
                    f_image: image.focal_lengths().0,
                    m: f64::from(cam.width.min(cam.height)),
                    opt_f: true,
                    opt_k1: matches!(cam.model, CameraModel::SimpleRadialFisheye { .. }),
                    opt_bspline: spline.is_some(),
                    opt_pp: true,
                    opt_image_f: false,
                    opt_image_pp: false,
                    opt_image_radial_bspline: false,
                    opt_image_rolling_shutter: false,
                    scanlines: None,
                    rho_max: 0.0,
                    n_coeffs,
                    d_max,
                    radial,
                    slot0,
                };
                slot0 += lens_block_width(n_coeffs);
                lens
            })
            .collect()
    };
    let n_shared: usize = lin.iter().map(|l| lens_block_width(l.n_coeffs)).sum();
    // One observation per point, of camera `j` from image `j`.
    let mut xp = Vec::new();
    let mut obs_ci = Vec::new();
    for (j, thetas) in thetas_deg.iter().enumerate() {
        for (n, &deg) in thetas.iter().enumerate() {
            let (theta, az) = (deg.to_radians(), 0.7 + 1.3 * n as f64);
            // Optical frame to canonical via S = diag(1, −1, −1).
            let opt = Vector3::new(theta.sin() * az.cos(), theta.sin() * az.sin(), theta.cos());
            xp.push(5.0 * Vector3::new(opt.x, -opt.y, -opt.z));
            obs_ci.push(j);
        }
    }
    let n_obs = xp.len();
    let uv: Vec<[f64; 2]> = (0..n_obs)
        .map(|k| {
            let (u, v) = images[obs_ci[k]]
                .ray_to_pixel([xp[k].x, xp[k].y, xp[k].z])
                .expect("in domain");
            [u + 0.5, v - 0.5]
        })
        .collect();
    let ci_cam: Vec<usize> = (0..cams.len()).collect();
    let st = LinState {
        lenses: &lin,
        ci_cam: &ci_cam,
        q: &vec![UnitQuaternion::identity(); cams.len()],
        t: &vec![Vector3::zeros(); cams.len()],
        pivots: &vec![Vector3::zeros(); cams.len()],
        xp: &xp,
        bases: &vec![(Vector3::zeros(), Vector3::zeros()); n_obs],
        cp_dir: &vec![false; n_obs],
        cp_held: &vec![false; n_obs],
        cp_origin: &(0..n_obs).map(|_| None).collect::<Vec<_>>(),
        cp_inverse: &[],
        inv_depth: &[],
        uv: &uv,
        n_shared,
        img_cols: 6,
    };
    let h = 1e-3;
    for k in 0..n_obs {
        let j = obs_ci[k];
        let (cam, lens) = (&cams[j], &lin[j]);
        let name = cam.model_name();
        // A loss scale wide enough that the robust weighting is the identity.
        let b = observation_blocks::<CAM_COLS>(&st, k, j, k, 1e18);
        let pose_c = CAM_COLS - 6;
        for c in 0..6 {
            assert_eq!(b.idx[pose_c + c], n_shared + 6 * j + c, "{name}: pose slot");
        }
        let block = lens.slot0..lens.slot0 + lens_block_width(lens.n_coeffs);
        let mut dense = vec![[0.0f64; 2]; n_shared];
        for c in 0..pose_c {
            assert!(
                block.contains(&b.idx[c]),
                "{name}: column {c} points at slot {}, outside {block:?}",
                b.idx[c]
            );
            for (row, d) in dense[b.idx[c]].iter_mut().enumerate() {
                *d += b.cam_j[(row, c)];
            }
        }
        let pp0 = pp_slot(lens.n_coeffs);
        for (slot, got) in dense.iter().enumerate() {
            let param = if block.contains(&slot) {
                match slot - lens.slot0 {
                    F_SLOT => Some(LensParam::F),
                    K1_SLOT if lens.opt_k1 => Some(LensParam::K1),
                    K1_SLOT => None,
                    l if l == pp0 => Some(LensParam::Cx),
                    l if l == pp0 + 1 => Some(LensParam::Cy),
                    l => Some(LensParam::Coef(l - BSPLINE_SLOT0)),
                }
            } else {
                None
            };
            let want = match param {
                Some(p) => {
                    let r = [xp[k].x, xp[k].y, xp[k].z];
                    let a = &adjustments[j];
                    let (up, vp) = nudged(cam, p, h)
                        .with_adjustment(a, scanlines[j])
                        .ray_to_pixel(r)
                        .expect("in domain");
                    let (um, vm) = nudged(cam, p, -h)
                        .with_adjustment(a, scanlines[j])
                        .ray_to_pixel(r)
                        .expect("in domain");
                    [(up - um) / (2.0 * h), (vp - vm) / (2.0 * h)]
                }
                None => [0.0, 0.0],
            };
            for row in 0..2 {
                // Every parameter enters the projection linearly, so the
                // difference reproduces its column to rounding; an empty slot
                // carries exactly zero.
                let tol = if param.is_some() {
                    1e-7 * want[row].abs().max(1.0)
                } else {
                    0.0
                };
                assert!(
                    (got[row] - want[row]).abs() <= tol,
                    "{name}, observation {k}: slot {slot} ({param:?}), row {row} is {}, \
                     the difference {}",
                    got[row],
                    want[row]
                );
            }
        }
    }
}

#[test]
fn released_lens_columns_beside_the_principal_point_match_a_central_difference() {
    check_released_lens_columns_on_three_cameras(&[IntrinsicAdjustment::default(); 3]);
}

#[test]
fn released_lens_columns_under_image_adjustments_match_a_central_difference() {
    // Each image reads its camera through its own focal scale and
    // principal-point offset. The shared focal's column is then the distorted
    // coordinate times `1 + s`, read about the image's principal point; the
    // `k1` and spline columns carry the image's focal; the principal point's
    // stays the identity.
    check_released_lens_columns_on_three_cameras(&[
        IntrinsicAdjustment {
            focal: 0.013,
            principal_point: [0.008, -0.011],
            radial_bspline: [0.0; 2],
            rolling_shutter: [0.0; 3],
        },
        IntrinsicAdjustment {
            focal: -0.017,
            principal_point: [-0.006, 0.004],
            radial_bspline: [0.0; 2],
            rolling_shutter: [0.0; 3],
        },
        IntrinsicAdjustment {
            focal: 0.021,
            principal_point: [0.012, 0.009],
            radial_bspline: [0.0; 2],
            rolling_shutter: [0.0; 3],
        },
    ]);
}

/// The lens columns of a `SIMPLE_RADIAL_FISHEYE` alone in the base-width
/// block, then beside an `SFMTOOL_PINHOLE` and an `SFMTOOL_FISHEYE` in the
/// spline-width block, image `j` read through camera `j` with
/// `adjustments[j]` applied.
fn check_released_lens_columns_on_three_cameras(adjustments: &[IntrinsicAdjustment; 3]) {
    let radial = radial_fisheye(130.0, 0.025).with_principal_point(PLANTED_PP.0, PLANTED_PP.1);
    let fisheye_thetas: &[f64] = &[8.0, 35.0, 62.0, 88.0, 104.0];
    // k1 beside the principal point in the base-width block.
    check_released_lens_columns::<BASE_PP_CAM_COLS>(
        std::slice::from_ref(&radial),
        &adjustments[..1],
        &[None],
        &[fisheye_thetas],
    );
    // Then in the spline-width block, which the second and third cameras'
    // splines call for, with the pinhole's and the fisheye's spline and
    // principal-point slots behind the k1 camera's block.
    let pinhole = sfmtool_pinhole(250.0, &PLANTED_PINHOLE_BSPLINE)
        .with_principal_point(PLANTED_PP.0, PLANTED_PP.1);
    let fisheye =
        sfmtool_fisheye(130.0, &PLANTED_BSPLINE).with_principal_point(PLANTED_PP.0, PLANTED_PP.1);
    let pinhole_thetas: Vec<f64> = [0.05f64, 0.2, 0.37, 0.52, 0.66, 0.81]
        .iter()
        .map(|rho| rho.atan().to_degrees())
        .collect();
    check_released_lens_columns::<BSPLINE_PP_CAM_COLS>(
        &[radial, pinhole, fisheye],
        adjustments,
        &[None; 3],
        &[fisheye_thetas, &pinhole_thetas, fisheye_thetas],
    );
}

#[test]
fn released_lens_columns_under_held_lens_corrections_match_a_central_difference() {
    // An `SFMTOOL_PINHOLE` image with a held radial correction and held
    // rolling-shutter rates of ten times the measured size, on rows and on
    // columns. The shared spline's column is unchanged by the correction
    // (`c + K·e` moves with `c` one for one) and becomes `(I + ṗ·∇tᵀ)·∂x_d`
    // under the rates; the focal's gains `t·ṗ`, since the readout position
    // is read in pixels; the principal point's stays the identity.
    let pinhole = sfmtool_pinhole(250.0, &PLANTED_PINHOLE_BSPLINE)
        .with_principal_point(PLANTED_PP.0, PLANTED_PP.1);
    let thetas: Vec<f64> = [0.05f64, 0.2, 0.37, 0.52, 0.66, 0.81]
        .iter()
        .map(|rho| rho.atan().to_degrees())
        .collect();
    let adjustment = IntrinsicAdjustment {
        focal: 0.013,
        principal_point: [0.008, -0.011],
        radial_bspline: [0.02, -0.03],
        rolling_shutter: [2e-2, -1.5e-2, 1e-2],
    };
    for scanlines in [
        RollingShutterScanlines::Rows,
        RollingShutterScanlines::Columns,
    ] {
        check_released_lens_columns::<BSPLINE_PP_CAM_COLS>(
            std::slice::from_ref(&pinhole),
            &[adjustment],
            &[Some(scanlines)],
            &[&thetas],
        );
    }
}

#[test]
fn held_image_adjustments_are_read_by_every_observation() {
    // The principal point's recovery scene, its observations made through each
    // image's own intrinsics: the planted camera with a focal scale of up to
    // 1.2 % and a principal-point offset of up to 0.8 % of the short side
    // (about 4 px) per image. The solve releases the shared principal point
    // from the centre and holds the adjustments, reading every observation,
    // a round's selection and the noise level through them: it
    // recovers the planted point and fits every observation. The same pixels
    // read through the shared camera leave residuals of pixels.
    let truth = pinhole_with_field(60.0, 320.0 + 0.02 * 640.0, 240.0);
    let start = pinhole_with_field(60.0, 320.0, 240.0);
    let n_img = 8;
    let mut s = scene_filling_field(truth.clone(), n_img, 120);
    let adjustments: Vec<IntrinsicAdjustment> = (0..n_img)
        .map(|i| IntrinsicAdjustment {
            focal: 0.012 * jitter(i, 41),
            principal_point: [0.008 * jitter(i, 42), 0.008 * jitter(i, 43)],
            radial_bspline: [0.0; 2],
            rolling_shutter: [0.0; 3],
        })
        .collect();
    let images: Vec<CameraIntrinsics> = adjustments
        .iter()
        .map(|a| truth.with_adjustment(a, None))
        .collect();
    reproject(&mut s, |i| &images[i]);
    let run = |mut s: Scene, adjustments: Option<&[IntrinsicAdjustment]>| {
        solve_every(
            &BaCameras {
                cameras: std::slice::from_ref(&start),
                image_camera: Cow::Owned(vec![0; n_img]),
                releases: None,
                image_adjustments: adjustments.map(Cow::Borrowed),
                rolling_shutter_scanlines: None,
                bspline_trend: Some(SplineTrendOptions::default()),
            },
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            None,
            None,
            FreePointPolicy::default(),
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            false,
            false,
            false,
            true,
            false,
            false,
            false,
            false,
            None,
            &settings(),
            &Progress::none(),
        )
        .unwrap()
    };
    let out = run(s.clone(), Some(&adjustments));
    let (cx, cy) = out.cameras[0].principal_point();
    assert!(
        (cx - 332.8).abs() < 0.05 && (cy - 240.0).abs() < 0.05,
        "principal point ({cx}, {cy}), planted at (332.8, 240)"
    );
    let worst = out.residual_norms.iter().copied().fold(0.0f64, f64::max);
    assert!(worst < 1e-3, "largest residual {worst} px");
    let decision = out.free_point_decision.expect("crossing on");
    assert!(decision.converged, "the final round did not converge");
    let sigma = decision.sigma_px.expect("a noise level");
    assert!(sigma < 1e-3, "noise level {sigma} px");
    // The camera that comes back is the shared one, with no adjustment in it.
    assert_eq!(out.cameras[0].focal_lengths(), start.focal_lengths());

    // All-zero adjustments are the solve with none, to the bit.
    let zeros = vec![IntrinsicAdjustment::default(); n_img];
    let (a, b) = (run(s.clone(), Some(&zeros)), run(s.clone(), None));
    assert_eq!(a.cameras, b.cameras);
    assert_eq!(
        a.residual_norms
            .iter()
            .map(|r| r.to_bits())
            .collect::<Vec<_>>(),
        b.residual_norms
            .iter()
            .map(|r| r.to_bits())
            .collect::<Vec<_>>()
    );
    // And without the adjustments these pixels cannot be fitted: each image's
    // pose takes up most of its adjustment, but not the edges of its field.
    let worst_shared = b
        .residual_norms
        .iter()
        .copied()
        .filter(|r| r.is_finite())
        .fold(0.0f64, f64::max);
    assert!(
        worst_shared > 0.2 && worst_shared < 50.0,
        "largest residual {worst_shared} px through the shared camera"
    );
}

#[test]
fn a_spline_is_recovered_under_held_image_adjustments() {
    // The planted pinhole spline's scene, its observations made through each
    // image's focal scale and principal-point offset. The spline is the
    // shared camera's, and its columns carry each image's focal: the solve
    // recovers the planted spline from none, with the adjustments held.
    let f = 250.0;
    let truth = sfmtool_pinhole(f, &PLANTED_PINHOLE_BSPLINE);
    let (mut s, _) = make_pinhole_scene_for(truth.clone(), 10, 500);
    let n_img = s.quats.len();
    let adjustments: Vec<IntrinsicAdjustment> = (0..n_img)
        .map(|i| IntrinsicAdjustment {
            focal: 0.012 * jitter(i, 51),
            principal_point: [0.006 * jitter(i, 52), 0.006 * jitter(i, 53)],
            radial_bspline: [0.0; 2],
            rolling_shutter: [0.0; 3],
        })
        .collect();
    let images: Vec<CameraIntrinsics> = adjustments
        .iter()
        .map(|a| truth.with_adjustment(a, None))
        .collect();
    reproject(&mut s, |i| &images[i]);
    let start = sfmtool_pinhole(f, &[0.0; 6]);
    let out = solve_every(
        &BaCameras {
            cameras: std::slice::from_ref(&start),
            image_camera: Cow::Owned(vec![0; n_img]),
            releases: None,
            image_adjustments: Some(Cow::Borrowed(&adjustments)),
            rolling_shutter_scanlines: None,
            bspline_trend: Some(SplineTrendOptions::default()),
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        false,
        false,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        &staged(),
        &Progress::none(),
    )
    .unwrap();
    for (i, (c, t)) in ba_bspline(&out)
        .iter()
        .zip(&PLANTED_PINHOLE_BSPLINE)
        .enumerate()
    {
        assert!(
            (c - t).abs() < 0.01,
            "coefficient {i}: {c} (want {t}; full spline {:?})",
            ba_bspline(&out)
        );
    }
    let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
    assert!(
        worst < 0.5,
        "worst reprojection {worst} px after the release"
    );
}

/// The pinhole spline's scene, its observations made through each image's own
/// intrinsics: a focal scale, a principal-point offset, a radial correction of
/// up to `0.01` and rolling-shutter rates of up to `2·10⁻²` per image, the
/// rates read on `scanlines`. The solve releases the shared focal and spline
/// from a wrong start and holds the corrections. Returns the solve, the
/// planted adjustments, and the same solve with the corrections left out.
fn solve_under_held_lens_corrections(
    scanlines: RollingShutterScanlines,
) -> (BundleAdjustment, Vec<IntrinsicAdjustment>, BundleAdjustment) {
    let f = 250.0;
    let truth = sfmtool_pinhole(f, &PLANTED_PINHOLE_BSPLINE);
    let (mut s, _) = make_pinhole_scene_for(truth.clone(), 10, 500);
    let n_img = s.quats.len();
    let adjustments: Vec<IntrinsicAdjustment> = (0..n_img)
        .map(|i| IntrinsicAdjustment {
            focal: 0.01 * jitter(i, 61),
            principal_point: [0.005 * jitter(i, 62), 0.005 * jitter(i, 63)],
            radial_bspline: [0.01 * jitter(i, 64), 0.01 * jitter(i, 65)],
            rolling_shutter: [
                2e-2 * jitter(i, 66),
                2e-2 * jitter(i, 67),
                2e-2 * jitter(i, 68),
            ],
        })
        .collect();
    let images: Vec<CameraIntrinsics> = adjustments
        .iter()
        .map(|a| truth.with_adjustment(a, Some(scanlines)))
        .collect();
    reproject(&mut s, |i| &images[i]);
    let start = sfmtool_pinhole(f * 1.02, &[0.0; 6]);
    let scanlines = [Some(scanlines)];
    // The trend regularization is off: the subject is that held corrections
    // are read exactly, which noise-free data recover to 1e-3, and the trend's
    // pull on the thinly reached outer coefficients would move that.
    let run = |mut s: Scene, adjustments: &[IntrinsicAdjustment]| {
        solve_every(
            &BaCameras {
                cameras: std::slice::from_ref(&start),
                image_camera: Cow::Owned(vec![0; n_img]),
                releases: None,
                image_adjustments: Some(Cow::Borrowed(adjustments)),
                rolling_shutter_scanlines: Some(&scanlines),
                bspline_trend: None,
            },
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            None,
            None,
            FreePointPolicy::default(),
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            true,
            false,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            &settings(),
            &Progress::none(),
        )
        .unwrap()
    };
    let out = run(s.clone(), &adjustments);
    // The same images with their focal scale and principal-point offset alone.
    let without: Vec<IntrinsicAdjustment> = adjustments
        .iter()
        .map(|a| IntrinsicAdjustment {
            focal: a.focal,
            principal_point: a.principal_point,
            ..Default::default()
        })
        .collect();
    let uncorrected = run(s, &without);
    (out, adjustments, uncorrected)
}

#[test]
fn a_focal_and_spline_are_recovered_under_held_lens_corrections() {
    for scanlines in [
        RollingShutterScanlines::Rows,
        RollingShutterScanlines::Columns,
    ] {
        let (out, planted, uncorrected) = solve_under_held_lens_corrections(scanlines);
        let focal = out.cameras[0].focal_lengths().0;
        assert!((focal - 250.0).abs() < 0.05, "{scanlines:?}: focal {focal}");
        for (i, (c, t)) in ba_bspline(&out)
            .iter()
            .zip(&PLANTED_PINHOLE_BSPLINE)
            .enumerate()
        {
            assert!(
                (c - t).abs() < 1e-3,
                "{scanlines:?}: coefficient {i}: {c} (want {t})"
            );
        }
        let worst = out.residual_norms.iter().cloned().fold(0.0f64, f64::max);
        assert!(worst < 1e-2, "{scanlines:?}: worst reprojection {worst} px");
        // The held corrections come back as they went in.
        assert_eq!(out.image_adjustments, planted, "{scanlines:?}");
        // Read without them, the same pixels leave pixels of residual.
        let worst_uncorrected = uncorrected
            .residual_norms
            .iter()
            .copied()
            .filter(|r| r.is_finite())
            .fold(0.0f64, f64::max);
        assert!(
            worst_uncorrected > 0.5,
            "{scanlines:?}: worst reprojection {worst_uncorrected} px without the corrections"
        );
    }
}

#[test]
fn two_cameras_recover_their_own_lenses_under_interleaved_held_adjustments() {
    // Two cameras of different models, alternate images each: a
    // `SIMPLE_PINHOLE` and an `SFMTOOL_PINHOLE` with a spline, each with its
    // own focal and principal point. Some images of each carry a focal scale
    // and a principal-point offset, the rest none, and camera 1's adjusted
    // image 1 comes between camera 0's images 0 and 2, so an adjusted image's
    // entry is not at its camera's index. Every observation is made through
    // its image's adjusted intrinsics. The solve starts both cameras off,
    // camera 1's spline from none, releases each camera's focal, principal
    // point and, on camera 1, the spline, and recovers each camera's planted
    // values: an entry whose columns landed in the other camera's block, or
    // that was read without its adjustment, would leave residuals of pixels.
    let truth = [
        simple_pinhole_at(250.0).with_principal_point(246.0, 236.0),
        sfmtool_pinhole(275.0, &PLANTED_PINHOLE_BSPLINE).with_principal_point(233.0, 247.0),
    ];
    let n_img = 10;
    let (mut s, _) = make_pinhole_scene_for(truth[0].clone(), n_img, 500);
    let image_camera: Vec<u32> = (0..n_img).map(|i| (i % 2) as u32).collect();
    let adjusted = [1, 2, 3, 6, 7];
    let adjustments: Vec<IntrinsicAdjustment> = (0..n_img)
        .map(|i| {
            if adjusted.contains(&i) {
                IntrinsicAdjustment {
                    focal: 0.012 * jitter(i, 61),
                    principal_point: [0.006 * jitter(i, 62), 0.006 * jitter(i, 63)],
                    radial_bspline: [0.0; 2],
                    rolling_shutter: [0.0; 3],
                }
            } else {
                IntrinsicAdjustment::default()
            }
        })
        .collect();
    assert!(adjusted.iter().all(|&i| !adjustments[i].is_zero()));
    let images: Vec<CameraIntrinsics> = (0..n_img)
        .map(|i| truth[image_camera[i] as usize].with_adjustment(&adjustments[i], None))
        .collect();
    reproject(&mut s, |i| &images[i]);
    let started = [
        simple_pinhole_at(250.0 * 1.03).with_principal_point(240.0, 240.0),
        sfmtool_pinhole(275.0 * 0.97, &[0.0; 6]).with_principal_point(240.0, 240.0),
    ];
    let releases = [
        CameraRelease {
            focal: true,
            principal_point: true,
            ..CameraRelease::HELD
        },
        CameraRelease::ALL,
    ];
    let out = solve_every(
        &BaCameras {
            cameras: &started,
            image_camera: image_camera.as_slice().into(),
            releases: Some(&releases),
            image_adjustments: Some(Cow::Borrowed(&adjustments)),
            rolling_shutter_scanlines: None,
            bspline_trend: Some(SplineTrendOptions::default()),
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        true,
        true,
        true,
        true,
        false,
        false,
        false,
        false,
        None,
        &staged(),
        &Progress::none(),
    )
    .unwrap();
    for (j, (got, want)) in out.cameras.iter().zip(&truth).enumerate() {
        let (f, f_want) = (got.focal_lengths().0, want.focal_lengths().0);
        assert!(
            (f - f_want).abs() < 0.05,
            "camera {j}: focal {f} (want {f_want})"
        );
        let ((cx, cy), (cx_want, cy_want)) = (got.principal_point(), want.principal_point());
        assert!(
            (cx - cx_want).abs() < 0.05 && (cy - cy_want).abs() < 0.05,
            "camera {j}: principal point ({cx}, {cy}) (want ({cx_want}, {cy_want}))"
        );
    }
    let spline = out.cameras[1]
        .model
        .radial_spline()
        .map(|(b, _, _)| b.to_vec())
        .expect("camera 1 keeps its spline");
    for (i, (c, t)) in spline.iter().zip(&PLANTED_PINHOLE_BSPLINE).enumerate() {
        assert!(
            (c - t).abs() < 1e-3,
            "camera 1's coefficient {i}: {c} (want {t}; full spline {spline:?})"
        );
    }
    assert!(
        out.cameras[0].model.radial_spline().is_none(),
        "camera 0 is still a SIMPLE_PINHOLE"
    );
    let worst = out.residual_norms.iter().copied().fold(0.0f64, f64::max);
    assert!(worst < 1e-3, "largest residual {worst} px");
}

mod parallel;
mod per_image;
mod scene_origin;
mod scene_unit;
mod solve;
mod trend;

#[test]
fn rates_without_a_scanlines_setting_are_refused_before_the_solve() {
    let truth = sfmtool_pinhole(250.0, &PLANTED_PINHOLE_BSPLINE);
    let (mut s, _) = make_pinhole_scene_for(truth.clone(), 4, 50);
    let n_img = s.quats.len();
    let adjustments = vec![
        IntrinsicAdjustment {
            rolling_shutter: [1e-3, 0.0, 0.0],
            ..Default::default()
        };
        n_img
    ];
    let out = solve_every(
        &BaCameras {
            cameras: std::slice::from_ref(&truth),
            image_camera: Cow::Owned(vec![0; n_img]),
            releases: None,
            image_adjustments: Some(Cow::Borrowed(&adjustments)),
            rolling_shutter_scanlines: None,
            bspline_trend: Some(SplineTrendOptions::default()),
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        None,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &BundleSolveOptions {
            max_iters: 5,
            min_obs: 12,
            ..settings()
        },
        &Progress::none(),
    );
    match out {
        Err(BaInputError::ImageAdjustment { image: 0, reason }) => assert!(
            reason.contains("rolling_shutter_scanlines"),
            "the reason names the missing setting: {reason}"
        ),
        other => panic!("expected image 0's adjustment refused, got {other:?}"),
    }
}

#[test]
fn a_reference_of_no_image_is_refused_by_from_arrays() {
    assert_eq!(
        PointConstraints::from_arrays(
            None,
            Some(&[5.0]),
            &[Some(DistanceReference::ImageMean(Vec::new()))],
            1,
            2,
        ),
        Err(PointConstraintsError::EmptyReference { point: 0 })
    );
}
