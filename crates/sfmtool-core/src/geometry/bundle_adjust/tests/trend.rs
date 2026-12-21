// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The trend regularization of a released spline ([`SplineTrendOptions`]):
//! the weakly supported tail fixture ([`tail_scene`]) with it on and off, the
//! weight, the reach rule of the fisheye step guard, and the refusal of a bad
//! support weight.

use super::*;

/// [`run_bspline`] with the focal and the spline released under the default
/// schedule and the trend regularization `trend`.
fn run_trend(s: &mut Scene, trend: Option<SplineTrendOptions>) -> BundleAdjustment {
    run_trend_result(s, trend).unwrap()
}

/// [`run_trend`], returning the solve's refusal rather than panicking on it.
fn run_trend_result(
    s: &mut Scene,
    trend: Option<SplineTrendOptions>,
) -> Result<BundleAdjustment, BaInputError> {
    let cameras = BaCameras {
        bspline_trend: trend,
        ..BaCameras::shared(&s.cam, s.quats.len())
    };
    bundle_adjust(
        &cameras,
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
        &DEFAULT_SCHEDULE,
        60,
        2,
        12,
        &Progress::none(),
    )
}

/// The fitted radial map `f·(ρ + δ(ρ))` against the fixture's truth `s·250·ρ`
/// at `rho`, with `s` the least-squares scale of the map to the truth over the
/// dense field `ρ ≤ 0.7`: the tail's departure from the curve the centre
/// fixes, free of the focal's ambiguity with the scene's depth. Returns the
/// raw error (`s = 1`) and the scale-free one, in pixels.
fn map_error(f: f64, spline: &[f64], rho: f64) -> (f64, f64) {
    let map = |r: f64| f * (r + bspline_delta(spline, TAIL_RHO_MAX, r));
    let grid = (1..=70).map(|k| k as f64 * 0.01);
    let (num, den) = grid.fold((0.0, 0.0), |(n, d), r| {
        (n + map(r) * 250.0 * r, d + (250.0 * r).powi(2))
    });
    let s = num / den;
    (
        (map(rho) - 250.0 * rho).abs(),
        (map(rho) - s * 250.0 * rho).abs(),
    )
}

/// The tail fixture's 60 runs (20 noise draws at 1000, 1500 and 2000 points),
/// each released with the trend off and at each support weight, printed as
/// one line per run and setting. A measurement, not a check: run with
/// `cargo test -p sfmtool-core --release trend_tail_fixture_measurement --
/// --ignored --nocapture`. `TREND_SIZES` and `TREND_SEEDS` (comma-separated)
/// narrow the runs, and `TREND_KAPPAS` (comma-separated support weights, `off`
/// for none; default `off,1e-2`) chooses the settings. The tables of
/// `specs/core/geometry/bundle-adjustment-measurements.md` § "A weakly
/// supported spline tail" are its output.
#[test]
#[ignore = "measurement; prints a table"]
fn trend_tail_fixture_measurement() {
    let parse = |name: &str, default: &[u64]| -> Vec<u64> {
        std::env::var(name)
            .map(|v| v.split(',').map(|x| x.trim().parse().unwrap()).collect())
            .unwrap_or_else(|_| default.to_vec())
    };
    let sizes = parse("TREND_SIZES", &[1000, 1500, 2000]);
    let seeds = parse(
        "TREND_SEEDS",
        &[
            3, 7, 11, 19, 23, 31, 41, 53, 61, 77, 89, 101, 127, 151, 199, 211, 307, 401, 509, 1009,
        ],
    );
    let kappas: Vec<String> = std::env::var("TREND_KAPPAS")
        .map(|v| v.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_else(|_| vec!["off".into(), "1e-2".into()]);
    let variants: Vec<(String, Option<SplineTrendOptions>)> = kappas
        .iter()
        .map(|k| {
            let opts = (k != "off").then(|| SplineTrendOptions {
                support_weight: k.parse().unwrap(),
                cubic: true,
            });
            (k.clone(), opts)
        })
        .collect();
    println!(
        "TREND variant n_pt seed end_slope max_abs_c med_held med_rel f err_end err_corner shape_end shape_corner final_round monotone last_span"
    );
    for &n_pt in &sizes {
        for &salt in &seeds {
            let s = tail_scene(n_pt as usize, salt);
            let last_span = outermost_rho(&s) > TAIL_LAST_SPAN;
            let held = run_bspline(&mut s.clone(), false, false, &DEFAULT_SCHEDULE);
            let before = median_residual(&held);
            for (name, trend) in &variants {
                let trend = *trend;
                let out = run_trend(&mut s.clone(), trend);
                let spline = ba_bspline(&out);
                let f = out.cameras[0].focal_lengths().0;
                let (err_end, shape_end) = map_error(f, &spline, TAIL_RHO_MAX);
                let (err_corner, shape_corner) = map_error(f, &spline, TAIL_RHO_CORNER);
                let end = out.rounds.last().expect("a round ran").end;
                println!(
                    "TREND {name} {n_pt} {salt} {:.4} {:.4} {before:.4} {:.4} {f:.3} {err_end:.3} {err_corner:.3} {shape_end:.3} {shape_corner:.3} {end:?} {} {last_span}",
                    tail_end_slope(&spline),
                    spline.iter().fold(0.0f64, |m, c| m.max(c.abs())),
                    median_residual(&out),
                    bspline_is_monotone(&spline, TAIL_RHO_MAX, TAIL_RHO_MAX),
                );
            }
        }
    }
}

/// The far corner of the tail fixture's 480 × 480 frame, as a normalized
/// radius at `f = 250`.
const TAIL_RHO_CORNER: f64 = 240.0 * std::f64::consts::SQRT_2 / 250.0;

/// With the trend regularization, the fixture's released tail follows the
/// curve the dense field fixes: over four draws on which the released tail
/// without it ends far from the truth's end slope of 1 (0.18, 0.14, 3.16 and
/// 2.73, with the map 105 to 292 px off its scale-free shape at the far
/// corner), every end slope is within `[0.8, 1.25]`, the four are within 0.25
/// of each other, and the map is within 25 px of its shape at the far corner.
/// Over the 60 runs of the measurement the end slopes fall in 0.90 to 1.13 and
/// the shape error at the corner reaches 18.9 px.
#[test]
fn a_trend_regularized_tail_follows_the_curve() {
    let mut slopes = Vec::new();
    for (n_pt, salt) in [(1000, 41), (1500, 11), (1500, 23), (1000, 3)] {
        let mut s = tail_scene(n_pt, salt);
        let out = run_trend(&mut s, Some(SplineTrendOptions::default()));
        let spline = ba_bspline(&out);
        let case = format!(
            "{n_pt} points, seed {salt}: tail {:?}",
            &spline[TAIL_N - 3..]
        );
        assert!(
            bspline_is_monotone(&spline, TAIL_RHO_MAX, TAIL_RHO_MAX),
            "{case}"
        );
        let end_slope = tail_end_slope(&spline);
        assert!(
            (0.8..=1.25).contains(&end_slope),
            "{case}: end slope {end_slope:.4}"
        );
        let f = out.cameras[0].focal_lengths().0;
        let (_, shape_corner) = map_error(f, &spline, TAIL_RHO_CORNER);
        assert!(
            shape_corner <= 25.0,
            "{case}: {shape_corner:.2} px off the shape at the corner"
        );
        slopes.push(end_slope);
    }
    let spread = slopes.iter().copied().fold(f64::MIN, f64::max)
        - slopes.iter().copied().fold(f64::MAX, f64::min);
    assert!(spread <= 0.25, "end slopes {slopes:?}");
}

/// The pull toward the trend is the threshold itself on a coefficient with no
/// data, an eighth of it where the data reach the threshold, and under `10⁻⁴`
/// of the coefficient's own data ten times past it.
#[test]
fn the_trend_weight_falls_off_past_the_threshold() {
    let t = 2.0;
    assert_eq!(trend_weight(0.0, t), t);
    assert!((trend_weight(t, t) - t / 8.0).abs() < 1e-12);
    let d = 10.0 * t;
    assert!(trend_weight(d, t) / d < 1e-4, "{}", trend_weight(d, t) / d);
}

/// A well-supported spline is left where its data put it: when every
/// coefficient's data diagonal is far above the threshold, the penalty's
/// curvature on each coefficient is a small share of its data's. With one
/// coefficient below the threshold, that coefficient carries a pull of the
/// order of the threshold.
#[test]
fn the_trend_penalty_pulls_only_the_weakly_supported_coefficients() {
    let n = 8;
    let mut penalty = SplinePenalty::for_round(0, 0, n, 1.0, 0).expect("interior rows");
    let dense = vec![1e6; n];
    penalty.set_trend(&dense, SplineTrendOptions::default());
    let q = penalty.trend.clone().expect("a trend penalty");
    for i in 0..n {
        assert!(
            q[(i, i)] < 1e-6 * dense[i],
            "coefficient {i}: {}",
            q[(i, i)]
        );
    }
    let mut thin = dense.clone();
    thin[n - 1] = 1.0;
    penalty.set_trend(&thin, SplineTrendOptions::default());
    let q = penalty.trend.clone().expect("a trend penalty");
    let t = SplineTrendOptions::default().support_weight * 1e6;
    assert!(q[(n - 1, n - 1)] > 0.1 * t, "{}", q[(n - 1, n - 1)]);
}

/// The reach rule: a candidate map is admissible when it reaches the target by
/// `θ = π`, or when it does not retreat from the current reach, and not when
/// it falls short of both.
#[test]
fn a_fisheye_step_may_not_retreat_short_of_the_reach_target() {
    let d_max = 2.0;
    let flat = [0.0, 0.0, 0.0, 0.0];
    let f = 100.0;
    let reach = spline_reach(f, &flat, d_max);
    assert!((reach - f * std::f64::consts::PI).abs() < 1e-9);
    assert!(reach_admissible(f, &flat, d_max, reach - 1.0, reach + 50.0));
    assert!(reach_admissible(f, &flat, d_max, reach + 50.0, reach - 1.0));
    assert!(!reach_admissible(
        f,
        &flat,
        d_max,
        reach + 50.0,
        reach + 1.0
    ));
}

/// The reach target is 5% past the camera's farthest observation from its
/// principal point, capped at the farthest image corner.
#[test]
fn the_reach_target_reads_the_farthest_observation() {
    let s = tail_scene(1000, 3);
    let lens = Lens::new(
        &s.cam, None, true, false, true, false, false, false, false, false,
    );
    let lenses = [lens];
    let image_camera = vec![0u32; s.quats.len()];
    let farthest =
        s.uv.iter()
            .map(|p| (p[0] - 240.0).hypot(p[1] - 240.0))
            .fold(0.0, f64::max);
    let target = reach_target(&lenses, &s.uv, &s.obs_img, &image_camera)[0];
    assert!(
        (target - 1.05 * farthest).abs() < 1e-9,
        "{target} {farthest}"
    );
    let far = vec![[479.0, 479.0]; 1];
    let capped = reach_target(&lenses, &far, &[0], &image_camera)[0];
    assert!(
        (capped - 240.0 * std::f64::consts::SQRT_2).abs() < 1e-9,
        "{capped}"
    );
}

/// A spline release of `s` with the focal held, one plain least-squares
/// round, and the trend regularization `trend`.
fn run_reach(s: &mut Scene, trend: Option<SplineTrendOptions>) -> BundleAdjustment {
    bundle_adjust(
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
        false,
        false,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        &[BaSchedule {
            trim_px: 1e6,
            loss_scale: 1e4,
        }],
        60,
        2,
        12,
        &Progress::none(),
    )
    .unwrap()
}

/// The reach rule in a solve. The scene is shot through a fisheye whose map
/// flattens past its observations, so its reach (about 241 px) is short of
/// the reach target, 5% past the farthest observation (about 250 px). From a
/// zero spline, whose reach is `f·π ≈ 408` px, the release without the trend
/// follows the data down to a map that falls short of the target; with the
/// trend on (at a support weight too small to move the spline), the steps
/// that would pull the reach under the target are held, the round settles at
/// the guard, and the map still reaches the target.
#[test]
fn a_fisheye_release_does_not_pull_its_reach_under_the_target() {
    let f = 130.0;
    // δ(θ_max) = −0.17 and an end slope of 0.02: θ_d(π) ≈ 1.85.
    let truth = [0.0, 0.0, -0.005, -0.012, -0.022, -0.035, -0.0767, -0.17];
    assert!(bspline_is_monotone(&truth, THETA_MAX, THETA_MAX));
    let (mut s, _) = make_fisheye_scene_for(sfmtool_fisheye(f, &truth), 8, 140);
    s.cam = sfmtool_fisheye(f, &[0.0; 8]);
    let farthest =
        s.uv.iter()
            .map(|p| (p[0] - 240.0).hypot(p[1] - 240.0))
            .fold(0.0, f64::max);
    let target = 1.05 * farthest;
    assert!(
        spline_reach(f, &truth, THETA_MAX) < target - 5.0,
        "the truth reaches the target: {} against {target}",
        spline_reach(f, &truth, THETA_MAX)
    );

    let off = run_reach(&mut s.clone(), None);
    let reach_off = spline_reach(f, &ba_bspline(&off), THETA_MAX);
    assert!(reach_off < target, "{reach_off} against {target}");

    let on = run_reach(
        &mut s,
        Some(SplineTrendOptions {
            support_weight: 1e-9,
            cubic: true,
        }),
    );
    let reach_on = spline_reach(f, &ba_bspline(&on), THETA_MAX);
    assert!(reach_on >= target, "{reach_on} against {target}");
    assert_eq!(on.rounds.len(), 1);
    assert_eq!(on.rounds[0].end, RoundEnd::SettledAtGuard);
}

/// A support weight that is not positive and finite is refused before the
/// solve.
#[test]
fn a_bad_trend_support_weight_is_refused() {
    let scene = tail_scene(1000, 3);
    for support_weight in [0.0, -1e-2, f64::NAN, f64::INFINITY] {
        let mut s = scene.clone();
        let quats = s.quats.clone();
        let err = run_trend_result(
            &mut s,
            Some(SplineTrendOptions {
                support_weight,
                cubic: true,
            }),
        )
        .unwrap_err();
        assert!(
            matches!(err, BaInputError::SplineTrendWeight { .. }),
            "{err:?}"
        );
        assert_eq!(s.quats, quats);
    }
}

/// The noisy recovery scenes of the spline tests, each released with the
/// trend on and off over `TREND_SEEDS` (default 3, 7, 11, 19, 23) at
/// `TREND_NOISE` px of keypoint noise (default 0.3), printed as one line per
/// scene, draw and setting with three map errors over the field the data
/// reach: the absolute one, the one free of the focal–depth trade
/// (`pinhole_map_px_scale_free`, pinhole only) and the shape (`map_shape_px`);
/// `zero` is the zero spline at the true focal, a release that recovers
/// nothing. A measurement, not a check: run with `cargo test -p sfmtool-core
/// --release noisy_recovery_measurement -- --ignored --nocapture`.
#[test]
#[ignore = "measurement; prints a table"]
fn noisy_recovery_measurement() {
    let seeds: Vec<u64> = std::env::var("TREND_SEEDS")
        .map(|v| v.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![3, 7, 11, 19, 23]);
    let noise: f64 = std::env::var("TREND_NOISE")
        .map(|v| v.parse().unwrap())
        .unwrap_or(RECOVERY_NOISE_PX);
    let (ff, fp) = (130.0, 250.0);
    let fish = |name: &str, seed: u64, on: &str, f: f64, c: &[f64], lo: f64, hi: f64| {
        let abs = fisheye_map_px(f, c, ff, &PLANTED_BSPLINE, lo, hi);
        let shape = fisheye_shape_px(f, c, ff, &PLANTED_BSPLINE, lo, hi);
        println!("NOISY {name} {seed} {on} abs {abs:.3} shape {shape:.3} f {f:.2}");
    };
    let pin = |name: &str, seed: u64, on: &str, f: f64, c: &[f64], lo: f64, hi: f64| {
        let abs = pinhole_map_px(f, c, fp, &PLANTED_PINHOLE_BSPLINE, lo, hi);
        let sf = pinhole_map_px_scale_free(f, c, fp, &PLANTED_PINHOLE_BSPLINE, lo, hi);
        let shape = pinhole_shape_px(f, c, fp, &PLANTED_PINHOLE_BSPLINE, lo, hi);
        println!("NOISY {name} {seed} {on} abs {abs:.3} sf {sf:.3} shape {shape:.3} f {f:.2}");
    };
    fish("fisheye_planted", 0, "zero", ff, &[0.0; 8], 0.05, 1.85);
    fish("fisheye_directions", 0, "zero", ff, &[0.0; 8], 0.5, 1.7);
    pin("pinhole_planted", 0, "zero", fp, &[0.0; 6], 0.05, 0.8);
    pin(
        "pinhole_directions",
        0,
        "zero",
        fp,
        &[0.0; 6],
        0.15,
        RHO_LIMIT,
    );
    for &seed in &seeds {
        for trend in TREND_ON_OFF {
            let on = if trend.is_some() { "on" } else { "off" };
            let (mut s, _) = make_fisheye_scene_for(sfmtool_fisheye(ff, &PLANTED_BSPLINE), 8, 140);
            s.cam = sfmtool_fisheye(ff, &[0.0; 8]);
            add_noise(&mut s, noise, seed);
            let out = run_bspline_trend(&mut s, false, true, &DEFAULT_SCHEDULE, trend);
            fish(
                "fisheye_planted",
                seed,
                on,
                ff,
                &ba_bspline(&out),
                0.05,
                1.85,
            );
            let (mut s, _) = make_fisheye_scene_for(sfmtool_fisheye(ff, &PLANTED_BSPLINE), 8, 140);
            s.cam = sfmtool_fisheye(124.0, &[0.0; 8]);
            scale_structure(&mut s, 124.0 / ff);
            add_noise(&mut s, noise, seed);
            let out = run_bspline_trend(&mut s, true, true, &DEFAULT_SCHEDULE, trend);
            fish(
                "fisheye_f_spline",
                seed,
                on,
                ba_focal(&out),
                &ba_bspline(&out),
                0.05,
                1.85,
            );
            let (mut s, mask, _) = fisheye_direction_scene();
            add_noise(&mut s, noise, seed);
            let out =
                run_bspline_masked_trend(&mut s, &mask, false, true, &DEFAULT_SCHEDULE, trend);
            fish(
                "fisheye_directions",
                seed,
                on,
                ff,
                &ba_bspline(&out),
                0.5,
                1.7,
            );
            let (mut s, _) =
                make_pinhole_scene_for(sfmtool_pinhole(fp, &PLANTED_PINHOLE_BSPLINE), 10, 500);
            s.cam = sfmtool_pinhole(fp, &[0.0; 6]);
            add_noise(&mut s, noise, seed);
            let out = run_bspline_trend(&mut s, false, true, &DEFAULT_SCHEDULE, trend);
            pin(
                "pinhole_planted",
                seed,
                on,
                fp,
                &ba_bspline(&out),
                0.05,
                0.8,
            );
            let (mut s, _) =
                make_pinhole_scene_for(sfmtool_pinhole(fp, &PLANTED_PINHOLE_BSPLINE), 10, 500);
            s.cam = sfmtool_pinhole(238.0, &[0.0; 6]);
            scale_structure(&mut s, 238.0 / fp);
            add_noise(&mut s, noise, seed);
            let out = run_bspline_trend(&mut s, true, true, &DEFAULT_SCHEDULE, trend);
            pin(
                "pinhole_f_spline",
                seed,
                on,
                ba_focal(&out),
                &ba_bspline(&out),
                0.05,
                0.8,
            );
            let (mut s, mask, _) = pinhole_direction_scene();
            add_noise(&mut s, noise, seed);
            let out =
                run_bspline_masked_trend(&mut s, &mask, false, true, &DEFAULT_SCHEDULE, trend);
            pin(
                "pinhole_directions",
                seed,
                on,
                fp,
                &ba_bspline(&out),
                0.15,
                RHO_LIMIT,
            );
        }
    }
}
