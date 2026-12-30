// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use nalgebra::Unit;

/// Deterministic LCG so fixtures need no `rand` and are bitwise-stable.
struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Standard normal via Box-Muller.
    fn gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn rotation(&mut self) -> UnitQuaternion<f64> {
        let axis = Unit::new_normalize(Vector3::new(
            self.uniform(-1.0, 1.0),
            self.uniform(-1.0, 1.0),
            self.uniform(-1.0, 1.0),
        ));
        let angle = self.uniform(0.1, 2.5);
        UnitQuaternion::from_axis_angle(&axis, angle)
    }
}

/// A synthetic scene: the generating world-to-camera pose plus `n` world
/// points guaranteed in front of the camera (canonical: `z_cam < 0`) and their
/// exact unit bearings.
struct Scene {
    rotation: UnitQuaternion<f64>,
    translation: Vector3<f64>,
    points: Vec<Point3<f64>>,
    bearings: Vec<Vector3<f64>>,
}

impl Scene {
    /// Build a non-degenerate scene. Camera-frame points are drawn with
    /// `z < 0` (in front), so bearings are `normalize(R·X + t)` with negative
    /// z — the exact convention the solver expects.
    fn new(n: usize, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let rotation = rng.rotation();
        let translation = Vector3::new(
            rng.uniform(-3.0, 3.0),
            rng.uniform(-3.0, 3.0),
            rng.uniform(-3.0, 3.0),
        );
        let mut points = Vec::with_capacity(n);
        let mut bearings = Vec::with_capacity(n);
        let rinv = rotation.inverse();
        for _ in 0..n {
            // Camera-frame point in front of the canonical camera (z < 0).
            let cam = Vector3::new(
                rng.uniform(-3.0, 3.0),
                rng.uniform(-3.0, 3.0),
                rng.uniform(-8.0, -1.5),
            );
            bearings.push(cam.normalize());
            let world = rinv * (cam - translation);
            points.push(Point3::from(world));
        }
        Scene {
            rotation,
            translation,
            points,
            bearings,
        }
    }

    /// Angular difference (radians) of a candidate rotation from the truth.
    fn rot_err(&self, r: &UnitQuaternion<f64>) -> f64 {
        self.rotation.angle_to(r)
    }

    fn trans_err(&self, t: &Vector3<f64>) -> f64 {
        (self.translation - t).norm()
    }
}

/// True if `poses` contains the generating pose to floating-point accuracy.
fn contains_truth(poses: &[Pose], scene: &Scene) -> bool {
    poses
        .iter()
        .any(|(r, t)| scene.rot_err(r) < 1e-9 && scene.trans_err(t) < 1e-9)
}

#[test]
fn exact_recovery_on_random_configs() {
    for seed in 0..200 {
        let scene = Scene::new(3, seed * 7 + 1);
        let b = [scene.bearings[0], scene.bearings[1], scene.bearings[2]];
        let x = [scene.points[0], scene.points[1], scene.points[2]];
        let poses = p3p_solve(&b, &x);
        assert!(
            contains_truth(&poses, &scene),
            "seed {seed}: {} solutions, none matched the generating pose",
            poses.len()
        );
        // Every returned pose must have positive depths / valid rotation.
        for (r, t) in &poses {
            assert!(r.coords.iter().all(|v| v.is_finite()));
            assert!(t.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn near_planar_triples_recover() {
    // Three world points nearly coplanar with the origin plane but not
    // collinear — the fiddly case for the depth cubic.
    for seed in 0..50 {
        let mut rng = Lcg(seed * 13 + 3);
        let rotation = rng.rotation();
        let translation = Vector3::new(
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
        );
        let rinv = rotation.inverse();
        // Camera points share nearly the same depth (near-planar frontal set).
        let z = rng.uniform(-6.0, -3.0);
        let mut b = [Vector3::zeros(); 3];
        let mut x = [Point3::origin(); 3];
        for i in 0..3 {
            let cam = Vector3::new(
                rng.uniform(-2.0, 2.0),
                rng.uniform(-2.0, 2.0),
                z + 1e-3 * rng.uniform(-1.0, 1.0),
            );
            b[i] = cam.normalize();
            x[i] = Point3::from(rinv * (cam - translation));
        }
        let scene = Scene {
            rotation,
            translation,
            points: x.to_vec(),
            bearings: b.to_vec(),
        };
        let poses = p3p_solve(&b, &x);
        let best = poses
            .iter()
            .map(|(r, t)| scene.rot_err(r) + scene.trans_err(t))
            .fold(f64::INFINITY, f64::min);
        // Near-coplanar triples are inherently worse-conditioned than the
        // general case (the depth cubic loses a few digits), so the tolerance
        // is looser than the 1e-9 of `exact_recovery_on_random_configs`.
        assert!(
            best < 1e-6,
            "near-planar seed {seed}: best error {best} over {} solutions",
            poses.len()
        );
    }
}

#[test]
fn multiplicity_returns_all_valid_solutions() {
    // Collect the number of distinct solutions over many configs; the true
    // pose is always present, and configs with more than one positive-depth
    // solution return all of them (the estimator disambiguates with a 4th
    // point). Verify each returned pose actually reproduces the three bearings.
    let mut multi = 0;
    for seed in 0..100 {
        let scene = Scene::new(3, seed * 11 + 5);
        let b = [scene.bearings[0], scene.bearings[1], scene.bearings[2]];
        let x = [scene.points[0], scene.points[1], scene.points[2]];
        let poses = p3p_solve(&b, &x);
        assert!(contains_truth(&poses, &scene));
        if poses.len() > 1 {
            multi += 1;
        }
        // Each solution must reproject the three input bearings exactly.
        for (r, t) in &poses {
            for i in 0..3 {
                let d = (r * x[i].coords + t).normalize();
                assert!(
                    b[i].dot(&d) > 1.0 - 1e-9,
                    "seed {seed}: a returned pose does not reproduce bearing {i}"
                );
            }
        }
    }
    assert!(multi > 0, "expected some multi-solution configurations");
}

#[test]
fn degenerate_inputs_return_empty() {
    // Collinear world points.
    let b = [
        Vector3::new(0.1, 0.0, -1.0).normalize(),
        Vector3::new(0.0, 0.1, -1.0).normalize(),
        Vector3::new(-0.1, 0.05, -1.0).normalize(),
    ];
    let collinear = [
        Point3::new(0.0, 0.0, 5.0),
        Point3::new(1.0, 1.0, 6.0),
        Point3::new(2.0, 2.0, 7.0),
    ];
    assert!(p3p_solve(&b, &collinear).is_empty(), "collinear points");

    // Coincident bearings.
    let same = Vector3::new(0.0, 0.0, -1.0);
    let x = [
        Point3::new(0.0, 0.0, 5.0),
        Point3::new(1.0, 0.5, 6.0),
        Point3::new(-1.0, 1.0, 7.0),
    ];
    assert!(
        p3p_solve(&[same, same, b[2]], &x).is_empty(),
        "coincident bearings"
    );

    // Antipodal bearings.
    let anti = [
        Vector3::new(0.0, 0.0, -1.0),
        Vector3::new(0.0, 0.0, 1.0),
        b[2],
    ];
    assert!(p3p_solve(&anti, &x).is_empty(), "antipodal bearings");

    // Non-finite input.
    let nan_b = [Vector3::new(f64::NAN, 0.0, -1.0), b[1], b[2]];
    assert!(p3p_solve(&nan_b, &x).is_empty(), "non-finite bearing");
    let inf_x = [Point3::new(f64::INFINITY, 0.0, 5.0), x[1], x[2]];
    assert!(p3p_solve(&b, &inf_x).is_empty(), "non-finite point");
}

#[test]
fn a_translation_too_long_for_f64_gives_no_pose() {
    // A right triangle with legs of `unit`, seen from ten times as far away.
    let b = [
        Vector3::new(0.0, 0.0, -10.0),
        Vector3::new(1.0, 0.0, -10.0),
        Vector3::new(0.0, 1.0, -10.0),
    ];
    let solve_at = |unit: f64| {
        let x = [
            Point3::origin(),
            Point3::new(unit, 0.0, 0.0),
            Point3::new(0.0, unit, 0.0),
        ];
        p3p_solve(&b, &x)
    };
    let longest = |poses: &[Pose]| poses.iter().map(|(_, t)| t.amax()).fold(0.0, f64::max);
    let representable = solve_at(1e300);
    assert!(!representable.is_empty());
    assert!(longest(&representable).is_finite());
    assert_eq!(solve_at(1e308), []);
}

/// A contaminated correspondence set: the scene, per-correspondence bearings
/// and points, and a per-correspondence inlier mask.
type ContaminatedSet = (Scene, Vec<Vector3<f64>>, Vec<Point3<f64>>, Vec<bool>);

/// Build a contaminated correspondence set: `n` total, `inlier_frac` fraction
/// consistent with the scene's pose, the rest random bearings. Inlier bearings
/// carry small angular noise `noise_rad`.
fn contaminated(n: usize, inlier_frac: f64, noise_rad: f64, seed: u64) -> ContaminatedSet {
    let scene = Scene::new(n, seed);
    let mut rng = Lcg(seed ^ 0x9e37_79b9);
    let n_in = ((n as f64) * inlier_frac).round() as usize;
    let mut bearings = Vec::with_capacity(n);
    let mut truth = vec![false; n];
    for (i, is_inlier) in truth.iter_mut().enumerate() {
        if i < n_in {
            // Perturb the true bearing by a small random rotation.
            let mut d = scene.bearings[i];
            if noise_rad > 0.0 {
                let axis = Unit::new_normalize(Vector3::new(
                    rng.gaussian(),
                    rng.gaussian(),
                    rng.gaussian(),
                ));
                d = UnitQuaternion::from_axis_angle(&axis, noise_rad * rng.gaussian()) * d;
            }
            bearings.push(d.normalize());
            *is_inlier = true;
        } else {
            // A random unit bearing pointing generally forward.
            let d = Vector3::new(
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-2.0, -0.2),
            );
            bearings.push(d.normalize());
        }
    }
    let points = scene.points.clone();
    (scene, bearings, points, truth)
}

#[test]
fn contamination_sweep_recovers_pose() {
    let n = 160;
    for &frac in &[0.6, 0.4, 0.25, 0.12, 0.05] {
        let (scene, bearings, points, _truth) = contaminated(n, frac, 0.0, 424242);
        let opts = AbsolutePoseOptions {
            max_angular_error: 0.01,
            confidence: 0.999,
            max_iterations: 200_000,
            min_inliers: 5,
            seed: 7,
            local_optimization: true,
        };
        let est = estimate_absolute_pose(&bearings, &points, &opts)
            .unwrap_or_else(|| panic!("frac {frac}: expected a pose"));
        assert!(
            scene.rot_err(&est.rotation) < 1e-6,
            "frac {frac}: rotation error {}",
            scene.rot_err(&est.rotation)
        );
        assert!(
            scene.trans_err(&est.translation) < 1e-6,
            "frac {frac}: translation error {}",
            scene.trans_err(&est.translation)
        );
    }
}

#[test]
fn below_min_inliers_returns_none() {
    // Only 3 inliers, but require 6.
    let n = 100;
    let (_scene, bearings, points, _truth) = contaminated(n, 0.03, 0.0, 99);
    let opts = AbsolutePoseOptions {
        max_angular_error: 0.01,
        confidence: 0.999,
        max_iterations: 20_000,
        min_inliers: 6,
        seed: 1,
        local_optimization: true,
    };
    assert!(estimate_absolute_pose(&bearings, &points, &opts).is_none());
}

#[test]
fn determinism_same_seed_bit_identical() {
    let n = 150;
    let (_scene, bearings, points, _truth) = contaminated(n, 0.3, 0.001, 2024);
    let opts = AbsolutePoseOptions {
        max_angular_error: 0.01,
        confidence: 0.999,
        max_iterations: 50_000,
        min_inliers: 6,
        seed: 42,
        local_optimization: true,
    };
    let a = estimate_absolute_pose(&bearings, &points, &opts).unwrap();
    let b = estimate_absolute_pose(&bearings, &points, &opts).unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(a.rotation.coords.as_slice()),
        bits(b.rotation.coords.as_slice())
    );
    assert_eq!(
        bits(a.translation.as_slice()),
        bits(b.translation.as_slice())
    );
    assert_eq!(a.iterations, b.iterations);
    assert_eq!(a.inliers, b.inliers);
}

#[test]
fn determinism_different_seed_within_tolerance() {
    let n = 150;
    let (scene, bearings, points, _truth) = contaminated(n, 0.4, 0.0, 3030);
    let base = AbsolutePoseOptions {
        max_angular_error: 0.01,
        confidence: 0.999,
        max_iterations: 50_000,
        min_inliers: 6,
        seed: 1,
        local_optimization: true,
    };
    let a = estimate_absolute_pose(&bearings, &points, &base).unwrap();
    let b = estimate_absolute_pose(
        &bearings,
        &points,
        &AbsolutePoseOptions {
            seed: 98765,
            ..base
        },
    )
    .unwrap();
    assert!(scene.rot_err(&a.rotation) < 1e-6);
    assert!(scene.rot_err(&b.rotation) < 1e-6);
}

#[test]
fn local_optimization_improves_or_equals() {
    // Noisy inliers so the raw 3-point consensus is imperfect and the
    // Gauss-Newton refit (fitting all inliers) can only help.
    let n = 150;
    let (scene, bearings, points, _truth) = contaminated(n, 0.5, 0.003, 555);
    let base = AbsolutePoseOptions {
        max_angular_error: 0.02,
        confidence: 0.999,
        max_iterations: 50_000,
        min_inliers: 6,
        seed: 3,
        local_optimization: false,
    };
    let raw = estimate_absolute_pose(&bearings, &points, &base).unwrap();
    let lo = estimate_absolute_pose(
        &bearings,
        &points,
        &AbsolutePoseOptions {
            local_optimization: true,
            ..base
        },
    )
    .unwrap();
    let raw_err = scene.rot_err(&raw.rotation) + scene.trans_err(&raw.translation);
    let lo_err = scene.rot_err(&lo.rotation) + scene.trans_err(&lo.translation);
    assert!(
        lo_err <= raw_err + 1e-9,
        "local optimization worse: raw {raw_err}, lo {lo_err}"
    );
    assert!(
        lo.inliers.iter().filter(|&&b| b).count() >= raw.inliers.iter().filter(|&&b| b).count()
    );
}

#[test]
fn local_optimization_refits_when_consensus_is_already_complete() {
    // Every correspondence is a noisy inlier and the threshold admits all of
    // them, so the first 3-point pose already has the full consensus and the
    // refit cannot grow it. The refit must still replace the 3-point pose,
    // because it fits all inliers instead of three.
    let n = 100;
    let (scene, bearings, points, _truth) = contaminated(n, 1.0, 0.002, 777);
    let base = AbsolutePoseOptions {
        max_angular_error: 0.1,
        confidence: 0.999,
        max_iterations: 50_000,
        min_inliers: 6,
        seed: 11,
        local_optimization: false,
    };
    let raw = estimate_absolute_pose(&bearings, &points, &base).unwrap();
    let lo = estimate_absolute_pose(
        &bearings,
        &points,
        &AbsolutePoseOptions {
            local_optimization: true,
            ..base
        },
    )
    .unwrap();
    assert!(raw.inliers.iter().all(|&b| b));
    assert!(lo.inliers.iter().all(|&b| b));
    let raw_err = scene.rot_err(&raw.rotation) + scene.trans_err(&raw.translation);
    let lo_err = scene.rot_err(&lo.rotation) + scene.trans_err(&lo.translation);
    assert!(
        lo_err < raw_err,
        "refit not kept on an equal inlier count: raw {raw_err}, lo {lo_err}"
    );
}

// ── Model-genericity: equidistant fisheye bearings past 90° ────────────────
//
// The estimator is bearing-native, so a camera model reaches it only through
// whatever produced the bearings. These pin that the *solver* has no hidden
// perspective assumption: its only sign constraints are the depths `λ > 0`
// along the observed rays and the angular consensus test, both of which are
// satisfied by a point imaged at `θ > 90°` — genuinely in front of a >180°
// lens but with canonical `z_cam > 0`.

/// A scene whose points are deliberately spread past 90° off the optical
/// axis: half the bearings have canonical `z > 0`.
fn wide_fov_scene(n: usize, seed: u64) -> (Scene, usize) {
    let mut rng = Lcg(seed);
    let rotation = rng.rotation();
    let translation = Vector3::new(
        rng.uniform(-3.0, 3.0),
        rng.uniform(-3.0, 3.0),
        rng.uniform(-3.0, 3.0),
    );
    let mut points = Vec::with_capacity(n);
    let mut bearings = Vec::with_capacity(n);
    let mut n_behind = 0usize;
    let r_inv = rotation.inverse();
    for i in 0..n {
        // Sweep θ over [5°, 140°] so a good share of the observations sit
        // behind the image plane.
        let theta = (5.0 + 135.0 * (i as f64) / (n as f64 - 1.0)).to_radians();
        let phi = rng.uniform(0.0, std::f64::consts::TAU);
        let range = rng.uniform(2.0, 8.0);
        let dir = Vector3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            -theta.cos(),
        );
        if dir.z > 0.0 {
            n_behind += 1;
        }
        let cam_pt = dir * range;
        // World point from the camera-frame point: X = Rᵀ(x_cam − t).
        let world = r_inv * (cam_pt - translation);
        points.push(Point3::from(world));
        bearings.push(dir);
    }
    (
        Scene {
            rotation,
            translation,
            points,
            bearings,
        },
        n_behind,
    )
}

#[test]
fn p3p_solves_bearings_past_ninety_degrees() {
    for seed in [1u64, 7, 19, 33] {
        let (scene, n_behind) = wide_fov_scene(24, seed);
        assert!(n_behind >= 8, "scene did not reach past 90° ({n_behind})");
        // Pick a triple that includes at least one backward bearing.
        let idx = [1usize, 12, 22];
        assert!(idx.iter().any(|&i| scene.bearings[i].z > 0.0));
        let b = [
            scene.bearings[idx[0]],
            scene.bearings[idx[1]],
            scene.bearings[idx[2]],
        ];
        let x = [
            scene.points[idx[0]],
            scene.points[idx[1]],
            scene.points[idx[2]],
        ];
        let sols = p3p_solve(&b, &x);
        assert!(!sols.is_empty(), "no P3P solution (seed {seed})");
        let best = sols
            .iter()
            .map(|(r, t)| r.angle_to(&scene.rotation) + (t - scene.translation).norm())
            .fold(f64::INFINITY, f64::min);
        assert!(best < 1e-9, "P3P missed the planted pose by {best}");
    }
}

#[test]
fn estimate_absolute_pose_recovers_a_wide_fov_pose() {
    for seed in [3u64, 11, 29] {
        let (scene, n_behind) = wide_fov_scene(60, seed);
        assert!(n_behind >= 20);
        let est = estimate_absolute_pose(
            &scene.bearings,
            &scene.points,
            &AbsolutePoseOptions::default(),
        )
        .expect("no consensus on a clean wide-FOV scene");
        assert_eq!(
            est.inliers.iter().filter(|&&b| b).count(),
            scene.points.len(),
            "backward-of-image-plane observations were rejected as outliers"
        );
        assert!(est.rotation.angle_to(&scene.rotation) < 1e-9);
        assert!((est.translation - scene.translation).norm() < 1e-9);
    }
}

// ── The scene's unit ───────────────────────────────────────────────────────

/// Powers of two a scene is restated in: the lengths of these tests, a few
/// units, become 1e-18 to 1e13.
const UNIT_POWERS: [i32; 6] = [-60, -20, -10, 10, 20, 40];

/// `points` stated in a unit `1/unit` as long.
fn restated(points: &[Point3<f64>], unit: f64) -> Vec<Point3<f64>> {
    points.iter().map(|p| p * unit).collect()
}

#[test]
fn a_triple_gives_the_same_poses_in_every_scene_unit() {
    let mut solutions = 0;
    for seed in 0..200 {
        let scene = Scene::new(3, seed * 7 + 1);
        let b = [scene.bearings[0], scene.bearings[1], scene.bearings[2]];
        let solve_at = |unit: f64| {
            let x = restated(&scene.points, unit);
            let poses = p3p_solve(&b, &[x[0], x[1], x[2]]);
            let restore = |(r, t): Pose| (r, t / unit);
            poses.into_iter().map(restore).collect::<Vec<_>>()
        };
        let one = solve_at(1.0);
        solutions += one.len();
        for power in UNIT_POWERS {
            assert_eq!(
                solve_at(2f64.powi(power)),
                one,
                "seed {seed} at a unit of 2^{power}"
            );
        }
    }
    assert!(
        solutions >= 200,
        "only {solutions} solutions over 200 triples"
    );
}

#[test]
fn an_exact_triple_is_recovered_at_every_scale() {
    for scale in [1e-6, 1e-3, 1.0, 1e3, 1e6] {
        for seed in 0..200 {
            let scene = Scene::new(3, seed * 7 + 1);
            let b = [scene.bearings[0], scene.bearings[1], scene.bearings[2]];
            let x = restated(&scene.points, scale);
            let poses: Vec<Pose> = p3p_solve(&b, &[x[0], x[1], x[2]])
                .into_iter()
                .map(|(r, t)| (r, t / scale))
                .collect();
            assert!(
                contains_truth(&poses, &scene),
                "scale {scale:e}, seed {seed}: none of {} solutions is the generating pose",
                poses.len()
            );
        }
    }
}

#[test]
fn an_estimate_is_the_same_in_every_scene_unit() {
    for seed in 0..4 {
        let (_, bearings, points, _) = contaminated(120, 0.4, 0.002, 31 + seed);
        let options = AbsolutePoseOptions {
            seed,
            ..Default::default()
        };
        let estimate_at = |unit: f64| {
            let est = estimate_absolute_pose(&bearings, &restated(&points, unit), &options)
                .unwrap_or_else(|| panic!("seed {seed}: no pose at a unit of {unit:e}"));
            let translation = est.translation / unit;
            (est.rotation, translation, est.inliers, est.iterations)
        };
        let one = estimate_at(1.0);
        for power in UNIT_POWERS {
            assert_eq!(
                estimate_at(2f64.powi(power)),
                one,
                "seed {seed} at a unit of 2^{power}"
            );
        }
    }
}

#[test]
fn a_refit_is_the_same_in_every_scene_unit() {
    let (scene, bearings, points, _) = contaminated(60, 1.0, 0.002, 5);
    let inliers: Vec<usize> = (0..points.len()).collect();
    let r0 = UnitQuaternion::from_scaled_axis(Vector3::new(0.03, -0.02, 0.01)) * scene.rotation;
    let t0 = scene.translation + Vector3::new(0.1, -0.2, 0.15);
    let refit_at = |unit: f64| {
        let (r, t) = refine_pose(r0, t0 * unit, &bearings, &restated(&points, unit), &inliers);
        (r, t / unit)
    };
    let one = refit_at(1.0);
    let cost = |r, t| angular_cost(r, t, &bearings, &points, &inliers);
    assert!(
        cost(&one.0, &one.1) < cost(&scene.rotation, &scene.translation),
        "the refit fits the noisy bearings no better than the generating pose"
    );
    for power in UNIT_POWERS {
        assert_eq!(refit_at(2f64.powi(power)), one, "at a unit of 2^{power}");
    }
}

#[test]
fn a_point_on_the_camera_centre_has_no_direction_in_any_scene_unit() {
    let r = UnitQuaternion::identity();
    let t = Vector3::new(1.0, -2.0, 3.0);
    // Two units in the last place off the centre, and a point 1e-6 off it.
    let on_centre = Point3::new(-1.0, 2.0, -3.0 * (1.0 + f64::EPSILON));
    let near = Point3::new(-1.0, 2.0, -3.0 - 1e-6);
    for power in UNIT_POWERS {
        let unit = 2f64.powi(power);
        assert_eq!(predict_dir(&r, &(t * unit), &(on_centre * unit)), None);
        let direction = predict_dir(&r, &(t * unit), &(near * unit));
        assert_eq!(direction, Some(-Vector3::z()), "at a unit of 2^{power}");
    }
}

// ── The scene's origin ─────────────────────────────────────────────────────

/// An offset of 10⁶ units, whole so that adding it to a coordinate and taking
/// it off again leaves the coordinate as the addition rounded it.
const FAR_ORIGIN: [f64; 3] = [480_000.0, -600_000.0, 640_000.0];

/// A hundred times the relative rounding of an `f64` at that distance, in
/// units and, over scenes a few units across, in radians. A camera-frame place
/// `R·X + t` there carries a few such roundings.
const FAR_ROUNDING: f64 = 100.0 * 1e6 * f64::EPSILON;

#[test]
fn an_estimate_is_the_same_camera_far_from_the_scene_origin() {
    let offset = Vector3::from(FAR_ORIGIN);
    for seed in 0..4 {
        let (_, bearings, points, _) = contaminated(120, 0.4, 0.002, 31 + seed);
        let far: Vec<Point3<f64>> = points.iter().map(|p| p + offset).collect();
        let near: Vec<Point3<f64>> = far.iter().map(|p| p - offset).collect();
        let options = AbsolutePoseOptions {
            seed,
            ..Default::default()
        };
        let estimate = |points: &[Point3<f64>]| {
            let est = estimate_absolute_pose(&bearings, points, &options)
                .unwrap_or_else(|| panic!("seed {seed}: no pose"));
            let centre = -(est.rotation.inverse() * est.translation);
            (est, centre)
        };
        let (near, near_centre) = estimate(&near);
        let (far, far_centre) = estimate(&far);
        assert_eq!(far.inliers, near.inliers, "seed {seed}");
        assert_eq!(far.iterations, near.iterations, "seed {seed}");
        let turn = far.rotation.angle_to(&near.rotation);
        let shift = (far_centre - offset - near_centre).norm();
        assert!(
            turn < FAR_ROUNDING && shift < FAR_ROUNDING,
            "seed {seed}: {turn:e} rad and {shift:e} units apart"
        );
    }
}
