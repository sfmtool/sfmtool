// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bounds on the per-image adjustments: the reduced system solved with
//! steps held at their bounds, a stored adjustment outside its interval moved
//! into it, an image kept at its bound and let go from it, and the report of
//! the images that end at one.

use super::*;

/// A symmetric positive definite system `S·δ = −g` of three slots, every pair
/// coupled, with the strict upper triangle filled with a value the solve must
/// not read.
fn coupled_system() -> (DMatrix<f64>, DVector<f64>) {
    let mut s = DMatrix::from_element(3, 3, 1e6);
    for (r, c, v) in [
        (0, 0, 4.0),
        (1, 0, 1.5),
        (1, 1, 3.0),
        (2, 0, -1.0),
        (2, 1, 0.8),
        (2, 2, 2.0),
    ] {
        s[(r, c)] = v;
    }
    (s, DVector::from_vec(vec![-2.0, -5.0, 1.0]))
}

/// Entry `(r, c)` of a symmetric matrix held in its lower triangle.
fn lower(s: &DMatrix<f64>, r: usize, c: usize) -> f64 {
    s[(r.max(c), r.min(c))]
}

/// The gradient of the system's quadratic at the step `delta`, `S·δ + g`.
fn step_gradient(s: &DMatrix<f64>, g: &DVector<f64>, delta: &DVector<f64>) -> Vec<f64> {
    (0..g.len())
        .map(|r| (0..g.len()).map(|c| lower(s, r, c) * delta[c]).sum::<f64>() + g[r])
        .collect()
}

#[test]
fn a_step_inside_its_limits_is_the_free_solution_to_the_bit() {
    let (s, g) = coupled_system();
    let free = solve_reduced(&s, &g, &Progress::none()).unwrap().unwrap();
    let limits: Vec<StepLimit> = (0..3)
        .map(|slot| StepLimit {
            slot,
            lo: -10.0,
            hi: 10.0,
        })
        .collect();
    let (step, added) =
        solve_reduced_in_bounds(&mut s.clone(), &mut g.clone(), &limits, &Progress::none())
            .unwrap()
            .unwrap();
    assert_eq!(added, 0);
    for k in 0..3 {
        assert_eq!(step[k].to_bits(), free[k].to_bits(), "slot {k}");
    }
}

#[test]
fn a_step_that_crosses_its_bound_is_fixed_there_and_the_others_solved_again() {
    let (s, g) = coupled_system();
    let free = solve_reduced(&s, &g, &Progress::none()).unwrap().unwrap();
    assert!(free[1] > 1.0, "the free step {} does not cross", free[1]);
    let limits = [StepLimit {
        slot: 1,
        lo: -1.0,
        hi: 1.0,
    }];
    let (step, added) =
        solve_reduced_in_bounds(&mut s.clone(), &mut g.clone(), &limits, &Progress::none())
            .unwrap()
            .unwrap();
    assert_eq!(added, 1);
    assert_eq!(step[1], 1.0);
    // The other slots are at the minimum given that one, which the free
    // solution with the one slot clipped is not.
    let gradient = step_gradient(&s, &g, &step);
    assert!(
        gradient[0].abs() < 1e-12 && gradient[2].abs() < 1e-12,
        "{gradient:?}"
    );
    assert!(gradient[1] < 0.0, "the held slot is not pulled outward");
    let clipped = DVector::from_vec(vec![free[0], 1.0, free[2]]);
    assert!(step_gradient(&s, &g, &clipped)[0].abs() > 0.1);
}

#[test]
fn a_slot_that_crosses_only_once_another_is_fixed_is_fixed_too() {
    let (s, g) = coupled_system();
    let limited = |limits: &[StepLimit]| {
        solve_reduced_in_bounds(&mut s.clone(), &mut g.clone(), limits, &Progress::none())
            .unwrap()
            .unwrap()
    };
    let first = StepLimit {
        slot: 1,
        lo: -1.0,
        hi: 1.0,
    };
    let free = solve_reduced(&s, &g, &Progress::none()).unwrap().unwrap();
    let (once, _) = limited(&[first]);
    // A limit on slot 2 between its free step and its step with slot 1 fixed.
    assert!(once[2] > free[2] + 0.1, "{} {}", once[2], free[2]);
    let hi = 0.5 * (once[2] + free[2]);
    let second = StepLimit {
        slot: 2,
        lo: -100.0,
        hi,
    };
    let (step, added) = limited(&[first, second]);
    assert_eq!(added, 2);
    assert_eq!((step[1], step[2]), (1.0, hi));
    assert!(step_gradient(&s, &g, &step)[0].abs() < 1e-12);
}

#[test]
fn a_stored_adjustment_is_moved_to_the_nearer_end_of_its_interval() {
    let bounds = ImagePriorOptions::default().component_bounds();
    let stored = IntrinsicAdjustment {
        focal: -0.6,
        principal_point: [0.2, 0.01],
        radial_bspline: [0.03, -0.2],
        rolling_shutter: [0.0; 3],
    };
    let mut a = stored;
    project_into_bounds(&mut a, [true; IMG_PARAMS], &bounds);
    assert!((a.focal.ln_1p() + 0.1).abs() < 1e-15, "{}", a.focal);
    assert_eq!(a.principal_point, [0.05, 0.01]);
    assert_eq!(a.radial_bspline, [0.03, -0.05]);
    // Moving it again changes no bit, and a component not released stays.
    let mut again = a;
    project_into_bounds(&mut again, [true; IMG_PARAMS], &bounds);
    assert_eq!(again, a);
    let mut held = stored;
    project_into_bounds(&mut held, releases(false, true), &bounds);
    assert_eq!(held.focal, stored.focal);
    assert_eq!(held.radial_bspline, stored.radial_bspline);
    assert_eq!(held.principal_point, [0.05, 0.01]);
}

/// The options at their defaults with no bound on any adjustment.
fn unbounded() -> ImagePriorOptions {
    ImagePriorOptions {
        bound: ImagePriorWidths::INFINITE,
        ..ImagePriorOptions::default()
    }
}

/// One round at the loose first widths, a tenth of the focal and of the short
/// side, with `bound`. The width derived after it on these scenes, whose other
/// images hardly differ, would pull a lone runaway back by itself.
fn loose(bound: ImagePriorWidths) -> ImagePriorOptions {
    let defaults = ImagePriorOptions::default();
    ImagePriorOptions {
        fixed: Some(defaults.loose),
        bound,
        ..defaults
    }
}

/// Twelve images of one camera with no adjustment, image 0 seeing twelve
/// points and the others 160, and 0.3 px of noise. Image 0's observations
/// are made through a focal and a principal point far from the camera's.
fn runaway_scene() -> Scene {
    let mut planted = [IntrinsicAdjustment::default(); 12];
    planted[0].focal = -0.4;
    planted[0].principal_point = [0.2, -0.15];
    per_image_scene(
        &wide_pinhole(320.0, 240.0),
        12,
        300,
        &planted,
        0.3,
        21,
        |i| if i == 0 { 12 } else { 160 },
    )
}

/// How far image `i`'s focal log scale and principal-point offsets are from
/// zero, as fractions of the default bounds: the largest.
fn largest_share_of_bound(a: &IntrinsicAdjustment) -> f64 {
    let bounds = ImagePriorOptions::default().component_bounds();
    (0..IMG_ADJ_COLS)
        .map(|k| adj_component(a, k).abs() / bounds[k])
        .fold(0.0, f64::max)
}

#[test]
fn an_image_that_runs_away_without_bounds_ends_at_one_with_them() {
    // Image 0 has twelve observations its shared camera does not explain.
    // Without bounds its focal and principal point take them up, far past what
    // a lens moves; with them it ends at a bound and is reported, and no other
    // image is.
    let truth = wide_pinhole(320.0, 240.0);
    let scene = runaway_scene();
    let run = |prior: &ImagePriorOptions| {
        let mut s = scene.clone();
        run_image(&mut s, &truth, &[], IMAGE_BOTH, Some(prior), &settings())
    };
    let free = run(&loose(ImagePriorWidths::INFINITE));
    assert!(
        largest_share_of_bound(&free.image_adjustments[0]) > 4.0,
        "image 0 does not run away: {:?}",
        free.image_adjustments[0]
    );
    assert!(free.images_at_bound.is_empty());
    let bounded = run(&loose(ImagePriorOptions::default().bound));
    // The images' mean, which the camera takes after the round, moves away from
    // image 0 by part of a bound, which is how far past it image 0 ends.
    assert!(
        largest_share_of_bound(&bounded.image_adjustments[0]) < 1.4,
        "{:?}",
        bounded.image_adjustments[0]
    );
    assert!(!bounded.images_at_bound.is_empty());
    assert!(
        bounded.images_at_bound.iter().all(|a| a.image == 0),
        "{:?}",
        bounded.images_at_bound
    );
    // The side reported is the one the adjustment is on.
    for a in &bounded.images_at_bound {
        let k = (0..IMG_PARAMS)
            .find(|&k| param_kind(k) == (a.parameter, a.component))
            .unwrap();
        let x = adj_component(&bounded.image_adjustments[0], k);
        assert_eq!(a.upper, x > 0.0, "{a:?} at {x}");
    }
}

#[test]
fn an_image_leaves_its_bound_once_its_observations_let_it() {
    // Image 0 starts at the ends of its intervals, as a solve over wrong
    // observations leaves it, and its observations are now right: the solve
    // brings it back to the shared camera, and reports nothing. It runs one
    // round, since the re-centring after a round moves an image off its bound
    // by itself.
    let truth = wide_pinhole(320.0, 240.0);
    let planted = [IntrinsicAdjustment::default(); 12];
    let mut s = per_image_scene(&truth, 12, 300, &planted, 0.0, 21, |_| 80);
    perturb_poses(&mut s);
    let mut start = vec![IntrinsicAdjustment::default(); 12];
    start[0] = IntrinsicAdjustment {
        focal: 0.1f64.exp_m1(),
        principal_point: [-0.05, 0.05],
        ..IntrinsicAdjustment::default()
    };
    let out = run_image(
        &mut s,
        &truth,
        &start,
        IMAGE_BOTH,
        Some(&loose(ImagePriorOptions::default().bound)),
        &settings_at(10.0, f64::INFINITY),
    );
    assert!(
        largest_share_of_bound(&out.image_adjustments[0]) < 1e-3,
        "{:?}",
        out.image_adjustments[0]
    );
    assert!(out.images_at_bound.is_empty(), "{:?}", out.images_at_bound);
}

#[test]
fn the_guard_keeps_an_image_whose_stored_adjustment_is_moved_into_its_interval() {
    // Image 0 stores a principal point 0.15 of the short side off with the
    // pose that fits it: its observations are made through that offset. Moved
    // to its bound at that pose, every residual of the image would be 48 px,
    // past a 10 px guard. Its pose turns with the move, so the guard keeps the
    // image but for a point or two in its corners, which a turn displaces most.
    let truth = wide_pinhole(320.0, 240.0);
    let mut planted = vec![IntrinsicAdjustment::default(); 12];
    planted[0].principal_point = [0.15, 0.0];
    let mut s = per_image_scene(&truth, 12, 300, &planted, 0.0, 21, |_| 80);
    // A round of no iterations hands back the moved adjustment and pose.
    let mut moved = s.clone();
    let start = run_image(
        &mut moved,
        &truth,
        &planted,
        IMAGE_PP,
        Some(&loose(ImagePriorOptions::default().bound)),
        &BundleSolveOptions {
            max_iters: 0,
            ..settings_at(1.0, 10.0)
        },
    );
    assert_eq!(
        start.images_at_bound,
        vec![ImageAtBound {
            image: 0,
            parameter: ImageAdjustmentParameter::PrincipalPoint,
            component: 0,
            upper: true,
        }]
    );
    assert_ne!(moved.quats[0], s.quats[0]);
    let out = run_image(
        &mut s,
        &truth,
        &planted,
        IMAGE_PP,
        None,
        &settings_at(1.0, 10.0),
    );
    let dropped = s.obs_img.len() - out.rounds[0].kept_observations;
    assert!(
        dropped <= 2,
        "{dropped} of image 0's 80 observations dropped"
    );
    let mut of_image: Vec<f64> = (0..s.obs_img.len())
        .filter(|&k| s.obs_img[k] == 0)
        .map(|k| out.residual_norms[k])
        .collect();
    let median = crate::numeric::median_in_place(&mut of_image);
    assert!(median < 15.0, "image 0's median residual is {median}");
}

/// The largest distance between the projections of `points` at `a` through
/// `from` and at `b` through `to`.
fn largest_displacement(
    points: &[(Vector3<f64>, bool)],
    (from, a): (&CameraIntrinsics, &(UnitQuaternion<f64>, Vector3<f64>)),
    (to, b): (&CameraIntrinsics, &(UnitQuaternion<f64>, Vector3<f64>)),
) -> f64 {
    points
        .iter()
        .map(|&(x, dir)| {
            let at = |cam: &CameraIntrinsics, pose: &(UnitQuaternion<f64>, Vector3<f64>)| {
                let c = pose.0 * x + if dir { Vector3::zeros() } else { pose.1 };
                cam.ray_to_pixel([c.x, c.y, c.z]).unwrap()
            };
            let ((u0, v0), (u1, v1)) = (at(from, a), at(to, b));
            (u1 - u0).hypot(v1 - v0)
        })
        .fold(0.0, f64::max)
}

#[test]
fn a_pose_moves_with_its_adjustment_so_that_the_points_stay_put() {
    // A narrow lens, on which the frame is close to a plane: a principal point
    // is nearly a turn, and a focal nearly a move towards the points.
    let camera = pinhole_with_field(20.0, 320.0, 240.0);
    let pose = (
        UnitQuaternion::from_scaled_axis(Vector3::new(0.1, -0.2, 0.05)),
        Vector3::new(0.3, -0.1, -10.0),
    );
    // Points around the camera's axis, 9 to 11 units in front.
    let finite: Vec<(Vector3<f64>, bool)> = (0..12)
        .map(|i| {
            let a = f64::from(i);
            let c = Vector3::new(a.cos(), 0.7 * a.sin(), -10.0 + (2.0 * a).sin());
            (pose.0.inverse() * (c - pose.1), false)
        })
        .collect();
    let adjusted = |focal: f64, x: f64| {
        let a = IntrinsicAdjustment {
            focal,
            principal_point: [x, 0.0],
            ..Default::default()
        };
        camera.with_adjustment(&a, None)
    };

    // A principal point 0.2 to 0.05: 72 px, all but a few of them a turn.
    let (from, to) = (adjusted(0.0, 0.2), adjusted(0.0, 0.05));
    let unmoved = largest_displacement(&finite, (&from, &pose), (&to, &pose));
    let kept = pose_keeping_projections(&from, &to, &finite, pose);
    let moved = largest_displacement(&finite, (&from, &pose), (&to, &kept));
    assert!(
        unmoved > 70.0 && moved < 5.0,
        "{unmoved} px, then {moved} px"
    );

    // A focal of 0.5 to 0.9 of the camera's needs the translation.
    let (from, to) = (adjusted(-0.5, 0.0), adjusted(-0.1, 0.0));
    let unmoved = largest_displacement(&finite, (&from, &pose), (&to, &pose));
    let kept = pose_keeping_projections(&from, &to, &finite, pose);
    let moved = largest_displacement(&finite, (&from, &pose), (&to, &kept));
    assert!(moved < 0.2 * unmoved, "{unmoved} px, then {moved} px");

    // Points at infinity are kept by the turn, and the centre stays put.
    let far: Vec<(Vector3<f64>, bool)> = finite
        .iter()
        .map(|&(x, _)| ((x + pose.0.inverse() * pose.1).normalize(), true))
        .collect();
    let (from, to) = (adjusted(0.0, 0.2), adjusted(0.0, 0.05));
    let kept = pose_keeping_projections(&from, &to, &far, pose);
    let moved = largest_displacement(&far, (&from, &pose), (&to, &kept));
    assert!(moved < 5.0, "{moved} px");
    let centre = |p: &(UnitQuaternion<f64>, Vector3<f64>)| -(p.0.inverse() * p.1);
    assert!((centre(&kept) - centre(&pose)).norm() < 1e-12);

    // An image that sees nothing keeps its pose.
    assert_eq!(pose_keeping_projections(&from, &to, &[], pose), pose);
}

#[test]
fn an_image_at_its_bound_is_solved_there_and_does_not_hold_up_the_others() {
    // Image 0's principal point is 0.08 of the short side off, past its bound.
    // It ends at the bound on that axis, and the solve converges with the
    // other images' adjustments recovered, to within what the points image 0
    // sees are moved by the part of its offset it may not take.
    let truth = wide_pinhole(320.0, 240.0);
    let mut planted = principal_point_draws(12, 0.004);
    planted[0].principal_point = [0.08, 0.0];
    let count = |i: usize| if i == 0 { 20 } else { 80 };
    let run = |prior: Option<ImagePriorOptions>| {
        let mut s = per_image_scene(&truth, 12, 300, &planted, 0.0, 21, count);
        run_image(
            &mut s,
            &truth,
            &[],
            IMAGE_PP,
            prior.as_ref(),
            &settings_at(1.0, f64::INFINITY),
        )
    };
    // The bounds are the defaults, which hold where no options are given.
    let bounded = run(None);
    assert_eq!(
        bounded.images_at_bound,
        vec![ImageAtBound {
            image: 0,
            parameter: ImageAdjustmentParameter::PrincipalPoint,
            component: 0,
            upper: true,
        }]
    );
    assert_eq!(bounded.rounds.last().unwrap().end, RoundEnd::Converged);
    // Compare the images with one another, which no mean enters.
    let worst = |out: &BundleAdjustment| {
        (2..12)
            .flat_map(|i| (0..2).map(move |k| (i, k)))
            .map(|(i, k)| {
                let solved = out.image_adjustments[i].principal_point[k]
                    - out.image_adjustments[1].principal_point[k];
                let want = planted[i].principal_point[k] - planted[1].principal_point[k];
                (solved - want).abs()
            })
            .fold(0.0, f64::max)
    };
    let (held, free) = (worst(&bounded), worst(&run(Some(unbounded()))));
    assert!(held < 4e-3, "the others are off by {held}, {free} without");
}

#[test]
fn bounds_no_image_reaches_change_nothing() {
    // The default bounds against none, on a scene whose adjustments stay well
    // inside them: the same solve, bit for bit.
    let truth = wide_pinhole(326.0, 236.0);
    let planted = principal_point_draws(10, 0.004);
    let scene = per_image_scene(&truth, 10, 200, &planted, 0.3, 21, |_| 50);
    let start = wide_pinhole(320.0, 240.0);
    let (mut a, mut b) = (scene.clone(), scene.clone());
    let with = run_image(&mut a, &start, &[], IMAGE_BOTH, None, &settings());
    let without = run_image(
        &mut b,
        &start,
        &[],
        IMAGE_BOTH,
        Some(&unbounded()),
        &settings(),
    );
    assert_bitwise_equal(&a, &with, &b, &without);
    assert_eq!(with.cameras, without.cameras);
    assert_eq!(with.image_adjustments, without.image_adjustments);
    assert_eq!(with.rounds, without.rounds);
    assert!(with.images_at_bound.is_empty());
}

#[test]
fn a_solve_that_runs_no_round_hands_back_a_stored_runaway_as_it_was() {
    // Too few observations to solve over: the state passes through, the
    // adjustment outside its interval and its image's pose with it. An image
    // with no observation keeps its own through a solve that runs.
    let truth = wide_pinhole(320.0, 240.0);
    let planted = [IntrinsicAdjustment::default(); 8];
    let runaway = IntrinsicAdjustment {
        focal: -0.6,
        ..IntrinsicAdjustment::default()
    };
    let mut start = vec![IntrinsicAdjustment::default(); 8];
    start[7] = runaway;
    let mut s = per_image_scene(&truth, 8, 200, &planted, 0.0, 21, |_| 50);
    let degenerate = BundleSolveOptions {
        min_obs: s.obs_img.len() + 1,
        ..settings()
    };
    let poses = (s.quats.clone(), s.trans.clone());
    let out = run_image(&mut s, &truth, &start, IMAGE_BOTH, None, &degenerate);
    assert!(out.rounds.is_empty());
    assert_eq!((s.quats.clone(), s.trans.clone()), poses);
    assert_eq!(out.image_adjustments[7], runaway);
    assert!(out.images_at_bound.is_empty());

    let mut s = per_image_scene(&truth, 8, 200, &planted, 0.0, 21, |i| {
        if i == 7 {
            0
        } else {
            50
        }
    });
    let out = run_image(&mut s, &truth, &start, IMAGE_F, None, &settings());
    assert!((out.image_adjustments[7].focal + 0.6).abs() < 1e-3);
    assert!(out.images_at_bound.is_empty());
}

#[test]
fn an_image_at_a_bound_gives_no_sample_of_that_parameter() {
    // Two images inside their bounds and one at the end of its focal's: the
    // focal's spread is the one the two alone give, and the principal point's
    // still reads all three.
    let mut inv = ImageParamsMatrix::zeros();
    for k in 0..3 {
        inv[(k, k)] = 1e-8;
    }
    let sample = |t: f64, x: f64| {
        (
            IntrinsicAdjustment {
                focal: t.exp_m1(),
                principal_point: [x, x],
                ..IntrinsicAdjustment::default()
            },
            Some(inv),
        )
    };
    let derive = |third_t: f64, prior: &ImagePriorOptions| {
        let samples = [
            sample(0.01, 0.01),
            sample(-0.01, -0.01),
            sample(third_t, 0.03),
        ];
        derive_image_prior_widths(&samples, releases(true, true), prior.loose, 0.1, 0.1, prior).1
    };
    let at = derive(0.1, &ImagePriorOptions::default());
    let counted = derive(0.1, &unbounded());
    // The two images' median deviation from their median is 0.02 or 0 by which
    // of them the median takes; the third moves it to 0.02 of three.
    assert!(at.focal.is_finite());
    assert_ne!(at.focal, counted.focal);
    assert_eq!(at.principal_point, counted.principal_point);
}

#[test]
fn a_bound_that_is_not_positive_is_refused() {
    let truth = wide_pinhole(320.0, 240.0);
    let planted = [IntrinsicAdjustment::default(); 4];
    let mut s = per_image_scene(&truth, 4, 60, &planted, 0.0, 21, |_| 30);
    let before = s.quats.clone();
    let cameras = BaCameras::shared(&truth, 4);
    for adjust in [Adjust::from(&settings()), Adjust::from(&passes())] {
        for bad in [0.0, -0.1, f64::NAN] {
            let mut prior = ImagePriorOptions::default();
            prior.bound.principal_point = bad;
            let refused = solve_every(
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
                false,
                false,
                false,
                false,
                true,
                true,
                false,
                false,
                Some(&prior),
                adjust.clone(),
                &Progress::none(),
            );
            assert!(
                matches!(
                    refused,
                    Err(BaInputError::ImageBound {
                        parameter: ImageAdjustmentParameter::PrincipalPoint,
                        ..
                    })
                ),
                "{bad}: {:?}",
                refused.map(|_| ())
            );
        }
    }
    assert_eq!(s.quats, before);
}

#[test]
fn an_image_that_sees_only_points_at_infinity_is_held_at_its_bound() {
    // Every point is a direction, and image 0's principal point is 0.08 of
    // the short side off. Rotations alone take up part of that, and the rest
    // takes image 0 to its bound, while every point stays a direction.
    let truth = wide_pinhole(320.0, 240.0);
    let n_img = 8;
    let mut planted = vec![IntrinsicAdjustment::default(); n_img];
    planted[0].principal_point = [0.08, 0.0];
    let quats: Vec<UnitQuaternion<f64>> = (0..n_img)
        .map(|i| {
            UnitQuaternion::from_scaled_axis(Vector3::new(
                0.15 * jitter(i, 1),
                0.15 * jitter(i, 2),
                1.5 * jitter(i, 3),
            ))
        })
        .collect();
    let points: Vec<[f64; 3]> = (0..200)
        .map(|p| normalized_dir([0.6 * jitter(p, 4), 0.5 * jitter(p, 5), -1.0]))
        .collect();
    let mut s = Scene {
        cam: truth.clone(),
        quats,
        trans: vec![Vector3::zeros(); n_img],
        points,
        uv: Vec::new(),
        obs_img: Vec::new(),
        obs_pt: Vec::new(),
    };
    for (i, a) in planted.iter().enumerate() {
        let cam = truth.with_adjustment(a, None);
        for (p, d) in s.points.iter().enumerate() {
            let c = s.quats[i] * Vector3::new(d[0], d[1], d[2]);
            if let Some((u, v)) = cam.ray_to_pixel([c.x, c.y, c.z]) {
                if (0.0..640.0).contains(&u) && (0.0..480.0).contains(&v) {
                    s.uv.push([u, v]);
                    s.obs_img.push(i as u32);
                    s.obs_pt.push(p as u32);
                }
            }
        }
    }
    let releases = [IMAGE_PP];
    let directions = vec![true; s.points.len()];
    let out = solve_every(
        &BaCameras {
            releases: Some(&releases),
            ..BaCameras::shared(&truth, n_img)
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(&directions),
        None,
        FreePointPolicy::NO_CROSS,
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        false,
        false,
        false,
        false,
        false,
        true,
        false,
        false,
        Some(&loose(ImagePriorOptions::default().bound)),
        &settings_at(10.0, f64::INFINITY),
        &Progress::none(),
    )
    .unwrap();
    assert!(out.point_at_infinity.iter().all(|&d| d));
    assert!(
        out.images_at_bound.iter().any(|a| a.image == 0 && a.upper),
        "{:?} {:?}",
        out.images_at_bound,
        out.image_adjustments[0]
    );
    assert!(
        out.image_adjustments
            .iter()
            .all(|a| largest_share_of_bound(a) < 1.2),
        "{:?}",
        out.image_adjustments
    );
}

#[test]
fn the_report_keeps_an_image_the_last_round_did_not_solve() {
    let at = |image, component| ImageAtBound {
        image,
        parameter: ImageAdjustmentParameter::RadialBspline,
        component,
        upper: true,
    };
    // Images 2 and 5 ended the first round at a bound; the second solved
    // image 5, which came off its bound, and image 3, which reached one.
    let out = carry_images_at_bound(vec![at(2, 1), at(5, 0)], vec![at(3, 0)], &[0, 1, 3, 5]);
    assert_eq!(out, vec![at(2, 1), at(3, 0)]);
    // One that is still read at its bound is listed once.
    let out = carry_images_at_bound(vec![at(2, 1)], vec![at(2, 0), at(2, 1)], &[0]);
    assert_eq!(out, vec![at(2, 0), at(2, 1)]);
}

#[test]
fn a_runaway_rate_ends_at_its_bound() {
    let truth = CameraIntrinsics {
        model: CameraModel::SfmtoolPinhole {
            focal_length: 554.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_rho_max: 0.8,
            bspline: vec![0.0; 4],
        },
        ..wide_pinhole(320.0, 240.0)
    };
    let scanlines = [Some(RollingShutterScanlines::Rows)];
    let mut planted = vec![IntrinsicAdjustment::default(); 8];
    planted[0].rolling_shutter = [0.3, 0.0, 0.0];
    // Image 0's observations are made through a rate of 0.3 per short side,
    // which the solve, under a prior wide enough not to hold it, takes up until
    // its bound stops it.
    let run = |bound: ImagePriorWidths| {
        let mut s = per_image_scene_on(
            &truth,
            Some(RollingShutterScanlines::Rows),
            8,
            300,
            &planted,
            0.0,
            21,
            |_| 80,
        );
        let releases = [CameraRelease {
            image_rolling_shutter: true,
            ..CameraRelease::HELD
        }];
        solve_every(
            &BaCameras {
                releases: Some(&releases),
                rolling_shutter_scanlines: Some(&scanlines),
                ..BaCameras::shared(&truth, 8)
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
            true,
            Some(&ImagePriorOptions {
                fixed: Some(ImagePriorWidths {
                    rolling_shutter: 1.0,
                    ..ImagePriorOptions::default().loose
                }),
                bound,
                ..ImagePriorOptions::default()
            }),
            &settings_at(10.0, f64::INFINITY),
            &Progress::none(),
        )
        .unwrap()
    };
    let free = run(ImagePriorWidths::INFINITE).image_adjustments[0].rolling_shutter[0];
    assert!(free > 0.15, "image 0's rate {free} does not run away");
    let out = run(ImagePriorOptions::default().bound);
    let held = out.image_adjustments[0].rolling_shutter[0];
    // The mean is held, so no re-centring moves image 0 off its bound.
    assert!((held - 0.1).abs() < 1e-6, "{held}");
    assert!(out.images_at_bound.contains(&ImageAtBound {
        image: 0,
        parameter: ImageAdjustmentParameter::RollingShutter,
        component: 0,
        upper: true,
    }));
}
