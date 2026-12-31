# Findings from the bundle solve's scene origin

Findings recorded while making the change on the branch
`bundle-adjust-scene-origin`, which makes the bundle solve turn its cameras
about the middle of the scene's points, so that its result does not depend on
where the scene's origin is. They are outside that change.

## Hygiene

**The LU fallback makes a bundle solve depend on the scene's unit**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust/reduced_system.rs`, `solve_reduced`.
- Problem: where the Cholesky factorization finds the damped system not positive definite, the solve runs LU with partial pivoting. The pivoting orders rows of pixels per radian, per unit and per focal by size, and so by the scene's unit, and the step differs in its last bits. The free gauge leaves the system nearly singular once `λ` is small, so this is common late in a solve that does not cross: the dino and seattle solve files from starts turned by 1° and moved by 5% of the extent, restated in a unit 2¹⁰ and 2⁻¹⁰ times as large, gave a result that was not identical to the bit on 17 of 36 inputs before the change of the turn, and on 14 of 28 after it. On one of them, traced, the first difference comes in the steps right after the first fallback. Most differ in the last digits; one took 108, 107 and 115 iterations.
- Proposed fix: scale the system to a unit diagonal before factoring it, by powers of two so that the scaling adds no rounding, and factor that by LU; or raise `λ` in place of the fallback, as a rejected rung does. The Cholesky factorization itself needs no change.
- Effort: small. Risk: medium, because it changes the last bits of the steps, and so the path of many solves.

**A turn about each camera's own centre leaves fewer images stuck on the dino**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust.rs`, `scene_middle` and `step_pose_about`.
- Problem: from 56 rough starts of the dino solve file, with points crossing, a solve that turns each camera about its own centre leaves 105 images stuck, where the kernel's turn about the scene's middle leaves 175 and the turn about the world's origin that it had before left 192. The kernel does not turn a camera about its own centre because from rough starts it then needs several times the iterations, and points that have a depth end stored at infinity ([measurements](../specs/core/geometry/bundle-adjustment-measurements.md#the-point-a-camera-turns-about)). No pivot measured does well on both, nor does a stronger starting damping.
- Proposed fix: find what keeps those images from getting stuck, such as cameras that are held back from circling the scene in the first solve, and give the passes' first solve that alone. Judge it by the images stuck on the dino and by the test `an_unconverged_round_keeps_points_with_depth`.
- Effort: medium. Risk: medium, because every solve takes a different path to its optimum.

**A bundle solve accepts a camera whose distortion already folds**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust.rs`, `BaCameras::check`; `crates/sfmtool-core/src/camera/intrinsics.rs`, `CameraIntrinsics::check_adjustment`.
- Problem: the radial map of an `SFMTOOL_FISHEYE` or `SFMTOOL_PINHOLE` camera is monotone by the model's invariant ([sfmtool-camera-models.md](../specs/formats/sfmtool-camera-models.md#the-monotonicity-invariant)). `bspline_is_monotone` is called where a spline is written: by the refit, by the solve's step guard on a candidate step, and by `drop_image_adjustments`. Nothing calls it on a solve's input, and the `.sfmr` reader does not check it, as the format spec says. So a camera that breaks the invariant is solved without an error or a message. Three cases were run through the low-level solve on synthetic scenes:
  - *The camera's spline.* With the distortion held, a folded spline comes back as it went in, and the poses and points are fitted to it. With it released, the guard refuses only a candidate that folds, so a solve near the optimum steps to a monotone spline, but one far from it keeps the folded spline for as many steps as the guard holds.
  - *An image's own correction.* `check_adjustment` checks that the coefficients are finite and that the camera can take them, not that the image's spline `c + K·e` is monotone. Of 12 images, the four given a correction that folds came back with the same fold, with the corrections released and with them held. With the camera's spline released and the corrections held, the camera's spline could not move at all, because the guard asks every image's spline to be monotone.
  - *`k1` of `SIMPLE_RADIAL_FISHEYE`.* The step guard asks that the map rise as far as the outermost observation, and the input is not asked. From a `k1` of −0.05, whose fold is 224 px out where the observations reach 237 px, the solve recovered. From −0.2, whose fold is 112 px out, no pose moved: with `k1` released the round ended settled at the guard, and with it held it ended *converged*, both at a median residual of 27.6 px.
- Proposed fix: detect it on input, in the reconstruction-level adjustment for each posed image's own spline and each `k1` against its observations, and either refuse the camera with an error that names it, or refit its lens to the nearest monotone one before the first solve, which the refit's monotonicity constraint already does for a spline. The low-level solve, which has no refit to call, refuses it in `BaCameras::check`. A polynomial model other than `SIMPLE_RADIAL_FISHEYE` can fold outside its trusted range by design, is never released by the solve, and stays accepted.
- Effort: medium. Risk: low for a spline, since no solve or refit writes a folded one; a `k1` needs the observed field, and a refusal could stop a file that solves today.

**The other damping ladders of the crate end on a count of rungs**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust/pose_refinement.rs`, `solve` (`LADDER_RUNGS`, 12); `crates/sfmtool-core/src/geometry/pose_refine.rs` and `crates/sfmtool-core/src/geometry/resect_images/finite.rs`, the loops `for _ in 0..12`; `crates/sfmtool-core/src/analysis/cluster_census/group_consistency.rs` (`MAX_DAMPING_STEPS`, 12); `crates/sfmtool-core/src/reconstruction/triangulation/points.rs` (`DISTANCE_DAMPINGS`, 6).
- Problem: each raises `λ` fourfold per rejected step and stops after a fixed count, as the bundle solve did, so a solve can end where a step at a larger damping would lower its cost. `pose_refinement.rs` then reports `SolveEnd::Converged`. Continuing each exhausted ladder to `λ = 10¹²` over the tests of `sfmtool-core`, without taking the step found, 321 of the 786 ladders of `pose_refinement.rs` that found no downhill step had one that lowers the cost by more than 1%, by 92% at the most. All 321 are first ladders, which start at `λ = 10⁻³` and end at 1.7·10⁴, from poses far from the answer, in two tests of `image_subset`, `an_image_refined_again_from_its_carried_pose_can_come_to_fit` and `a_cancel_leaves_no_carried_pose_that_the_report_does_not_name`. `pose_refine.rs` had one such ladder of 5404, by 0.8%, and `finite.rs` none of 405. The last two solvers were read and not measured.
- Proposed fix: run each ladder to the cap `λ = 10¹²`, ended earlier only by steps that leave the cost where it was, as the bundle solve does. Measure on image subsets whether the images that then move come to fit or are placed wrongly.
- Effort: small. Risk: medium, because a pose that now stays at its start can move to another minimum.

**A round ends settled at the guard where a shorter full step lowers the cost**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust.rs`, `solve_lm`, the count `tiny_held`.
- Problem: two accepted held steps in a row that each lower the cost by less than `1e-8` relative end the round as `RoundEnd::SettledAtGuard`. An accepted step ends its ladder, so no larger damping is tried, though there the full step can be short enough to pass the guard and lower the cost. The change on this branch stopped rejected held steps from ending a ladder for that reason, and left the accepted ones as they were before it. Confirmed by a run that, in place of ending, refused held steps until a full step was accepted, with 200 iterations at the most:

  | Starts that end on two accepted held steps | A full step lowers the cost | Final cost more than 1% lower | Final cost, median ratio and least | Iterations |
  |---|---|---|---|---|
  | the scene of `a_round_settled_at_the_guard_is_not_converged`, trend on, 181 of 200 | 177 | 174 | 0.92, 0.83 | 15196 → 34626 |
  | the scene of `an_unsupported_tail_that_would_fold_is_held`, trend off, exact pixels, 99 of 100 | 99 | 95 | 0.87, 0.39 | 6426 → 17805 |
  | the same with 0.3 px of noise, 98 of 100 | 98 | 25 | 0.996, 0.91 | 7044 → 15757 |

  No final cost was higher. With the trend on, no start of the second scene ends this way. Many of the longer rounds ran out of iterations, 214 of the 378, because a full step is followed by held ones again.
- Proposed fix: after two such held steps, raise the damping until a full step passes the guard and lowers the cost, and end the round only when none does or when the full step's own fall is below a bound. Measure the iterations on solves of real files, and whether the lower cost brings better cameras.
- Effort: small. Risk: medium, because a round at the guard takes two to three times the iterations.
