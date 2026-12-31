# Bundle adjustment

## Purpose

Bundle adjustment jointly refines camera poses and 3D points, and optionally
each camera's focal length and lens distortion (a radial coefficient or a
spline), so that the points project as closely as possible onto the pixels
where they were observed. The solve minimizes a robust (soft-L1) pixel
reprojection error over the observations its caller includes, at a loss scale
in units of a noise level the caller measures. Which observations, points and
images take part is decided between solves, by decision steps that read the
residuals a solve returns, and the passes compose the solve and the steps into
one adjustment, so a gross outlier is set aside before the fine fit. The images
may be taken through one or more cameras: each camera keeps its own lens
parameters in the solve, and every observation is read through the camera of
its own image, with that image's intrinsic adjustment applied where it has one:
held (see "Held image adjustments"), or solved under a prior centred on the mean
of the camera's images where the caller releases it (see "The per-image
release").

This is the optimizer that the trimmed pose-only refinement
(`crates/sfmtool-core/src/geometry/pose_refine.rs`) is the single-pose
special case of. The [plain solve](#the-plain-solve) runs it over the
observations it includes, and the [adjustment in passes](#the-passes) runs
the plain solve between its decisions. Through them it runs inside
[reconstruction growth](reconstruction-growth.md),
[far-field rotation initialization](rotation-init.md) and the
[reconstruction-level adjustment](../reconstruction/bundle-adjust.md), which
adjusts a whole `.sfmr` for the viewer's Bundle Adjust command and for
`sfm xform --bundle-adjust` when any camera of the reconstruction has a spline
model (otherwise that command uses pycolmap).

## Definitions

- `n_cam` **cameras**, each a `CameraIntrinsics` with its own model,
  parameters and initial focal. A camera here is what the `.sfmr` calls one:
  one of the reconstruction's cameras, which images reference by index. Rigs are not
  modelled: every image keeps its own free pose.
- `n_img` **images**, each taken through one of the cameras (`image_camera[i]`),
  optionally with an intrinsic adjustment of that camera's focal and principal
  point (`image_adjustments[i]`), and each with a
  world-to-camera pose `(R_i, t_i)` in the canonical convention
  (`x_cam = R·X + t`; the camera looks along `−Z`, a point in front has
  `z < 0`), rotations supplied as WXYZ unit quaternions.
- `n_pt` world **points** `X_p` (canonical world frame). Points may be
  non-finite (`NaN`) — their observations are invalid, and the solve leaves
  such a point as it is; the passes re-triangulate it as a set-aside point.
- `n_obs` **observations** `(image, point, uv)` with `uv` the observed full
  (un-centered) pixel position.
- A **track** is the set of observations of one point.

The state arrays are full-sized (the solve compacts internally over what
the observations reference). Images never touched by an observation pass
through unchanged, and so do points: the solve re-triangulates no point.

## The kernel

The kernel's types live in
[bundle_adjust.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust.rs)
(`BaCameras`, `BundleAdjustment`,
`BaInputError`, `CameraRelease`, `ImagePriorOptions`, `ImagePriorWidths`,
`ImagePrior`, `ImageAtBound`, `ImageAdjustmentParameter`, `PointConstraint`,
`PointConstraints`, `DistanceReference`, `FreePointPolicy`,
`FreePointDecision`, `SplineTrendOptions`, `RoundReport`, `RoundEnd`), with the rounds of the [plain solve](#the-plain-solve), which
is its entry point. Its arguments and its result are those of the plain
solve's binding ([Bindings](#bindings)). The reduced camera system of its LM
solve, its normal equations, Schur elimination and factorization, is in
[bundle_adjust/reduced_system.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/reduced_system.rs),
and tested in
[bundle_adjust/tests/parallel.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/tests/parallel.rs).

```rust
/// The cameras of a solve, and which of them took each image.
pub struct BaCameras<'a> {
    pub cameras: &'a [CameraIntrinsics], // n_cam, each with its initial focal
    pub image_camera: Cow<'a, [u32]>,    // n_img, an index into `cameras`
    pub releases: Option<&'a [CameraRelease]>, // n_cam; None = the flags alone
    pub image_adjustments: Option<Cow<'a, [IntrinsicAdjustment]>>, // n_img; None = none
    // n_cam: the scanlines each camera's images' rolling-shutter rates are
    // read on; None = no camera has a setting
    pub rolling_shutter_scanlines: Option<&'a [Option<RollingShutterScanlines>]>,
    // the trend regularization of every released spline (`shared` sets
    // SplineTrendOptions::default()); None = the second-difference penalty alone
    pub bspline_trend: Option<SplineTrendOptions>,
}

/// How a released spline is placed where its data are thin.
pub struct SplineTrendOptions {
    pub support_weight: f64, // κ, positive and finite; default 1e-2
    pub cubic: bool,         // the trend carries b·τ³ as well as a·τ²; default true
}

/// What one camera may release; `Default` and `HELD` release nothing.
pub struct CameraRelease {
    pub focal: bool,
    pub distortion: bool,      // k1 or the spline, whichever the model carries
    pub principal_point: bool, // (cx, cy), on any model that has one
    pub image_focal: bool,           // each image's focal scale; holds the shared focal
    pub image_principal_point: bool, // each image's offset; holds the shared principal point
}

/// The widths of one camera's prior on its images' adjustments.
pub struct ImagePriorWidths {
    pub focal: f64,           // the log focal scale ln(1 + s)'s, read as a fraction
    pub principal_point: f64, // the offset's, in the short-side unit
    pub radial_bspline: f64,  // the radial correction's, in units of ρ
    pub rolling_shutter: f64, // the rates', in radians per short side of readout
}

pub struct ImagePriorOptions {
    pub loose: ImagePriorWidths,         // the first round's, and the cap (0.1, 0.1, 0.01, 0.01)
    pub floor: ImagePriorWidths,         // the least a derived width may be (0.001, 0.001, 1e-4, 1e-4)
    pub fixed: Option<ImagePriorWidths>, // every round's, derived from nothing
    pub bound: ImagePriorWidths,         // how far each adjustment may go (0.1, 0.05, 0.05, 0.1)
}

/// One component of one image's adjustment that a solve ended at its bound.
pub struct ImageAtBound {
    pub image: usize,
    pub parameter: ImageAdjustmentParameter, // Focal, PrincipalPoint, RadialBspline or RollingShutter
    pub component: usize,                    // which of the parameter's; 0 for the focal
    pub upper: bool,                         // the upper bound, else the lower
}

/// The prior one camera's per-image release ran under.
pub struct ImagePrior {
    pub widths: ImagePriorWidths, // the final round's; NaN where not released per image
    pub derived: bool,            // false under `fixed`
    pub spread: ImagePriorWidths, // the last derivation's, before the clamp
}

impl<'a> BaCameras<'a> {
    /// Every image taken by one camera: the single-camera case, with
    /// `bspline_trend: Some(SplineTrendOptions::default())`.
    pub fn shared(camera: &'a CameraIntrinsics, n_img: usize) -> BaCameras<'a>;
}

pub struct BundleAdjustment {
    pub cameras: Vec<CameraIntrinsics>,  // n_cam, the cameras after the solve
    pub residual_norms: Vec<f64>,        // n_obs
    pub point_at_infinity: Vec<bool>,    // n_pt, the representation each ended with
    pub free_point_decision: Option<FreePointDecision>, // the storage decision; None under NO_CROSS or on a degenerate exit
    pub image_adjustments: Vec<IntrinsicAdjustment>, // n_img, after the solve
    pub image_priors: Vec<Option<ImagePrior>>,       // n_cam; None without a per-image release
    pub images_at_bound: Vec<ImageAtBound>,          // what ended at a bound of `ImagePriorOptions::bound`
    pub moved_radial_bspline: Vec<[f64; 2]>,         // n_cam, the mean radial correction moved into each spline
    pub final_round: Option<FinalRound>,             // the final round's cost; None with no round or on a degenerate exit
    pub rounds: Vec<RoundReport>,                    // each round that ran its solve, in order: one, or two under a derived prior
}

pub struct RoundReport {
    pub end: RoundEnd,
    pub kept_observations: usize, // KEPT_VALUE: the observations the round kept
    pub sigma_px: Option<f64>,    // NOISE_VALUE: the σ_n its prior is weighed at; None without a per-image release
    pub start_cost: f64,          // COST_VALUE before the first iteration, px²
    pub cost: f64,                // COST_VALUE at the round's end: the last accepted step's
}

pub enum RoundEnd {
    Converged,      // two small full steps, or a ladder exhausted with no held retry
    SettledAtGuard, // the poses and points settled with a distortion held at its step guard
    Stopped,        // the iteration budget ran out, or the solve was cancelled
}

pub struct FinalRound {
    pub kept: Vec<usize>,                   // the observations the final round solved over, ascending
    pub residuals: Vec<Option<[f64; 2]>>,   // each one's (u − u_obs, v − v_obs) at the returned state
    pub loss_scale: f64,                    // the round's, px
    pub prior: f64,                         // prior and mean holds, in units of the round's σ_n²
    pub spline_penalty: f64,                // px²
}
```

A single-camera caller passes `&BaCameras::shared(&cam, quats.len())`; the
plain solve's example shows a call.

**Why a `Result`.** Every argument comes from the caller, so the solve checks
each length, index and camera before it moves anything and returns a
`BaInputError` naming what is wrong, leaving the state it was handed as it
was: an array not as long as what it is parallel to (`trans`, `image_camera`
and `image_adjustments` to `quats`; `obs_pt`, `uv` and `protected` to
`obs_img`; `point_at_infinity` and each array of `constraints` to `points`;
`releases` and `rolling_shutter_scanlines` to `cameras`), an `image_camera`,
`obs_img` or `obs_pt` entry out of range, an empty camera list, a camera or
image adjustment the projection cannot apply, a camera releasing its rates
with no scanlines setting, a trend support weight that is not positive and
finite (`BaInputError::SplineTrendWeight`), a bound on the per-image
adjustments that is not positive (`BaInputError::ImageBound`), and a constraint
the solve cannot honour (the `PointConstraintsError` variants, carried in
`BaInputError::PointConstraint`).
A stopped solve is not an error: it returns the state it reached, and the
caller asks the `Progress` whether it was cancelled.

**Why `BaCameras` rather than two more arguments.** The camera list and the
image-to-camera column only mean something together, and the checks on them
belong in one place: an empty camera list, an `image_camera` whose length is not
`n_img`, or an index past the list is a caller error, refused like the
kernel's other shape checks. `image_camera` is a `Cow` so that
`BaCameras::shared` can own the all-zero column it builds, while a caller with a
column of its own lends it (`image_camera: column.as_slice().into()`).

**Why `releases` narrows the flags rather than replacing them.** The six
flags are the kernel's whole-solve switches, and every caller that has one
decision for every camera keeps passing them as it always has, with `releases:
None`. A caller that decides camera by camera -- the reconstruction-level
adjustment, whose caller states a release per camera -- passes every flag on
and one `CameraRelease` per camera, and camera `j` releases its focal under
`opt_f && releases[j].focal`, its `k1` under `opt_k1 && releases[j].distortion`,
its spline under `opt_bspline && releases[j].distortion`, its principal point
under `opt_pp && releases[j].principal_point`, and its images' focal scales and
principal-point offsets under `opt_image_f && releases[j].image_focal` and
`opt_image_pp && releases[j].image_principal_point`, each still only where its
model admits it. With `releases: None` every camera takes the flags as they are
(`CameraRelease::ALL`). A list whose length is not `n_cam` is a caller error,
refused with the other shape checks.

**Why the result returns cameras.** A caller wants each solved camera back to
write into its own image set. The result carries the whole `CameraIntrinsics` per
input camera, in order: the input camera with its released parameters replaced
by the solved ones (the focal under `opt_f`, `k1` under `opt_k1`, the spline
under `opt_bspline`, where its model admits the release, the principal point
under `opt_pp`, and the shared value a per-image release re-centres), and equal
to the input camera otherwise. A caller copies it rather than reassembling it
from scalars.

`progress` is where the rounds and the LM iterations inside them are reported: a
phase per round with an iteration count under it, so a caller knows
which round a long solve is in. Each round also reports three values
(`Progress::value`) under names the module exports: `KEPT_VALUE`, the
observations it kept, and, in a solve with a per-image release,
`NOISE_VALUE`, the noise level `σ_n` it weighs the prior at, both before its
first iteration; and `COST_VALUE`, the cost its damping ladder compares (the
robust data cost over the kept observations at the round's loss scale, the
per-image prior with its mean holds and the spline penalty, in px²), once before
the first iteration and once at the end of each. The cost never rises within a
round but at a trend-regularized spline's restatement, below, and stays where
it was after an iteration whose ladder found no downhill step. An iteration
whose ladder factored the reduced system again for a per-image adjustment at
its bound reports how many times as `BOUND_SOLVES_VALUE` before its
`COST_VALUE`. Divided by the
round's `σ_n²` it is in the units the scanlines race compares; two solves'
costs compare directly only within one round and over the same kept
observations. A caller comparing two solves as they run reads them ([../reconstruction/bundle-adjust-measurements.md](../reconstruction/bundle-adjust-measurements.md)).
The result keeps them per round in `BundleAdjustment::rounds`, for a caller
that reads the result rather than the run: a `RoundReport`'s
`kept_observations` and `sigma_px` are the round's `KEPT_VALUE` and
`NOISE_VALUE` (`None` without a per-image release), its `start_cost` the
round's first `COST_VALUE` and its `cost` the cost of the last step it
accepted, which is its last `COST_VALUE`. A trend-regularized spline's penalty
is restated in the round's first iteration, after the first `COST_VALUE`, so
only there can a round's `cost` be above its `start_cost`, and a first
iteration cancelled after that restatement leaves in `cost` the restated cost,
which the round did not report. `progress` is also how the solve is asked to
stop. The
solve polls it between rounds, at the top of each LM iteration, at the top of
each rung of the damping ladder, every 1024 points inside the Schur elimination
(`CANCEL_POLL_POINTS`, in each of its parallel tasks), and before each
64-column panel of the reduced system's Cholesky factorization and before
an LU fallback, the held-distortion retry's included.
Each of those is a point where the state is a whole answer rather than a
half-written candidate, since a candidate is written only once a rung accepts
it. A rung's factorization grows with the cube of the image count, and a
ladder can run tens of rungs, so polling only between iterations would
leave a cancel waiting for a whole ladder. A cancel inside an iteration ends it with no step taken and no
`COST_VALUE` reported for it, and ends the round as `RoundEnd::Stopped`, never
as a ladder that found no downhill step. A stopped solve
returns the state it had reached rather than an error, since it has no `Result`
to put one in, and the caller asks `Progress::is_cancelled` again to find out.
A solve cancelled before its first round, or in it before that round accepted
a step, returns the state it was given, bit for bit: a round a cancel stops
before it accepts a step writes nothing back, its adjustments are not
re-centred, and its direction rows come back as the caller wrote them rather
than normalized. A trip through the solve's own representation (normalizing a
direction, an inverse depth about an anchor, a focal scale's logarithm) need
not return the same bits, and which values it moves depends on the platform's
maths library.
`&Progress::none()` reports nothing and never stops: every method on it is a
branch on a null sink. Reporting changes nothing the solve computes: a run that
reports every phase into a sink returns the same output bit for bit as one
passed `&Progress::none()`, which the reconstruction-level adjustment's tests
assert ([../../gui/operation-progress.md](../../gui/operation-progress.md)).

A round of the solve:

1. **Select.** Keep the observations the caller includes whose residual norm
   is valid, whose in-front measure is over the round's in-front floor
   (below), and, in the first round, whose residual is under the guard; the
   second round, which a derived prior adds, starts from the first's set. A
   residual is valid under the invalid residual (`1e6` px), so an observation
   whose point is not finite or whose projection fails is left out with no
   guard. The in-front measure is model-aware: the canonical depth `−z_cam`
   for the perspective family, whose projection is defined only for
   `z_cam < 0`, and the range `‖p_cam‖` for a ray-path model (fisheye,
   equirectangular), which images rays out past `θ = 90°`; there the floor
   rejects only a point on the camera centre and the domain test is
   `ray_to_pixel`, whose failure is an invalid residual. A direction's
   measure is checked against zero (see "Points at infinity"). A protected
   observation the caller includes is kept whatever its residual and its
   measure. If fewer than `min_obs` observations are kept, return
   degenerate: `residual_norms` all `+∞`, `free_point_decision` `None`, and
   the poses, points and cameras as they stand at that moment. When the first
   round exits this way that is the caller's input; when the second does, it
   is the poses and lenses the first settled on. A wildly wrong focal is the
   usual cause, and a caller recognises the exit by its all-`+∞` residuals.
2. **Solve.** One robust sparse Levenberg–Marquardt solve (below) over the
   kept observations at the solve's loss scale.

After the last round, `residual_norms` is the unweighted reprojection
residual norm of **every supplied observation** at the final state (`+∞`
where invalid), so callers tally inlier fractions against denominators of
their own choosing.

### The in-front floor

A finite observation is kept when its in-front measure is greater
than

```
floor = 1e-6 · s,   s = median in-front measure over the round's
                        observations of finite points whose measure is positive
```

(`in_front_floor`, `IN_FRONT_FLOOR_FRACTION`), and a direction's observation
when its measure is greater than zero. With no finite observation in front at
all, the floor is zero.

**What the floor protects against.** The projection is singular at the camera
centre: the direction from the centre to a point there is undefined, and the
projection's derivative with respect to the point grows as one over the
point's range. The other place a perspective projection breaks, the image
plane (`z_cam → 0` at a finite range), needs no floor: a point there projects
far outside any image, where its residual reaches the invalid residual or the
guard, or the decision steps set it aside, and the soft-L1 loss bounds its
pull while it is in. Past the sign of the measure, which is the projection's own
domain test, the floor's one job is to reject a point at, or numerically at,
its camera's centre. Such a point comes from a triangulation that failed
(rays that cross at the camera that took one of them), and an observation of
it would hand that camera's translation a derivative orders of magnitude
larger than any other in the solve.

**Why a fraction of the scene.** Range is a length, and a reconstruction's
world unit is arbitrary: a solver's gauge, metres after a GPS fit, or anything
an `xform --scale` makes of it. A floor stated in any fixed unit leaves out a
different set of observations when the same scene is stated in another, so the
floor is a fraction of a length the scene states. The median in-front measure
is that length: it is positive whenever anything is in front, it is not moved
by a minority of far or near points, and, unlike the spread of the camera
centres, it does not vanish for a capture that rotates about one point. It is a
selection, not a sum, so it does not depend on the order of the observations.
It is read every round, at that round's state, from the same measures the
round's selection reads.

**Why `1e-6`.** A legitimately near point sits at a percent-level fraction of
the median: in a solve of `seoul_bull_sculpture`'s 17 images by COLMAP's
global mapper, whose median depth is 1.44 world units, the nearest observation
is at 8% of it before the adjustment and at 6% after, and a quarter of the
observations end within a tenth of it. The fraction leaves four orders of magnitude between those and the
floor, and a point at the floor has a projection derivative a million times its
scene's typical one, which is the camera centre for every purpose the solve
has. The verdicts do not depend on the scale: scaling the world by any factor
scales the floor with it.

A floor stated through the focal compares pixels with world units and is not
scale invariant: `1e-3 · f` on that same solve (`f` = 341) would sit at 0.24
of the median depth, over 959 of its 2921 observations.

**Inverse depth.** A free point solved in inverse depth (`p̃ = ρ·p_cam`, see
"The parametrisation") is tested on the same measure, read from the position
the round handed back. In `(u, ρ)` the measure of the point is the measure of
`p̃` divided by `ρ`, so the test reads `measure(p̃) > 1e-6 · s · ρ`. A point
pulled onto its anchor (large `ρ`) meets the floor only where the anchor is
itself on a camera centre, which is the case of a track whose observing images
share one centre. As `ρ` goes to zero the bound goes to zero with it, and at `ρ = 0`
it is the direction's test, `measure(R_i · u) > 0`: the direction's floor of
zero is the same rule at zero inverse depth, not a separate one.

## The plain solve

`bundle_adjust_solve` is one robust Levenberg–Marquardt solve over the
observations its caller marks. It is in
[bundle_adjust/inclusion.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion.rs)
beside the kernel's types, and its rounds are the kernel's `solve_rounds` in
[bundle_adjust.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust.rs).
The [decision steps](#deciding-inclusion-between-solves) decide between
solves which observations to give it.

```rust
pub struct BundleSolveOptions {
    pub loss_scale_sigmas: f64, // the soft-L1 scale in units of sigma_px; positive, finite
    pub guard_sigmas: f64,      // an included residual at or over this · sigma_px at the start
                                // is set aside; positive, ∞ = no guard (the default)
    pub max_iters: usize,       // LM iterations (60)
    pub min_obs: usize,         // the degenerate exit (12)
}

impl BundleSolveOptions {
    /// The defaults above at the given loss scale, which has none.
    pub fn new(loss_scale_sigmas: f64) -> Self;
}

pub fn bundle_adjust_solve(
    cameras: &BaCameras<'_>,                // the cameras and the image-to-camera column
    quats: &mut [UnitQuaternion<f64>],      // n_img, world-to-camera
    trans: &mut [Vector3<f64>],             // n_img
    points: &mut [[f64; 3]],                // n_pt (NaN allowed)
    uv: &[[f64; 2]],                        // n_obs
    obs_img: &[u32],                        // n_obs
    obs_pt: &[u32],                         // n_obs
    point_at_infinity: Option<&[bool]>,     // n_pt, the INITIAL representation
    included: &[bool],                      // n_obs: the observations to solve over
    sigma_px: f64,                          // the noise level the loss and guard are read in
    constraints: Option<&PointConstraints>, // n_pt constraints; None = all free
    free_points: FreePointPolicy,           // default: free points cross; NO_CROSS opts out
    protected: Option<&[bool]>,             // n_obs
    protected_loss_scale: f64,
    guard_spared: Option<&[bool]>,          // n_obs: the observations the guard does not test
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    opt_image_f: bool,
    opt_image_pp: bool,
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
    image_prior: Option<&ImagePriorOptions>, // None = ImagePriorOptions::default()
    options: &BundleSolveOptions,
    progress: &Progress<'_>,                // phases, counts, values and the cancel flag
) -> Result<BundleAdjustment, BaInputError>;
```

The solve runs at a loss scale of `loss_scale_sigmas · sigma_px` pixels over
the observations `included` marks. It drops no point for a short track and
re-triangulates no point. Its one inclusion
decision is the guard, read once from the residuals at the start: an included
observation whose residual norm is at or over `guard_sigmas · sigma_px` is set
aside, and under the default `f64::INFINITY` none is. An included observation
with no valid residual at the start, whose point is not finite, does not
project or is under [the in-front floor](#the-in-front-floor), cannot take
part in any solve and is left out. A protected observation passes the guard
and those tests where it is included; one that is not included is not solved over. An included
observation `guard_spared` marks passes the guard alone: it is still left out
where its residual is not valid or it is under the in-front floor, and it is
solved at the loss scale of every other observation, where a protected one is
solved at a wider one. `None`, or a mask with no `true`, spares none. Points
at infinity, the cameras, constraints, free-point policy, releases and image
prior are as [the kernel](#the-kernel) and the sections after it describe.

Three values a round computes at its start read observations beyond those it
solves over, and the plain solve decides each:

- **A free point's inverse-depth anchor** reads only the observations the
  solve is given, less those its guard sets aside. The anchor is the centroid
  of the cameras observing the point, and it is the default anchor of the
  storage decision's own point fit, which reads only the observations the
  final round solved over; an observation the caller left out, from an image
  whose pose is wrong, would otherwise still pull the anchor of a point it
  observes. An observation with no valid residual counts. Leaving an
  observation out is then, bit for bit, the same solve as removing it from the arrays wherever the two values below
  come out the same: with no released spline trend whose reach its pixel
  sets, and with no observation's in-front verdict changed by the floor's
  median moving.
- **[The in-front floor](#the-in-front-floor)'s median** reads every supplied
  observation of a finite point. It is a length the scene states, and the
  floor sits four orders of magnitude under the nearest legitimate point, so
  the observations it is read over change no verdict short of moving the
  median by that much; reading every observation keeps it from depending on
  the set the caller gives.
- **A released spline's reach target** reads every supplied observation's
  pixel. It asks each camera's map to reach past the
  farthest pixel at which the camera has an observation, capped at the image
  corner. An observation left out still marks a pixel of the image, and a set
  aside one is tested again on every pass; were the map allowed to stop short
  of its pixel, no ray would project there and its residual could never become
  small enough to re-admit it.

The result is the kernel's `BundleAdjustment`. Its `final_round.kept` is the
set the solve ran over, the given set less the guard's and the invalid
residuals, and its `residual_norms` cover every supplied observation, included
or not, at the state the solve returned, so a caller can test again an
observation it left out. `final_round.residuals` covers only the kept ones.
With fewer than `min_obs` observations to solve over, the solve takes the
degenerate exit of step 1 of [a round](#the-kernel).

```rust
let included = vec![true; uv.len()];
let out = bundle_adjust_solve(
    &BaCameras::shared(&cam, quats.len()),
    &mut quats, &mut trans, &mut points, &uv, &obs_img, &obs_pt, None,
    &included, 0.4,
    None, FreePointPolicy::default(), None, DEFAULT_PROTECTED_LOSS_SCALE, None,
    true, false, false, false, false, false, false, false, None,
    &BundleSolveOptions::new(3.0),
    &Progress::none(),
)?;
let solved_over = &out.final_round.as_ref().unwrap().kept;
```

**Why a set and a noise level rather than a trim.** A trim inside the solve
would decide which observations take part by residual in pixels, on a fixed
timetable of rounds. Taking the set as an argument leaves that decision to
the caller, who can make it between solves with whatever the last solve's
residuals say, and taking the loss scale and the guard in units of a noise
level the caller measures keeps one setting meaning the same thing on a
capture whose noise is 0.05 px and on one whose noise is 1 px. The guard is
the one decision kept inside, for a caller that has not yet measured the
residuals it would decide on; it is off by default.

**Why a guard that spares.** A caller that has just posed an image from
evidence the solve has not seen, as growth's force-accept does, knows its
observations start far off at a σ the rest of the capture measured, and wants
the solve to move the image rather than leave it out. A protected observation
would do that, but it is solved at a wider loss scale and no decision step
sets it aside, so an image whose pose is wrong fits by moving its own points
and stays. `guard_spared` keeps it in this one decision and in no other: the
loss scale is the others', and the steps between solves test it as any
other.

**The derived prior.** Under a per-image release whose prior widths are
derived (`image_prior.fixed` is `None`), the solve runs its round twice
(`rounds_run`): the second time under widths derived from the first. The
second run reads the guard no more and re-triangulates nothing; it solves
over the first run's set less any observation no longer valid.

**Refusals.** Besides those in [Why a `Result`](#the-kernel), before anything moves: `included` or
`guard_spared` not as long as `obs_img` (`BaInputError::Length`), `sigma_px`, `loss_scale_sigmas` or
the loss scale their product makes not positive and finite
(`BaInputError::SolveSetting`, naming which), and `guard_sigmas` zero,
negative or `NaN` (`BaInputError::GuardSigmas`).

`progress` reports each round as [the kernel](#the-kernel) describes, after a
first message naming the count of given observations, the loss scale and a
finite guard, and is polled for cancellation where that section says. A
cancelled solve returns the state it reached.

Its Python binding, `sfmtool.geometry.bundle_adjust_solve`, is in
[§ Bindings](#the-solve-the-steps-and-the-passes).

## Deciding inclusion between solves

Four decision steps read the residuals a solve returns and decide what the
next plain solve is given: the noise estimate `median_noise`, the image
classes `classify_images`, the mismatch test `decide_mismatches` and the track
test `decide_tracks`. They are in
[bundle_adjust/inclusion.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion.rs)
beside the plain solve. Each is a function of the current residual norms
(`BundleAdjustment::residual_norms`, one per supplied observation, `+∞` where
the residual is not valid) and of the decisions the steps before it left, and
every bound is in units of the noise the residuals measure rather than in
pixels. A fifth, the resection of stuck images `resect_stuck_images`, moves
the poses of the images the classes find stuck, in
[bundle_adjust/inclusion/resection.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection.rs),
and [the passes](#the-passes), `bundle_adjust_in_passes`, compose the steps
with the solve into one adjustment. They are step 2 of
[../../drafts/bundle-adjustment-inclusion.md](../../drafts/bundle-adjustment-inclusion.md),
whose later steps switch the callers to them. Their Python bindings are in
[§ Bindings](#the-solve-the-steps-and-the-passes).

An observation or a point the steps leave out of the next solve is **set
aside**; it stays in the reconstruction and is tested again on every call, and
one that fits again is **re-admitted**. An image is never set aside, only
classified.

### The shared state

```rust
pub enum ImageClass { Fitting, Stuck, Unconstrained }
pub enum ObservationInclusion { Included, Mismatch, Excluded }
pub enum PointInclusion { Included, Inconsistent, Excluded }

pub struct Inclusion {
    pub observations: Vec<ObservationInclusion>, // n_obs
    pub points: Vec<PointInclusion>,             // n_pt; not included takes its observations out
    pub images: Vec<ImageClass>,                 // n_img, as classify_images last found them
}

impl Inclusion {
    /// Every observation and point included, every image fitting.
    pub fn everything(n_obs: usize, n_pt: usize, n_img: usize) -> Inclusion;
    /// bundle_adjust_solve's `included`: the observation and its point both included.
    pub fn included_observations(&self, obs_pt: &[u32]) -> Result<Vec<bool>, InclusionInputError>;
}
```

`Inclusion` is a value the caller holds between solves, so it can run any
step alone, run them in another order, or edit the entries by hand between
two solves. Each entry that is not included says why: `Mismatch` and
`Inconsistent` are the mismatch and track tests' own decisions, which they
test again on every call, and `Excluded` is the caller's, which no step tests
or re-admits. The reason is part of the state because a hand edit that set an
observation aside as a mismatch would be undone by the next mismatch test
wherever the observation's residual is small.

Every step checks its whole input before it writes anything and returns an
`InclusionInputError` rather than panicking: an array not as long as what it
is parallel to (`Length`), an image or point index past `inclusion.images` or
`inclusion.points` (`ImageIndex`, `PointIndex`), a residual norm that is
negative or `NaN` (`ResidualNorm`), a noise level in a `MedianNoise` given to
a step that is not positive and finite (`NoiseLevel`), a setting out of
its range (`Setting`, naming the setting and the range), and, for the
resection, cameras the plain solve would refuse (`Cameras`, carrying the
solve's `BaInputError`).

### The noise estimate

```rust
pub struct MedianNoiseOptions {
    pub min_image_observations: usize, // fewer: the image reads the capture's σ (10)
}

pub struct MedianNoise {
    pub sigma_px: Option<f64>,            // the capture's per-axis σ; None with nothing to measure
    pub image_sigma_px: Vec<Option<f64>>, // n_img: max(σ_image, σ), or σ under the minimum
    pub image_observations: Vec<usize>,   // n_img: what each image's median read
    pub observations: usize,              // what sigma_px read
}

pub fn median_noise(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,
    keypoint_resolution_px: f64, // the least σ may be; positive and finite
    options: &MedianNoiseOptions,
) -> Result<MedianNoise, InclusionInputError>;
```

The capture's per-axis σ is the median residual norm over the included
observations of fitting images and of points in the solve, divided by
`√(2 ln 2)` ≈ 1.1774, the median norm of a two-dimensional Gaussian residual
of unit per-axis spread, and never under the keypoint resolution, for the
reason [the measured noise level](../reconstruction/batch-triangulation-api.md#the-measured-noise-level)
is not. A residual of `+∞` is not noise and is not counted. The images and
points the last pass set aside do not count, so a stuck image, a set-aside
mismatch and a set-aside point do not raise it. Observations of points at
infinity count like any other, since their residuals are pixels. The median
comes from `sfmtool_core::numeric` ([numeric.md](../numeric.md)). It is a
median rather than the reprojection noise's gated RMS because it decides which
residuals are noise: the RMS keeps a tail up to 30 robust spreads, and that
tail is what the steps test. With no observation to measure it over, as after
a solve's degenerate exit, `sigma_px` is `None`: the image classes then class
no image stuck, and the mismatch and track tests test nothing.

An image's σ is the same median over the image's own included observations,
whatever its class, floored at the capture's, `max(σ_image, σ)`. An image
with fewer than `min_image_observations` observations in the data, or with no
included one that has a valid residual, reads the capture's σ. The
observations in the data are every observation the caller has not excluded,
of a point the caller has not excluded, whether the steps set it aside or not
and whatever its residual, so that the count says what the data holds rather
than what the steps decided, as the image classes' count does. The mismatch
and track tests read it, so that an image with a blurred or rolling-shutter
frame is not judged by the capture's sharpest, while the floor keeps a sharp
image's own small σ from setting aside ordinary noise. The image classes read
the capture's σ instead, because an image's own median cannot judge the image:
a median norm is 1.1774 times the per-axis σ, so at least half of any image's
residuals lie within about 1.18 of its own σ, and a misplaced image, whose
residuals are all large, raises its own σ with them and would never test as
stuck.

**A reconstruction's median noise** is the capture's σ of `median_noise` read
off a reconstruction as it stands, with every observation, point and image
included, since nothing has been decided about any of them:

```rust
impl SfmrReconstruction {
    pub fn median_noise_px(&self, progress: &Progress)
        -> Result<Option<f64>, ReconstructionError>;
}
impl EditedReconstruction {
    /// The base's, kept once a measurement completes.
    pub fn base_median_noise_px(&self, progress: &Progress)
        -> Result<Option<f64>, ReconstructionError>;
}
```

Each observation's residual is the distance from its pixel, the inline keypoint
or the `.sift` position, to its point's projection through its image's
intrinsics, a point at infinity projecting its bearing; one whose pixel is not
finite, or whose point the camera model cannot image, is `+∞` and is not
counted. `None` where no observation has a valid residual. It is in
[reprojection_noise.rs](../../../crates/sfmtool-core/src/analysis/reprojection_noise.rs)
beside the gated RMS. The call is linear in the observations and, where the
reconstruction carries no inline keypoints, reads every image's `.sift` file,
so it reports a `read pixels` phase and a `residuals` phase that counts the
observations, and reads the cancel flag before each and between blocks of
`MEDIAN_NOISE_BLOCK` (65,536) observations; a cancelled call returns
`ReconstructionError::Cancelled`. The edited value keeps its base's once a
measurement completes, and keeps nothing from a call that is cancelled or
fails, so the next call measures again. The viewer's consensus retriangulation states its
default pixel bound in it
([../../gui/edits/retriangulate-point.md](../../gui/edits/retriangulate-point.md)
§ "The consensus fit").

### The image classes

```rust
pub struct ImageClassOptions {
    pub inlier_sigmas: f64,        // the inlier test, in units of the capture's σ (5)
    pub stuck_fraction: f64,       // under this share within the test: stuck (0.5)
    pub leave_stuck_fraction: f64, // a stuck image is fitting again at this share (0.6)
    pub min_observations: usize,   // fewer of finite points: unconstrained (6)
}

pub struct ImageClassification {
    pub observations_of_finite_points: Vec<usize>, // n_img, in the data, set aside or not
    pub inlier_fraction: Vec<f64>,                 // n_img; NaN with none or with no σ
    pub changed: Vec<usize>,                       // the images whose class this call changed
}

pub fn classify_images(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>, // n_pt
    noise: &MedianNoise,
    inclusion: &mut Inclusion,          // the classes are written to inclusion.images
    options: &ImageClassOptions,
) -> Result<ImageClassification, InclusionInputError>;
```

An image is **unconstrained** when it has fewer than `min_observations`
observations of finite points in the data: every observation the caller has
not excluded, of a point the caller has not excluded, whether the steps set it
aside or not and whatever its residual. Nothing in the data corroborates its
pose, and an observation of a point at infinity constrains its rotation but
not its centre. It is not stuck, is never resected by these steps, and is
reported for a person to add observations to it or remove it. The count is of
the data rather than of the solve's set because the class tells a person that
the data cannot place the image: an image that loses observations to the
mismatch or track test keeps the class its data gives it, and its set-aside
observations stay where the mismatch test re-admits them once they fit.

An image with enough is **stuck** when the share of its included observations
within `inlier_sigmas · σ`, at the capture's σ, is under `stuck_fraction`: its
observations agree with the points poorly as a whole, which says the pose is
wrong rather than the observations. An image whose observations in the data
are all set aside has a share of 0 for the test. Every other image is
**fitting**. The
share counts observations of points at infinity like any other, and an
observation with no valid residual as outside the test, so an image turned
until its points are behind it is stuck rather than unconstrained. With no
capture σ no image is stuck.

An image the last call classed stuck stays stuck until its share reaches
`leave_stuck_fraction`, so that an image near `stuck_fraction` does not change
class back and forth as a solve moves it by a little. The margin belongs to
the stuck class alone: an unconstrained image that gains enough observations
is classed as a fitting one would be.

### The resection of stuck images

```rust
pub struct StuckResectionOptions {
    pub resect: ResectPoseOptions, // the RANSAC's consensus floor (12) and base seed (0)
    pub inlier_sigmas: f64,        // the keep test, in units of the capture's σ (5)
    pub keep_fraction: f64,        // the share within it a kept pose needs (0.6)
}

pub enum StuckResectionEnd {
    Kept,                  // the new pose fits more, and replaced the old
    NotBetter,             // the new pose fits no more; the old is kept
    StillStuck,            // it fits more, but under keep_fraction; the old is kept
    NoConsensus,           // the RANSAC ran and found no consensus of the floor's size
    TooFewCorrespondences, // not attempted: under the floor
    NoCaptureSigma,        // not attempted: no σ to judge a pose at
    Cancelled,             // not attempted: cancelled before the image's turn
}

pub struct StuckResection {
    pub image: usize,
    pub end: StuckResectionEnd,
    pub correspondences: usize,        // what the RANSAC reads: observations of finite points
    pub observations: usize,           // what the keep test counts over, directions included
    pub inliers_before: Option<usize>, // within inlier_sigmas · σ at the old pose
    pub inliers_after: Option<usize>,  // the same at the RANSAC's pose; None with none
}
// attempted(), kept(), share_before() and share_after() read the fields.

pub fn resect_stuck_images(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>, // n_pt
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,              // the stuck images, as classify_images wrote them
    noise: &MedianNoise,
    options: &StuckResectionOptions,
    progress: &Progress<'_>,
) -> Result<Vec<StuckResection>, InclusionInputError>; // one entry per stuck image, in image order
```

Each image `inclusion.images` classes stuck is resected by `resect_pose`
([absolute-pose.md](absolute-pose.md)) with no initial pose, so the RANSAC
starts from nothing rather than from the pose that is stuck, against the
current points, which do not move. The arguments are the plain solve's, so a
caller passes what it gave the solve.

**What it reads.** Of a stuck image's observations it reads every one the
caller has not excluded whose point is included. An observation set aside as
a `Mismatch` is read: an image whose observations are all set aside is stuck
by its data, and over the included observations alone it would have nothing
to be resected from, while the RANSAC itself leaves out what does not agree
with its pose. A point set aside as `Inconsistent` is not read: fewer than
`min_track` of its observations agreed with its position, so the position is
not one to place a camera by. What the caller excluded is never read. The
RANSAC reads the observations of finite points whose point row and pixel are
finite, gathered as `gather_image_correspondences`
([growth-steps.md](growth-steps.md)) gathers them. An observation of a point at
infinity constrains the rotation alone, which the P3P estimator cannot take,
so it is not a correspondence; the keep test counts it, so a pose that turns
the image away from its directions does not win.

**The intrinsics.** Each image is read through its camera with its own
`BaCameras::image_adjustments` entry applied, its focal, principal point,
radial correction and rolling-shutter rates on its camera's scanlines
setting, as `ImageSet::image_intrinsics` builds it and the solve reads it. The
RANSAC's bearings come from that camera's `pixel_to_ray` and the refinement's
and the keep test's residuals from its `ray_to_pixel`, so a rolling shutter is
applied in both; its rates are held, not estimated, as are the other
intrinsics.

**The keep test.** The new pose replaces the old only where strictly more of
the observations read are within `inlier_sigmas · σ`, at the capture's σ
`noise.sigma_px`, at the new pose than at the old, and where at least
`keep_fraction` of them are within it at the new pose; a pose that fits more
but under that share is reported `StillStuck`, and the old pose is kept. Both counts are made by one
rule, the residual through the image's intrinsics at that pose, with a point
behind the camera or outside the lens's domain outside the test, the rule of
the growth steps' inlier fraction; neither reads the solve's residual norms,
which exist only at the old pose. The capture's σ is read rather than the
image's own because a misplaced image raises its own σ with its residuals,
which would widen the test at the old pose and flatter it. A tie keeps the
old pose, so a pose that already fits every observation is never replaced.

The share `keep_fraction` is the image classes' `leave_stuck_fraction` by
default, 0.6, so a pose is kept only where the image would no longer be stuck
at it: a pose at which the image is still stuck says nothing about whether
the old one was wrong. Where a camera model fails over part of each image, a
sound image whose observations lie mostly there is stuck at its own pose, and
a RANSAC pose fitted partly to the observations the model cannot place fits a
few more of them: on the 62-image capture of the measurements, from the
reference, under 3 percentage points more, at a share between 0.14 and 0.43.
A test that keeps such a pose because it fits more replaces it again on later
passes and moves the sound images by degrees, as the test of strictly more
alone did there. A displaced image of a sound capture is resected to a pose
at which 71% to 100% of its observations fit. The image classes decide after
the next solve whether the new pose has freed the image, with the leaving
margin; [the passes](#the-passes) do not resect again an image whose kept pose
that solve left stuck. What the share cannot tell apart is a displaced image
whose own observations lie mostly where the camera model fails: at its true
pose it is as stuck as the sound images beside it, so the pose the resection
finds for it is reported `StillStuck` and not kept, and it stays where it was
displaced to: on the 62-image capture each displaced start leaves one
displaced image 12° to 19° off. Measured in
[bundle-adjustment-measurements.md § A camera model that fails over part of each image](bundle-adjustment-measurements.md#a-camera-model-that-fails-over-part-of-each-image).
`resect_pose`'s own inlier fraction, within a fixed 3 px, is not read.

**The floor.** An image with fewer correspondences than
`max(resect.min_consensus, 6)` is not attempted, since the RANSAC could not
return a consensus of the floor's size from it, and is reported
`TooFewCorrespondences` with the count it has. The default floor is growth's,
12, so a stuck image of 6 to 11 observations of finite points, enough for the
image classes' `min_observations` of 6, is reported rather than passed over;
a caller that wants such an image tried sets a lower floor, down to the
estimator's own 6. With no capture σ nothing is attempted, and each stuck
image is reported `NoCaptureSigma`.

**The record.** `inclusion` is read, not written. An image whose pose is kept
stays stuck until the next `classify_images`, which classes it at the
residuals of the solve that follows, with the stuck margin. Classed fitting at
once, its observations would be judged by the mismatch test that follows in
the same pass at residuals the last solve measured at the old pose, and all
set aside. Its set-aside observations are re-admitted by the mismatch test once
a solve's residuals, which cover every supplied observation at the new pose,
fit them.

**Threads and cancellation.** The images run in parallel, each independent of
the others, its RANSAC seeded from `(resect.seed, image)` as the batch
resection ([batch-resection.md](batch-resection.md)) seeds it, so the result
does not depend on the thread count. Only the kept images' `quats` and
`trans` change. The call reports one phase, "Resect stuck images", with a
count of the images done, and reads a cancel before each image: an image
whose resection had begun finishes and is written as above, and an image not
begun keeps its pose and is reported `Cancelled`. Which images were begun
depends on the timing, so a cancelled call leaves some stuck images resected
and the rest where they were, each wholly one or the other.

```rust
let classes = classify_images(
    &solve.residual_norms, &obs_img, &obs_pt, Some(&point_at_infinity),
    &noise, &mut inclusion, &ImageClassOptions::default(),
)?;
let resected = resect_stuck_images(
    &cameras, &mut quats, &mut trans, &points, Some(&point_at_infinity),
    &uv, &obs_img, &obs_pt, &inclusion, &noise,
    &StuckResectionOptions::default(), &progress,
)?;
for r in resected.iter().filter(|r| !r.attempted()) {
    println!("image {} was not resected: {:?}", r.image, r.end);
}
```

### The mismatch test

```rust
pub struct MismatchOptions {
    pub set_aside_sigmas: f64, // over this · max(σ_image, σ): set aside (5); +∞ sets nothing aside
    pub readmit_sigmas: f64,   // under this · max(σ_image, σ): re-admitted (4); ≤ set_aside_sigmas
}

pub struct MismatchReport {
    pub set_aside: Vec<usize>,  // observations newly set aside
    pub readmitted: Vec<usize>, // observations newly re-admitted
}

pub fn decide_mismatches(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    protected: Option<&[bool]>, // n_obs
    noise: &MedianNoise,
    inclusion: &mut Inclusion,
    options: &MismatchOptions,
) -> Result<MismatchReport, InclusionInputError>;
```

An included observation is tested for setting aside only where its image is
fitting and its point is included: the image and the point agree with their
other observations, so an observation over `set_aside_sigmas · max(σ_image, σ)`
is the odd one out and is set aside as a `Mismatch`. A residual of `+∞` is
over every finite bound. An included observation of a stuck or unconstrained
image, or of a point that is not included, stays included, so a misplaced
image keeps the observations that would pull it back. Every set-aside
observation is tested again on every call, whatever its image's class and its
point's state, at the residual its image and point have then, and re-admitted
under the smaller `readmit_sigmas · max(σ_image, σ)`; without that margin an
observation near the bound changes side as the solve moves it by a fraction of
σ. Re-admission reads every class and state so that no class an image passes
through, and no point set aside, keeps an observation out once it fits. A
protected observation ([Protected
observations](#protected-observations)) is never set aside, and one found set
aside as a mismatch is re-admitted, as the solve's guard never sets one aside.

### The track test

```rust
pub struct TrackOptions {
    pub min_track: usize,      // fewer consistent observations: set aside (2)
    pub inlier_sigmas: f64,    // consistent within this · max(σ_image, σ) (5)
    pub readmit_sigmas: f64,   // re-admission counts only those under this (4); ≤ inlier_sigmas
}

pub struct TrackReport {
    pub set_aside: Vec<usize>,  // points newly set aside
    pub readmitted: Vec<usize>, // points newly re-admitted
}

pub fn decide_tracks(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    protected: Option<&[bool]>,
    constrained: Option<&[bool]>, // n_pt: held or ranged, never set aside
    noise: &MedianNoise,
    inclusion: &mut Inclusion,
    options: &TrackOptions,
) -> Result<TrackReport, InclusionInputError>;
```

A point's consistent observations are its included ones with a valid
residual that lie within `inlier_sigmas · max(σ_image, σ)` where the image is
fitting. An observation of a stuck or unconstrained image is not judged and
counts as consistent, as the mismatch test leaves it in: its residual says the
image's pose is wrong, not the point. An included point with fewer than
`min_track` consistent observations is set aside as `Inconsistent`, with its
observations, and a set-aside point, tested again on every call whatever its
images' classes, is re-admitted when `min_track` of its observations are
consistent under the smaller `readmit_sigmas` bound, the same margin as the
mismatch test's. An included protected observation counts as
consistent whatever its residual, and its point is never set aside, since that
would set the protected observation aside with it. A point `constrained` marks, one whose position or distance
the caller owns, a held or ranged point of the solve's `PointConstraints`, is
never set aside either, and one that was is re-admitted: the caller placed
it, so whether its track fits is not the test's to judge. Its observations are
still tested one by one by the mismatch test, so one that does not fit is set
aside while the point stays in the solve with the rest. The passes give the
test every held and ranged point of their `constraints`. Points at infinity
are tested like finite ones: the bound is in pixels, and a direction is held
by two observations as a point is.

```rust
let mut inclusion = Inclusion::everything(uv.len(), points.len(), quats.len());
let noise = median_noise(
    &solve.residual_norms, &obs_img, &obs_pt, &inclusion,
    keypoint_resolution_px, &MedianNoiseOptions::default(),
)?;
let classes = classify_images(
    &solve.residual_norms, &obs_img, &obs_pt, Some(&point_at_infinity),
    &noise, &mut inclusion, &ImageClassOptions::default(),
)?;
decide_mismatches(
    &solve.residual_norms, &obs_img, &obs_pt, None,
    &noise, &mut inclusion, &MismatchOptions::default(),
)?;
decide_tracks(
    &solve.residual_norms, &obs_img, &obs_pt, None,
    &noise, &mut inclusion, &TrackOptions::default(),
)?;
let included = inclusion.included_observations(&obs_pt)?; // the next solve's set
```

**The defaults.** Each was varied on its own, on captures that were not
used to choose it as well as on those that were, in
[bundle-adjustment-measurements.md § The passes' defaults](bundle-adjustment-measurements.md#the-passes-defaults).
Measured and kept: the 5σ inlier test of the image classes, the track test
and the resection's keep test, where 3σ and 4σ ran the passes to their
limit; the resection's `keep_fraction` of 0.6, where 0.5 and 0 kept poses
that moved sound images of the 62-image capture by degrees and 0.7 gave the
same answers; the 5σ mismatch bound over the per-image σ floored at the capture's,
the closest to the truth on captures whose truth is known; both
`readmit_sigmas` 4, where 3 to 5 gave the same answers;
`min_image_observations` 10, where 5 to 50 did; and `min_track` 2, where 3
set aside over 40% of the observations of a walking capture. Provisional:
the stuck share of 0.5 and `leave_stuck_fraction` 0.6, which made no
difference where an image was displaced, and on a capture whose camera model
fails over part of the image no value of which kept the resection from
replacing sound poses before the keep test read `keep_fraction`; `min_observations` 6, twice the three observations
that fix a pose exactly, so that an image's pose is over-determined, which
no capture measured put an image near; and the resection's consensus floor
of 12, growth's, since no stuck image measured had fewer correspondences.

**Cost.** Each step is one or two passes over the observations and one over
the images or points, with a median over each image's residuals read from one
buffer grouped by image, so the whole is linear in the observations: well
under a second at 10,000 images and 4 million observations. They take no
`Progress`. The resection is one pass over the observations and then a
RANSAC and a trimmed refinement for each stuck image, which over thousands of
stuck images runs longer than a second, so it takes one.

### The passes

`bundle_adjust_in_passes` composes the plain solve and the decision steps into
one adjustment that runs in passes until the decisions settle. It is in
[bundle_adjust/inclusion/passes.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs).

```rust
pub struct AdjustmentPassesOptions {
    pub loss_scale_sigmas: Vec<f64>, // each pass's loss scale in units of σ; the last repeats ([40, 16, 8])
    pub guard_sigmas: f64,           // each solve's guard in units of σ (20)
    pub max_iters: usize,            // each solve's iterations (60)
    pub min_obs: usize,              // each solve's degenerate exit (12)
    pub noise: MedianNoiseOptions,
    pub classes: ImageClassOptions,
    pub resection: StuckResectionOptions,
    pub mismatch: MismatchOptions,
    pub set_aside_floor_fraction: f64, // the least the mismatch and track bounds may be, of the image's larger dimension (0)
    pub tracks: TrackOptions,
    pub max_passes: usize,           // (8)
    pub settled_fraction: f64,       // (0.003)
    pub settled_sigma_fall: f64,     // σ falling by more over a solve holds the passes open (0.1)
    pub consensus_start: bool,       // place the points again by the consensus fit first (true)
    pub set_aside_poses: bool,       // end by fitting a pose to each image's set-aside observations (true)
}

pub const CONSENSUS_START_MAX_ROUNDS: usize = 4;
pub const CONSENSUS_START_QUANTILE: f64 = 0.25; // the lower quartile, the start's second σ

pub struct ConsensusStart {
    pub start_sigma_px: f64,          // σ at the caller's start; the first bound is read in it or its lower quartile's
    pub bounds_px: Vec<f64>,          // each round's bound; the last may be a round that was dropped
    pub sigma_px: Option<f64>,        // σ at the state kept; None where no round lowered it
    pub placed: Vec<usize>,           // points whose row or representation it changed
    pub set_aside: Vec<usize>,        // observations, as mismatches
    pub points_set_aside: Vec<usize>, // points with no consensus, as inconsistent
}

pub enum PassesEnd { Settled, PassLimit, Stopped, Degenerate }

pub struct PassReport {
    pub resected: Vec<StuckResection>, // the images stuck when the pass began
    pub not_resected_again: Vec<usize>, // stuck, but a pose kept for it before left it stuck
    pub retriangulated: Vec<usize>,    // the set-aside points it moved before its solve
    pub solve_sigma_px: f64,           // the σ the solve's loss scale and guard were read in
    pub loss_scale_sigmas: f64,
    pub observations: usize,           // given to the solve
    pub solved_over: usize,            // the solve's kept set
    pub start_cost: Option<f64>,       // the solve's first round's RoundReport::start_cost, px²
    pub cost: Option<f64>,             // and its last round's RoundReport::cost
    pub round_end: Option<RoundEnd>,
    pub largest_rotation_deg: f64,     // the largest change of an image's rotation in the pass
    pub sigma_px: Option<f64>,         // the σ the decisions read, at the solve's residuals
    pub classes_changed: Vec<usize>,   // images
    pub stuck: Vec<usize>,             // images, when the pass ended
    pub unconstrained: Vec<usize>,     // images, when the pass ended
    pub set_aside: Vec<usize>,         // observations, newly
    pub readmitted: Vec<usize>,        // observations
    pub points_set_aside: Vec<usize>,
    pub points_readmitted: Vec<usize>,
    pub changed_fraction: f64,         // of the observations in the data, as members of the solve's set
}

pub struct AdjustmentPasses {
    pub consensus_start: Option<ConsensusStart>, // None where it did not run
    pub solve: Option<BundleAdjustment>, // the last pass's; None where no solve ran
    pub inclusion: Inclusion,            // as the last pass left it
    pub passes: Vec<PassReport>,
    pub end: PassesEnd,
    pub moved_radial_bspline: Vec<[f64; 2]>, // per camera, summed over every pass's solve
    pub set_aside_poses: Vec<SetAsidePoseReport>, // one per fitting image with an observation set aside
}

pub struct SetAsidePoseReport {
    pub image: usize,
    pub set_aside: usize,        // its mismatches of included points, directions among them
    pub correspondences: usize,  // of those, of finite points: what the RANSAC reads
    pub included: usize,         // its included observations of included points
    pub pose: Option<(UnitQuaternion<f64>, Vector3<f64>)>, // the RANSAC pose from the set-aside ones alone
    pub agreeing: Option<usize>, // set-aside ones within classes.inlier_sigmas · σ at pose
    pub included_agreeing: Option<usize>, // included ones within the same bound at pose
    pub rotation_deg: Option<f64>,        // pose's rotation from the image's
    pub centre_shift_depths: Option<f64>, // its centre's move over the median distance to the image's points
    pub other_pose: bool,        // the set-aside ones agree on pose and the included ones do not
}

impl AdjustmentPassesOptions {
    /// The refusals of the settings, for a caller that checks them first.
    pub fn check(&self) -> Result<(), AdjustmentPassesError>;
}

pub enum AdjustmentPassesError {
    Solve(BaInputError),
    Inclusion(InclusionInputError),
    Setting { setting: &'static str, value: f64, requirement: &'static str },
}

pub fn bundle_adjust_in_passes(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    constraints: Option<&PointConstraints>, // … through image_prior, as `bundle_adjust_solve`,
    // …                                       guard_spared among them
    image_prior: Option<&ImagePriorOptions>,
    inclusion: Inclusion,                   // the start: Inclusion::everything, or the caller's
    options: &AdjustmentPassesOptions,
    progress: &Progress<'_>,
) -> Result<AdjustmentPasses, AdjustmentPassesError>;
```

**A pass.** Each pass, counted from 0 as `k`:

1. measures σ with `median_noise` at the residuals the state has, the start's
   on the first pass and the last solve's after it, over the observations the
   solve is about to be given;
2. resects the images `inclusion` classes stuck, at that σ, but not one for
   which an earlier pass kept a pose that the solve after it left stuck;
3. re-triangulates each point set aside as `Inconsistent` (below);
4. solves over the observations `inclusion` gives, at a loss scale of
   `loss_scale_sigmas[k] · σ`, the last entry past the end, and a guard of
   `guard_sigmas · σ`, which the observations `guard_spared` marks pass;
5. measures σ again at the solve's residuals, classifies the images, and tests
   the mismatches and the tracks, at bounds no less than the set-aside floor
   (below).

The steps that move the state, the resection and the re-triangulation, come
before the solve, and the decisions after it move nothing, so the state
returned is always the last solve's: its residual norms, cameras, image
adjustments and point representations are those of the poses and points
handed back. Each solve's cameras, image adjustments and point
representations are carried to the next. The decisions of a pass read the
residuals of the solve just run, never the start's: a perturbed start makes
every residual large, and classifying or setting aside at it would read the
perturbation as mismatches. A resected image is classed at the residuals of
the solve that follows its resection, as [the resection's
record](#the-resection-of-stuck-images) requires.

**The first pass's σ.** The first solve reads σ at the start, over the
observations it is given, after the consensus start below, so a start far from
the solution gives a large σ and a loose first loss scale and guard, which
tighten as σ is measured again after each solve. From a sound start the first
σ is the noise's own. With no included observation of a fitting image that
has a valid residual there is nothing to measure, no solve runs, and the
passes end `Degenerate`.

**The consensus start.** A start whose points were placed through mismatched
observations reads a σ many times the noise: growth's refill places each point
through every observation of its cluster, and on the dino ground truth's
tracks with 30% of keypoints moved to random pixels the start of a growth
adjustment read 16.7 px against a noise of about 0.6 px. Read in that σ the
first solve's loss scale and guard keep the mismatches in, the solve is close
to least squares over them, and the reconstruction slides to where no later
pass brings it back. So, with `consensus_start` on, the default, before the
first pass every point in the solve that is not held is placed again by the
consensus fit ([triangulation-rules.md § The consensus
fit](../reconstruction/triangulation-rules.md#the-consensus-fit)), from its
included observations in fitting images, at the current poses, under the
rules the re-triangulation of set-aside points uses (below), a ranged point
at its distance. The observations the fit names as disagreeing are set aside as
mismatches, and a free point with no consensus is set aside as inconsistent,
so the mismatch test and the track test re-admit them in later passes as
they re-admit any other. The fit's bound is `mismatch.set_aside_sigmas` times
σ, the bound at which the mismatch test would set the same observation aside
after a solve. It is read in rounds: the first at the start's σ, each later
one at the σ the round before it left, over the observations it left
included. A round is kept where it lowers σ, and is followed by another while
σ falls by more than `settled_sigma_fall` of the σ it was read in, up to
`CONSENSUS_START_MAX_ROUNDS`; a round that does not lower σ is dropped and
ends the start. From a start at σ 50 to 200 px the first round's bound of
several hundred pixels still rejects most observations drawn at random over
the frame, and the second or third round reads σ within a few times the
noise; on the measured starts the fourth round was sometimes still falling,
and the passes' own solves took σ the rest of the way. Each
round places the points from the caller's rows and inclusion, so the kept
round's decisions replace the start's whole.

Each round's σ is read twice over the same residuals: at their median, as
`median_noise` reads it, and at their lower quartile
(`CONSENSUS_START_QUANTILE`), divided by a Rayleigh's quartile,
`√(−2 ln 0.75)`, and floored at the keypoint resolution as the median's is.
The bound is read in the lower of the two. Over residuals that are noise the
two estimate the same σ. Where more than half the residuals come from
mismatches, as when growth's refill has placed most points through moved
keypoints, the median reads the mismatches, and a bound of five times it can
pass nearly every pixel in the frame: the round then places each point
through the same observations, σ falls by less than `settled_sigma_fall`, and
the start would end hundreds of times above the noise. The lower quartile
still reads the residuals of the points no mismatch pulled, so the bound
starts near the noise: on growth's synthetic arc of 72° with 30% of keypoints
moved the start's σ was 178.7 px and its lower quartile's 0.76 px, a first
round at 3.8 px brought σ to 0.16 px, and growth, run on the passes in a
measurement build, registered every image on all 24 draws of that arc, where
it had on 13
([bundle-adjustment-measurements.md § The consensus start's bound from the
lower quartile](bundle-adjustment-measurements.md#the-consensus-starts-bound-from-the-lower-quartile)).
On real residuals, whose tails are heavier than noise's, the quartile's σ is
often a little lower than the median's, so the bound is a little tighter
than five times σ: on the test data's files the first bound fell by 5% to
13%, the start set aside more observations, 102 on Kerry Park `_v02`, where
with the median's bound alone no round lowered σ, and the answers moved by
at most two thirds of the distance the adjustment itself moved the poses.

Four things keep the start from changing what it should not. A held point is
not read; a ranged point keeps its distance and, with no consensus, its row,
and stays in the solve; a point holding an included protected observation is
not read, since that observation is never set aside. An image most of whose
observations read disagree, under `classes.stuck_fraction` of them agreeing,
keeps every observation: its pose is wrong rather than its observations, as
the mismatch test sets aside only a fitting image's, and those observations
are what a solve or the resection of a stuck image places it by. From a sound
start the round's σ is no lower than the start's, or lower only by the few
observations over the bound, so it is dropped or changes the answer within
the noise: on the test data's ground truths and solve files, the
reconstruction-level adjustment with the start on and off ended within the
distance the adjustment itself moved the poses, or, on the dino and seattle
ground truths, which it moved by hundredths of a degree, within about twice
that
([bundle-adjustment-measurements.md § The consensus start on the
passes](bundle-adjustment-measurements.md#the-consensus-start-on-the-passes)).
Placing the points again moves the start within the adjustment's free gauge,
as any re-triangulation does, so an answer can come back in a
slightly different gauge: on the reconstruction-level adjustment's
noise-free test fixture, whose answers fit every pixel exactly, the scale of
the answer moved by 0.06% against the start off.
With `mismatch.set_aside_sigmas` infinite the bound is not finite and the
start does not run, so a caller that turns the mismatch test off turns it off
too.

**The loss scale and the guard.** The loss scale falls over the first passes,
40, 16 and then 8 times σ, 5, 2 and 1 px at a σ of 1/8 px, the loss scales
the adjustment ran at before the passes, and the guard sets aside, for one solve, an observation 20 times σ or
more from where the solve starts. Both are measured: no other loss
schedule and no other guard tried moved the worst rotation error by more
than about 0.05° on the captures of
[bundle-adjustment-measurements.md § The passes' defaults](bundle-adjustment-measurements.md#the-passes-defaults),
and without the guard the passes moved sound images further on a capture
whose camera model fails over part of the image. The guard is what keeps a
stuck image whose resection fails from dragging the rest: the decision steps
leave a stuck image's observations included, so that a solve can pull a
misplaced image back, and the guard leaves out of each solve those of them
that its start puts far off, the whole image where its pose is wrong.
`guard_spared` is passed to every solve and read by its guard alone: the
consensus start, the classes and the mismatch and track tests do not read
it, so a spared observation is set aside and re-admitted as any other. It
is for a caller whose start may hold an image far from its true pose, and that
wants the solve to move that image in: every growth adjustment spares the
nearest half of each image's own observations
([grow-reconstruction.md](grow-reconstruction.md#bounded-adjustments)).

**The set-aside floor.** With `set_aside_floor_fraction` over 0, the mismatch
test's bound in an image is the larger of `mismatch.set_aside_sigmas ·
max(σ_image, σ)` and that share of the larger dimension of the image's camera,
in pixels, and the track test's the larger of `tracks.inlier_sigmas ·
max(σ_image, σ)` and the same floor. Where the floor binds, each re-admission
bound keeps its proportion to its set-aside bound, 0.8 at the defaults, so
the margin that keeps an observation from changing side stays. The default
is 0, no floor: measured in the passes' other callers, a floor of growth's
size helps none of them and moves the reconstruction-level adjustment away
from the ground truth on most of the test data
([bundle-adjustment-measurements.md § The set-aside floor in the passes' other callers](bundle-adjustment-measurements.md#the-set-aside-floor-in-the-passes-other-callers)).
The floor is for a caller whose reconstruction is still partial: σ
is read over the images that already fit, so while the others are being
brought in it understates how far their good observations are off, and a
bound in units of it alone sets those observations aside. The floor is a
share of the image and not a count of pixels, so that the decisions are the
same at every resolution of a capture: with the image, its noise and its
errors four times the size, every residual and every bound is four times as
large. It is not an angle through the lens, because what it is weighed
against is a mismatch, whose keypoint can be anywhere in the frame: the chance
that a mismatch falls under the floor is the floor's area over the frame's,
the same for a telephoto, a wide lens and a fisheye, where a fixed angle
would cover a different share of each frame. Each image's floor is read in its
own camera, so a solve may mix image sizes. The consensus start, the image
classes, the guard and the re-triangulation of set-aside points do not read
it, so an observation the consensus start sets aside comes back only under the
re-admission bound, 0.8 of the floor. Growth's adjustments set it
([grow-reconstruction.md](grow-reconstruction.md#bounded-adjustments)).

**Re-triangulating set-aside points.** A point set aside takes no part in the
solve, so nothing else moves it, and its residuals on the next pass would be
read at the position it had when it was set aside, against cameras that have
moved since. A point that started far from its observations, or was dragged
there by a stuck image, would stay set aside for good. So at the start of each
pass each point set aside as `Inconsistent` is re-triangulated, by the
kernel's re-estimation (`reestimate_points`; see "Re-estimation between
solves" under "The parametrisation") through the point estimation operation
([triangulation-rules.md](../reconstruction/triangulation-rules.md)), from
its observations in the data in fitting images: every one the caller has not
excluded, the set-aside mismatches among them, since a misplaced point's
observations are all set aside by the time its track is; not those of a stuck
or unconstrained image, whose pose is not one to place a point by. Under the
crossing a free point's change of representation is costed at the mismatch
bound, `set_aside_sigmas · σ`, and needs the track test's `min_track`
observations under it. The new row is kept only where it is finite, so a
point with fewer than two such observations keeps its row. Only set-aside
points are written: the operation runs on a copy of the rows, so no point in
the solve moves. A point included in the solve, whose observations the steps
changed, is not re-triangulated: the next solve moves it from where the last
one left it, which is a better start than a triangulation of its rays. A
re-triangulated point whose observations now fit is re-admitted by that pass's
mismatch and track tests and solved by the next pass.

**When the passes stop.** The passes settle after a pass that read the last
entry of `loss_scale_sigmas`, over whose solve σ fell by no more than
`settled_sigma_fall` of the σ the solve was read in, that resected no image,
classed no image newly stuck, and changed no more than `settled_fraction` of
the observations in the data as members of the solve's set, the observations
the caller has not excluded, of points the caller has not excluded. The
decisions alone do not say that the solve has reached the noise. From a start
far from the solution the first solve, at a loose loss scale read in a large
σ, can converge by its own test with σ still many times the noise, and at that
σ the decisions change nothing: on the walk subset of the measurements the
first σ is 23.6 px and the first solve ends at 14.7 px, where the decisions
alone would settle the passes, and two more passes reach 0.2 px. A pass before the last loss
scale has solved at a looser loss than the passes are set to end at, and a
solve over which σ fell by more than a tenth was still moving toward the
noise; the second rule also covers a caller's one-entry `loss_scale_sigmas`.
Both σs of the fall are medians over the same set, the observations the solve
was given, at the start of the pass and at the solve's residuals. With the
default three loss scales the passes run at least three passes. A resected
image has not yet been solved at its new pose, and a newly stuck one would be
resected by the next pass, so either needs another. Every other class change
has been acted on within the pass that made it: the mismatch test reads the
classes the same pass wrote. An image that stays stuck because its resection
finds no pose that would free it is tried again on each pass but does not
hold the passes open. An image whose new pose was kept and which the solve
that followed still left stuck is not resected again while it stays stuck,
and is listed in the report's `not_resected_again`: a pose found again from
the same points would be fitted to the same observations, and kept, it would
hold the passes open on every pass. The returned inclusion of settled passes can
differ from the last solve's set by up to `settled_fraction`, at the default
of 0.3% three observations in a thousand; at the pass limit it holds the
last pass's decisions, which no solve has run over, however many they
changed. The three defaults are measured. A `settled_sigma_fall` of 0.05 or
0.2 gave the same passes as 0.1 on every capture of the measurements: where
σ fell over a pass by between 5% and 23%, the pass's decisions, or its place
before the last loss scale, held the passes open as well.
Even with the margins the share
changed does not reach 0 on every capture: on two captures a share of 0 ran
the passes to their limit while the share changed fell under 0.1% and stayed
there, and 0.3% settled up to two passes sooner than 0.1%, with no rotation
error worse by more than 0.04°. Passes that settle took at most 5 in the
measurements. With `max_passes` 1 and every step off (no guard, a
`stuck_fraction` of 0, an infinite `set_aside_sigmas` and a `min_track` of 0)
the call is one plain solve over `inclusion` at the start's σ, bit for bit,
and ends at the pass limit, since its one pass read the first of the loss
scales.

**The poses the set-aside observations agree on.** The passes read σ from
the observations that already fit, so where a camera is misplaced against
the established points, they set aside exactly the observations that show
it, and the answer alone does not say so. With `set_aside_poses` on, the
default, the passes end, when they settle or reach the pass limit with a σ
measured by the last pass, by fitting one pose to each image's set-aside
observations and reporting it in `set_aside_poses`, one `SetAsidePoseReport` per image classed fitting that
has an observation set aside as a mismatch of an included point, in image
order. It moves nothing: the state, the inclusion and the pass reports are
the same, bit for bit, with it off. A stuck image is not listed, since the
passes already report it and resect it.

For each such image the fit is the resection of a stuck image, in
[bundle_adjust/inclusion/resection.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection.rs)
(`fit_set_aside_poses`, which shares the RANSAC and the count with
`resect_stuck_images`), applied to the set-aside observations alone: a
RANSAC pose (`resect_pose`, no initial pose, seeded from
`(resection.resect.seed, image)`) from those of finite points with a finite
row and pixel, attempted only where there are at least the resection's
floor, `max(resection.resect.min_consensus, 6)`, 12 by default. At that pose
it counts the set-aside observations (`agreeing`) and the image's included
observations of included points (`included_agreeing`) whose residual,
through the image's intrinsics, is within `classes.inlier_sigmas · σ`, σ the
capture's noise level the last pass's decisions read. It reports the pose,
its rotation from the image's in degrees, and the move of its centre over the
median distance from the image's centre to the finite points of the image's
observations counted, a share that reads the same at every scale of the
scene. The image's set-aside observations agree on another pose,
`other_pose`, where at least the floor's count of them agree, at least
`classes.stuck_fraction` of them do, and under `classes.stuck_fraction` of
its included observations do: each set would class the image stuck at the
pose the other fits.

Every bound is a setting the passes already read, and the counts that decide
`other_pose` are in units of σ or are shares, so the report reads the same
at every resolution. The floor is the count the passes already place a stuck
image from; under it a pose fitted to a handful of observations in one region
of the frame is fitted as well by a pose a few tenths of a degree from the
image's own, and on the test data's stored files floors of 6 and 8 named such
poses for 20 and 2 images where 12 named none. The share of the set-aside
observations keeps a few that agree by chance among many scattered ones from
naming a pose; the share of the included ones keeps a pose the set-aside
observations agree on only because they were just over the set-aside bound
from naming it, since the image's own observations then fit it too. A point
at infinity's observation constrains only the rotation, which the P3P
estimator cannot take, so it is no correspondence, but it is counted in
`set_aside`, `agreeing`, `included` and `included_agreeing`, and it is left
out of the distance the centre's move is read over.

The statistic is agreement on a pose rather than a shared direction of the
residuals. A misplaced camera gives a smooth field of residuals, a rotation
about the optical axis or a translation in a scene with depth, rather than one
vector, and observations moved to random pixels share a direction of their
own, toward the middle of the frame: on the test data's tracks with 10–30% of
keypoints moved, the shared direction at five standard errors over 12 or more
observations flagged 209 of 2,214 images in a prototype of the fit, where
the pose flagged none. On
starts with a group of images and the points only they see displaced together
by 2°, 5° or 10°, the pose was named in 36 of the 38 runs that ended with the
group off, at a median rotation of 2.20°, 5.01° and 10.01°, on images on both
sides of the boundary between the group and the rest. A single displaced
image that ends off its pose is classed stuck, or ends within 1.5° of it with
too few set-aside observations or none that agree on a pose, and none was
named: the report is for a misplaced group, which the passes leave fitting
because the points only the group observes move with it
([bundle-adjustment-measurements.md § The poses the set-aside observations agree on](bundle-adjustment-measurements.md#the-poses-the-set-aside-observations-agree-on)).
On an early solve of a 143-image capture it named none to seven images per
run, among them, in every run with the lenses released, an image whose
set-aside observations name a pose about 2° from its own and which one solve
over every observation moves three times as far as the median image; most of
the observations that capture sets aside more than 20 px off do not agree on
one pose per image.

The fit runs once, after the last pass, at most one RANSAC per listed image,
the work the resection does for one stuck image on each pass; on the test
data's starts it attempted a median of 4 images per run, 15% of them, and
read a median of 2.6% of the observations, at most 32%, and on the early
solve 28 to 41 of about 136 images and about 1,000 of 16,000 observations.
Its phase is "set-aside poses", with a count of the images over the last
2% of the passes' range, which the fit has only where it is on, as the
consensus start has the first 5%; the phase is opened only where an image is
listed, so that the passes' progress shows it only where an observation was
set aside. A cancel is read before each image, and the passes then end
`Stopped`, for which nothing is reported. Growth's adjustments and the
rotation-only start's finishing adjustment, which return no report, turn it
off.

**Points at infinity** take part in every step: a direction's observation has
a residual in pixels, counts toward σ and the classes' shares, is set aside
and re-admitted like any other, and a set-aside direction is re-triangulated
as a direction.

**Progress.** With the consensus start on, it takes the first 5% of the range
under a phase "consensus start", with a message naming its σs and counts, and
the passes the rest. The passes take an even share of that each, up to
`max_passes`, under a phase "pass", inside which the resection's phase, a
"re-triangulate set-aside points" phase, the solve's round with its
`COST_VALUE`s, which the report keeps the first and last of, and a "decide
inclusion" phase are reported, with a count of the passes and a message per
pass naming its σ, loss scale, counts and images. A cancel is read before each
pass, by the resection before each image, before the re-triangulation, and by
the solve where it polls. A cancelled pass still calls its solve, which returns
at once with the residuals of the state reached, and makes no decisions; the
call returns that state with `end: Stopped`. A cancel before the first pass
runs no solve.

**What else comes back.** `moved_radial_bspline` sums each pass's solve's
`BundleAdjustment::moved_radial_bspline`, the mean radial correction each
re-centring moved into a camera's spline, so that a caller holding images the
passes did not see, as the reconstruction-level adjustment holds unposed
images, can keep their splines by taking it off their corrections; the last
solve's alone would miss the earlier passes' moves.

**Refusals.** Before anything moves: the plain solve's own refusals
(`Solve`), among them a `guard_spared` not as long as `obs_img`, a loss scale that is not positive and finite and a guard that is
not positive (`Solve`, as `SolveSetting` and `GuardSigmas`), an `inclusion`
whose `observations`, `points` or `images` are not as long as `obs_img`,
`points` or `quats` and a step's setting out of range (`Inclusion`), and an
empty `loss_scale_sigmas`, a `max_passes` of 0, or a
`set_aside_floor_fraction`, `settled_fraction` or `settled_sigma_fall` outside
`[0, 1]` (`Setting`). A residual norm the solve returns as `NaN`, as a
`NaN` pixel gives, is read as `+∞` by the steps rather than refused.

```rust
use sfmtool_core::geometry::{
    bundle_adjust_in_passes, AdjustmentPassesOptions, BaCameras, FreePointPolicy, Inclusion,
    DEFAULT_PROTECTED_LOSS_SCALE,
};
use sfmtool_core::progress::Progress;

let start = Inclusion::everything(uv.len(), points.len(), quats.len());
let out = bundle_adjust_in_passes(
    &BaCameras::shared(&cam, quats.len()),
    &mut quats, &mut trans, &mut points, &uv, &obs_img, &obs_pt, None,
    None, FreePointPolicy::default(), None, DEFAULT_PROTECTED_LOSS_SCALE,
    false, false, false, false, false, false, false, false, None,
    start, &AdjustmentPassesOptions::default(), &Progress::none(),
)?;
for image in &out.passes.last().unwrap().stuck {
    println!("image {image} does not fit its observations");
}
```

**Cost.** A pass is one plain solve, the resection of its stuck images, one
re-triangulation of its set-aside points and the linear decision steps; the
solve is nearly all of it. A settled scene costs one pass, a scene with a
stuck image three. The consensus start adds one to four consensus fits over
the points, each followed by a residual and σ evaluation; growth on the
dino tracks with 30% of keypoints moved took 2.6 s with it, against 3.0 s
under the trim schedule it ran before the passes.

## The solve

Levenberg–Marquardt over a local parameterization, minimizing the soft-L1
robust cost applied per residual COMPONENT (scipy's element-wise
`loss="soft_l1"`)

```
cost = Σ_i s² · ρ(r_i² / s²),   ρ(z) = 2·(√(1 + z) − 1),   s = loss_scale
```

- **Parameters.** Per touched image a local `SO(3) × ℝ³` step,
  `step_pose_about` (`R ← exp(δθ)·R`, `t ← exp(δθ)·(t − x) + x + δt`), whose
  `δθ` turns the camera about [its pivot](#the-point-a-camera-turns-about) `x`,
  a point of its own frame; per touched point `X ← X + δX`; and per
  camera, when `opt_f`, its focal `f_j ← f_j + δf_j`; when `opt_k1`, its
  radial coefficient `k1_j ← k1_j + δk1_j`; when `opt_bspline`, its
  spline `c_j,i ← c_j,i + δc_j,i`; when `opt_pp`, its principal point
  `(cx_j, cy_j) ← (cx_j + δcx_j, cy_j + δcy_j)`. The four flags are requests
  to every camera, each decided on that camera's own model (below and "Several
  cameras"). Focal optimization requires a
  single-focal model whose projection multiplies `f` onto a distorted
  coordinate that does not itself depend on `f` — `SIMPLE_PINHOLE`
  (`x_d = rx/(−rz)`), `SIMPLE_FISHEYE` (`x_d = θ·ûx` with
  `θ = atan2(ρ, rz)`), `SIMPLE_RADIAL_FISHEYE`
  (`x_d = θ·(1 + k1·θ²)·ûx` — `θ` comes from the ray, not from `r/f`,
  so the condition holds with distortion present), and the two spline
  models `SFMTOOL_FISHEYE` (`x_d = (θ + δ(θ))·ûx`) and `SFMTOOL_PINHOLE`
  (`x_d = (ρ + δ(ρ))·ûx` with `ρ = ρ_xy/rz`), whose coefficients are
  dimensionless and likewise ride on the ray's own radial coordinate. In
  all five `∂u/∂f = x_d = (u − cx)/f` at every incidence angle, the
  fisheye periphery past `θ = 90°` included. `opt_k1` is the fisheye family's radial
  distortion release and requires `SIMPLE_RADIAL_FISHEYE`:
  `∂(u, v)/∂k1 = f·θ³·(ûx, ûy)` exactly — the θ³ curvature the
  equidistant map cannot express, which is what lets the adjustment
  flatten a lens's residual field instead of absorbing it into the
  geometry (as a finite dome that pulls sky and horizon points in from
  infinity).
  Every other model fails the conditions — a second focal `fy` (no slot
  in the camera block), or higher polynomial coefficients recovered
  through `f`-dependent normalization. The binding rejects `opt_f` /
  `opt_k1` for those loudly, and the core silently holds that camera's
  parameter fixed (never a half-modeled DOF) while releasing it on the cameras
  whose models admit it. The `k1` release also needs the
  model's INVERSE to carry `k1`: retriangulation and direction
  re-estimation read `pixel_to_ray`, which for `SIMPLE_RADIAL_FISHEYE` is
  the Newton recovery of `θ` without the family's wide-angle blend — that
  blend hands back the identity `θ = r_d` ray past 90°, dropping `k1`
  exactly where `k1·θ³` is largest (a 105° rim at `k1 = 0.02` comes back
  6° off, which is a ray, not a rounding error).
- **The spline release.** `opt_bspline` is the radial distortion
  release of the two models that carry one, `SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE`
  ([../../formats/sfmtool-camera-models.md](../../formats/sfmtool-camera-models.md)),
  and only when that spline is defined: at least two coefficients on a
  positive finite domain end (`bspline_theta_max` / `bspline_rho_max`;
  anything shorter evaluates as the identity and has nothing to release).
  The released block is the camera's whole coefficient vector `c₀..c_{N−1}`,
  shared by every image that camera took like its `f` and `k1`, so with one
  camera the reduced camera system is `[f, k1, c₀..c_{N−1}, cx, cy | 6·n_im]`,
  width `4 + N + 6·n_im` (see "Several cameras" for more). `opt_k1` and
  `opt_bspline` are mutually exclusive on any one camera: no model carries both
  parameters, so the binding rejects the combination (checked before the model
  gates, so the caller sees the real reason) and the core degrades each on its
  own model test. Retriangulation and direction re-estimation read the model's Newton
  inverse, which carries the spline over the model's whole radial domain, for
  the same reason the `k1` release needs its own (for the fisheye that means no
  wide-angle blend; for the pinhole, an explicit Newton arm rather than the
  generic fixed-point undistortion).
  **The tail is regularized.** Observations thin out toward the image corners,
  so the outermost coefficients are often touched by one or two observations
  and would otherwise follow those few pixels' noise. A released spline
  `c = (c₀, …, c_{N−1})` of camera `j` therefore adds a second-difference
  penalty to the round's cost, the one the camera refit uses
  ([`../camera/refit-camera-intrinsics.md`](../camera/refit-camera-intrinsics.md)
  § "The span past θ_fit is regularized"):

  ```
  E_pen,j = w_j · Σ_{i ∈ rows_j} (f_ref,j · (c_{i−1} − 2cᵢ + c_{i+1}))²
  w_j     = SMOOTHING · n_rows,j / N,   n_rows,j = 2 · (camera j's kept observations in the round)
  ```

  `SMOOTHING = 1e-6` and the weight function `smoothing_weight` live beside the
  spline basis in
  [`bspline.rs`](../../../crates/sfmtool-core/src/camera/distortion/bspline.rs)
  and are shared with the refit, which counts two data rows per sampled ray
  where the adjustment counts two per kept observation; the penalty itself is
  `SplinePenalty` in
  [`bundle_adjust.rs`](../../../crates/sfmtool-core/src/geometry/bundle_adjust.rs).
  - *The focal in the row is fixed for the round.* `f_ref,j` is camera `j`'s
    focal at the start of the round, so the penalty is exactly quadratic in `c`
    and has no focal column. (The refit's unknowns are `f·cᵢ`, so its row is
    linear; with `f` and `c` separate, `f·Δ²c` would couple the penalty into
    the focal slot.)
  - *The gauge.* No row reaches the two gauge-anchored coefficients, which are
    implicitly zero: the first row is `c₀ − 2c₁ + c₂`. A row through them would
    pull `c₀` and `c₁` toward zero near the centre, where the data are densest
    and the gauge already fixes the value and slope. The last coefficient is
    held only by the last row, so with little data there it continues `c_{N−3}`
    and `c_{N−2}` in a straight line.
  - *The row set.* Every interior row, `i = 1, …, N − 2`, enters every round,
    whether or not data reach its coefficients. The set does not change with
    support, so the cost the damping ladder compares is one function for the
    whole round.
  - *In the normal equations.* With `P_j = √w_j · f_ref,j · D` for the round's
    rows, the penalty adds `P_jᵀP_j` to the camera block and `P_jᵀP_j·c` to its
    gradient, after the data and before the damping, so the Marquardt
    `λ·diag(h_cc)` reads the penalty too. The points do not enter it, so the
    Schur elimination is unchanged.
  - *In the cost.* Step acceptance compares the robust data cost plus
    `Σ_j E_pen,j` at the candidate's coefficients, and the relative improvement
    the termination test reads includes the penalty. The per-observation
    residuals the adjustment reports, `residual_norms`, are the data's alone.
  - *The weight is a decision for now.* `SMOOTHING` and the count of two rows
    per kept observation are the refit's, so the two agree on what a smooth
    tail is. The adjustment's data rows are soft-L1 with second-order scaling,
    so an observation's curvature is `(1 + z)^(−3/2)` of a plain row's, with
    `z = (r/s)²`, and at the last stage's loss scale of 1 px many inliers have
    `z` near or above one. The weight still counts each kept observation as
    two plain rows; counting each by its robust weight, or by `s²`, would
    change the penalty's share of the solve. On the `dino_dog_toy` case the
    weight kept the release off the monotonicity limit under the trim
    schedule the adjustment ran before the passes, but not under one round at
    a 12 px trim and a 2 px loss scale, which settled at the guard. On the
    synthetic tail fixture it lets the one observation in the last span pull
    the end slope to between 0.0024 and 0.42, on 11 of the 43 runs in which an
    observation reaches that span
    ([`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#a-weakly-supported-spline-tail)).
    What a heavier weight would cost a well-supported tail is not measured,
    and the weight may be changed once there is more experience with real
    reconstructions. These figures are with the trend regularization off;
    under the default it places that last coefficient instead (below).

  **The penalty places an unsupported coefficient.** A coefficient whose basis
  span no surviving observation touches has an exactly-zero data column, hence
  an exactly zero data diagonal (a sum of squares). It stays released, and its
  penalty rows alone place it: between supported coefficients it takes the
  smoothest curve through them (the fourth difference centred on it is zero, so
  a lone gap coefficient is the cubic through the two coefficients on each
  side), and past the last supported coefficient it continues the last two in
  a straight line (zero second difference), as the camera refit's span past
  `θ_fit` does. A coefficient that gains support within a round already has
  its rows, so nothing changes for it. Two cases are pinned, with the
  identity row and column and zero gradient entry that hold an unreleased
  `f` or `k1` and the `δt` of an image whose centre nothing reads:
  - *A coefficient that loses its support within a round* keeps its value
    until the next round, whose first linearization decides afresh. Its
    value came from data in this round, and the loss comes from one of the
    round's own steps moving its observations out of its span before the
    poses have settled; placed by the penalty alone from there, it follows
    its neighbours through the unsettled steps that come next. On the kernel test in which far-field
    directions carry the spline, the rim observations leave the last
    coefficient's span after the first step; released, it followed a weakly
    supported neighbour to 0.12 (the truth is −0.07), every full step after
    that folded the spline, and the solve ended with the map 11.9 px off. On
    the folded-rim scene of the held-distortion retry the observations
    collapse until only `c₀` and `c₁` are supported; with the other six
    released, the candidate steps continued them from those two to values
    near 16, and the round ran out its iteration budget instead of settling
    at the guard.
  - *A spline with fewer than two supported coefficients* in a
    linearization is held there, every coefficient slot pinned: two are the
    fewest that anchor the straight line the penalty continues, and with
    one the rows would place the others relative to a single value the
    data hold. A camera with kept observations off the principal point has
    at least two supported coefficients, since every basis function active
    inside a knot span is positive there.

  The support test reads the diagonal from the data accumulation, before the
  penalty is added, since every row gives each of its coefficients a
  positive diagonal; support decides nothing else.

  Why every row, and why released: a coefficient released with the tiny
  column of an observation at the edge of its basis span and no row follows
  that observation without bound (0.0601 to 32,152 in one round on the tail
  fixture of the testing requirements), and one held at its input keeps
  whatever value an earlier model left there, which on that fixture leaves a
  wild starting end slope in place, between 0.0001 and 9.3, on 12 of 60 runs
  ([`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#a-weakly-supported-spline-tail)).

  **The trend regularization.** The second-difference rows place a
  coefficient the data barely reach by continuing its neighbours, and one or
  two observations in the last span still pull it where their noise puts it.
  `BaCameras::bspline_trend`, on by default (`SplineTrendOptions::default()`
  from `BaCameras::shared`, the reconstruction-level adjustment and both
  bindings; `None` turns it off), places such a coefficient on a global trend that the well-supported
  coefficients decide:

  ```
  δ(d) = a·τ² + b·τ³ + r(d),   τ = d / d_max
  ```

  Both trend terms keep the gauge `δ(0) = δ'(0) = 0`, and the clamped cubic
  basis represents them exactly (the columns of `radial_bspline_insertion`,
  `T`), so the trend is a fixed subspace of the coefficients the camera
  already stores and nothing new is stored. `cubic: false` keeps `a·τ²`
  alone. At the round's first linearization, with `dᵢ` each coefficient's
  data diagonal (the support test's) and `d_ref` the camera's largest:

  - *The trend is fitted, not profiled.* `t = L·c`, `L = (TᵀDT)⁻¹TᵀD`, the
    least-squares fit of the trend to the coefficients weighed by `D =
    diag(dᵢ)`, so the coefficients with data decide it and one with none
    does not move it. The residual is `r = P·c`, `P = I − T·L`.
  - *The pull falls off with support.* Each residual coefficient is pulled
    toward zero with the weight

    ```
    wᵢ = t_κ / (1 + dᵢ/t_κ)³,   t_κ = κ · d_ref,   κ = support_weight (10⁻² by default)
    ```

    A coefficient with much less data than `t_κ` is pulled with weight `t_κ`
    and lands on the trend; at `dᵢ = t_κ` the weight is `t_κ/8`; past it the
    weight falls as `t_κ⁴/dᵢ³`, so its share of the coefficient's own
    curvature falls as `(t_κ/dᵢ)⁴`, under `10⁻⁴` at ten times `t_κ`. A
    well-supported spline therefore comes back as it would without the
    option.
  - *The penalty.* `E_pen,j = rᵀ(W + s·ΔᵀΔ)r = cᵀQc`,
    `Q = Pᵀ(W + s·ΔᵀΔ)P`, with `W = diag(wᵢ)` and `s·ΔᵀΔ` the
    second-difference rows above at their weight, so the smoothing acts on
    the residual and does not bend the trend. `Q` is fixed for the round, as
    the rows are, and enters the normal equations and the cost the ladder
    compares the same way; the cost is restated with it before the first
    step. When no coefficient has data, or too few to fit the trend to
    (`TᵀDT` singular), the round keeps the second-difference rows alone.
  - *With the support rules.* A coefficient with no data at the round's start
    has `dᵢ = 0`, the full pull, and no say in the trend: the trend, the
    residual's smoothing and its neighbours place it. A coefficient that loses
    its support within the round is pinned until the next round as before;
    the pinned slot's row and column of `Q` drop out with it. A spline with
    fewer than two supported coefficients is held, as before.

  *Why these choices.* The weight must vanish on supported coefficients and
  still leave the trend to them. A trend profiled out of the penalty
  (`min over (a, b)` of the weighted rows, the trend read through the same
  weights as the pull) cannot do both: with a weight that falls off, only the
  weak coefficients weigh in the trend, it follows them, and the pull on them
  vanishes. On a saturated relaxed fisheye member of the measurements the
  profiled form with a weight falling as `t_κ/(1 + dᵢ/t_κ)²` left the map
  reaching 1068 px, short of its farthest observation at 1190 px, where the
  fitted form reaches 1640 px with the same weight. A pull of `κ·d_ref·d_ref/(d_ref
  + dᵢ)`, which falls by at most half across the coefficients, moved
  `kerry_park_ground_truth_v02`'s two dense lenses 1.6% and 1.4% in focal and
  0.4 and 0.8 px in their curve; the cubic fall-off moves them 0.02% and 0.07%
  and 0.00 and 0.04 px, within what the adjustment without the option moves
  them from their stored lenses (0.11% and 0.04%, 0.05 and 0.01 px), and on
  the tail fixture the end slope over 60 runs falls in 0.90 to 1.13 against
  0.002 to 3.16 without the option. `κ = 10⁻²` because `10⁻³` leaves end
  slopes from 0.004 to 2.38, and `10⁻¹` bends the dense lenses (focals 6.5%
  and 5.4% lower, and median residuals of 0.188 and 0.184 px against 0.153
  and 0.142)
  ([`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#the-trend-regularization)).

  *What the default costs.* The pull reads how much data a coefficient has,
  not whether those data are right. Where a thinly reached rim coefficient's
  few observations are exact, the trend moves it off them: on the kernel's
  noise-free planted-spline scenes, the recovered map lands 0.3 to 1.5 px off
  the planted one on the fisheye scenes and 1.1 to 11.8 px off on the pinhole
  ones, a co-released pinhole focal at 263.3 against 250, and a co-released
  pinhole principal point 0.12 px off the planted one. Real
  observations carry noise, and at 0.3 px of keypoint noise the two settings
  are close: on the planted pinhole scene the map's error, free of the
  focal–depth trade, is 0.15 to 0.39 px with the trend and 0.03 to 0.23 px
  without it over five draws, and on the pinhole far-field scene 0.97 to
  1.31 px against 0.66 to 1.10 px: the measured cost of the default. That
  error is free of the trade, which also absorbs most of the planted pinhole
  spline; read as the map's shape (the map less its best-fitting linear
  term), the trend recovers only part of the spline where the pinhole's
  focal is co-released: at 0.1 px of noise over eight draws the shape error
  is 1.26 to 2.39 px with the trend and 0.12 to 0.92 px without it, where a
  zero spline is 3.03 px off, and it is no smaller than at 0.3 px. On the
  fisheye scenes the trend is better on some draws and worse on others. Against that, it places the rims the observations
  reach thinly and noisily: the tail fixture, the `dino_dog_toy` releases,
  which converge, and the saturated relaxed fisheye solves, whose maps reach
  their observations
  ([`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#the-trend-regularization)).
  The tests that check exact recovery from noise-free data, and the
  placement rules of the second-difference penalty alone, run with the trend
  off and say so.

  **The reach.** An `SFMTOOL_FISHEYE` spline maps `θ = π` to a finite
  radius, its reach `f·(π + δ(π))`
  ([`../camera/sfmtool-fisheye-kernels.md`](../camera/sfmtool-fisheye-kernels.md#reach)),
  and no ray lands past it. A map that flattens toward its rim can fold its
  reach inside the image's observed area, and an observation past it has no
  ray to triangulate. Under the trend regularization a fisheye camera's map is
  asked to reach, by `θ = π`, its round's target

  ```
  target = min(1.05 · r_obs, r_corner)
  ```

  where `r_obs` is the largest distance from the camera's principal point, at
  the round's start, of any observation supplied for it (kept or not, since a
  map that falls short leaves out the observations past it), and `r_corner` that of
  the farthest image corner. The farthest observation rather than the corner,
  because a circular fisheye's corners are black and its image circle ends
  well inside them; the 5% margin keeps the farthest observation off the
  steep end of the inverse. The camera states no image circle, so the
  observations are the measure. A candidate spline (with the candidate focal)
  is admissible when its reach is at least the target, or at least the reach
  of the map the step starts from, so a map short of the target may still
  move as long as it does not retreat (`reach_target`, `reach_admissible`).
  A held spline is not checked again. A failure is handled as a fold is, by
  the held-distortion retry. `SFMTOOL_PINHOLE` has no reach short of the
  image: its monotone map is onto every radius.

  **Step guard.** A candidate spline is admissible when it is
  finite and keeps the model's monotonicity invariant `1 + δ'(d) > 0`
  everywhere on `[0, d_max]` and on the linear tail past it, where the single
  `1 + δ'(d_max) > 0` decides the whole half-line. The whole domain rather
  than the imaged field: monotonicity is the model's construction invariant
  (the bracket behind its inverse) and the accepted spline is persisted into
  the camera. Past the data the coefficients move as the penalty continues
  them, and a continuation of a falling slope can fold; the guard holds such
  a step, so the spline stops short of the continuation rather than folding.
  What the damping ladder does with a candidate that fails the guard is the
  next item.
- **The principal-point release.** `opt_pp` releases each camera's principal
  point, on every model that has one, which is all but `EQUIRECTANGULAR`
  (`principal_point_is_releasable`): that one is always the full panorama of its
  image size, so its camera is held. Every other model projects as `u = fx·x_d +
  cx`, `v = fy·y_d + cy` with a distorted coordinate `(x_d, y_d)` read off the
  ray alone, so `∂(u, v)/∂(cx, cy)` is the identity, exact at every incidence
  angle and for a direction as for a finite point. It is not a scale, so it
  needs no focal release beside it, and on a two-focal model, whose focal cannot
  be released, it is released all the same. The camera's lens block carries `cx`
  and `cy` after its spline slots (`[f, k1, c₀..c_{N−1}, cx, cy]`), so the
  focal, `k1` and spline slots keep their places; unreleased, the two slots are
  pinned like an unreleased focal. The `k1` step guard's imaged field is
  measured about the principal point the round starts from.

  *The near-degeneracy.* A principal-point shift and a small rotation of every
  image of the camera move the image almost alike: in a pinhole camera a shift
  of `δ` pixels in `cx` and a rotation of `δ/f` about the camera's y axis differ
  only by a term of order `δ·x²/f²` at image coordinate `x`, plus whatever the
  distortion adds, since the distortion centre moves with the principal point
  and not with the rotation. So the principal point is determined by the
  field's width and by the distortion: well on a wide field or a strongly
  distorted lens, barely on a narrow undistorted one. The release has no prior.
  It is one pair of numbers fitted from every image of the camera, the
  Marquardt damping `λ·diag(JᵀJ)` keeps a step along a weak direction short,
  and the step guard below keeps it on the sensor. On a 60° field a principal
  point planted 2% of the width off centre is recovered to within 0.05 px from
  noise-free observations; on a 5° field the solve converges with the principal
  point on the image and a residual no higher than with it held, and recovers
  nothing in particular, which the data cannot support. The kernel reports no
  conditioning for it; the reconstruction-level adjustment reports how far it
  moved.
- **Step guards and the held-distortion retry.** Inside the damping ladder
  each camera's candidate lens is checked. A focal that is not finite and
  above `1e-6`, a principal point that is not finite or lies off the image
  (`cx` outside `[0, width]` or `cy` outside `[0, height]`; no physical lens
  has its optical axis off the sensor, and a solve heading there is following
  a degenerate direction rather than the data), or a `k1` or spline
  coefficient that is not finite, rejects the whole step, which is
  re-damped. A finite `k1` that folds the imaged field (it
  fails `k1_step_admissible`) or a finite spline that breaks monotonicity does
  not: the same rung solves the step again at the same `λ` with that camera's
  distortion slots (the `k1` slot, or every spline slot) pinned in the reduced
  system, with the identity row and column and zero gradient entry the support
  pinning uses. Pinning a slot after the Schur elimination is the same as
  removing that variable from the damped system, so the back-substituted
  points are the exact solution with the distortion held, and the focal, the
  principal point, the poses, the points and every other camera's lens still
  move. The held
  candidate is checked again: a held spline is the current, admissible one,
  but a held `k1` is re-checked because `k1_step_admissible` reads the
  candidate focal, and its failure rejects the whole step; a camera whose
  distortion the held step makes inadmissible joins the held set and the step
  is solved again, which ends within `n_cam` solves since the set only grows.
  A held step is accepted or rejected on the cost like any other, and the next
  rung, or the next iteration, tries the full step first again. The reduced
  system is copied before its factorization for this, in every rung of a
  solve that releases a distortion. The `λ > 10¹²` cap ends the ladder after
  every kind of rejection.

  Why: rejecting the whole joint step because the distortion part crosses
  the guard raises `λ` for every slot under Marquardt scaling, so the poses'
  and points' steps shrink with the distortion's, and two such steps end the
  round by the tiny-step test with the poses and points unsettled. The held
  step is not the constrained optimum along the guard. It moves everything
  except the distortion, and it needs no constrained solver. Its limit: when
  the full step crosses the guard because it overshoots rather than because
  the optimum lies past the limit, the held step is accepted at the same `λ`,
  `λ` falls, and a damped full step that would have moved the distortion
  part of the way is not tried, so the distortion can stay where it was for
  the round (measured in
  [`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#a-weakly-supported-spline-tail);
  a damped distortion step in its place is an
  [open question](#open-questions)).
- **Staged releases.** Callers open the shared parameters in stages:
  fixed → `opt_f` → `opt_f` plus a distortion release, so a distortion
  parameter opens only on a focal that has already settled — `opt_f + opt_k1`
  for the `k1` release, `opt_f + opt_bspline` for the spline. The spline
  **must** be co-released with the focal, even where an earlier stage froze
  `f`: under the center-anchored gauge the spline pins `δ(0) = δ'(0) = 0` and
  so cannot express a central-scale correction at all — that is what `f` is
  for — so a spline released against a frozen focal could only bend the
  periphery around a scale it has no way to fix. A caller honoring an earlier
  focal decision therefore guards the released *map* rather than the raw `f`
  (the equivalent equidistant focal of the composite map), refitting with `f`
  frozen only when that guard trips.
  The reconstruction-level adjustment
  ([`../reconstruction/bundle-adjust.md`](../reconstruction/bundle-adjust.md))
  exposes this pair per camera, as a `CameraRelease` of `focal` and
  `distortion` for each camera, which it passes as `BaCameras::releases` with
  every flag on, so each camera frees whichever of `k1` and the spline its model
  has, and refuses the distortion without the focal, shared or per image (a
  per-image focal moves the camera's focal to its images' mean). The same
  `CameraRelease` carries `principal_point` and the per-image releases, which
  stand apart from this staging. That is how the
  viewer's Bundle Adjust dialog, the MCP `bundle_adjust` tool and `sfm xform
  --bundle-adjust` on a spline camera reach it.
- **Jacobian.** The projection block `∂(u, v)/∂p_cam` — analytic from
  `CameraIntrinsics::ray_to_pixel_with_jacobian` for the perspective
  family (`SFMTOOL_PINHOLE` included, whose radial spline enters the
  family's own `x_d = x·g(r²)` form as `g(ρ) = 1 + δ(ρ)/ρ`),
  `SIMPLE_FISHEYE`, `SIMPLE_RADIAL_FISHEYE` (the chain
  through `θ_d = θ·(1 + k1·θ²)` is closed-form) and `SFMTOOL_FISHEYE`
  (the same chain at `θ_d = θ + δ(θ)`), a central difference of
  `ray_to_pixel` for the remaining polynomial fisheye models and
  equirectangular, which have no analytic form, with a step of `1e-6` of the
  camera-frame point's range (the projection is homogeneous of degree zero, so
  its derivative scales as one over the range and a step that scales with it
  is equally accurate at every world scale) — composed with
  `−[x_cam − x]ₓ` (rotation, with `x` the camera's pivot), `I₃`
  (translation), and `R` (point) blocks. The projection block is the one the
  pose refinements read (`project_with_jac` in `pose_refine.rs`, including the
  fallback); their rotation block is this one at `x = 0`. An observation
  whose point is behind the camera / outside the model domain contributes
  residual `(1e6, 0)` with a zero Jacobian row — penalized, never steering. The
  shared-parameter columns are analytic too: `(u − cx)/f` for the focal, the
  identity for the principal point, `f·θ³·(ûx, ûy)` for `k1`, and
  `∂(u, v)/∂cᵢ = f·Bᵢ(d)·(ûx, ûy)` for spline coefficient `i` over the
  model's radial coordinate `d` (`θ` for `SFMTOOL_FISHEYE`, `ρ = ρ_xy/rz`
  for `SFMTOOL_PINHOLE`), all with `d` and `û` read from the ray in the
  optical frame, so all are exact over the whole field, the fisheye's
  periphery past 90° included; on the spline's linear tail past `d_max` the
  correction continues along its end tangent, so the column is the exact
  `f·(Bᵢ(d_max) + B'ᵢ(d_max)·(d − d_max))·(ûx, ûy)`, both terms read from the
  one clamped basis evaluation. A direction (point at infinity) takes every one of these
  columns unchanged — it projects through the very same map, at `R·d`
  instead of `R·X + t`. Cubic local support means at most four spline
  columns are non-zero at one observation, so the per-observation camera
  block stays fixed-width (`[f, k1, 4 active coefficients, (cx, cy,) 6 pose]`)
  however long the spline is; the observation's own knot span decides
  which coefficient slots those four columns scatter into, and an active
  basis function from the gauge-anchored pair has no coefficient and no
  column.
- **Robust weighting.** Second-order (Triggs-style) scaling, exactly
  scipy's `scale_for_robust_loss_function`: per residual component with
  `z = (r/s)²`, the Jacobian row scales by `√(ρ' + 2ρ''z)` — for soft-L1
  `(1 + z)^(−¾)` — and the residual by `ρ'/√(ρ' + 2ρ''z) = (1 + z)^(+¼)`,
  so `Jᵀr` is the true robust gradient while `JᵀJ` carries the corrected
  curvature. The true robust cost (not the surrogate) decides step
  acceptance. First-order IRLS is not used: its curvature model is
  shallower, and on the seoul bull images it stopped a released focal short,
  at its starting value, where the second-order scaling moves it the 20% to
  the reference focal.
- **Schur complement.** Points are eliminated: per-point 3×3 blocks are
  inverted directly and the reduced camera system (one lens block
  `[f_j?, k1_j?, c_j,0..c_j,N_j−1?, cx_j?, cy_j?]` per camera, then `6·n_im`,
  dense) is
  solved by a blocked Cholesky factorization, with LU where that fails (see
  "Factorization" below); point updates back-substitute. Unreleased lens slots (and a
  released spline's coefficient slots that lost their support within the
  round, every coefficient slot of a released spline with fewer than two
  supported coefficients, and every slot of a camera no kept observation
  reaches) are
  pinned to an identity row/column with a zero gradient entry, which is what
  keeps that system regular.
  Rejected steps re-damp and re-solve from the same linearization (no
  re-evaluation), with Marquardt scaling `λ·diag(JᵀJ)` for the
  `x_scale="jac"` parameter-scale invariance of the scipy original. Since
  `λ` enters each `V_p⁻¹`, every rung forms the reduced system and factors it
  again.
- **The damping's floor.** The diagonal that `λ` scales is `diag(JᵀJ)` with
  each entry held at or above a floor, so that a parameter the residuals barely
  read still gets a pivot. The entry of a parameter that is a length is in px²
  per squared scene unit, and the scene's unit is arbitrary, so its floor is
  stated by the scene: `10⁻¹²` of the trace of the block of like parameters it
  is in, the three coordinates of one position or the three translation slots
  of one image (`length_floor` in
  [damping.rs](../../../crates/sfmtool-core/src/geometry/damping.rs)). The
  trace scales as the entries do, so a scene stated in another unit takes the
  same steps. A fixed floor there acts at a distance that depends on the unit:
  a position whose rays fit best at infinity runs away, its entries fall as
  one over the square of its distance, and from where they reach the floor
  the same solve goes differently in metres and in millimetres. The other entries
  carry no scene length, namely those of a rotation, of a lens, of an image's
  adjustment and of a direction's two tangent slots, and their floor is the
  fixed `10⁻¹²`. An inverse depth's entry is in px² times a squared scene unit.
  Its column is `J·(R·a + t) = J·R·(a − C)` for a camera at `C`, where the
  direction's two are `J·R` times a unit vector, so its entry is about theirs
  times the squared distance of the camera from the anchor `a`, and its floor
  is `10⁻¹²` of the sum of the point's two direction entries times `L²`. `L` is
  one length for the whole solve: the root mean square distance of the camera
  centres from their mean (`centre_spread_sq`), over every image with an
  observation in the solve, one whose translation is pinned included, at the
  poses the solve starts from. A length of the point's own, the distance of its
  cameras from its anchor, would not do: a point one image observes has its
  anchor on that image's centre, its entry and its gradient are rounding alone,
  and with nothing but its own size to damp it by, its step is of any length at
  every `λ`, and every rung of the ladder is rejected. Where the centres differ
  by no more than the rounding of a centre computed from its pose and turned
  about through the steps of a solve, as one camera's does, `L` is zero: no
  depth can be read, and every `ρ` of the solve keeps its value, its column
  dropped as at the bound `ρ = 0`. A block of lengths that is all zeros has a
  zero gradient too; it takes `λ` as its pivot, which gives a zero step. The
  pose refinements ([image-pose-refinement.md](image-pose-refinement.md),
  [`refine_absolute_pose`](absolute-pose.md#pose-refinement) and the refit of
  [resect-image.md](../../gui/edits/resect-image.md)) damp their one pose by
  the same rule (`damp_pose`) and solve it by Cholesky, which works through the
  slots in their order. LU's row pivoting would order the rotation's rows and
  the translation's by size, and so by the scene's unit, and the steps would
  differ in their last bits.
- **One triangle of the reduced system.** `S` is symmetric, so the Schur
  elimination (`eliminate_points`) writes only its lower triangle, the
  diagonal included, and leaves the strict upper triangle holding the damped
  `JᵀJ` it started from, which nothing reads. Each point's term is
  `W_p V_p⁻¹ W_pᵀ`, where `W_p` is all the point's rows: every row of each
  observation's camera block and each reference row a ranged point's
  observation carries, each with its reduced-system slot. Entry `(i, j)` of
  that term is `w_i · V_p⁻¹ w_j`, and the rows `j` that share a column `c`
  sum first, so a point forms `y_c = V_p⁻¹ Σ_j w_j` once for each column it
  reaches and subtracts `w_i · y_c` from every entry `(i, c)` with `i ≥ c`.
  That is one product per row and column the point reaches, rather than a
  block per pair of the point's observations, and it treats the reference
  rows as any other row.
- **Factorization.** After the damping and the pins `S` is symmetric
  positive definite, and `solve_reduced` factors its lower triangle as
  `L Lᵀ` by a right-looking Cholesky factorization in 64-wide tiles
  (`CHOLESKY_TILE`, `cholesky_in_place`), then solves the two triangular
  systems. For each panel the diagonal tile is factored serially, the rows
  below it are solved against that factor in parallel, and the trailing
  matrix takes `A₂₂ −= L₂₁ L₂₁ᵀ` on and below its diagonal in parallel, one
  tile column per task, each a matrix product of fixed shape (nalgebra's
  `gemm`, which runs `matrixmultiply`'s kernel). Where the factorization
  meets a diagonal that is not positive, or a factor or a solution that is
  not finite, the solve mirrors the lower triangle into the upper and runs
  LU on the whole of `S`; `None` from LU, a singular `S`, rejects the rung.
  The fallback is there because the damping adds to an entry no more than `λ`
  times its size or its floor, and `λ` falls to `10⁻¹²`, so a system the
  damping leaves nearly singular can lose
  definiteness to rounding, where LU with pivoting still gives a step for
  the ladder to judge. The Cholesky factorization takes half of LU's
  arithmetic, and its tiles run in parallel where nalgebra's LU is serial.
- **Parallel and deterministic.** The linearization, the normal equations,
  the Schur elimination, the factorization, the back-substitution and the
  cost run on the rayon pool, and each gives the same result whatever the
  thread count: every entry is computed by one task, in an order the
  system's layout fixes, so a solve's output is the same on one thread as on
  thirty-two, and the same from run to run. The linearization and the
  back-substitution are maps, one observation's blocks or one point's step
  each, collected in index order. The cost computes each observation's term
  in parallel and sums the terms in one pass in observation order: a sum of
  per-thread partial sums would change with the thread count, and the cost
  decides whether a rung's step is accepted. The normal equations and the
  elimination split the reduced system by columns, since it is column-major:
  each compact image is one task and owns its 6, 9 or 14 columns and their
  gradient entries, and one more task owns the lens head. An observation's
  columns lie in its camera's lens block, its own image's block and, for a
  ranged point, its reference images' pose columns, so an image's task
  visits, in increasing order, only the observations (for the normal
  equations) or the points (for the elimination) that reach its columns,
  and the lens task visits all of them. The normal equations add each
  observation's products in the order a single loop over the observations
  does, so they are that loop's to the bit; each point's `V_p` and gradient
  are a map over the points, summed over the point's observations in order.
  The factorization's tiles are fixed by the system's width alone, and each
  entry of a tile is written by one task. The inversion of the point blocks,
  the pins and the triangular solves after the factorization are serial and
  take a few milliseconds.

  Two things are not fixed by the code: the matrix product kernel picks its
  instructions (with or without fused multiply-add) from the CPU at run time,
  so two machines with different instruction sets can round the
  factorization differently; and the result is not the one a full-matrix
  assembly factored by LU gives, though the two differ only by rounding: on
  the test data and a 333-image reconstruction, by at most `1.5·10⁻¹¹` of
  the camera centres' extent in a point after a whole adjustment. The comparison and the
  timings are in
  [bundle-adjustment-measurements.md](bundle-adjustment-measurements.md#cholesky-factorization-and-one-triangle-assembly).
- **Termination.** `max_iters` accepted-step budget per round. Each accepted
  step is a **full** step or a **held** step (one retried with a distortion
  held), and the round ends in one of four ways:
  - *Converged*: two accepted full steps in a row each improve the cost by
    less than `1e-8` relative (a single small improvement is also how a long
    run of small steps across a nearly flat stretch of the cost begins, and a
    focal release can move the focal 20% across one). An accepted held step
    ends the run.
  - *Settled at the guard*: two accepted held steps in a row each improve the
    cost by less than `1e-8` relative; an accepted full step ends the run. The
    poses and points have settled with the distortion held, so the round
    stops, but the full step at that damping is one the guard forbids. The
    round does not try a larger damping, where a shorter full step can pass
    the guard and lower the cost, and it does not count as converged.
  - *No downhill step*: the ladder ends without one, either on two rejected
    full steps in a row that each raise the cost by less than `1e-8` relative
    or past the cap, `λ = 10¹²`. A rejected held step ends the run of full
    steps: once the poses and points have settled for the held distortion, a
    held step leaves the cost level at any damping, while a few rungs higher
    the full step can be short enough to pass the guard and lower the cost. A
    step refused before its cost is computed leaves the run as it is. The
    round ends settled at the guard if any rung of that ladder made a held
    retry, and converged otherwise. The rungs, each four times the damping of
    the last, are not counted: an accepted step halves `λ`, so a long run of
    them takes it far below the damping at which a later step holds, and a
    ladder cut off on its way back up would report an end that a solve started
    again from there steps away from.
  - *Iteration budget*: `max_iters` accepted steps, or a cancellation; not
    converged.

  A round that ends settled at the guard says so on `progress`:
  `the round settled with a distortion held at its step guard: camera 0
  (spline end slope 0.013)`, naming each camera the latest retry held, with
  its end slope `1 + δ'(d_max)` for a spline and its value for a `k1`
  (`camera 1 (k1 -0.1234)`). Each round's ending is
  `RoundReport::end` in `BundleAdjustment::rounds`, one `RoundReport` per
  round that ran its solve, so a caller tells a round that settled at the
  guard from one that ran out of iterations. Only the final round's ending reaches
  `FreePointDecision::converged`, which is true for *converged* alone.

### The point a camera turns about

`δθ` turns a camera about its pivot: a point `x` of the camera's own frame that
the turn leaves in place, so a camera-frame point `p` moves to
`exp(δθ)·(p − x) + x + δt`. A pivot changes no residual and no optimum. The
same motion about `x'` in place of `x` has `δθ × (x' − x)` added to its `δt`, a
linear change of the parameters, so to first order an undamped step is the same
about any pivot. What it decides is what the damping holds back, since the
damping is in proportion to the diagonal, which is that of these parameters.
Two pivots serve badly:

- **The world's origin** (`x = t`, a step that holds `t`). At a distance `D`
  from the origin a turn moves the camera by `D` times its angle, the rotation's
  diagonal entries grow as `D²`, and the damping holds back the turn of the
  camera about its own centre, which changes the residuals no more than it does
  anywhere else. The solve then ends short of its optimum, often reporting that
  it converged.
- **The camera's own centre** (`x = 0`). A turn and a sideways move of the
  camera shift the pixels of points at one depth almost alike, so each has a
  large diagonal entry while the combination of the two that carries the camera
  around the points changes little. The damping holds that combination back, and
  a solve from a rough start needs more iterations.

So the kernel turns every camera about one world point `m`, the **scene's
middle** (`scene_middle`), whose place in camera `i`'s frame is
`x_i = R_i·m + t_i`:

```
m = Σ X_p / ‖R_i·X_p + t_i‖²  /  Σ 1 / ‖R_i·X_p + t_i‖²,   over the kept observations (i, p) of finite points
```

The sums are taken relative to the first camera's centre, so `m` moves with the
scene, to the rounding of the coordinates, and a scene moved a long way gives
the same cameras relative to its points; and `m` is stated in the scene's own
unit. It is fixed for one run of the kernel, at the poses and points the run
starts from. The weight is that of the observation's translation entries, up to
the focal. A point far beyond the scene, at a distance `r`, adds `r/r²`, so it
does not move `m`. A point next to a camera, a wrong one included, can take the
mean over, which puts `m` beside that camera, still within the scene. Where no
kept observation is of a finite point, `m` is the mean of the camera centres.

An image with no translation column has the pivot `x = 0`: turning it about any
other point with `δt` pinned would move its centre, which nothing reads
([points at infinity](#residuals-and-derivatives)).

One pivot serves the whole scene rather than one per camera at the middle of
what that camera sees. With the latter, cameras started far off turn about
different points, and measured from rough starts more images end stuck. A camera
whose distance from `m` is large against the depth of what it sees is held back
as the origin holds back a scene at that distance: at a hundred times the depth
that costs iterations, and at ten thousand times the solve ends short.
[The measurements](bundle-adjustment-measurements.md#the-point-a-camera-turns-about)
compare the pivots.

## Several cameras

Everything above is stated for one camera, and a solve over several is the same
solve with the lens parameters kept per camera. `BaCameras` carries the camera
list and, per image, the index of the camera that took it.

### The reduced camera system

The reduced system has one lens block per camera, then the poses:

```
[ f₀?, k1₀?, c₀,₀..c₀,N₀−1?, cx₀?, cy₀? | f₁?, k1₁?, c₁,₀..c₁,N₁−1?, cx₁?, cy₁? | … | 6·n_im ]
```

Camera `j`'s block has a focal slot, a `k1` slot, `N_j` spline slots and the
principal point's two slots, where `N_j` is the length of its spline when its
spline is released and `0` otherwise. The principal point comes after the
spline so that the focal, `k1` and first spline slot keep fixed offsets
(`F_SLOT`, `K1_SLOT`, `BSPLINE_SLOT0`) within the block. The system's width is
`Σ_j (4 + N_j) + 6·n_im`. An observation of image `i`
writes its lens columns into the block of camera `image_camera[i]` and into no
other camera's block, so two cameras' lens parameters couple only through the
poses and points they both observe. A few cameras add a few slots beside the
`6·n_im` pose slots, so the dense solve costs what it does with one. The
system is formed and factored as one dense matrix at every width, which grows
as the square of the image count in memory and as the cube in time;
[../../drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md)
proposes how the solve gets faster at a few hundred images and reaches about
10,000, with an iterative solve of this system among the changes.

The per-observation camera block keeps a fixed width, one of eight, each a
compile-time instantiation of the solve: `2 + 6` columns when no camera
releases a spline or a principal point, `2 + 4 + 6` when some camera releases a
spline, each of those with the principal point's two columns before the pose
(`4 + 6`, `4 + 4 + 6`) when some camera releases its principal point, each
of those two with the image's three adjustment columns after the pose
(`4 + 6 + 3`, `4 + 4 + 6 + 3`) when some camera releases a per-image parameter
(see "The per-image release"), where each image's block in the reduced system
is nine wide rather than six, and each of those two with the image's five
correction columns after its adjustment columns (`4 + 6 + 8`, `4 + 4 + 6 + 8`)
when some camera releases a radial correction or rolling-shutter rates per
image (see "The per-image corrections"), where each image's block is fourteen
wide. In
the spline instantiations a spline column that carries no coefficient (one of
the gauge-anchored pair, or any spline column of a camera whose spline is not
released) points at the observing camera's own `k1` slot and is exactly zero,
so it adds exact zeros there whether or not that slot is released. In the
principal-point instantiations a camera whose principal point is not released
has zero columns there, pointing at its own pinned `cx`, `cy` slots.

The principal point's columns are in the block only when a principal point is
released, rather than always, because the Schur elimination's cost grows with
the square of the block's width over every pair of observations of every
point: carrying them in every solve makes the kernel's own tests about 40%
slower, solves that release no principal point included. A solve that releases
none computes exactly what it would if the lens blocks had no `cx`, `cy` slots
at all: those slots are pinned identity rows that no observation reaches, and
they change no other entry of the reduced system or of its solution.

Every rule the single block follows applies to each block separately:

- **Release gates, per camera.** `opt_f`, `opt_k1`, `opt_bspline` and
  `opt_pp` are requests to every camera, narrowed per camera by
  `BaCameras::releases` where it is given. A camera whose model the release is not exact for keeps that
  parameter fixed, so a `SIMPLE_PINHOLE` and an `OPENCV_FISHEYE` in one solve
  under `opt_f` release the pinhole's focal and hold the fisheye's, and a camera
  whose entry releases nothing is held whatever the flags say.
- **Pinning.** A slot that is not released is pinned with an identity row and
  column and a zero gradient entry, and so is every slot of a camera none of
  whose images has a kept observation in the round. Such a camera is not
  stepped, and comes back exactly as it went in.
- **Step guards.** A candidate step is rejected, and re-damped, when any
  camera's candidate focal is not finite and above `1e-6`, its principal point
  is not finite or lies off its own image, its distortion step is not finite,
  or an image's focal or adjusted principal point fails the per-image guards
  ("The per-image release"). A camera whose `k1` folds inside its own imaged field
  (the largest pixel radius of its own kept observations about its own
  principal point), or whose spline breaks monotonicity on its own domain, has
  its distortion held for a retry of the step, and only that camera's: the
  other cameras' distortions move in the held step.
- **Staged releases** are the caller's, as with one camera.

### What reads the camera, per observation

Everything that reads a camera reads the intrinsics of the observation's image:
the camera `cameras[image_camera[obs_img[k]]]` with the image's adjustment
applied, which is the camera itself for an image with none. That is the
projection, its Jacobian and the lens columns; the round's in-front measure; and
`pixel_to_ray` in the re-estimation of set-aside points between solves. The in-front floor is the
scene's, not a camera's, so it reads no camera.

Under `FreePointPolicy::cross` the storage decision reads each camera twice
more. The noise level pools every camera's residuals and gates each camera's
against its own robust spread, as the stored measure does, each residual read
through its image's intrinsics and gated with its camera's, and each ray's noise
weight is the projection derivative of its own image's intrinsics, so a track
seen through two lenses weights each sighting by the pixels per radian of the
lens that took it. The noise level's floor is the cameras' keypoint resolution.

### Held image adjustments

`BaCameras::image_adjustments` gives each image an intrinsic adjustment of its
camera, a focal scale `s_i` and a principal-point offset `a_i` in the short-side
unit `m = min(width, height)`, so that image `i` reads its camera at
`f_i = f·(1 + s_i)` (both focals on a two-focal model) and
`(cx_i, cy_i) = (cx, cy) + a_i·m`
([`IntrinsicAdjustment`](../../../crates/sfmtool-core/src/camera/intrinsics.rs)).
On an `SFMTOOL_PINHOLE` camera an image may also carry a radial correction
`e_i`, read as the spline `c + K·e_i`, and rolling-shutter rates `ω_i`, read on
the camera's entry of `BaCameras::rolling_shutter_scanlines`
([sfmtool-pinhole-kernels.md § Per-image
corrections](../camera/sfmtool-pinhole-kernels.md#per-image-corrections)).
Unless a camera releases them per image ("The per-image release" and "The
per-image corrections", below), the solve holds them: they are inputs, read
wherever a camera is read (above). The released parameters are still the
camera's shared ones, with each image's adjustment applied on top of them, so a
camera's lens block is unchanged and its columns from an adjusted image are:

```
∂(u, v)/∂f       = (1 + s_i)·(x_d, y_d) = (u − cx_i, v − cy_i) / f
∂(u, v)/∂k1      = f_i·θ³·û
∂(u, v)/∂cⱼ      = f_i·(Bⱼ(d) + B'ⱼ(d)·(d − d_max)₊)·û
∂(u, v)/∂(cx,cy) = I
```

the unadjusted columns with the image's focal in place of `f` and the focal
column read about the image's principal point. The focal column keeps `f` in
its denominator because the parameter is the shared focal, which the image's
focal is `1 + s_i` times.

A held radial correction changes no column: the image's spline `c + K·e_i`
moves one for one with the shared `c`, so `∂(u, v)/∂cⱼ` is the basis column
above. Held rolling-shutter rates add the step `(x_r, y_r) = (x_d, y_d) + t·ṗ`
after the radial map, with the readout position `t` and the velocity `ṗ` of
[sfmtool-pinhole-kernels.md § The rolling-shutter
step](../camera/sfmtool-pinhole-kernels.md#the-rolling-shutter-step). The pose
and point columns come from the ray Jacobian, which differentiates the whole
map. `t` is read in pixels, so it is proportional to the image's focal
(`∂t/∂f_i = t/f_i`), and with `F = f_i·diag(1, −1)` the pixel step of the
`.sfmr` frame and `∇t = ∂t/∂(x_d, y_d)`:

```
∂(u, v)/∂f       = (u − cx_i, v − cy_i)/f + (1 + s_i)·diag(1, −1)·t·ṗ
∂(u, v)/∂cⱼ      = F·(I + ṗ·∇tᵀ)·(Bⱼ(d) + B'ⱼ(d)·(d − d_max)₊)·û
∂(u, v)/∂(cx,cy) = I
```

and the per-image log focal scale's column gains `F·t·ṗ` the same way (below).
Without rates each added term is zero and the columns are the ones above. The
spline step guard checks each image's spline `c + K·e_i` under its held
correction as well as the shared one. The `k1` step guard's imaged field reads each
observation's pixel radius about its image's principal point divided by
`1 + s_i`, since the image's map folds at `1 + s_i` times the shared map's
radius. Where the camera releases its principal point, the step guard checks
each image's adjusted principal point as well as the shared one.

An image with an adjustment is linearised through an entry of its own, after
the cameras', whose camera is the adjusted one and whose lens slots are its
camera's, and the robust cost the damping ladder compares reads the same
entries. Those entries are built per image per evaluation, never per
observation. `image_adjustments` of `None`, or of all-zero adjustments, adds no
entry and reads every camera as it is, so the solve is the one without
adjustments bit for bit. A length other than `n_img` is a caller error,
refused with the other shape checks.

### The per-image release

`opt_image_f` and `opt_image_pp` release each image's intrinsic adjustment:
its focal scale `s_i` on the models `opt_f` admits (`focal_is_releasable`), and
its principal-point offset `a_i` on the models `opt_pp` admits, narrowed per
camera by
`CameraRelease::image_focal` and `CameraRelease::image_principal_point`. They
are for a lens whose focal and principal point move a little from one
photograph to the next: a phone camera's autofocus changes its focal with the
focus distance, and its optical image stabilisation shifts the lens sideways,
which moves the principal point
([`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#per-image-intrinsic-adjustments)).
The distortion stays the camera's, being the part the images share and the part
that needs observations from many images to reach the edge of the field.

**Per-image values only.** A camera that releases a per-image parameter holds
its shared value of the same kind for the solve: `image_focal` holds the shared
focal and `image_principal_point` the shared principal point, whatever `opt_f`,
`opt_pp` and the camera's `focal` and `principal_point` say. The data depend on
a shared value and an image's adjustment only through their sum, so releasing
both would leave a direction no observation sees. Holding the shared value
removes it; the prior below acts only on each image's deviation from the mean
of the camera's images, so the data alone decide that mean; and after every
round the camera takes the mean (below), which is how the shared value moves.
Asking for the shared and the per-image release of one parameter is therefore
the per-image release alone, bit for bit. A per-image focal stands for the focal
a spline release needs: the images' mean scale is the central scale the spline
cannot express.

**The log focal scale.** The focal is solved, held and re-centred in log space:
the parameter is `t_i = ln(1 + s_i)`, so the image's focal is `f·exp(t_i)`. A
focal scale is multiplicative, and in `t` a focal `k` times the camera's and
one `1/k` times it lie the same distance from it, `±ln k`, where in `s` they
lie `k − 1` and `1 − 1/k` away; the prior, the mean it centres on, the
re-centring and the widths below all read `t`, so they treat the two alike.
Storage is unchanged: the file, `IntrinsicAdjustment::focal`, the kernel's
`image_adjustments` in and out and every accessor hold `s`, with
`f_i = f·(1 + s_i)`. The kernel converts where it reads and writes the
parameter, `t = ln(1 + s)` (`s.ln_1p()`) in and `s = exp(t) − 1`
(`t.exp_m1()`) out. For small scales `t ≈ s − s²/2`, so `t` reads as a fraction
of the focal as `s` does and a width keeps its meaning to first order,
`σ_t ≈ σ_s`; the mean of `t` and the arithmetic mean of `s` differ by about
`var(s)/2`, which for the 1% spread of a phone's autofocus is `5·10⁻⁵`.

**The columns.** Each image's block of the reduced system grows to
`[δθ×3, δt×3, t_i, a_x, a_y]`, nine wide, in a solve where some camera releases a
per-image parameter, and stays six wide otherwise; an image's slots its camera
does not release are pinned. The per-observation camera block carries the same
three columns after the pose in two more instantiations, `BASE_IMG_CAM_COLS`
and `BSPLINE_IMG_CAM_COLS`, which also carry the shared principal point's two
columns, so the widths stay one instantiation each and number six. At the
image's adjusted camera:

```
∂(u, v)/∂t_i   = (u − cx_i, v − cy_i)     (= f·exp(t_i)·(x_d, y_d))
∂(u, v)/∂a_x,i = (m, 0)
∂(u, v)/∂a_y,i = (0, m)
```

exact on every model the release admits, as the shared focal's and principal
point's are: the model projects `u = f_i·x_d + cx_i` with `x_d` independent of
the focal, and `∂f_i/∂t_i = f_i`, so the focal column is the pixel's offset from
the image's own principal point. Under held rolling-shutter rates the focal
column is `(u − cx_i, v − cy_i) + F·t·ṗ` ("Held image adjustments", above). An image of a camera that releases a
per-image parameter is read through a lens entry of its own whatever its
adjustment, since the adjustment moves within a round.

**The prior.** Each camera `c` holds its images' deviations from their mean with
a Gaussian prior of widths `σ_t,c` (the log focal scale's, read as a fraction)
and `σ_pp,c` (the principal point's, in the short-side unit, the same on both
axes):

```
σ_n² · Σ_i ( ‖a_i − ā‖² / σ_pp,c²  +  (t_i − t̄)² / σ_t,c² )
```

over the camera's images the round solves (its posed images with a kept
observation), with `ā` and `t̄` their means. `σ_n` is the reprojection noise
level at the state the round starts from, over its kept observations, measured
as the storage decision measures it (`round_noise`), or the round's loss scale
where it measures nothing; it is fixed for the round, so the cost the damping
ladder compares is one function per round, as the spline penalty's `f_ref` is.
The prior is in the data's units, `Σ r²` in pixels, and the offsets and their
width share a unit, so `m` cancels. A camera with one image in the round has no
deviation to hold, and that image is solved by its data alone.

The prior couples the images of a camera. With `w = σ_n²/σ²` and `n` images it
adds `w·(I − 𝟏𝟏ᵀ/n)` to the camera's per-image slots of one parameter and
`w·(x_i − x̄)` to each image's gradient entry, after the data and before the
damping, and its value to the cost the ladder compares. It is added exactly,
into the dense reduced system: that system is already dense and factored
whole, so the `n²` entries per camera and parameter add no structure the solve
must respect and cost nothing beside the `(9·n_im)²` it holds, and the prior
reads no point, so the Schur elimination is unchanged. A camera-level mean as a
slot of its own, with each image's prior centred on it, reaches the same
minimum once that slot is eliminated, but adds slots, a mean to pin for a camera
of one image, and a sparse block the dense factorization cannot use.

**Deriving the widths.** The widths are derived for each camera from the solve,
an empirical Bayes estimate, because the right width differs between cameras (a
stabilised phone lens moves its principal point by a percent of the image, a
fixed lens by nothing) and a width read off a clean reconstruction holds an
ordinary one too tightly:

1. *A loose first round.* The first round runs every prior at
   `ImagePriorOptions::loose`, wide enough that a deviation the data support is
   pulled very little; its job is to stop a runaway, an image with few
   observations whose principal point would otherwise follow the rotation it is
   nearly degenerate with. How far a runaway can go is the bounds' to limit
   ("The bounds on the per-image adjustments", below).
2. *Each image's variance.* After a round, each image's data-only block `H_i` of
   the reduced system is read at the round's last linearisation: its pose and
   adjustment slots, the points eliminated undamped, before the prior and the
   damping (a ranged point's reference columns, a share of another image's
   observation, are left out). Inverting the whole block over the slots that
   move counts the adjustment's coupling with the same image's pose against it,
   which is the near-degeneracy the prior exists for. `V_i = σ_e²·[H_i⁻¹]_aa` is
   then the adjustment's covariance with every other image and the shared
   camera held, where `σ_e` is the noise level of the round's solved residuals,
   read at the state the round ended at: the level it started from still holds
   the start's error, which in a first round from an unadjusted camera can be
   ten times the noise. An image whose block is not positive definite gives no
   sample, and one that ended the round at a bound gives none of that parameter.
3. *Undoing the prior's pull.* The solved deviation `d_i = a_i − ā` was pulled
   toward the mean by the round's prior, whose curvature on the image's own
   block is `W = σ_n²·P⁻¹` (`P = diag(σ_t², σ_pp², σ_pp²)`, the round's widths).
   The deviation the data alone give is `d̂_i = (I + H_i⁻¹·W)·d_i`, every
   released parameter together, since one image's focal scale and principal
   point can be correlated. This is exact for the image's own block with every
   other image held; the prior's own diagonal there is `w·(1 − 1/n)` rather than
   `w`, a factor left out, which makes `d̂_i` slightly small for a camera of few
   images. Without the undoing, a width derived from pulled deviations and
   solved under again would shrink the next spread, running the width down to
   the floor wherever the images' variances are comparable to the spread.
4. *The spread.* `d̂_i` is the true deviation plus noise of variance `v_i`, so
   its variance is `τ² + v_i` for a spread `τ`. The camera's spread `s` solves
   `s² = max(0, m² − median_w v)` with `m = 1.4826·median_w |d̂ − c|`, every
   median weighted by `1/(s² + v_i)`, each sample's precision as a sample of the
   spread, and iterated from the round's width; `c` is each axis's weighted
   median of `d̂`. The principal point pools its two axes as two samples per
   image. Medians, so one wild image counts as one sample; the weight, so an
   image whose noise swamps the spread counts little while images whose noise is
   well under it count alike; the centre a median rather than the mean, so an
   image that moves the mean by its share, which moves every deviation alike,
   does not widen the spread. `1.4826` makes the median absolute deviation of a
   Gaussian its standard deviation. What remains errs high: `d̂_i` carries the
   other images' errors as well as its own, so its noise is larger than the
   conditional `v_i` the subtraction removes.
5. *The width.* The camera's next width is `s` clamped to
   `[ImagePriorOptions::floor, ImagePriorOptions::loose]`: the floor keeps a
   camera whose images do not vary from being pinned to its mean by a spread
   that rounds to nothing, and the loose width as a cap keeps a derived width
   from releasing more than the first round did. A parameter with fewer than
   two images giving a sample keeps the loose width and has no spread.

Every step reads the focal as the log focal scale `t_i`: the deviation is
`t_i − t̄`, the variance is that of `t_i`, since the solve's column is `t`'s, and
the spread, the floor and the loose width are of `t`. `ImagePriorOptions` keeps
its defaults, 0.1 loose and 0.001 floor, which read as the same fractions of the
focal they would of `s`.

The widths are derived before the second round, from the first, and the
second round runs under them: the round is where the cost is already fixed and
re-measured, so the final round runs under a width measured on the
observations the first kept. The previous width enters a derivation only
through the pull the undoing removes, so deriving again on the same
observations gives the same width up to the linearisation, rather than
ratcheting it down. The solve runs its round a second time under widths
derived from the first, so every derived prior is derived once; with `ImagePriorOptions::fixed` every round runs
under the fixed widths as given, without the floor or the cap, and nothing is
derived.

**Re-centring after every round.** After each round, every camera with a
per-image release takes the mean of the released adjustments over its images
the round solved, and every image of the camera keeps its difference from it:
`cx += mean(a_x)·m`, `cy += mean(a_y)·m` and `a_i −= mean(a)` for the principal
point; `f ← f·exp(t̄)` (every focal of a two-focal model) and `t_i −= t̄` for
the focal, with `t̄` the mean of the log focal scales, so that the mean of `t`
is zero to rounding. In `s` that is `f ← f·g` and `1 + s_i ← (1 + s_i)/g` with
`g` the geometric mean of `1 + s_i`, which differs from the arithmetic mean by
about `var(s)/2`. It is applied to every image of the camera in the solve's
arrays, the ones the round did not solve included, so every image's intrinsics
are unchanged by it, to rounding. The mean is over the images the round solved, the set the
prior's mean is over, because those are the images whose adjustments the data
fixed. It runs after every round rather than once at the end so that the shared
value is the images' mean at the start of every round: the spline penalty's
`f_ref`, the `k1` guard's imaged field and the shared principal point's guard
read the shared value, and each reads it as the camera's typical image only when
the adjustments are centred on it. The prior and the derivation measure about
the mean, so the re-centring changes neither.

**Step guards.** A candidate step is rejected and re-damped when an image's
log focal scale `t_i` is not finite, its focal `f·(1 + s_i)` with
`s_i = exp(t_i) − 1` is not finite and above `1e-6`
(`image_focal_step_admissible`), or its adjusted principal point is not finite
or leaves the image. `1 + s_i = exp(t_i)` is then positive by construction. The
principal point's test reads every image of a camera that releases its
principal point, shared or per image, whose adjustment is released or not zero;
an image at a zero held adjustment is the shared principal point, which its own
guard checks. How far an image's focal scale or principal-point offset moves
from the camera's is limited by its bound ("The bounds on the per-image
adjustments", below), which no candidate step crosses, rather than by a guard.

**The result.** `BundleAdjustment::image_adjustments` holds every image's
adjustment after the solve, and `image_priors` one `Option<ImagePrior>` per
camera: `widths`, the widths the final round ran under (`NaN` for a parameter
the camera does not release per image), `derived`, false under `fixed`, and
`spread`, the last derivation's spread before it was clamped (`NaN` for a
parameter not released per image or with fewer than two samples, and both `NaN`
when nothing was derived). The camera in `cameras` carries the re-centred shared
values.

**Parity.** A solve in which no camera releases a per-image parameter takes the
six-wide image blocks and the instantiations it took before the release existed,
reads all-zero adjustments as none, and computes the same output bit for bit:
the kernel's, the reconstruction-level adjustment's, growth's and rotation
initialisation's test scenes (377 solves) gave identical outputs before and
after the release was added.

### The per-image corrections

`opt_image_radial_bspline` and `opt_image_rolling_shutter` release each image's
radial correction `e_i = (e_i0, e_i1)` and its rolling-shutter rates
`ω_i = (ωx, ωy, ωz)`
([sfmtool-pinhole-kernels.md § Per-image
corrections](../camera/sfmtool-pinhole-kernels.md#per-image-corrections)),
narrowed per camera by `CameraRelease::image_radial_bspline` and
`CameraRelease::image_rolling_shutter`. They are for distortion that changes
with the focus distance and for the image distortion a camera's turning causes
while a rolling-shutter sensor reads the image out
([sfmtool-pinhole-kernels.md § Per-image
corrections](../camera/sfmtool-pinhole-kernels.md#per-image-corrections)).
Both exist on `SFMTOOL_PINHOLE` alone, the radial correction only where the
camera's spline domain end `bspline_rho_max` is positive and finite and its
spline is empty or has at least two coefficients; a camera of another model
holds them whatever the flags say, and the binding refuses the request.

The solve reads each camera's rates on one fixed scanlines setting, its entry
of `BaCameras::rolling_shutter_scanlines`, `Rows` or `Columns`. A camera that
releases its rates without one is a caller error, which the solve refuses
before it starts.
Choosing between rows and columns compares two solves, so it is the
reconstruction-level adjustment's, which releases both corrections from Rust
and from the Python `EditedReconstruction.bundle_adjust`
([../reconstruction/bundle-adjust.md § The rolling-shutter
scanlines](../reconstruction/bundle-adjust.md#the-rolling-shutter-scanlines)).
The viewer's Bundle Adjust dialog
([../../gui/edits/bundle-adjust.md § The
dialog](../../gui/edits/bundle-adjust.md#the-dialog)), the MCP
`bundle_adjust` tool
([../../gui/mcp-server.md](../../gui/mcp-server.md#resect_camera_image--bundle_adjust))
and `sfm xform --bundle-adjust`
([../../cli/reconstruction/xform/xform-command.md § Per-image
releases](../../cli/reconstruction/xform/xform-command.md#per-image-releases))
release both through that adjustment.

Neither correction holds a shared value of its kind, as the focal scale and the
principal-point offset do: the rates have no shared counterpart, and the camera's
spline `c` is released by `opt_bspline` on its own terms. The mean over the
camera's images is held instead ("The mean hold", below).

**The columns.** In a solve where some camera releases a correction, each
image's block of the reduced system grows to fourteen wide,
`[δθ×3, δt×3, t_i, a_x, a_y, e_0, e_1, ωx, ωy, ωz]`, and stays as it was
otherwise. The per-observation camera block carries the five columns after the
three adjustment columns in two more instantiations, `BASE_CORR_CAM_COLS` and
`BSPLINE_CORR_CAM_COLS`, so the widths stay one instantiation each and number
eight; an image's slots its camera does not release are pinned. The reduced
system is dense and factored whole, so at 85 images its width goes from 765 to
1190, about 3.8 times the factorization's cost. In `.sfmr` coordinates, at
the image's intrinsics, with the pixel step
`F = f_i·diag(1, −1)`, `û = (x, y)/ρ` the undistorted point's direction and
`J_rs = I + ṗ·∇tᵀ` the rolling-shutter step's derivative in the distorted point
("Held image adjustments", above; the identity without rates):

```
∂(u, v)/∂e_j = F·J_rs·(B_j(ρ) + B_j'(ρ_max)·(ρ − ρ_max)₊)·û       j = 0, 1
∂(u, v)/∂ω   = F·t·[[ −x·y,       1 + x²,  y ],
                    [ −(1 + y²),  x·y,    −x ]]
```

`B_0 = 3τ²(1 − τ)` and `B_1 = τ³`, `τ = ρ/ρ_max`, are the two-coefficient
basis on the camera's domain, read at `min(ρ, ρ_max)` with the linear tail past
`ρ_max`, as the shared spline's columns read theirs. The correction adds
`e_0·B_0 + e_1·B_1` to the image's `δ`, so it moves the distorted point by the
basis column, and the readout position `t` reads the distorted point, which is
where `J_rs` comes from. The rolling-shutter step `x_r = x_d + t·ṗ` is linear
in the rates and `t` does not read them, so the rate columns are exact and do
not depend on the rates. The kernel computes both in the radial kernels'
optical frame, where the pixel step is `f_i·I`, and computes the rate columns
at zero rates too, reading `t` on the camera's setting, since that is where a
fresh release starts (`CameraIntrinsics::rolling_shutter_rate_columns`). The
focal columns' rolling-shutter terms are those of "Held image adjustments".

**The prior** gains two terms per camera, isotropic over each field's
components and in the same `σ_n²`-scaled units:

```
σ_n² · Σ_i ( ‖e_i − ē‖² / σ_rb,c²  +  ‖ω_i − ω̄‖² / σ_rs,c² )
```

with `σ_rb,c` and `σ_rs,c` the camera's `ImagePriorWidths::radial_bspline` and
`::rolling_shutter`, in units of `ρ` and in radians per short side of readout.
It is added exactly into the dense reduced system, as the other terms are. The
four widths are in different units, so they cannot be compared as numbers: on
the dino capture a rate of `2·10⁻³` moves the centre of the bottom edge by about
1.9 px, while a principal-point width of `0.0131` is about 20 px.

**The mean hold.** The mean over the camera's images the round solves of each
component of `e` and of `ω` is held at its value at the start of the round,
zero for a fresh release. It has to be held, for two reasons: the camera's
basis contains the correction's span exactly, `c + K·e_i`, so with the camera's
spline released the mean correction and `c` move every image's spline alike
and no observation tells them apart, while the spline penalty, which reads `c`
alone, would pull the mean away; and the mean rate over a camera's images is
nearly a common vertical stretch of the scene, for an orbit capture, which on
the dino capture drifted from `−7.4·10⁻⁴` to `−1.8·10⁻³` in `ωx` with no change
in held-out error as a free mean's prior widened
([bundle-adjustment-measurements.md § Cross-validation with a scratch
solver](bundle-adjustment-measurements.md#cross-validation-with-a-scratch-solver)).

The hold is a stiff prior, one term per camera and component,
`σ_n²·(x̄ − x̄₀)²/σ_h²` with `x̄₀` the mean at the round's start and
`σ_h = MEAN_HOLD_WIDTH = 10⁻⁶` in the field's own unit. Its normal equations are
`(w_h/n²)·𝟏𝟏ᵀ` over the component's `n` image slots and `(w_h/n)·(x̄ − x̄₀)` in
each one's gradient entry, `w_h = σ_n²/σ_h²`, and its value enters the cost the
damping ladder compares. It is added to the damped system after the damping
rather than to the matrix the damping scales, so that its stiffness does not
damp the images' own steps. A camera with one image in the round holds that
image's correction and rates.

`10⁻⁶` is a hundred times tighter than the `10⁻⁴` on the mean the scratch
experiments used, and is chosen against the two things it competes with. Along
the mean its curvature is `σ_n²·10¹²`, `6·10¹⁰` at `σ_n = 0.25` px, far above
the data's curvature along a near-gauge and the spline penalty's along `K·ē`, so
the mean moves by a small fraction of what they ask for: on the dino capture the
mean rates ended within `2·10⁻⁷` of their start, under `2·10⁻⁴` of the rates'
spread
([bundle-adjustment-measurements.md § The kernel's release on the dino
candidate](bundle-adjustment-measurements.md#the-kernels-release-on-the-dino-candidate)). On each
image's own slot it adds `w_h/n²`, `8.6·10⁶` at 85 images, of the order of the
data's own diagonal there, so the dense factorization loses at most a digit or two to it. An exact constraint in a bordered system would hold
the mean exactly, but adds a row per camera and component to a system that
otherwise needs none, and the stiff prior is already tight to well under any
width.

**Re-centring after every round.** A camera that releases a radial correction
per image then moves the mean correction over its solved images into its spline,
`c ← c + K·ē` and `e_i −= ē` for every image of the camera, which leaves every
image's spline `c + K·e_i` unchanged to rounding and the mean at zero for the
next round; a camera whose spline is empty keeps `ē` in its images. The mean
rate is left where the round held it, having no shared value to move into. The
spline is written into the camera even where `opt_bspline` does not release it.

**Deriving the widths.** The new widths are derived per camera by the steps of
"Deriving the widths" above, extended to the new slots: each image's data-only
block is read over its fourteen slots, the prior's pull is undone over every
released parameter together, the radial correction's two coefficients are
pooled as two samples per image and the rates' three components as three, and
each spread is clamped to its own `[floor, loose]`. `ImagePriorOptions` defaults
both new fields to `loose = 10⁻²` and `floor = 10⁻⁴`: the existing loose width of
`0.1` would allow a radial correction of about 145 px at the domain end on the
dino capture, and the measured held-out error is flat above about `4·10⁻³` for
the radial correction and `2·10⁻³` for the rates
([bundle-adjustment-measurements.md § Cross-validation with a scratch
solver](bundle-adjustment-measurements.md#cross-validation-with-a-scratch-solver)),
so `10⁻²` is loose enough for
a first round and a cap, and `10⁻⁴` is about a tenth of a pixel at the image's
edge. `fixed` sets all four widths.

**Step guards.** A candidate step is also rejected and re-damped when an image's
`e_i` or `ω_i` is not finite, when its spline `c + K·e_i` at the candidate's `c`
(`e_i` itself on a camera with an empty spline) fails `bspline_is_monotone` over
`[0, ρ_max]` and its tail, or when its rolling-shutter step at the image's
corners is farther from the identity than `0.5`. That distance is
`CameraIntrinsics::rolling_shutter_contraction`, the largest Frobenius norm at
the four corners of `∂(t·ṗ)/∂(x_d, y_d) = ṗ·∇tᵀ + t·∂ṗ/∂(x, y)·D⁻¹`, read with each
corner pixel's normalized position taken as its distorted point, which differs
from it only by the step's own small displacement: it bounds the
contraction of the unprojection's fixed-point iteration, which converges while
it is under one. Measured rates give about `10⁻³`, so `0.5` holds no real image
and keeps the iteration well inside convergence. The coefficients and the rates
also stay inside their bounds ("The bounds on the per-image adjustments",
below); these guards remain for a spline whose own shape is near folding and
for a solve given wider bounds or none.

**The spline penalty** is unchanged: it smooths the shared coefficients `c`,
and a two-coefficient correction has no interior coefficient for it to act on.

**The result.** `BundleAdjustment::image_adjustments` carries each image's
solved correction and rates, and each camera's `ImagePrior` reports
`radial_bspline` and `rolling_shutter` widths and spreads beside the other two,
`NaN` for a field the camera does not release per image.
`BundleAdjustment::moved_radial_bspline` is, per camera, the mean radial
correction the re-centring moved into its spline, summed over the rounds, so a
caller holding images the solve did not see (the reconstruction-level
adjustment's unposed ones) takes it off their corrections and leaves their
splines as they were.

**The final round's cost.** `BundleAdjustment::final_round` states what the
last round's damping ladder compared, split so that a caller can compare two
solves of one problem: the observations the round kept, each one's residual at
the state the solve returned, the round's loss scale, the prior's cost with the
mean holds' as `Σ (x − x̄)²/σ² + Σ (x̄ − x̄₀)²/σ_h²` (the ladder's prior cost over
the round's `σ_n²`), and the spline penalty in px², both at the state the
round's last accepted step left, before the re-centring. The data term is left
to the caller, because two solves keep observations from their own states and are compared
over the observations both kept, under one noise level. The
reconstruction-level adjustment's scanlines race reads it
([../reconstruction/bundle-adjust.md § The rolling-shutter
scanlines](../reconstruction/bundle-adjust.md#the-rolling-shutter-scanlines)).
Neither field changes the solve.

**Parity.** A solve in which no camera releases a correction takes the
instantiations it took before the corrections could be released, and computes
the same output bit for bit: the kernel's, the reconstruction-level
adjustment's, growth's and rotation initialisation's test scenes (412 solves)
gave identical outputs before and after.

### The bounds on the per-image adjustments

Each per-image adjustment a solve releases stays inside a fixed interval about
its camera's shared value, whatever the observations ask for.
`ImagePriorOptions::bound` holds the four half-widths, each positive, or
infinite for no bound:

| Adjustment | Default | Unit |
|---|---|---|
| Log focal scale `t_i` | `±0.10` | fraction of the camera's focal |
| Principal-point offset `a_i`, each axis | `±0.05` | short side of the image |
| Radial correction `e_i`, each coefficient | `±0.05` | `ρ` |
| Rolling-shutter rates `ω_i`, each component | `±0.10` | radians per short side of readout |

In `s` the focal's interval is `[−0.095, +0.105]`. A bound that is not positive
is a caller error, `BaInputError::ImageBound`, refused before anything moves.

**Why the prior is not enough.** The prior is Gaussian, so its pull grows only
linearly with the deviation. An image with few observations and a wrong pose
has residuals of tens of pixels, and reducing them by a large change to its own
focal or principal point can cost less than the prior charges. The first
round's loose width does not stop it either: it is a width, not a limit. The
adjustment then absorbs the pose error instead of exposing it, and the image
looks acceptable by its residuals. On an early-stage 200-megapixel capture one
image with 9 observations took a focal 39% of its camera's
([`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#the-bounds-on-the-per-image-adjustments)).

**Why these values, and why fixed.** They are stated as what a camera can do
between two photographs. Each is 1.7 to 5 times the largest value in the
checked-in ground truths, so it binds on none of them. The four also displace
the image by about the same amount: at half a short side from the centre the
focal's moves a pixel by a twentieth of the short side, as the principal
point's does anywhere, and on a lens whose focal is near the short side the
radial correction's at the domain end and the rates' at half a short side of
readout move it by a twentieth of the focal. A limit derived from the images'
spread would widen with the very images it is meant to stop. The derived widths
keep their role inside the interval.

**The interval is on the parameter itself**, `|t_i| ≤ 0.10` and so on, because a
camera that releases a per-image parameter holds its shared value for the round
and the images' adjustments are centred on it at the round's start. The bound
is one value for every camera of a solve.

**The start.** Every round starts by moving each released adjustment that is
outside its interval to the nearer end. That covers a stored adjustment from a
solve without bounds, and the excess the re-centring can leave (below). It
applies to every image with an observation in the solve's arrays, included or
not. An adjustment the solve holds, and an image with no observation, are left
as they are given.

An image whose adjustment is moved also takes the pose at which its points
project most nearly where they did (`pose_keeping_projections`): the least
rotation that takes the mean ray back, which undoes nearly all of what a
principal point moves, then, with six finite points or more, a least-squares
refinement of the whole pose onto the old projections, which a focal needs.
Without it the move would displace all of the image's observations alike, by
hundreds to thousands of pixels on a 200-megapixel photograph. The guard would
drop the image, and without a guard the solve would start where no step of the
damping ladder lowers the cost, which holds up every other image too. The fit
reads the old projections rather than the observed pixels, so it needs no
noise level and a wrong observation has no say in it. The guard and the
round's noise level are read after it. A round that keeps too few observations
to solve, or that is cancelled before it accepts a step, hands back the
adjustments and the poses it was given; one that solves and accepts no step
hands back the moved ones.

**The bounded step.** Each iteration solves its linear system subject to the
intervals, by an active set:

1. A released slot at a bound whose gradient, the data, the prior and the mean
   holds together, points out of the interval is pinned for the iteration, as
   the slots a camera does not release are.
2. The damped system is solved. Every free slot whose step crosses its bound
   has its step fixed at the distance to the bound: its column times that
   distance moves to the right-hand side, the slot is pinned, and the system is
   solved again. This repeats until no free slot crosses, at most once per
   slot (`solve_reduced_in_bounds`).
3. The damping ladder compares the candidate as it does any other.

A slot at a bound is freed as soon as its gradient points inward, so an image
whose pose is corrected comes back into its interval by itself. A slot fixed in
step 2 is not freed again within the solve; the next iteration's step 1 decides
it from the gradient there. The system the elimination leaves is valid in its
lower triangle only, so moving a column reads the entries above the diagonal
from their mirror.

Two simpler ways were rejected. A step guard, rejecting a candidate in which
some image leaves its interval, raises the damping of the whole solve, so one
image pressing on its bound would shorten every other image's and point's step
in every iteration. A bounded parameter, `t_i = b·tanh(u_i/b)`, has a zero
column at the bound, so an image that reached it would have no gradient to
leave it by, and correcting such images is what the bound is for. Clipping the
step without solving again would shift a held mean of the radial correction or
the rates, and the hold's stiff prior would reject it; solved again, the other
images of the camera take up the fixed slot's displacement. Where every image
of a camera crosses the bound of one component in one step there is no other
image to take it up, and the ladder damps that step until fewer do.

**The mean and the widths.** An image at a bound counts in the mean its camera
takes after a round, as the prior's mean and the mean hold count it: the three
are over one set of images, so the re-centring moves nothing the prior or the
hold measured. One image of `n` moves that mean by at most `b/n`. It gives no
sample of the parameter it is at the bound of to that parameter's width: its
deviation is the bound's, not the data's. When the image's other parameters'
variances are read, the slot at the bound is held like one the camera does not
release.

The re-centring after a round subtracts the camera's mean, so an image at its
bound can end a solve outside the interval about the camera's new shared value,
by as much as that mean moved. The next round or solve starts by moving it
back. A shared focal more than a bound from the start's is reached over several
rounds or passes, one bound at a time.

**The report.** `BundleAdjustment::images_at_bound` lists each component that
ended within a thousandth of its bound: the image, the parameter
(`ImageAdjustmentParameter`), the component and whether it is the upper bound.
It is read at the end of the last round that solved the image, before that
round's re-centring; an image no round solved is read as the solve started it. The reconstruction-level adjustment
carries it to its callers per camera
([../reconstruction/bundle-adjust.md](../reconstruction/bundle-adjust.md)). An
image at a bound is more likely misplaced than taken by a lens that moved that
far, but the report does not name every misplaced image: one that settles at a
wrong pose with its adjustments inside their intervals is not in it.

What the viewer, `sfm xform` and the inclusion passes make of the report, and
bounds per camera, are proposed in
[`../../drafts/bundle-adjustment-per-image-bounds-amendment.md`](../../drafts/bundle-adjustment-per-image-bounds-amendment.md);
none of them reads the report.

**Parity and cost.** A solve in which no adjustment reaches a bound takes the
steps it takes without bounds, bit for bit: step 1 pins nothing and step 2
returns the first solution. Each repeat of step 2 is one more factorization of
the reduced system, and an iteration whose ladder made any reports their count
through `progress` as `BOUND_SOLVES_VALUE`, before its `COST_VALUE`.

### Parity

With one camera and every image on it, the layout above reduces to
`[f, k1, c₀..c_{N−1}, cx, cy | 6·n_im]` and every per-camera read reads that camera, so
the solve is the one the sections before "Several cameras" describe, bit for bit
on every output: poses, points, residual norms, representation and the returned
camera.

## Bindings

The kernel is reached from Python through the plain solve,
`sfmtool.geometry.bundle_adjust_solve`, and the passes,
`bundle_adjust_in_passes`
([The solve, the steps and the passes](#the-solve-the-steps-and-the-passes)).
The arguments and the result they share with the kernel are read and written
by
[geometry/bundle_adjust.rs](../../../crates/sfmtool-py/src/geometry/bundle_adjust.rs):

```python
bundle_adjust_solve(
    cameras,                   # sequence of CameraIntrinsics, one per camera
                               # (each carries its own initial f)
    image_camera,              # (n_img,) uint32 index into `cameras`
    quaternions_wxyz,          # (n_img, 4) world-to-camera (WXYZ)
    translations,              # (n_img, 3)
    points,                    # (n_pt, 3), NaN allowed
    uv,                        # (n_obs, 2)
    obs_image,                 # (n_obs,) uint32
    obs_point,                 # (n_obs,) uint32
    included,                  # (n_obs,) bool: the observations solved over
    sigma_px,                  # the noise level σ the loss scale is read in
    loss_scale_sigmas,         # the soft-L1 loss scale, in σ
    *,
    point_at_infinity=None,    # (n_pt,) bool; a marked row of `points` is a
                               # world-frame direction, the representation the
                               # point starts in. None and all-False agree bit
                               # for bit
    held=None,                 # (n_pt,) bool; a held point's coordinate is the
                               # caller's for the whole solve
    distance=None,             # (n_pt,) float64; a ranged point's distance,
                               # +inf for a direction, NaN where not ranged
    distance_from=None,        # (n_pt,) image index, or a sequence of image
                               # indices to average, with -1 where there is
                               # none; a finite `distance` requires one
    free_points_cross=True,    # solve free points in inverse depth and decide
                               # each one's representation at the end, on the
                               # point-or-bearing test at the measured noise;
                               # False keeps the caller's representation
    protected=None,            # (n_obs,) bool; protected observations pass
                               # the guard and take the wider loss scale.
                               # None/all-False reproduces the unprotected
                               # behavior bit for bit
    protected_loss_scale=3.0,  # multiplier on the solve's loss scale for
                               # protected observations (positive and finite)
    guard_spared=None,         # (n_obs,) bool: what the guard spares
    opt_f=False,               # every camera SIMPLE_PINHOLE,
                               # SIMPLE_FISHEYE, SIMPLE_RADIAL_FISHEYE,
                               # SFMTOOL_FISHEYE or SFMTOOL_PINHOLE
    opt_k1=False,              # every camera SIMPLE_RADIAL_FISHEYE
    opt_bspline=False,         # every camera SFMTOOL_FISHEYE or
                               # SFMTOOL_PINHOLE with a defined spline;
                               # exclusive with opt_k1
    opt_pp=False,              # any camera model but EQUIRECTANGULAR
    opt_image_f=False,         # each image's focal scale, on the opt_f models
    opt_image_pp=False,        # each image's principal-point offset, as opt_pp
    image_adjustments=None,    # (n_img, 3) [focal, a_x, a_y]; None = none
    image_prior=None,          # {"loose", "floor", "fixed", "bound"}: dicts of focal,
                               # principal_point, radial_bspline and
                               # rolling_shutter; None = the defaults
    opt_image_radial_bspline=False,  # each image's radial correction,
                               # SFMTOOL_PINHOLE only
    opt_image_rolling_shutter=False, # each image's rates, SFMTOOL_PINHOLE
                               # with a scanlines setting
    image_radial_bspline_adjustments=None,  # (n_img, 2) [e_0, e_1]; None = 0
    image_rolling_shutter_rates=None,       # (n_img, 3) [wx, wy, wz]; None = 0
    rolling_shutter_scanlines=None,  # one "ROWS" / "COLUMNS" / None per camera
    bspline_trend=0.01,        # κ of the trend regularization; None = off
    bspline_trend_cubic=True,  # the trend carries τ³; read only with a κ
    guard_sigmas=inf,          # the guard, in σ, on each observation's
                               # residual at the start
    max_iters=60,              # the LM iteration budget
    min_obs=12,                # fewer observations to solve over exit
                               # degenerate
    progress=None,
) -> dict                      # cameras (list of CameraIntrinsics),
                               # quaternions_wxyz (n_img, 4),
                               # translations (n_img, 3), points (n_pt, 3),
                               # residual_norms (n_obs,),
                               # point_at_infinity (n_pt,),
                               # free_point_decision (dict or None),
                               # image_adjustments (n_img, 3),
                               # image_radial_bspline_adjustments (n_img, 2),
                               # image_rolling_shutter_rates (n_img, 3),
                               # image_priors (list of dict or None),
                               # images_at_bound (list of dict: image,
                               # parameter, component, side),
                               # rounds (list of dict: end, one of
                               # "converged", "settled_at_guard" or
                               # "stopped", kept_observations,
                               # sigma_px or None, start_cost, cost),
                               # kept (int64 indexes of FinalRound::kept,
                               # or None)
```

`cameras` in the result holds one `CameraIntrinsics` per input camera, in
order: the kernel's returned cameras, each the input camera with its released
parameters replaced by the solved ones. A caller reads a solved focal as
`out["cameras"][j].focal_lengths[0]` and a solved `k1`, spline or principal
point from the camera's `parameters`.

The binding holds every camera to every release it is asked for: a release that
some camera's model does not admit raises a `ValueError` naming that camera,
rather than letting the kernel hold that camera's parameter fixed. `opt_bspline`
raises for a camera that is neither `SFMTOOL_FISHEYE` nor `SFMTOOL_PINHOLE`, and
for an undefined spline; `opt_k1` together with `opt_bspline` raises first, so
the caller sees the exclusion rather than whichever model gate happens to fire.
An empty `cameras`, an `image_camera` whose length is not `n_img`, and an index
past `cameras` raise `ValueError` as well. `opt_image_f` raises for a camera
whose focal `opt_f` would refuse. `image_adjustments` is the kernel's
`BaCameras::image_adjustments`, one `[focal, a_x, a_y]` row per image, held
unless a per-image release moves it, and `image_adjustments` in the result is
`BundleAdjustment::image_adjustments` in the same layout. Each image's radial
correction and rates are two more arrays rather than wider columns of
`image_adjustments`, so a caller that predates them is not broken by a wider
array: `image_radial_bspline_adjustments` (n_img, 2) and
`image_rolling_shutter_rates` (n_img, 3) go in held unless
`opt_image_radial_bspline` or `opt_image_rolling_shutter` moves them, zero where
absent, and come back in the same layouts.
`rolling_shutter_scanlines` is `BaCameras::rolling_shutter_scanlines`, one
`"ROWS"`, `"COLUMNS"` or `None` per camera: one known setting each, since the
kernel runs one solve, and not read for a camera that releases no rates and
whose images' rates are zero. `opt_image_radial_bspline` raises for a camera
that is not `SFMTOOL_PINHOLE` or whose spline domain end is not positive and
finite, `opt_image_rolling_shutter` for a camera that is not `SFMTOOL_PINHOLE` or
has no scanlines setting, and an image correction its camera cannot take
(`CameraIntrinsics::check_adjustment`: not finite, on another model, or rates
with no setting) raises naming the image. `image_prior` is
`ImagePriorOptions` as a dict of `loose`, `floor`, `fixed` and `bound`, each a
dict of `focal`, `principal_point`, `radial_bspline` and `rolling_shutter`
(`fixed` also `None`), a missing key at its default; an unknown key, a width
that is not positive and finite, or a bound that is not positive (infinity is no
bound), raises. `images_at_bound` is `BundleAdjustment::images_at_bound`, one
dict per entry of `image`, `parameter` (`"focal"`, `"principal_point"`,
`"radial_bspline"` or `"rolling_shutter"`), `component` and `side` (`"upper"` or
`"lower"`). `image_priors` holds one entry per camera, `None`
where it released nothing per image, and otherwise a dict of `widths`,
`derived` and `spread`, each widths dict with the four keys.
`bspline_trend` and `bspline_trend_cubic` are `BaCameras::bspline_trend`: a
support weight `κ` (`SplineTrendOptions::default()` is `0.01` with the cubic
term, the default), or `None` for the second-difference penalty alone; a
weight that is not positive and finite raises the kernel's refusal as a
`ValueError`. `rounds` is `BundleAdjustment::rounds`, one dict per round
that ran its solve, its `end` the round's `RoundEnd` by name.

`held`, `distance` and `distance_from` are the flat form of the kernel's
`PointConstraints`: the binding assembles them, so a caller states each point's
constraint in the same array layout it states the rest of its per-point data. A
row is ranged where `distance` is not `NaN`; `distance_from` naming a single
index is `DistanceReference::Image` and one naming a sequence is
`DistanceReference::ImageMean`.
The assembly is `PointConstraints::from_arrays`, in the kernel rather than in the
binding, because a Rust caller reading the same three statements off a
reconstruction's constraint columns
([`../reconstruction/bundle-adjust.md`](../reconstruction/bundle-adjust.md))
has to reach the same verdicts; the binding maps its refusals onto `ValueError`
and adds none of its own. `None` comes back where every point is free, which is
the off position the parity requirement is stated against.
The refusals are a point that is both held and ranged, a distance that is
not strictly positive, a finite distance with no origin, an origin that is an
empty sequence, and an origin past the image set.
`distance_from` is ignored on a `NaN` or `+inf` row, which is measured from
nothing.

`point_at_infinity` in the result is the representation each point ended with,
and is how a caller learns the outcome of the storage decision: `True` where
the returned row is a direction, `False` where it is a position.
`free_point_decision` is `BundleAdjustment::free_point_decision` as a dict with
the `FreePointDecision` fields as keys (`sigma_px` or `None`,
`observation_count`, `outlier_count`, `decided`, `converged`, `to_finite`,
`to_direction`, `unscored`), and `None` with `free_points_cross=False` or
on a degenerate exit.

A reconstruction read from a `.sfmr` carries its constraints as the
`point_constraints` column, a `uint8` array in the canonical numbering (`0`
free, `1` ranged, `2` held) whatever legend the file stored, and `write_sfmr`
takes it the same way; the file's legend never reaches the dict or
`SfmrReconstruction.point_constraints`.
`sfmtool.fileio.POINT_CONSTRAINT_NAMES` is that canonical numbering as a
tuple of names, so a consumer labels a code with
`POINT_CONSTRAINT_NAMES[code]` rather than hard-coding the numbers, and a caller
building `held=` and `distance=` from the column compares against those codes.

Shapes are validated like `reprojection_residuals`; observation indices out
of range raise. The returned arrays are new (inputs are not mutated from
Python's point of view).

### The solve, the steps and the passes

The plain solve, the decision steps and the passes are bound in
[geometry/bundle_adjust_inclusion.rs](../../../crates/sfmtool-py/src/geometry/bundle_adjust_inclusion.rs)
and
[geometry/bundle_adjust_in_passes.rs](../../../crates/sfmtool-py/src/geometry/bundle_adjust_in_passes.rs),
on the argument readers of
[geometry/bundle_adjust.rs](../../../crates/sfmtool-py/src/geometry/bundle_adjust.rs)
above, so every argument they share is read and refused the same way.

```python
Inclusion(observations, points, images)   # uint8 codes; frozen, compares by value
Inclusion.everything(n_obs, n_pt, n_img)
inclusion.observations / .points / .images  # new uint8 arrays on every read
inclusion.included_observations(obs_point)  # (n_obs,) bool: the solve's `included`
OBSERVATION_INCLUSION_NAMES = ("included", "mismatch", "excluded")
POINT_INCLUSION_NAMES = ("included", "inconsistent", "excluded")
IMAGE_CLASS_NAMES = ("fitting", "stuck", "unconstrained")

bundle_adjust_solve(...)             # as above

median_noise(residual_norms, obs_image, obs_point, inclusion,
             keypoint_resolution_px, *, min_image_observations=10) -> MedianNoise
                                     # .sigma_px (float or None), .image_sigma_px
                                     # (n_img,) NaN where None, .image_observations,
                                     # .observations
classify_images(residual_norms, obs_image, obs_point, noise, inclusion, *,
                point_at_infinity=None, inlier_sigmas=5.0, stuck_fraction=0.5,
                leave_stuck_fraction=0.6, min_observations=6)
    -> {"inclusion", "observations_of_finite_points", "inlier_fraction", "changed"}
decide_mismatches(residual_norms, obs_image, obs_point, noise, inclusion, *,
                protected=None, set_aside_sigmas=5.0, readmit_sigmas=4.0)
    -> {"inclusion", "set_aside", "readmitted"}
decide_tracks(residual_norms, obs_image, obs_point, noise, inclusion, *,
            protected=None, constrained=None, min_track=2, inlier_sigmas=5.0,
            readmit_sigmas=4.0)
    -> {"inclusion", "set_aside", "readmitted"}

resect_stuck_images(
    cameras, image_camera, quaternions_wxyz, translations, points, uv,
    obs_image, obs_point, inclusion, noise, *,
    point_at_infinity=None, image_adjustments=None, ...,  # the image arguments
    min_consensus=12, seed=0, refine_on_consensus=True, inlier_sigmas=5.0,
    keep_fraction=0.6, progress=None,
) -> {"quaternions_wxyz", "translations", "resected"}

bundle_adjust_in_passes(
    cameras, image_camera, quaternions_wxyz, translations, points, uv,
    obs_image, obs_point, *, inclusion=None,  # None: Inclusion.everything
    point_at_infinity=None, ...,              # bundle_adjust_solve's, guard_spared
    loss_scale_sigmas=[40.0, 16.0, 8.0], guard_sigmas=20.0, max_iters=60,
    min_obs=12, noise=None, classes=None, resection=None, mismatch=None,
    set_aside_floor_fraction=0.0, tracks=None, max_passes=8,
    settled_fraction=0.003, settled_sigma_fall=0.1, consensus_start=True,
    set_aside_poses=True, progress=None,
) -> {"solve", "consensus_start", "inclusion", "passes", "end", "set_aside_poses"}
```

**The inclusion as codes.** An `Inclusion` holds its three arrays as `uint8`
codes in the order of the Rust enums' variants, each code indexing the tuple
of names beside it, as a reconstruction's `point_constraints` codes index
`POINT_CONSTRAINT_NAMES`: a caller compares or counts with numpy, builds an
array from the names, and reads a step's decision as a code without a Python
object per entry. It is one object rather than three arrays per call because
every step checks the three against each other, and a step that took them
apart could be handed arrays of two different states. It is frozen: each step
returns a new `Inclusion` in its dict and changes no argument, as every other
adjustment binding returns new arrays, so a caller keeps the state before a
step to compare with the one after. A hand edit, such as a person excluding
observations, is a new `Inclusion` built from edited copies of the arrays,
and its `excluded` codes are what no step and no pass re-admits. A code past
2 raises `ValueError`.

**The noise.** `MedianNoise` is made only by `median_noise`, and a step takes
it as its `noise`: a noise level is measured, and a caller that set one by
hand could give an image a σ with no capture σ, which the Rust struct allows
and no step expects. `image_sigma_px` reads NaN where the Rust entry is
`None`, which is exactly where `sigma_px` is `None`.

**The settings.** Each step's settings are keyword arguments named as the
fields of its options struct, each defaulting to the struct's `Default`, read
in the binding's signature from the Rust default rather than restated, so the
two cannot drift; the binding checks no setting itself, and a setting out of
range raises the step's own refusal as a `ValueError`. The passes take theirs
as `AdjustmentPassesOptions`' fields: the solve's settings as keyword
arguments, and each step's as a dict named as its field (`noise`, `classes`,
`resection`, `mismatch`, `tracks`) whose keys are that step's keyword
arguments, a missing key at its default, as `image_prior`'s dicts are read;
the steps' names repeat (`inlier_sigmas` is the image classes', the
resection's and the track test's), so one flat list could not name them all.
An unknown key or a value of the wrong type raises `ValueError`.

**What comes back.** Every index list is an `int64` array. `kept`, the
passes' `not_resected_again`, `retriangulated`, `classes_changed`, `stuck`, `unconstrained`,
`set_aside`, `readmitted`, `points_set_aside` and `points_readmitted` are the
Rust fields of the same names. A resection is a dict of `StuckResection`'s
fields with its `end` as a name (`"kept"`, `"not_better"`, `"still_stuck"`,
`"no_consensus"`, `"too_few_correspondences"` or `"no_capture_sigma"`) and
its `share_before` and `share_after`; a pass is a dict of `PassReport`'s
fields with its `round_end` as `bundle_adjust_solve`'s `rounds` name an `end`. The
passes' `solve` is the last solve as `bundle_adjust_solve` returns it, whose
poses, points, cameras and image adjustments are the state the passes ended
at, or `None` where no solve ran and the state is the input's; their `end` is
`"settled"`, `"pass_limit"` or `"degenerate"`; their `consensus_start` is
`None` where the consensus start did not run, and otherwise a dict of
`ConsensusStart`'s fields, `bounds_px` a list of floats; their
`set_aside_poses` is a list with one dict of `SetAsidePoseReport`'s fields
per image, its `pose` as `quaternion_wxyz` (four floats, W first) and
`translation` (three), each `None` where there is no pose.
`EditedReconstruction.bundle_adjust` takes the settings as the `passes`
dict's keys `consensus_start` and `set_aside_poses`.

**Progress and cancellation.** The three that can run longer than a second
take `progress`: `bundle_adjust_solve` runs on the calling thread, watched at
its events, and `resect_stuck_images` and `bundle_adjust_in_passes`, which
resect on the rayon pool, run on a thread of their own, watched every 50 ms
([python-bindings.md § Signal handlers during a run](../../python-bindings.md#signal-handlers-during-a-run)).
A Rust caller of a cancelled solve or of cancelled passes gets the state they
reached; the bindings raise `InterruptedError` instead, as every binding does
for a cancelled `Progress`, so `"stopped"` and `"cancelled"` are never
returned. The four steps are linear in the observations and take none.

## Testing requirements

The kernel's tests in
[bundle_adjust/tests.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/tests.rs)
and its `tests/` modules run one plain solve over every observation, at a
loss scale of 1 px with no guard unless a test says otherwise. A test that
starts too far from its answer for one solve to settle runs three plain
solves in sequence, each from where the last ended, at loss scales of 5, 2
and 1 px under guards of 50, 12 and 4 px; a test of what the passes do, such
as re-admitting a point with no estimate, runs the passes.

- **Perfect-data fixpoint**: synthetic poses/points/observations with zero
  noise stay put (cost already ~0, parameters unchanged to tolerance).
- **Noise recovery**: perturbed poses and points recover the ground truth
  to sub-pixel reprojection on synthetic data; with `opt_f`, a focal
  started 20% off converges to the true value.
- **Robustness**: a contaminated fraction of junk observations does not
  pull the solution (soft-L1 under the guard, or the passes), and the junk
  ends with large `residual_norms` while inliers end small.
- **Guard/track semantics**: a point the guard leaves with one kept
  observation is not scored by the storage decision; fewer than `min_obs`
  kept observations returns the degenerate all-∞ result with the state
  passed through.
- **Retriangulation re-admission**: a `NaN` point with ≥ 2 observations,
  which the passes' track test sets aside, is re-triangulated by them before
  a later solve, re-admitted, and ends with small residuals
  (`retriangulation_readmits_nan_points`).
- **World scale**: a scene with noise, perturbed poses, directions and a far
  track, scaled by `×0.01`, `×10` and `×1000`, gives under either policy the
  same representations, storage decision, focal and residuals as at `×1`, and
  poses and points (in camera 0's frame, which takes out the free rotation
  and translation of the world) that are the unscaled ones times the scale.
- **Scene unit**: a scene with a position whose rays diverge, restated in units
  that are powers of two from `2⁻⁴⁰` to `2⁴⁰`, gives bit-identical rotations,
  residuals and cost, and every length times the unit, both with the point
  carried as a position, which runs past `10⁷` units, and with the free points
  in inverse depth.
- **Scene origin**: scenes with exact pixels and perturbed poses and points,
  solved near the origin and moved `10⁶` units from it, end within `10⁻⁶` of
  the true cameras and points in radians and in the span of the cameras, with
  the free points carried as positions, in inverse depth, and with two thirds
  of the points held at a distance from camera centres. At `10⁶` units, an image
  observing only directions keeps its camera centre to `10⁻⁷` units while its
  rotation refines. The scene's middle lies among the near points, moves with
  the scene, and is not moved by a point a million units off.
- **Unobserved depth**: points that one image each observes, in a scene whose
  other pixels are exact, do not keep a solve from a perturbed start from
  bringing its cost under a millionth of what it began at. With every camera on
  one centre, up to the rounding of the poses, and with a single camera, the
  solve lowers its cost, nothing it returns is non-finite, and each point
  stored as a position is as far from the centre as it began.
- **In-front floor**: at every one of those scales, a point a billionth of the
  median depth in front of a camera's centre and a point behind it are
  left out, and a point a thousandth of the median depth in front is kept.
  Through the whole adjustment, a two-view point on a camera's centre is left
  out of the solve and comes back unchanged, while the same point a
  thousandth of the median depth out is solved.
- **Pass-through**: images not referenced by any observation are returned
  bit-identical; so are unreferenced points.
- **Non-perspective models**: a fisheye scene with perturbed poses
  converges through the central-difference Jacobian fallback in the plain
  solve, which re-triangulates nothing — guarding against a zero-Jacobian
  no-op solve.
- **Focal column exactness off the perspective family**: the analytic
  `(u − cx)/f` column agrees with a central difference of the projection
  in the focal over a `SIMPLE_FISHEYE` field sampled out to
  `θ = 170°` at several azimuths and ray scales, to rounding (no
  truncation allowance) — the derivative of an exactly-linear dependence.
- **Focal release and the fixed-focal gauge, equidistant**: a released
  focal recovers a planted one from a several-percent start on a scene
  whose periphery is past `θ = 90°`; the same solve with `opt_f = false`
  returns the input focal bit-identically; and a multi-coefficient fisheye
  scene (`RADIAL_FISHEYE`) with `opt_f = true` also returns its focal
  bit-identically (the core's degrade, since that model's `∂u/∂f` is not
  `(u − cx)/f`).
- **The `k1` release**: `∂(u, v)/∂k1` matches a central difference of the
  projection in `k1` over a field sampled past `θ = 90°`, to rounding (the
  derivative of an exactly-linear dependence, like the focal column); a
  planted `k1` is recovered from a `k1 = 0` start with the focal fixed and
  again with the focal co-released from a several-percent error; on a scene
  that really is equidistant the released `k1` stays at zero and the
  reconstruction is the fixed-`k1` one (the fixed point the
  SIMPLE_FISHEYE → SIMPLE_RADIAL_FISHEYE(`k1 = 0`) promotion rests on);
  and every other model returns `k1` and the focal unmoved under
  `opt_k1 = true` (the core's degrade).
- **The `k1` step guard**: the admissibility predicate accepts every
  `k1 ≥ 0` and every fold past `θ = π`, rejects a fold inside the imaged
  field, accepts the same `k1` for a camera whose field stops short of it,
  and rejects non-finite steps; end to end, a released solve never returns a
  folded map.
- **The spline release**, on each of the two models that carry a spline: the
  spline columns match a central difference of the projection over the
  model's field and across its domain end (normalized by the sample's
  largest column — an out-of-support column is exactly zero and would
  otherwise measure the finite-difference noise floor); from noise-free
  observations with the trend regularization off, a planted spline is
  recovered from a zero start, coefficient-wise and as a composite map, with
  the focal fixed and again with the focal co-released from a
  several-percent error, and with the trend on (the default) the
  co-released fisheye's pixel map `f·(θ + δ(θ))` comes back within 0.1 px;
  with keypoint noise on draws 3, 7 and 11, the releases with the trend on
  and off both keep the map over the field the data reach within a bound
  both meet and a release holding the spline at zero fails (at 0.3 px, 2 px
  of pixel map on the fisheye with the focal held and 1.0 px of the
  pinhole's shape, the map less its best linear term; at 0.1 px, 2.5 px of
  shape with the pinhole's focal co-released, 3 px of pixel map in the
  fisheye far field and 1.4 px in the pinhole's, free of the focal–depth
  trade); on a scene that really is the base model the
  released spline stays at zero and the reconstruction is the fixed-spline
  one (the fixed point the `SIMPLE_FISHEYE` → `SFMTOOL_FISHEYE`(zero
  spline) and `SIMPLE_PINHOLE` → `SFMTOOL_PINHOLE`(zero spline) promotions
  rest on); every other model — and a spline model with an undefined spline
  — returns its parameters unmoved under `opt_bspline = true`, as do the
  spline models under `opt_k1 = true` (the core's degrades); the focal
  release is exercised on its own for each spline model, leaving the
  unreleased coefficients bit for bit; through a field-limited scene on each
  model, with the trend off the coefficients past the field leave their
  nonzero starting sentinels and continue the supported ones in a straight
  line, to `10⁻⁶`, and with it on the supported ones still recover the map
  over the field and the sentinels are still left; through a scene with an
  annulus of radii left out, with the trend off the one coefficient it leaves
  unsupported is the cubic through the two coefficients on each side, to
  `10⁻⁶`, and with it on that coefficient lands within `10⁻³` of the truth; a
  spline moves only in a linearization where at least two of
  its coefficients are supported; and directions carry the release where a
  near-axis finite cloud cannot (noise-free, with the trend off). The
  principal-point recoveries and the held-correction tests read exact
  noise-free recovery, and run with the trend off.
- **The spline penalty**: on a nonzero planted spline, the penalty's
  contribution to the gradient is half the central difference of its cost in
  each coefficient and its contribution to the camera block half the second
  difference; every interior row is present, so each end coefficient takes
  exactly one row's curvature; a zero spline has zero penalty and zero
  penalty gradient.
- **The spline step guard**: the admissibility predicate rejects a folded
  spline and non-finite coefficients on either radial coordinate; end to
  end, a released solve never returns a spline violating `1 + δ'(d) > 0` on
  `[0, d_max]`, and where the straight-line continuation of the supported
  coefficients past a field-limited scene would fold, the solve returns a
  monotone spline short of that continuation.
- **The held-distortion retry**: on a scene whose rim observations are folded
  back, so a distortion fitted to them folds, a single iteration with the
  focal and the distortion released returns the spline (and, on a
  `SIMPLE_RADIAL_FISHEYE`, the `k1`) bit for bit while the focal and the poses
  moved; with two cameras of which only one images the folded rim, only that
  camera's spline is held and the other's moves; and the same round run to
  its end reports `converged: false`, says on `progress` that it settled with
  camera 0's spline held, and returns a monotone spline.
- **A weakly supported spline tail**: the tail fixture is a pinhole scene
  with no distortion whose observations thin out toward the domain end, the
  last four knot spans holding at most 1, 3, 12 and 30 of them from the end,
  so that the last of 20 coefficients is reached by one observation or none,
  with ±0.3 px of noise and a starting spline whose last three coefficients
  alternate and give an end slope `1 + δ'(d_max)` of 5.6; the poses and points
  are settled by one plain solve with the lens held.
  - *Support gained within a round.* On a draw where no observation reaches
    the last span at the start and the first step of a round with the focal
    and the spline released carries one into it, two iterations of that
    round move the last coefficient from its start and keep it within 0.25.
  - *The release.* Over four draws at two scene sizes, the focal and the
    spline released in one plain solve return a monotone spline with
    every coefficient within 0.25 (the spline's share of a focal up to 15%
    off is about 0.13), a median residual no more than 0.005 px above a held
    adjustment's from the same start, at a noise level near 0.16 px, and a
    final round that does not report convergence with the end slope under
    0.05, and an end slope under 4 (the start is 5.6). The draws include two
    on which the last coefficient ran away when it was released on gaining
    support within a round with no penalty row, and two on which, without
    the regularization and the held retry, the release ended at an end slope
    of 0.000 and reported convergence there. The end slope itself is not
    bounded away from 0 on this family; the measurements say why
    ([`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#a-weakly-supported-spline-tail)).
  - *The trend regularization*
    ([`bundle_adjust/tests/trend.rs`](../../../crates/sfmtool-core/src/geometry/bundle_adjust/tests/trend.rs)).
    Over four draws on which the release without it ends with an end slope of
    0.18, 0.14, 3.16 and 2.73 and the map 105 to 292 px off its scale-free
    shape at the frame's far corner, the release with the default options
    returns a monotone spline, every end slope in `[0.8, 1.25]`, the four
    within 0.25 of each other, and the map within 25 px of its shape at the
    corner. The weight is `t` on a coefficient with no data, `t/8` at `t`,
    and under `10⁻⁴` of the coefficient's data at ten times `t`; on a spline
    whose every coefficient has data far above `t` the penalty's curvature on
    each is under `10⁻⁶` of its data's, and one coefficient below `t` takes a
    pull of the order of `t`. The reach rule admits a candidate that reaches
    the target or does not retreat, and refuses one short of both; the target
    is 5% past the farthest observation, capped at the farthest corner. A
    support weight of zero, below zero, `NaN` or infinite is refused before
    the solve, with the state as it was. In a solve, on a fisheye scene shot
    through a lens whose map flattens so that its reach (241 px) is short of
    the reach target (250 px), a release from a zero spline without the
    option ends short of the target, and with it (at a support weight too
    small to move the spline) settles at the guard with the map reaching the
    target.
- **Round endings**: the folded-rim round run to its end reports one round
  ending `RoundEnd::SettledAtGuard`, the same round cut off after one iteration
  one ending `RoundEnd::Stopped` whose cost fell below its start cost, and the
  exact unfolded scene with the focal and the spline released one ending
  `RoundEnd::Converged` at a cost of zero to rounding, with a kept count no
  larger than the observations and no noise level, since nothing is released
  per image. A plain solve cancelled as its
  round opens reports one stopped round whose cost is its start cost, bit for
  bit. In a solve with per-image corrections, whose derived prior runs its
  round twice, each `RoundReport` holds the values its round reported live: its kept count, its
  noise level, its first cost and its last.
- **The principal-point release**: on every model that has one, the `cx` and
  `cy` columns match a central difference of the projection in the principal
  point to `10⁻⁶`, and point at the camera's `cx` and `cy` slots; on a
  distortion-free `SIMPLE_PINHOLE` scene whose points fill a 60° field, a
  principal point planted 2% of the width off centre is recovered to within 0.05
  px from the centre with the focal held and noise-free observations; the same
  scene narrowed to a 5° field converges with the principal point on the image
  and a median residual no higher than with it held; the guard accepts the
  image's edges and rejects a non-finite or off-image principal point, and a
  solve pulled toward a principal point 40 px left of the image ends with it
  still on the image; in a solve with every flag on, a camera whose release has
  only the principal point recovers its own and keeps its focal, and a held
  camera beside it comes back bit for bit.
- **Held image adjustments**: with each image read through its own focal scale
  and principal-point offset, the focal, `k1`, spline and principal-point
  columns of the `SIMPLE_RADIAL_FISHEYE`, `SFMTOOL_PINHOLE` and
  `SFMTOOL_FISHEYE` blocks match a central difference of the adjusted
  projection in the shared parameter; on the 60° principal-point scene with
  observations made through per-image adjustments of up to 1.2% in focal and
  0.8% of the short side in principal point, the solve holding them recovers
  the planted principal point to 0.05 px with every residual and the noise
  level under `10⁻³` px, while the same pixels read without the adjustments
  leave residuals over 0.2 px; on the planted pinhole spline's scene with
  per-image adjustments the spline is recovered from none; and all-zero
  adjustments give the solve with none bit for bit.
- **The per-image release**
  ([`bundle_adjust/tests/per_image.rs`](../../../crates/sfmtool-core/src/geometry/bundle_adjust/tests/per_image.rs)),
  on scenes whose images look from a cap of directions, each at its own point
  and rolled, since images whose axes meet in one point leave the per-image
  focal a family of exact solutions:
  - the log focal scale's and the offset's columns match a central difference
    of the adjusted projection, in `t = ln(1 + s)` for the focal, on every
    model each is released on, and point at the image's own slots;
  - from noise-free observations made through per-image focal scales and
    offsets about a common part that is not zero (1% long, `(6, −4)` px), every
    image's intrinsics are recovered to `10⁻⁷`, the camera holding the planted
    mean, the geometric mean of `1 + s` for the focal, and the adjustments
    averaging zero to rounding, the focal's in `t`;
  - the derived width recovers a planted spread of offsets (0.4% of the short
    side over forty images with half a pixel of noise) within `[0.75, 1.35]` of
    it, and, where each image's variance is comparable to the spread's square
    (25 observations at 0.7 px), within `[0.7, 1.4]`, the width after five more
    rounds on the same observations within 5% of the first; the derived focal
    width recovers a planted spread of 1% in `t` over forty images within
    `[0.75, 1.35]` of it;
  - one more image of eight observations through an offset twelve spreads out
    moves the width by less than 15%;
  - images that do not vary derive the floor; `fixed` widths are used as given
    and nothing is derived; a solve derives once, for its second round;
  - images that share one offset, `(6, −4)` px from the starting camera's principal
    point, solved in one round under a fixed width far narrower than it, move
    together, and the camera ends within 1.5 px of their principal point: the
    prior holds the images to their mean, not to zero; likewise images that
    share one focal 3% longer than the starting camera's end with the camera
    within 0.2% of it;
  - an image with no observation keeps its intrinsics through the re-centring
    while its camera moves;
  - the shared and per-image release of one kind gives the per-image release's
    solve bit for bit, and flags on with nothing released per image give the
    solve with the flags off bit for bit;
  - the focal guard refuses a log focal scale that is not finite or leaves the
    focal not finite and above `1e-6`, and an image whose observations pull its
    principal point off the image ends on it;
  - the derivation alone, on samples made as a round makes them, undoes a pull
    to under 60% of the spread and recovers the spread within 15%, and reads
    the focal in `t`: the same deviations given as log focal scales and as
    principal-point offsets derive the same spread.
- **The per-image corrections**
  ([`bundle_adjust/tests/per_image/corrections.rs`](../../../crates/sfmtool-core/src/geometry/bundle_adjust/tests/per_image/corrections.rs)),
  on the per-image release's scenes through a 60° `SFMTOOL_PINHOLE` with a mild
  barrel spline:
  - the five correction columns match a central difference of the projection
    and point at the image's own slots, on rows and on columns, at a held
    correction and rates and at zero ones;
  - from thirty images with radial corrections (spread `3·10⁻³`) and rates
    (`4·10⁻³`) drawn about a zero mean and 0.1 px of noise, each is recovered to
    25% and 15% of its spread (rms) on rows and on columns, the mean
    rate stays under `10⁻⁷`, the mean correction is zero to rounding and the
    camera's spline moves by under `10⁻⁷`;
  - with the camera's spline released beside corrections that share a common
    part, the camera takes the common part and every image reads its planted
    spline, within 0.3 and 0.5 px at three radii;
  - rates whose mean starts away from zero, planted with a common part of
    `3·10⁻³`, end with their mean at its start to `10⁻⁷` and their differences
    from it recovered;
  - the derived widths recover planted spreads of both fields within
    `[0.7, 1.4]` over forty images with half a pixel of noise, images that do not
    vary derive both floors, and `fixed` widths cover both fields;
  - the re-centring moves the mean correction into the spline and leaves every
    image's spline as it was, an unsolved image's included;
  - an image pulled toward a correction that folds its spline keeps it
    monotone, and one pulled toward rates of 0.8 per short side stops at the
    rolling-shutter guard, each having moved toward its pull; the guard's
    distance is zero without rates and linear in them;
  - the correction flags on with nothing released per image give the solve with
    them off bit for bit, a `SIMPLE_PINHOLE` holds both corrections whatever its
    release, and releasing rates with no scanlines setting is refused;
  - the binding returns held corrections bit for bit, recovers released ones
    about their mean on rows and on columns, reports the four widths and
    refuses each malformed argument
    ([`test_bundle_adjust_rust_bindings.py`](../../../tests/rust_bindings/geometry/test_bundle_adjust_rust_bindings.py)).
- **The bounds on the per-image adjustments**
  ([`bundle_adjust/tests/per_image/bounds.rs`](../../../crates/sfmtool-core/src/geometry/bundle_adjust/tests/per_image/bounds.rs)):
  - on a coupled three-slot system, a step inside its limits is the free
    solution bit for bit; a slot that crosses ends at its bound with the
    others at the minimum given it, which clipping it alone does not give; and
    a slot that crosses only once another is fixed is fixed too;
  - a stored adjustment outside its interval moves to the nearer end, a
    component not released does not, and a solve that runs no round, or an image
    with no observation, keeps it and the pose;
  - the pose that goes with a moved principal point or focal leaves the image's
    points, finite or at infinity, nearly where they projected, and a guard
    narrower than the move keeps the image;
  - an image whose twelve observations are made through a focal 40% short and a
    principal point 0.2 of the short side off ends over four bounds out without
    bounds, and at them with them, the one image reported and on the side it is
    on; a rate and a radial correction past their bounds end at them, the
    correction's mean staying held;
  - an image that starts at its bounds with a good pose comes back inside and is
    not reported; one whose true offset is past its bound ends at it with the
    solve converged and the other images' offsets recovered;
  - an image that sees only points at infinity is held at its bound and every
    point stays a direction;
  - bounds no image reaches leave the solve bit for bit the one without them;
  - an image at a bound gives no sample of that parameter and still gives one of
    the others; the report keeps an image the last round did not solve; and a
    bound that is zero, negative or not a number is refused by the plain solve
    and the passes with nothing moved.
- **Directions carry the `k1` release**: on a scene whose finite cloud sits near the
  optical axis (no `θ³` signal) and whose far field is marked at infinity,
  `opt_k1` recovers the planted curvature — and the same solve with the
  direction observations removed does not.
- **Memory order**: Fortran-ordered inputs to the binding produce the same
  result as C-ordered ones (guards the `to_contiguous!` zero-copy path
  against silent transposition).
- **Binding behavior**: the Python binding reproduces the kernel's
  behavior on analogous synthetic scenes (`tests/rust_bindings/`).
- **Several cameras**:
  - *Parity.* Every single-camera test runs through `BaCameras::shared`, and a
    scene run through an explicit one-entry `BaCameras` matches it to the bit.
  - *Two models.* A scene with a `PINHOLE` and an `OPENCV_FISHEYE` camera,
    images from each, and perturbed poses and points converges to sub-pixel
    reprojection; the same scene with every image read through the pinhole
    does not, which shows each observation is read through its own camera.
  - *Per-camera focal release.* Two releasable cameras with different planted
    focal lengths, both started several percent off, recover each its own focal
    under `opt_f`; with one releasable and one not, the releasable one moves and
    the other comes back bit for bit.
  - *Independent blocks.* Cameras no image uses come back bit for bit under
    every release, whatever their models admit, while the used camera is solved.
  - *Two distortion releases in one solve.* A `SIMPLE_RADIAL_FISHEYE` releasing
    `k1` and a `SFMTOOL_FISHEYE` releasing its spline recover a planted `k1` and
    a planted spline together.
  - *Directions past 90°.* On an equidistant fisheye scene wider than 180°,
    directions observed at `θ = 100°` are kept and recover the rotation
    of an image whose only observations they are; on a perspective camera a
    direction behind the image plane is left out.
  - *The storage decision reads each lens.* A decision over images split
    between two focal lengths measures the level the residuals of both cameras
    give, and decides each track as `bearing_score` does on rays weighted
    through the camera of each sighting's image.
  - *Shape checks.* An index past the camera list, an `image_camera` of the
    wrong length and an empty list are refused with the `BaInputError` that
    names each, before the state moves; so are a `trans`, `uv`, `obs_pt`,
    `protected` or `point_at_infinity` of the wrong length, an observation
    naming an image or point past the end, and a constraint that is not a
    distance, names no reference, names an empty one or one past the images.
    The binding raises `ValueError` for each, and names the camera a refused
    release does not admit.
- **The plain solve**
  ([bundle_adjust/tests/solve.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/tests/solve.rs)):
  - *The given set.* Corrupting an observation that is not included changes
    nothing the solve returns but that observation's residual norm, which is
    still reported at the corruption's size; included, the same corruption
    moves the poses. Leaving an observation out returns, bit for bit, the solve
    over the arrays with it removed, its point's anchor read without it.
  - *The guard.* Over every observation, a guard between the start's clean and
    corrupted residuals keeps exactly the clean ones, reports the corrupted
    ones' norms, and returns the solve over the given set less them, bit for
    bit.
  - *The derived prior.* It runs two rounds over one set and leaves a point
    none of whose observations is given where it was; the same solve over
    every observation, which also runs twice, moves that point.
  - *Cancellation and refusals.* A cancelled `Progress` returns the state it
    was given; so does a cancel that lands as the round opens, before its
    first iteration, with directions not of unit length, free points in
    inverse depth and per-image adjustments of non-zero mean, poses, points,
    cameras and adjustments bit for bit; each refusal of the solve's own
    settings, and a refusal of its arrays, is returned before the state moves.
- **The decision steps**
  ([bundle_adjust/inclusion/tests.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/tests.rs)),
  on synthetic residual norms whose answer is known:
  - *The noise estimate.* On 4,000 Gaussian residuals of per-axis σ 0.5 it
    reads 0.5 within 5%, over four standard errors of a median of that many;
    adding a stuck image's residuals, set-aside mismatches, a set-aside point,
    excluded observations and `+∞` residuals leaves it bit for bit; an image's
    σ is the capture's where its own is smaller or it has too few
    observations in the data, and its own median where that is larger, also
    when most of its observations are set aside; the keypoint resolution
    floors it.
  - *A reconstruction's median noise*
    ([reprojection_noise/tests.rs](../../../crates/sfmtool-core/src/analysis/reprojection_noise/tests.rs)).
    On 2,000 observations with Gaussian keypoint noise of per-axis σ 0.5 it
    reads 0.5 within 0.03; with a twentieth of them moved by about 3 px, a
    tail the gated RMS keeps, it reads 0.5 within 0.035 where the RMS reads
    over 0.62; it is `None` where no
    pixel is finite; and it reads points at infinity through their bearings,
    where the gated RMS, which leaves them out, has nothing to read.
    A cancelled measurement returns `Cancelled`, and the edited value keeps
    nothing from it, measures on the next call, and keeps that answer for
    a version that shares its base
    ([edited/tests.rs](../../../crates/sfmtool-core/src/reconstruction/edited/tests.rs)).
  - *The image classes.* A misplaced image, nearly all of whose residuals are
    within five of its own σ, is stuck at the capture's σ, and the next pass's
    σ no longer counts it; an image with five observations far off is
    unconstrained, one with six stuck, one with none unconstrained, and one
    whose residuals are all `+∞` stuck; over repeated calls with shares of
    45% to 62% the margin changes the class twice where no margin changes it
    four times; an image of 10 observations, 8 set aside, is fitting and one
    with all 10 set aside stuck, not unconstrained, and excluded observations
    and points do not count.
  - *The mismatch test.* Only observations of fitting images and included
    points are set aside, a `+∞` residual among them; set-aside observations
    that fit are re-admitted in a stuck image, an unconstrained image and of a
    set-aside point, and an excluded one keeps its state; an image of seven
    observations that loses two to the test stays fitting and gets both back
    once its residuals are small; each image's σ sets
    its bound; over residuals stepping across 5σ the margin sets aside and
    re-admits once each where no margin flips at every step.
  - *The track test.* A point with one consistent observation is set aside,
    whether the others are far off, set aside or not valid; an observation of
    a stuck image counts; each image's σ is read; re-admission waits for the
    margin; a constrained point is never set aside and a set-aside one is
    re-admitted, and a `constrained` mask not one per point is refused.
  - *Protected observations, points at infinity and no σ.* A protected
    observation is never set aside, and a set-aside one or its point is
    re-admitted; observations of points at infinity count in an image's share
    but not toward placing it, and are set aside and hold tracks like any
    other; with every residual `+∞` there is no σ and no step changes
    anything.
  - *Refusals.* Each step refuses each array of the wrong length, index out of
    range, invalid residual norm, noise level and setting out of range, and
    writes nothing when it does.
- **The resection of stuck images**
  ([bundle_adjust/inclusion/resection/tests.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection/tests.rs)),
  on four images of 100 finite points and 10 points at infinity, their pixels
  within 0.2 px of the true projections:
  - An image moved 20° and 1.4 scene units from its pose is brought back
    within 0.05° and 0.01 and kept, from no observation within the test to all
    of them, its directions counted by the keep test and not by the RANSAC;
    no other image moves.
  - An image classed stuck at the pose its pixels came from keeps that pose
    bit for bit: the new pose fits no more.
  - A displaced image half of whose observations of finite points are
    scattered keeps its pose, reported `StillStuck`: the true pose fits 60 of
    its 110 observations, more than the old but under 0.6 of them. At a
    `keep_fraction` of 0.5 the same pose is kept.
  - An image whose observations are all set aside as mismatches is resected
    from them.
  - Observations the caller excluded, of points the caller excluded and of
    points set aside as inconsistent, made to fit a decoy pose and
    outnumbering the rest, are not read: the image comes back to its own pose.
  - An image of 10 correspondences is reported not attempted at the default
    floor, with its counts, and resected at a floor of 8; an image of
    scattered pixels finds no consensus; neither moves.
  - An image with its own focal, principal point and rolling-shutter rates,
    read on the camera's scanlines, is brought back within 0.05°.
  - One thread and four give the same report and poses bit for bit.
  - Cancelled before the call, nothing moves; cancelled after the first image
    on one thread, the first is kept and the second keeps its pose.
  - With no capture σ nothing is attempted.
  - Each array of the wrong length, index out of range, noise level,
    `inlier_sigmas`, `keep_fraction` and camera column the solve refuses is
    refused, and nothing moves.
- **The passes**
  ([bundle_adjust/inclusion/passes/tests.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes/tests.rs)),
  on ten images of 150 finite points and 10 points at infinity, their pixels
  within 0.3 px of the true projections:
  - An image moved 20° and 1.4 scene units, which the first pass's solve on
    its own leaves over 19° off, its guard setting aside every observation of
    it, is classed stuck by the first pass, resected and kept by the
    second, and fitting after it; the passes settle in three, within 0.005° of
    the passes' answer from the true state.
  - An image whose every observation is a random pixel is stuck on every pass
    after the first and its resection finds no pose; its observations stay
    included but the guard keeps over nine in ten of them out of the last
    solve, and the other images end within 0.06° of their true rotations,
    where one solve over every observation leaves them over 0.3° off.
  - Twenty-five observations moved 12 px, one of a point at infinity, are set
    aside by the first pass and never re-admitted; at the end they and nothing
    else are set aside, within 0.001° of the passes from the true state with
    them excluded.
  - A point moved 2 scene units is set aside by the first pass,
    re-triangulated and re-admitted by a later one, and ends within 0.01 of
    the answer from the true state. The re-triangulation alone moves the
    set-aside points it can place from fitting images and no other point, and
    leaves a point with one such observation where it was.
  - From the true state the passes settle on the third pass, the first to read
    the last loss scale, each pass setting nothing aside, moving no image more
    than 0.03° and reading σ within 0.15 to 0.20 px.
  - From a perturbed start with one loss scale, σ falls by over half in the
    first pass, which does not settle though it changed nothing; the second
    settles. With `settled_sigma_fall` 1 the first settles, and with the three
    default loss scales the third.
  - A displaced image half of whose observations are scattered, resected at
    a `keep_fraction` of 0.3, is kept by the second pass and left stuck by its
    solve; every later pass reports it not resected again and resects
    nothing, and it ends within 0.1° of its true rotation.
  - An observation and a point the caller excluded keep their entries, are
    never solved over and the point is not moved; a protected observation
    moved 10 px stays included and solved over, where unprotected it is set
    aside.
  - One pass with every step off is the plain solve at the start's σ, bit for
    bit, and ends at the pass limit.
  - One pass with mismatches to set aside ends at the pass limit; a solve's
    degenerate exit and a start with no residual end `Degenerate`, the poses and
    finite points unmoved bit for bit.
  - Cancelled before the call nothing moves and no solve runs; cancelled as
    the second pass begins, the state and inclusion are those of one pass.
  - One thread and three give the same state, reports and inclusion bit for
    bit, with an image resected.
  - Twelve observations moved 7.5 px and twelve moved 20 px are all set aside
    with no set-aside floor, and only those moved 20 px at a floor of a
    sixtieth of the image, 10.7 px, and nothing else. With the pixels and the
    camera of every other image four times the size the same twelve are set
    aside, though 7.5 px is 30 px there. With the whole capture 4 and 32
    times the size they are the same twelve again, where a floor of 10.7 px at
    4 times the size sets others aside too
    ([passes/tests/set_aside_floor.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes/tests/set_aside_floor.rs)).
  - Each refusal of the inclusion's lengths, a pass setting (with
    `set_aside_floor_fraction` and `settled_sigma_fall`), a step setting (with `keep_fraction`) and the
    solve's input comes before anything moves.
  - Through the binding, on the seoul bull ground truth `_v02` with its own
    pixels, every image but the first turned 0.2° and three turned 20° and
    moved: the passes resect, settle and leave every image within 0.15° of
    the reference
    ([`test_bundle_adjust_in_passes_rust_bindings.py`](../../../tests/rust_bindings/geometry/test_bundle_adjust_in_passes_rust_bindings.py)).

## Points at infinity

There is one solve, not two: direction handling is a per-point branch
inside it, so with nothing marked the solve *is* the finite-only solve.

A point at infinity is a pure direction: its observations depend on the
observing image's rotation and its camera's model, never on any
translation. Supplying far-field tracks as directions therefore pins
rotations (and, under `opt_f`, the focal) without touching the
depth/translation side of the solve — exactly the coupling that lets a
near-planar or low-parallax scene trade rotation bends against a wrong
focal.

### State and inputs

- A per-point mask `point_at_infinity: &[bool]` (`n_pt`) marks direction
  points. A marked point's `X_p` slot holds a **world-frame direction**;
  the kernel normalizes it on input and returns it normalized. `NaN`
  directions are allowed and behave like `NaN` finite points (invalid
  until the passes re-estimate them). An absent mask (binding: `point_at_infinity=None`)
  is normalized to an all-`false` mask at the entry point, and an all-`false`
  mask skips every direction branch — so both are exactly the finite-only
  solve.
- Directions live in the same `points` array; the mask is the only
  distinction. The caller's array is not modified: the representation each
  point ended with comes back as the result's own `point_at_infinity`, which
  is the input mask unless a free point crossed (see "Point constraints").

### Residuals and derivatives

A direction projects like a point at infinite depth: `uv_pred =
ray_to_pixel(R_i · d)`. The residual is the same pixel difference as a
finite observation — same units, same soft-L1 loss, same guard.
Whether a direction is "in front" is model-aware, like the finite in-front
measure: for the perspective family it is `(R_i · d)_z < 0` (canonical −Z
forward), and for a ray-path model, whose domain runs past `θ = 90°`, it is
that `ray_to_pixel(R_i · d)` is defined, so a direction a wide fisheye sees past
90° off-axis is in front. A round reads the same measure it reads for a finite
point, the range `‖R_i · d‖ = 1` for a ray-path model, against a floor of zero,
and the domain test is the residual. A behind-camera or out-of-domain direction
contributes the standard `(1e6, 0)` penalized residual with a zero Jacobian row.

- **Parameters.** A direction perturbs in the 2-DOF tangent plane of the
  unit sphere: `d ← normalize(d + B(d) · δ)` with `B(d)` an orthonormal
  basis of `d⊥` rebuilt at each linearization. Its Schur block is 2×2
  where a finite point's is 3×3; the translation Jacobian block is zero;
  the rotation block is `−[R·d]ₓ` composed with the same projection
  Jacobian as finite points, and the `opt_f` derivative applies
  unchanged.
- **Translation observability.** Infinity observations constrain no
  translation, so an image's `δt` is pinned at zero when no surviving
  observation of it carries a translation Jacobian: every direction, free or
  held, carries none, while a finite point does whoever owns it (a held finite
  point and a ranged point at a finite distance included). Its rotation still
  updates, and its pivot is its own centre, which stays where it is to the
  rounding of the pose, so `t` changes with `R`. A point held at a distance
  from that camera's centre therefore keeps the place it is measured from.
  Without the pin the reduced camera system would carry a zero-curvature
  translation block. The `min_obs` degenerate-exit floor is independent of that
  and counts **every kept observation**, finite and direction alike: it
  measures whether the round retained enough evidence to solve on, and a
  direction constrains the rotations and its camera's lens parameters just as a
  finite observation does. A directions-only observation set therefore runs at
  the default floor.

### Selection and re-estimation

- **A round's selection** treats direction observations exactly like finite
  ones (the guard, the invalid residual); the in-front check is the
  model-aware test above, against a floor of zero, the in-front floor's
  value at zero inverse depth.
- **Re-estimation (the passes, between solves).** Where finite points
  retriangulate, a direction re-estimates in closed form as the
  normalized mean of its observations' back-rotated rays
  `R_iᵀ · pixel_to_ray(uv)` at the current rotations. A direction track
  with fewer than 2 observations becomes `NaN`, mirroring finite tracks. Both
  families are one call of the retriangulation operation with the
  adjustment's settings (marks on, few absent, every other rule off), see
  [triangulation-rules.md](../reconstruction/triangulation-rules.md).

### Binding

`bundle_adjust_solve(..., point_at_infinity=None)` — optional `(n_pt,)` bool
array. The returned `points` rows of marked points are unit directions.
All other shapes, validation, and outputs are unchanged.

### Testing requirements (additional)

- **Regression**: an absent mask and an all-`false` mask agree bit for bit
  on the existing synthetic scenes (the entry point's normalization), and
  appending a marked direction row that no observation references leaves
  every finite result bit-identical (the direction branches stay inert when
  their flag is unset — the guard on the single-loop reduction).
- **Direction fixpoint and recovery**: noiseless direction observations
  stay put; perturbed rotations recover ground truth against a far-field
  direction set to sub-pixel reprojection.
- **Rotation lock under `opt_f`**: on a synthetic low-parallax scene
  (near-planar finite cloud) where a focal started well off converges
  wrongly without directions, adding far-field direction tracks recovers
  the true focal.
- **A centre nothing reads**: an image observing only directions keeps its
  camera centre, to the rounding of the pose, while its rotation refines.
- **Re-estimation**: a `NaN` direction with ≥ 2 observations, which the
  track test sets aside, is reborn by the passes' re-triangulation as the
  mean back-rotated ray (`nan_direction_reborn_as_mean_back_rotated_ray`).
- **Memory order and binding parity** as for the kernel above.

## Point constraints

`point_at_infinity` says what a point's coordinate *is*; `constraints` says who
*owns* it. The two are orthogonal, and every point carries one of three
constraints.

- **Free.** The solve owns the point. Under `FreePointPolicy::cross` it is
  solved in inverse depth and its representation is whatever its rays support
  at the geometry the solve ends at, decided once at the end; with the policy
  off it keeps the representation the caller handed in.
- **Ranged.** The caller owns one number, the point's distance `r` from a
  reference it names; the solve owns the direction. The point is `X = O + r · d`
  with `d` a unit vector, and `d` is its only parameter -- two degrees of
  freedom on the sphere. `r = ∞` needs no reference and is exactly a direction.
- **Held.** The caller owns the point. Its coordinate, finite or direction, is
  fixed for the whole solve. Its observations still form residuals and still
  feed the camera and lens blocks, but the point has no parameters and no Schur
  block, and the re-estimation skips it.

The constraints nest: a held point is a ranged point that has also given up its
direction, and a ranged point at an infinite distance is what the mask alone
calls a marked point. `protected` stays orthogonal to both, being about whether
an observation can be set aside, not about whether a point can move. The
guard, the in-front floor and `min_obs` treat a ranged or held point's
observations exactly like any other's.

A caller states only the points it owns, and leaves the rest free:

```rust
let mut cons = PointConstraints::all_free(points.len());
cons.hold(survey_marker);                        // known in the solve's frame
cons.constrain_distance(spire, 1045.0, Some(DistanceReference::Image(shot)));
cons.constrain_distance(sky, f64::INFINITY, None);  // a bearing, no reference
bundle_adjust_solve(&BaCameras::shared(&cam, quats.len()),
                    quats, trans, points, uv, obs_img, obs_pt,
                    None, &vec![true; uv.len()], sigma_px, Some(&cons),
                    FreePointPolicy { cross: true },
                    None, DEFAULT_PROTECTED_LOSS_SCALE, None,
                    true, false, false, false, false, false, false, false, None,
                    &BundleSolveOptions::new(8.0), &Progress::none())?;
```

An absent `constraints` is every point free, and with `FreePointPolicy::NO_CROSS`
(`cross = false`) every free point keeps the representation it is handed in,
as the sections above describe. The Rust interface is
[bundle_adjust.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust.rs)
(`PointConstraint`, `PointConstraints`, `DistanceReference`, `FreePointPolicy`,
`FreePointDecision`);
the Python binding takes the same three constraints as flat per-point arrays
(see [Bindings](#bindings)), and a reconstruction carries them in the `.sfmr`
constraint triple (see
[Per-point constraints](../../formats/sfmr-file-format.md#per-point-constraints-optional)).

### Free points: inverse depth and the storage decision

```rust
pub struct FreePointPolicy {
    pub cross: bool, // solve free points in inverse depth and decide them
}

impl FreePointPolicy {
    pub const CROSS: FreePointPolicy;    // the default
    pub const NO_CROSS: FreePointPolicy; // the opt-out: the caller's representation stands
}

pub struct FreePointDecision {
    pub sigma_px: Option<f64>,   // the level measured at the end; None: no finite observation
    pub observation_count: usize,
    pub outlier_count: usize,
    pub decided: bool,           // the test was read (a level, and not cancelled)
    pub converged: bool,         // the final round met its convergence test
    pub to_finite: usize,        // free points handed in as directions, stored finite
    pub to_direction: usize,     // free points handed in as positions, stored as directions
    pub unscored: usize,         // free points with too few kept observations to score
}
```

Under `cross` every free point is solved in **inverse depth**, so that within a
round it can move between a near position and infinity, and whether it is
stored as a position or as a direction is decided once, at the end of the solve,
by the point-or-bearing test
([batch-triangulation-api.md](../reconstruction/batch-triangulation-api.md)
§ "Point or bearing") at the noise level the final round's residuals measure.
`BundleAdjustment::free_point_decision` reports that decision; it is `None`
with the crossing off, and when the solve exits degenerate (see "The
kernel"), since no final round was solved to measure a noise level on. A free
point that ends as a direction comes back as a unit row, as any direction
does. Ranged and held points keep their own parametrisations and are not
decided.

The crossing is the default, `FreePointPolicy::default()` being
`FreePointPolicy::CROSS`, so every caller in the crate crosses unless it states
otherwise: `rotation_init`, `grow_reconstruction` (whose `GrowOptions::
free_points` carries the switch), the reconstruction-level adjustment (whose
`BundleAdjustOptions::free_points` carries it) and through that `sfm xform
--bundle-adjust` and the viewer's Bundle Adjust. Each of those but
`rotation_init` lets its own caller opt out with `FreePointPolicy::NO_CROSS`:
`--bundle-adjust cross=off`, the Bundle Adjust dialog's crossing checkbox, the
`bundle_adjust` wire tool's `free_points_cross`, and the bindings'
`free_points_cross=False`. The default is the module's rather than each
caller's because the decision is the representation every consumer of a
reconstruction should read: a caller that holds the representation it was
handed is the one making a choice, and it says so.

The kernel says what the decision did through its `progress`, after the
rounds: `free points decided at noise 0.412 px: 3 to finite, 25 to directions`,
with `, 2 not scored: too few kept observations` appended when some free
points could not be scored, `; the final round stopped on its iteration
budget` when the final round ran out of iterations, and `; the final round
settled with a distortion held at its step guard` when it settled at the guard
(see "Termination"), or `free points not decided: the final round kept no
observation of a finite point`. `sfm xform --bundle-adjust` prints its own line from the returned
decision instead (`Free points decided at 0.412 px: …`, without `noise`).

#### The parametrisation

A free point is an anchor `a`, a unit direction `u` and an inverse depth
`ρ ≥ 0`, with the point at `a + u/ρ`. Its observation from image `i` projects
the ray

```
p̃ = R_i·(u + ρ·a) + ρ·t_i
```

which is `ρ·(R_i·X + t_i)`, a positive multiple of the camera-frame point, so it
projects to the same pixel and lies on the same side of the camera. At `ρ = 0`
it is `R_i·u`, the direction's own ray. Every projection, Jacobian and lens
column the solve reads is homogeneous of degree zero in the ray, so the solve
reads `p̃` directly and never forms the point. This is the parametrisation of
the test's own point fit (`fit_point_and_bearing`).

- **Parameters.** `u` perturbs in its 2-DOF tangent plane, `u ← normalize(u +
  B(u)·δ)`, as a direction does, and `ρ ← ρ + δρ`: three slots, the same as a
  Euclidean point's, so the point block stays 3×3 and the Schur complement is
  unchanged in shape.
- **Jacobian.** With `J` the projection block at `p̃`, the rotation block is
  `−J·[p̃ − ρ·x]ₓ` for a camera whose pivot is `x`, the translation block
  `ρ·J`, the point block
  `[J·R_i·b₁, J·R_i·b₂, J·(R_i·a + t_i)]`, the last column being the anchor as
  image `i` sees it, and the lens columns are read at `p̃` unchanged. All are
  analytic and are checked against a central difference, at `ρ = 0` included.
- **The bound.** `ρ` is clamped at zero inside the damping ladder, as the point
  fit clamps it. A step that would take a positive `ρ` below zero stops it at
  zero. A point already at zero whose gradient asks for a negative `ρ` has its
  `ρ` column dropped for that iteration, before the reduced system is formed,
  so it is eliminated over its two tangent slots as a direction is and the
  camera step is not solved as though it could pass through infinity. A point at
  zero whose joint step still goes below zero takes the step in `u` alone. An
  accepted state never holds a negative `ρ` (asserted in debug builds). Without
  the bound, rays that diverge would be fitted by a negative `ρ`, a point
  behind the cameras.
- **The anchor.** The centroid of the centres of the images observing the
  point, one term per observation, at the poses the round starts from, and
  fixed for the round. A point that sits exactly on its anchor has no
  direction from it and is solved as a position for that round.
- **In and out of the round.** Outside a round the arrays hold the ordinary
  representation, which is what a round's selection, the re-estimation and
  the caller read: a position `X` enters as `u = (X − a)/‖X − a‖`,
  `ρ = 1/‖X − a‖`, a direction `d` as `u = d`, `ρ = 0`, and the round hands
  back a position where `ρ > 0` and the direction `u` where `ρ = 0`. Soft-L1,
  the guard and protection apply exactly as to any other point.
- **Translation observability.** A point at `ρ = 0` carries no translation
  column, as a direction does not, so an image is pinned as before when none of
  its kept observations carries one, re-read every iteration rather than once a
  round since `ρ` moves.
- **Re-estimation between solves.** The passes re-triangulate each point
  they set aside before the next solve (see "The passes"), and a free point
  starts that solve from whichever of three states fits the observations they
  read best: the state the last solve left it in, its midpoint over those
  observations, and its mean ray at `ρ = 0`. The fit is the sum over them of
  the squared residual capped at the passes' mismatch bound,
  `set_aside_sigmas · σ`, and a tie keeps the earlier state in that order. A
  state in the other representation than the last solve left is taken only
  when at least the track test's `min_track` of them reproject under that
  bound from it, the number the track test needs to re-admit the point;
  otherwise the last state stands. A point with no estimate (`NaN`) takes its
  midpoint, or its mean ray where that costs less, with no such condition,
  since it has no representation of its own to keep. The midpoint is read with
  `cheirality` on, so one that lands behind an observing camera is the mean
  ray ([triangulation-rules.md](../reconstruction/triangulation-rules.md)); a
  track with fewer than two usable observations has no estimate and is `NaN`,
  as any track is. That is a starting value, not a decision: the next solve
  moves `ρ` from there. Neither closed form is right for every track. The
  midpoint of nearly parallel rays can land near the cameras, where its
  residuals put the whole track past the bound, so a far point the solve has
  just fitted is kept as fitted; the mean ray of a near point is off by its
  parallax, so a point handed in as a direction whose rays fan out starts the
  next solve at its midpoint and is solved there. The capped sum reads the
  track the way the mismatch test will, so a single gross outlier costs no
  more than any other observation the test will set aside. The condition on a
  change of representation is for a rough start, where every state leaves
  most of a track past the bound and the mean ray can cost least by bringing a
  single observation under it: the track would then fit too thinly to be
  re-admitted. These rules were chosen for the trim schedule's
  re-triangulation between rounds, which the adjustment ran before the
  passes, and measured there: on the seoul bull `sift_files` solve from 1° and
  5% at five iterations a round, without the condition 62 positions became
  directions at the second round and 60 of them came back unscored and were
  reset to their input rows; with it 3 became directions and none was reset.
  The result held 9 directions either way, with a median residual of 2.814 px
  and 1,660 observations under 4 px against 2.819 px and 1,656 without the
  condition; the Kerry Park solve and the Kerry Park ground truth from the same
  start stored the same 225 and 27 directions either way.

#### The storage decision

After the last round, the level `σ` is measured with the estimator of the stored
measure: the RMS per-axis residual over the final round's kept observations
of finite points at the state the solve ended at, each camera's residuals gated
at `OUTLIER_GATE` robust spreads, no degrees-of-freedom correction, never under
the cameras' keypoint resolution
([batch-triangulation-api.md](../reconstruction/batch-triangulation-api.md)
§ "The measured noise level"). A direction's residuals are left out. Each free
track with an estimate is then scored over the same set: the observations of it
the final round kept, with rays and noise weights from `observed_ray` through
the camera of each observing image as the solve ended, and `is_finite` at
`DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD` decides:

- **A finite verdict** keeps the position the solve placed where `ρ > 0`. Where
  the solve left the point at `ρ = 0`, it is placed at the test's own point fit
  (`fit_point_and_bearing` with the default soft-L1), where that point lies in
  front of every observing camera; otherwise the direction stands.
- **A bearing verdict** stores the bearing the test fits, where that bearing
  lies in front of every observing camera, whether the solve left the point at
  a position or at `ρ = 0`: the stored bearing does not depend on which side of
  the bound the solve's own fit ended. A bearing behind a camera describes no
  sighting there, and what the solve left stands.
- **Too few kept observations to score.** A free point whose kept
  observations give fewer than two usable rays -- the caller, the guard or the
  in-front floor left out the rest -- is not scored. It is stored in the
  representation the caller handed it in: as the solve left it where that is
  the same, and as handed in where the rounds moved it to the other, so that a
  point the test never read is never stored in a representation nothing
  chose. A point handed in with no estimate (`NaN`) is not read, and comes
  back as it went in, since the solve re-estimates no point. It is counted in
  `unscored` and in neither `to_finite` nor `to_direction`.

The decision reads the observations the solve fitted and nothing else. An
observation the caller, the guard or the in-front floor left out changes
neither a verdict nor a stored bearing, so an outlier left out does not pull a
bearing off or turn it finite, and a track whose observations the guard left
out as junk is not stored as the bearing that best fits that junk. The level and the scores are
then read from one set of observations at one state.

`residual_norms` are read after the decision, at the representation stored,
over every supplied observation as always; the kept set and its counts are the
solve's and the decision does not change them. A solve with no kept observation
of a finite point at the end has no level and decides nothing (`sigma_px:
None`); nor does a cancelled one; each free point is then stored as the solve
left it, a position where `ρ > 0` and a direction where `ρ = 0`, and `unscored`
is zero. `to_finite` and `to_direction` count the free
points stored in the other representation than the caller handed in.

The decision changes representations without refitting the poses. A point the
solve left at `ρ > 0` and the decision stores as a bearing leaves poses that
were fitted to it as a finite point: re-solving the result of the clean
[Kerry Park ground truth](../../../test-data/images/kerry_park/kerry_park_ground_truth_v01.sfmr)
with the crossing off, every point held in the representation the decision
stored, lowers its cost by 17.3 noise units and takes the scores of the six
far points the decision made finite
([measurements](bundle-adjustment-measurements.md#the-default-schedule-against-the-crossing-between-rounds))
back under the
threshold of 25, to 18.8 to 24.2. No refit follows the decision, because a solve
that carries a point in the representation just chosen is the direction bias
described below ("Why inverse depth"), which pulls each score toward the side
it was put on; the poses the inverse-depth solve leaves are the ones fitted with
no representation imposed.

#### Why inverse depth

The alternative, called the crossing between rounds, carries each free point
as a position or a direction for a whole round and re-decides it on the test
between rounds. It is rejected because the geometry of a round is then solved
with the point in the representation it has, and the solve fits that
representation: a borderline track's score moves toward the representation it
starts in, so the track keeps it, and one round bends the poses to fit a far
track as whichever it is given. A marginal track needs several rounds to
settle. A round that stops on its iteration budget far from convergence
measures a level that is mostly pose error, makes points with a depth
directions at it, and the next round bends the poses to fit them
([measurements](bundle-adjustment-measurements.md#the-crossing-between-rounds)).

In inverse depth `ρ = 0` is a value the solve can reach, so a point carries no
representation through a round and the poses are not fitted to one chosen
before it; a far point stays well conditioned because its inverse depth is
close to linear in the observations; and nothing is decided at a round
boundary, so a rough round cannot demote anything. On synthetic far tracks
spanning the threshold, the verdict at the result agrees with the verdict at
the true poses on more tracks solved in inverse depth than carried as positions
or as directions. On the trim schedule the adjustment ran before the passes,
over the four inputs of the point-or-bearing work, every converged solve stores every point as the test at
the level the decision read says; read at the result's own level, the Kerry
Park solve disagrees on 2 to 10 points, where the crossing between rounds left
27 to 34
([measurements](bundle-adjustment-measurements.md#the-default-schedule-against-the-crossing-between-rounds)).

#### Decisions

**Translation observability needs only the pinning directions already had.** For
`ρ > 0` the translation column is the Euclidean point's (`ρ·J` at `p̃ = ρ·p_cam`
is `J` at `p_cam`), and the Schur complement is invariant under an invertible
reparametrisation of a point, so the reduced camera system is the Euclidean one
up to the Marquardt damping; on the images observing the most far points the
translation blocks of the two agree to the printed digits
([measurements](bundle-adjustment-measurements.md#translation-observability-in-inverse-depth)).
Only `ρ = 0` exactly makes the column zero, and that is the case the existing
pin covers; no damping that reads the column's size is needed.

**The anchor is re-read at the start of every round.** The anchor only chooses
the parametrisation, but the bound at `ρ = 0` and the singularity at the anchor
are places a point cannot move through, and an anchor left at the input poses
can sit away from cameras a rough start has moved. Because a round reads a
position at its start anyway, `ρ` keeping its meaning across rounds buys
nothing. Measured under the trim schedule the adjustment ran before the
passes, from starts up to 1° and 5% the two choices stored the same
representation for every point and agreed on the median residual to 0.001 px;
from 4° and 20% the anchor left at the input poses stopped the second round
early and kept fewer observations under 4 px
([measurements](bundle-adjustment-measurements.md#re-reading-the-anchor-every-round)).

**The decision is read at the end of an unconverged solve too.** A final round
that stops on its iteration budget measures a level that still carries pose
error, which errs toward a direction, and `converged: false` says so. Not
deciding, storing each point as the solve left it, is further from the
converged answer at every budget measured: noise puts the best `ρ` of a far
point above zero about half the time, so the solve's own `ρ` leaves nearly
every far point finite. A rule that decided only after convergence would also
leave undecided a run whose level has already settled at the converged one
([measurements](bundle-adjustment-measurements.md#deciding-at-the-end-of-an-unconverged-solve)).

**At the default budget an unconverged end is rare, and its level is the
converged one.** Every caller runs 60 iterations a round. Of 48 solves of
thirteen inputs through the reconstruction-level adjustment, with the lenses
released, 6 end with an unconverged final round, none of them from a clean
start, and in each the level is within 2% of the level the same input reaches
when every round converges
([measurements](bundle-adjustment-measurements.md#unconverged-ends-at-the-default-budget)).

**At short budgets the remaining error is the unconverged state.** At 5 to 20
iterations a round, deciding at the converged level instead of the measured one
removes a small part of the disagreement with the converged solve; the rest
comes from poses and points that are not yet the converged ones, which no level
corrects. Deciding at the previous round's level or at a median-based level, or
never demoting a point handed in as a position, disagrees more. Running the
last round once more disagrees a little less in total but more on some inputs,
and far more on a solve that has collapsed; what it approximates is a larger
`max_iters`, which is the caller's to choose
([measurements](bundle-adjustment-measurements.md#remedies-at-short-budgets)).
So the decision is read at the final round's measured level whether or not that
round converged, `converged: false` and the progress line saying when it did
not.

**`converged` reports how the final round ended, not success.** It says whether
the final round met its convergence test, rather than stopping on its iteration
budget or settling with a distortion held at its step guard, and a solve that
has collapsed meets it as readily as one that has recovered, so its points are
decided all the same. A collapse shows in the final round's kept count and the
median residual, not in
`converged`, and it is not specific to the crossing: with the crossing off the
same rough starts collapse too
([measurements](bundle-adjustment-measurements.md#collapsed-solves-that-report-convergence)).
`FreePointDecision::observation_count` is the number of observations the level
was measured over, which a caller can set against the number it supplied.

**Rough starts with the lenses released.** The crossing changes which rough
starts the reconstruction-level adjustment recovers from, in both directions,
and with every lens released neither setting recovers reliably from 4° and 20%
([measurements](bundle-adjustment-measurements.md#rough-starts-with-the-lenses-released)).

**Cost is the solve's own.** The crossing changes how many iterations the
rounds take, not what an iteration costs: an iteration costs the same in either
parametrisation, and the re-estimation and the decision under the crossing add
hundredths of a second a round on the dino global solve. Over the callers
and inputs measured the solve with the crossing takes 0.43 to 2.68 times the
time it takes with the crossing off, and the slower runs are the ones whose
rounds take more iterations
([measurements](bundle-adjustment-measurements.md#cost)).

**Inverse depth is the crossing, not a second switch.** The two halves are not
useful apart. Inverse depth without the decision stores the solve's own `ρ`,
which leaves almost every far point finite (see the decision at an unconverged
end, above), and a decision on a point carried through the solve as a position
or a direction reads the score that representation has pulled toward itself
("Why inverse depth"). With the switch off every free point keeps the
representation it is handed in, which is what a caller that opts out relies
on.

**The level is measured, not the loss scale.** The loss scale is a setting,
chosen before the final residuals are measured, and one setting runs over
captures whose noise differs fivefold: the levels the decision read on the
clean inputs, under the trim schedule the adjustment ran before the passes,
ran from 0.19 px on the Kerry Park solve to 1.05 px on `dino_dog_toy`. The
level comes from the final round's kept observations, the residuals the solve
has just minimised, from which the decision steps between solves set a gross
outlier aside, and the gate bounds what one they pass can add. The level
`sfm analyze --depth-reliability` reports for a result is the stored measure
over every observation, including those the adjustment left out, so it can be
higher than the level the decision read, and a
point it lists as disagreeing with its stored representation can be one the
decision stored as the test said
([measurements](bundle-adjustment-measurements.md#disagreements-left-at-a-converged-end)).

### Ranged points: a direction at a distance

A reference is a function of the camera poses, never a fixed world coordinate:
the adjustment's gauge is free, so a distance measured from a point the cameras
can move away from constrains nothing about the cameras. The two forms are one
image's camera centre, `O = C_k = −R_kᵀ · t_k`, and the mean of a set of them,
`O = (1/|K|) · Σ_{k∈K} C_k`, a capture station whose frames sit close together
and none of which is the survey point on its own.

Residual and derivatives at a finite `r`:

- `uv = ray_to_pixel(R_i · X + t_i)` with `X = O + r · d`, the finite
  projection with the point's position substituted. The caller's row of
  `points` is a position, read as `d = normalize(X − O)` at the round's poses,
  so a row that does not sit at exactly `r` from the reference is snapped onto
  the sphere the distance names; the row written back is `O + r · d` at the
  poses the round settled on.
- **Point block.** `d` perturbs in its 2-DOF tangent plane exactly as a
  direction does, and the block is `r · J_X · B(d)` with `J_X = ∂uv/∂X` the
  finite point's position Jacobian. Its Schur block is 2×2.
- **Observing camera's block.** The rotation, translation and lens blocks of a
  finite point at `X`, unchanged.
- **Reference images' blocks.** `X` moves with `O`, so every observation of the
  point also contributes `J_X · ∂C_k/∂(pose_k) / |K|` to image `k`'s camera
  block for every `k ∈ K`, with `∂C_k/∂δt_k = −R_kᵀ` and
  `∂C_k/∂δθ_k = −R_kᵀ · [x_k]ₓ`, the derivative of the centre of a camera that
  turns about the pivot `x_k` of its own frame. The second is zero for an image
  whose pivot is its centre. Where
  the observing camera is itself in `K` the two contributions land in the same
  block and add. A reference image no surviving observation touches has no slot
  in the round's reduced system, so the round holds it fixed and its centre
  enters `O` as a constant.
- **At `r = ∞`** every one of these is the direction case: the point block is
  the tangent Jacobian, the translation block and the reference blocks vanish,
  and the re-estimation returns the normalized mean of the back-rotated rays.

Because `r` is held in the solve's own units, ranged points carry metric scale
into an adjustment that otherwise has none: several ranged points on one
reference set fix the scale gauge, and a distance that disagrees with the
caller's other scale evidence shows up as residual rather than being absorbed.
The converse is worth expecting: a solve carrying one distance moves the whole
reconstruction under it until the scale fits.

The passes' re-estimation of a set-aside point between solves keeps `r` and
re-solves `d` through the retriangulation operation's `distance` rule at the
origin the reference resolves to at the poses the last solve left
([triangulation-rules.md](../reconstruction/triangulation-rules.md)).

### Held points: residuals without parameters

A held point's observations project exactly as any observation of its
representation does, and the camera Jacobian blocks are formed the same way. The
point's own Jacobian block is absent: nothing is accumulated into a point block,
no Schur complement is taken for it, no update is back-substituted, and its
coordinates are copied through to the output untouched. A held direction row is
normalized on input like any direction row; a held finite row passes through as
it came.

The guard and the decision steps apply to a held point's observations as to
any other's; a held point does
not make an observation `protected`, and a caller that wants both marks both. A
held point that loses every observation contributes nothing and is still
returned unchanged. An image observing one held finite point and otherwise only
directions keeps its translation live, which is what a surveyed landmark is for.

### Testing requirements (additional)

- **Parity**: on a fixture mixing finite points, directions and protected
  observations, an absent `constraints` and an all-free one under
  `FreePointPolicy::NO_CROSS` agree on every output field to the bit (poses,
  points, focal, residual norms and the reported representation), and neither
  reports a storage decision.
- **The crossing off**: under `FreePointPolicy::NO_CROSS`, on a fixture with a
  released focal, directions, a far track, pixel noise, perturbed poses,
  protected observations, a held point and a ranged one, sums over the points,
  poses, residual norms and focal match values recorded for the fixture, to
  `1e-12` relative (so that a platform's `libm` rounding a transcendental
  differently in its last place does not fail it), and every marked point comes
  back in the representation it went in with. A change to what the kernel
  computes with the crossing off is a change to those recorded values.
- **The ranged Jacobian**: the analytic blocks of every observation, assembled
  into a dense Jacobian, match a central difference of the whole residual
  vector on a small ranged scene, with the reference image apart from the
  observers, among them, and as the mean of two.
- **The inverse-depth Jacobian**: the same check for a free point in inverse
  depth, in every pose slot and in `(δ₁, δ₂, δρ)`, at a finite `ρ` and at
  `ρ = 0`, where the difference reads both sides of the bound and the
  translation columns are exactly zero.
- **The bound**: a track whose rays diverge, so that the best inverse depth is
  negative, comes out of a round's solve a unit direction in front of every
  observing camera, from a finite start and from a direction; the solve asserts
  in debug builds that no accepted `ρ` is negative, which the test trips when
  the clamp is removed.
- **Both directions**: a near cloud started at infinity comes back finite at
  its true positions, and a far track started finite in a capture with a third
  of a pixel of noise comes back as a unit direction, with the reported
  representation matching the row and the decision counting one direction. On
  exact pixels the measured level is the keypoint resolution and any parallax
  is a depth, so the far case needs the noise.
- **The boundary is the measured noise**: over ten cameras and 300 points, the
  same track 3,000 units out is finite with 0.09 px of noise and a bearing with
  0.76 px, from either starting representation, and the measured level follows
  the noise put in.
- **The storage decision, by hand**: one round with no iterations and no guard,
  so the state the decision reads is the input: its level is the gated RMS of
  the finite residuals computed by hand (a 40 px mismatch is the one outlier),
  and every verdict and bearing is that of `bearing_score` and `is_finite` on
  rays `observed_ray` builds through each image's own camera, over two cameras
  of different focal length; the decision reports that it did not converge.
- **No finite observation, no decision**: a directions-only solve reports no
  level, decides nothing and changes no representation.
- **A borderline verdict does not depend on the start**: across distances whose
  score at 0.76 px runs from about 60 to about 8, the track ends with the same
  verdict from either starting representation, at the same bearing to 2e-5 rad
  or the same position to 1e-4 in the first camera's frame (two solves can end
  in gauges a small rotation apart), and the sweep spans both verdicts.
- **A far point from a wrong depth**: a track 20,000 units out in 0.76 px of
  noise, started 100 units out and at infinity, ends a bearing both ways at the
  same bearing; one 1,000 units out in 0.09 px, started ten times too far and
  at infinity, ends the same point both ways, near its true distance.
- **A rough start**: from rotations perturbed by up to 0.6°, with two
  iterations a round the decision is taken and reports no convergence, every
  near point ends finite and nothing is `NaN`; with 60 it converges and the far
  tracks end directions as well.
- **An unconverged round keeps points with a depth**: from rotations perturbed
  by up to about 6° about each axis and translations by up to 0.2 units along
  each, over six plain solves in sequence at falling loss scales, the thirty
  points 250 to 395 units out, whose rays carry a depth at the converged level
  but not at three pixels, and every near point end finite with three
  iterations a solve and with 60, and the decision makes no point a
  direction.
- **Held points**: their coordinates come back to the bit while free points
  move, and their observations still carry residuals; an image whose only
  finite evidence is one held point solves its translation, where the same
  landmark as a direction leaves the camera centre where it was.
- **Ranged points**: an infinite distance reproduces a marked direction held
  as one (`FreePointPolicy::NO_CROSS`) bit for bit; a finite one comes back at
  exactly its distance from the reference read at the final pose; and a
  landmark started at a wrong bearing but its true distance recovers the
  bearing the reference image sees, where the same track free converges to a
  wrong depth.
- **The binding**: with `free_points_cross=False`, its off position (absent
  arguments, and explicitly-off ones) agrees bit for bit; a held point comes
  back unchanged while a free one moves; a ranged point lands at exactly its
  distance from the reference read at the final pose, for a single image and
  for the mean of two; an infinite distance is reported as a direction; the
  storage decision promotes a marked near point and reports itself by default,
  and is `None` with the crossing off;
  and every rejection above raises `ValueError`.
- **What the crossing changes in the kernel's other tests**: the tests of a
  marked direction held for the whole solve (the camera centre it leaves in
  place, the guard and protection of its observations) state
  `FreePointPolicy::NO_CROSS`, since under the default a marked free point is
  solved in inverse depth and decided like any other. A track the guard
  starves, under the default, comes back a position rather than a bearing
  through its junk rays, and is the one point the decision counts as
  `unscored`. On the noisy low-parallax scene where far direction tracks lock
  the rotations for a focal release, marked directions recover the focal to
  within 5 px and the same tracks crossing to about 8 px, against 76 px off
  with no far tracks. A perturbed finite scene recovers its relative poses
  either way, and the absolute gauge drifts further under the crossing (camera
  0 turns by about 7e-3 rad), so that test reads poses relative to camera 0.
- **Kept observations only**: a far track with one observation shifted 20 px
  across the baseline, which the guard sets aside, is stored as the same
  bearing, to 1e-6 rad in the first camera's frame, as the track with that
  observation left out; read over every observation the bearing moves about
  7e-3 rad. Shifted 100 px, the observation would turn the verdict finite and
  does not.
- **Re-estimation under the crossing**: each of the three starting states was
  needed under the trim schedule, whose rounds re-estimated every point.
  Without the state the last round left, the midpoint of a far track's rays,
  through an outlier, started it near the cameras and the next trim dropped
  the whole track; without the mean ray, a direction re-estimated from no
  estimate started at the midpoint of parallel rays and stayed there;
  re-estimating in the representation the round left instead left near
  points handed in as directions, and a far direction on a wide fisheye,
  trimmed in every round. The re-estimation's own tests: a position whose
  mean ray costs least but reprojects only one of five observations under the
  bound stays a position, and becomes the mean ray with a `min_track` of one;
  a direction whose midpoint, a position, does the same stays a direction.
  The cap is the bound itself: on a track with one outlier, a cap of a
  quarter of the bound, of 1 px, of four times the bound or no cap at all
  takes the midpoint over the state the last solve left.
- **Unscored points**: a point the decision cannot score that the rounds left
  in the other representation comes back as it was handed in, a position or a
  direction, and is counted in neither `to_finite` nor `to_direction`. The progress line
  appends `, 1 not scored: too few kept observations` for a starved track and
  says nothing of unscored points on a clean solve.

## Protected observations

Appearance-verified observations (e.g. photometric LOO-ZNCC consensus) can
carry corrective long-range signal on a drifted reconstruction — but they
are a 1–2% minority whose *large* residuals are exactly what the guard and
the mismatch test classify as outliers, so the unprotected BA silently
removes the correction and re-converges inside the drift gauge. The
`protected` mask lets the caller mark observations whose evidential standing
exceeds SIFT matches so neither ever sets them aside.

### State and inputs

- A per-observation mask `protected: Option<&[bool]>` (`n_obs`, parallel to
  the observation arrays) marks protected observations. Absent (binding:
  `protected=None`) or all-`false` reproduces the unprotected kernel bit
  for bit.
- A scale multiplier `protected_loss_scale` (default 3.0; the binding
  requires it positive and finite) widens the robust loss for protected
  observations only.

### Semantics

- **Never set aside.** A protected observation the caller includes bypasses a
  round's selection entirely: it stays in the solve set every round
  regardless of its residual, depth, or validity (an invalid protected observation — `NaN`
  point, behind-camera, out-of-domain — contributes the standard penalized
  `(1e6, 0)` residual with a zero Jacobian row: penalized, never steering).
- **Counts toward `min_obs`.** Protected observations count toward the
  `min_obs` degenerate-exit floor like any kept observation, and toward the
  track test's `min_track` as consistent ("The track test").
- **Wider robust scale, bounded pull.** A protected observation passes
  through the same soft-L1 loss at scale
  `protected_loss_scale` times the solve's loss scale. Soft-L1's influence
  saturates (the per-component gradient is bounded by `2·s`), so protected
  observations pull with bounded influence rather than being either set
  aside or dominating a well-supported fit. The widened scale is applied per
  observation inside the solve (cost and Triggs weighting); nothing else in
  the LM changes. Note the saturated cost is still *linear* in the residual
  — protection states that the caller trusts the observation, and does not
  bound the harm a wrong one does: enough mutually inconsistent
  protected pixels can outweigh the clean majority's fit, so the caller
  marks only observations whose evidential standing warrants exactly that
  trade.
- **Re-estimation.** Protected observations participate in the passes'
  re-triangulation of set-aside points like any other observation they read.
- **Composable with `point_at_infinity`.** The masks are independent — a
  protected direction observation is legal — and both simply apply; there
  is no special casing.

### Binding

`bundle_adjust_solve(..., protected=None, protected_loss_scale=3.0)` — optional
`(n_obs,)` bool array plus the widening multiplier. All other shapes,
validation, and outputs are unchanged.

### Testing requirements (additional)

- **Regression**: an all-`false` mask and an absent mask both reproduce the
  unprotected output bit for bit — with no direction marked and with a
  points-at-infinity mask in play.
- **Passing the guard**: a track corrupted with large mutually inconsistent
  offsets is set aside by the guard when unprotected (its point passes through
  bit-identical, since the solve re-triangulates nothing) and stays in the
  solve when protected — also from a perturbed start — while the clean
  majority still fits and the junk never gets driven to fit (bounded
  influence).
- **Gauge correction (load-bearing)**: two internally rigid fragments tied
  only by a ~2% minority of long-range tracks, the second fragment drifted
  by a similarity that leaves every local observation self-consistent.
  Unprotected, the guard sets the long-range observations aside and the BA is a fixpoint
  of the drift gauge; protected, the same solve recovers the true relative
  gauge (similarity-aligned camera-center RMS, asserted with margin, not
  bitwise). At least three non-collinear shared points are required — two
  leave a 1-DOF family that fits every observation without fixing the
  gauge.
- **Composability**: a protected corrupted direction observation passes
  the guard and pulls its direction, where the unprotected one is set aside
  (smoke).

## Non-goals

- Rigs. Every image keeps its own free pose; a rig-aware adjustment would solve
  one pose per frame plus camera-to-rig offsets, which is a different
  parameterization.
- Per-observation camera models: an observation's camera is its image's.
- Optimizing distortion beyond the `k1` of `SIMPLE_RADIAL_FISHEYE` and the
  spline of `SFMTOOL_FISHEYE` / `SFMTOOL_PINHOLE`; `opt_k1`/`opt_bspline`
  cover those two radial releases only. Each image's focal and principal point
  are adjusted per image ("The per-image release"); its distortion is always
  its camera's apart from the per-image radial correction and rolling-shutter
  rates of an `SFMTOOL_PINHOLE` camera ("The per-image corrections"). No other
  part of the lens varies per image, and the rolling shutter exists on
  `SFMTOOL_PINHOLE` alone
  ([../camera/sfmtool-pinhole-kernels.md § What the corrections leave out, and
  why](../camera/sfmtool-pinhole-kernels.md#what-the-corrections-leave-out-and-why)).
- Gauge fixing and covariance estimation. The kernel holds no pose fixed to
  set the gauge and reports no uncertainty. A caller that wants a gauge states
  it through the point constraints (held points, or ranged points, which fix
  the scale; see "Point constraints") or aligns the result afterwards.
- Replacing the production solvers (`sfm solve` wraps COLMAP's incremental
  and global mappers). The kernel runs inside reconstruction growth and
  rotation initialization, and through the reconstruction-level adjustment it
  backs the viewer's Bundle Adjust command, the `bundle_adjust` MCP tool and `sfm xform --bundle-adjust`
  on spline cameras.

## Open questions

- **The cost of an observation that fits far worse than the rest.** An
  observation with no valid projection costs as one `1e6` px off and steers
  nothing, and the guard sets a far-off observation aside for a whole solve.
  [`../../drafts/bundle-adjustment-observation-cost-cap-amendment.md`](../../drafts/bundle-adjustment-observation-cost-cap-amendment.md)
  records one bound on every observation's cost in their place, which was
  measured and not adopted, because it judges an observation only by its
  residual.
- **The per-image prior's floor and passes.** The floor of `0.001` on a derived
  width is provisional, and so is whether deriving once, between the solve's
  two rounds, is enough or the final round should run once more under widths
  derived from its own solution. Both are to be checked on solves noisier than the hand-curated
  ground truths, which understate an ordinary solve's noise and spread: Kerry
  Park (the first case with a rig and a wide field, not yet measured) and the
  raw output of `sfm solve` on `dino_dog_toy` and `seoul_bull_sculpture` among
  them, with a script under `scripts/` that repeats the held-out measurement of
  [`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#per-image-intrinsic-adjustments)
  and compares the derived widths with the held-out error at fixed widths
  around them.
- **One width for both radial coefficients.** The radial correction's prior is
  isotropic over `e_0` and `e_1`, though the two coefficients mean different
  things. On the dino candidate `e_1` spreads about 3.4 times as far as `e_0`,
  and the pooled width sits near `e_0`'s spread
  ([`bundle-adjustment-measurements.md`](bundle-adjustment-measurements.md#the-kernels-release-on-the-dino-candidate)).
  A width per coefficient, or one read as the correction's size at a radius,
  are the alternatives.
- **The breadth of the evidence for the per-image corrections.** The radial
  correction and the rolling-shutter rates were measured on one capture from
  one phone. The other checked-in datasets need promotion to `SFMTOOL_PINHOLE`
  before they can test them, and a second phone capture would show whether the
  scanlines setting and the size of the rates generalise.
- **A per-image focal on a two-focal model.** The log focal scale's column
  `(u − cx_i, v − cy_i)` is exact on a two-focal model too, since one
  scale moves both focals; whether to release it past `focal_is_releasable` is
  open.
- **A focal driven by the subject distance.** On `dino_dog_toy` the per-image
  focal scale follows the EXIF `SubjectDistance` closely. A camera could model
  it as `f_i = f₀ + a/D_i`, two shared parameters fitted from every image, in
  place of one free scale per image: a different parameterisation.
- **The dino ground truth.** The `dino_dog_toy` candidate ground truth's spline
  was fitted with one shared principal point and focal, and has absorbed part of
  what the per-image adjustments model. Rebuilding it with them, and refitting
  its spline, is not yet done.
- **The conditioning of a released principal point.** On a narrow field the
  data barely tell a principal-point shift from a turn of every image, and the
  reconstruction-level report states only how far the principal point moved.
  Whether it should carry the solved principal point's standard deviation, read
  from the final linearization's reduced system with the gauge's null space
  projected out (the system is singular along the gauge, so this needs a
  pseudo-inverse), so that a narrow-field solve can say its principal point is
  not determined, is open; covariance estimation is otherwise a non-goal.
- **A damped distortion step beside the held one.** The held-distortion retry
  pins the distortion outright, so when the full step crosses the guard by
  overshooting rather than because the optimum lies past the limit, the
  distortion does not move for the round (a round at a 50 px trim and a 5 px
  loss scale, run alone, in the measurements). The alternative is to damp the inadmissible
  camera's distortion slots more, by their own factor on the diagonal, and
  retry at the same `λ` with that factor rising until the step is admissible,
  pinning being the limit. The poses and points would keep the step `λ`
  allows them while the distortion takes the largest admissible damped step.
  It costs more factorizations per rung and a second damping factor to carry
  between iterations. Whether a real case needs it is open, since the
  passes' later solves move the spline anyway.
