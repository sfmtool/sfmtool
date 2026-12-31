# Image Pose Refinement

Image pose refinement moves the camera poses of many images to fit points that
are held fixed: each image starts from the pose it has, is read through its
own camera intrinsics, rolling shutter included, and is fitted under a robust
loss whose scale is a multiple of the noise in the observations, so that
mismatched observations pull on it with a bounded weight and are then set
aside. Each image is an independent problem of six parameters, three for the
rotation and three for the translation, so the images are refined in
parallel. A caller uses it to place images against points another step has
placed: the images outside a subset whose adjustment placed the points, in the
subset pipeline of
[drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md#a-subset-of-the-images-first).
The report says for each image whether its refinement converged and whether
the pose it reached fits enough of its observations, so a caller can find the
images a local refinement could not place and resect them from no pose.

## Rust API

The refinement lives in
[pose_refinement.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/pose_refinement.rs),
re-exported from `sfmtool_core::geometry`, and is bound as
`sfmtool.geometry.refine_image_poses` by
[image_pose_refinement.rs](../../../crates/sfmtool-py/src/geometry/image_pose_refinement.rs).

```rust
pub struct ImagePoseRefinementOptions {
    pub loss_scale_sigmas: Vec<f64>, // the solves' loss scales in σ, in turn (40, 16, 8)
    pub set_aside_sigmas: f64,       // the set-aside bound in σ (5)
    pub readmit_sigmas: f64,         // the bound a set-aside observation is taken back under (4)
    pub max_set_aside_rounds: usize, // the most set-aside tests (3)
    pub inlier_sigmas: f64,          // the inlier counts' and the placement test's bound (5)
    pub stuck_fraction: f64,         // the share within it under which an image is stuck (0.5)
    pub max_iters: usize,            // each solve's iteration budget (50)
    pub min_observations: usize,     // the fewest observations of finite points refined from (6)
}

pub enum ImagePoseRefinementEnd {
    Fitting,       // converged, and stuck_fraction of the observations within the bound
    Stuck,         // converged, under that share: a pose the data do not support
    NotConverged,  // the last solve ran out of its budget
    Unconstrained, // not refined: under min_observations; the pose is kept
    Cancelled,     // not refined, or stopped part way; the pose is kept
}

pub struct ImagePoseRefinement {
    pub image: usize,
    pub end: ImagePoseRefinementEnd,
    pub iterations: usize,                    // linearizations, over every solve
    pub evaluations: usize,                   // cost evaluations, over every solve
    pub observations: usize,                  // read: of placed points, with a finite pixel
    pub observations_of_finite_points: usize, // what min_observations is compared with
    pub used: usize,                          // in the last solve
    pub down_weighted: usize,                 // kept, with a residual over the last loss scale
    pub set_aside: usize,                     // not in the last solve
    pub inliers_before: usize,                // within inlier_sigmas · σ at the start
    pub inliers_after: usize,                 // the same at the end
    pub start_cost: f64,                      // soft-L1 at the last scale over every observation, px²
    pub cost: f64,                            // the same at the end
}
// converged() and fits() read the end.

pub enum ImagePoseRefinementError {
    Input(BaInputError), // what bundle_adjust_solve refuses of the same arrays
    ImageOutOfRange { entry: usize, image: u32, num_images: usize },
    ImageRepeated { image: u32 },
    StartPose { image: u32 }, // an image to refine with a pose that is not finite
    Sigma { value: f64 },     // sigma_px, or a loss scale it makes, not positive and finite
    Setting { setting: &'static str, value: f64, requirement: &'static str },
}

pub fn refine_image_poses(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    images: &[u32],
    sigma_px: f64,
    options: &ImagePoseRefinementOptions,
    progress: &Progress<'_>,
) -> Result<Vec<ImagePoseRefinement>, ImagePoseRefinementError>;
```

**Why it takes the bundle adjuster's arrays.** The arguments are those of
[`bundle_adjust_solve`](bundle-adjustment.md#the-plain-solve) and
[`resect_stuck_images`](bundle-adjustment.md#the-resection-of-stuck-images):
the cameras as `BaCameras`, with each image's intrinsic adjustment and each
camera's rolling-shutter scanlines, the poses, the points with their
`point_at_infinity` mask, and the observation arrays. That is the state a
caller holds between an adjustment that placed the points and the passes that
polish the result, so it passes the same arrays to each, and an image is read
through the same intrinsics by all of them: `BaCameras::image_intrinsics` is
the one place an image's camera and adjustment are combined, which the stuck
resection reads too. `images` names the images to refine, so a caller refines
those outside a subset without building arrays for them alone. The poses are
written in place, as the solve and the stuck resection write them.

**Why it is not a form of `refine_absolute_pose` or `resect_images_batch`.**
[`refine_absolute_pose`](absolute-pose.md#pose-refinement) refines one image
through one camera from correspondences of finite points, `[f64; 3]` rows that
cannot state a direction, trims by a share kept and a pixel bound, and returns
a pose and an inlier fraction at that bound with no word on whether it
converged. A batch form of it would carry the pixel bound and the trim into
the batch, and its callers, `resect_pose`'s ladder and the batch resection,
depend on both: the batch resection's spec keeps their 3 px bound so that "an
inlier means the same thing in both". [`resect_images_batch`](batch-resection.md)
estimates each pose from no pose by RANSAC over the clusters of a `.matches`
file, reads finite points only, scores at a fixed 3 px, and shares its input
checks with `verify_poses` and `repair_poses`; giving it per-image
intrinsics would leave it a resection from no pose, which is not what a caller
with a pose near its place wants. What both lack, per-image intrinsics with
the rolling shutter, points at infinity, bounds in units of σ and a report
per image, is what the bundle adjuster's arrays and its decision steps already
have, so the refinement is a sibling of `resect_stuck_images` in the
adjuster's module.

**Why σ is the caller's.** Every bound is a multiple of `sigma_px`, the
per-axis noise level of the residuals at which the points were placed, such
as the capture's σ that `median_noise` measures after the adjustment that
placed them. The refined images' own residuals at their start poses measure
how far each start is off, not the noise, as `classify_images` says of a
misplaced image's own σ, so the call does not measure σ from them.

**Why the poses are written whatever the end.** An image refined to a pose it
cannot be placed at, or not converged, is written all the same and reported:
the report, not a pose left at its start, is how a caller finds it, and the
start is in the caller's hands. An image not refined (too few observations,
or cancelled) keeps its pose.

A call against the state a subset's adjustment left:

```rust
use sfmtool_core::geometry::{refine_image_poses, ImagePoseRefinementOptions};
use sfmtool_core::progress::Progress;

// `cameras`, `quats`, `trans`, `points`, `at_infinity`, `uv`, `obs_img` and
// `obs_pt` as the subset's adjustment took them; `rest` the images outside
// the subset; `sigma` the capture's σ after that adjustment.
let report = refine_image_poses(
    &cameras, &mut quats, &mut trans, &points, Some(&at_infinity),
    &uv, &obs_img, &obs_pt, &rest, sigma,
    &ImagePoseRefinementOptions::default(), &Progress::none(),
)?;
let to_resect: Vec<usize> = report.iter().filter(|r| !r.fits()).map(|r| r.image).collect();
```

## The refinement

**What it reads.** Of each image named, every observation whose point is
placed, its row of `points` finite, and whose pixel is finite. An observation
of a finite point constrains the whole pose; one of a point at infinity, a
unit direction `d`, projects as `R·d` with no translation, so it constrains
the rotation alone. Directions are normalized as the solve normalizes them.

**Too few observations.** An image with fewer than `min_observations`
observations of finite points (6 by default, the image classes'
`min_observations`: twice the three that fix a pose exactly) is not refined,
keeps its pose and is reported `Unconstrained`; the rest of the batch
runs as it would without it. Observations of points at infinity are not
counted, since they leave the centre free. An early-stage solve has such
images, and failing the whole call for one of them would leave every other
image unplaced.

**The intrinsics.** Each image is projected through its camera with its
intrinsic adjustment applied, the focal scale, the principal-point offset, the
radial correction and the rolling-shutter rates read on its camera's
scanlines setting, as the solve reads it. All of them are held: only the pose
moves. The releases and the spline trend of `BaCameras` are not read.

**The solves.** Each image's pose is solved by Levenberg–Marquardt over the
[local `SO(3) × ℝ³` step](absolute-pose.md#the-step-of-a-pose) of the pose
refinements, `R ← exp([δθ]ₓ)·R`, `t ← exp([δθ]ₓ)·t + δt`, which turns the camera
about its own centre, so the result does not depend on where the scene's origin
is. The cost is the
bundle adjuster's: each residual component's soft-L1 `s²·ρ(r²/s²)` with
`ρ(z) = 2(√(1 + z) − 1)`, at a loss scale `s`, and the normal equations take
the adjuster's second-order scaling of each component's row, and its damping
with [the floor that does not depend on the scene's unit](bundle-adjustment.md#the-solve).
The solve runs
first at each scale of `loss_scale_sigmas · σ` in turn, each from where the
one before ended. A wide first scale lets every observation pull on a start
that is far off with a bounded weight, and the narrower ones then fit the
observations that agree with the pose; the default schedule is the passes'
(40, 16 and 8 σ), measured there on starts from the reference to far off.
A solve leaves out an observation with no valid residual at its start (its
point not in front of the camera, or outside the lens's domain), and one that
loses its residual during the solve is costed at the adjuster's penalty and
does not steer the step. A solve has converged when two accepted steps in a
row each lower the cost by less than `1e-8` of it, or no rung of a damping
ladder lowers it, the adjuster's rule; it stops unconverged after `max_iters`
iterations.

**Setting aside.** After the schedule, an observation in the solve whose
residual norm is over `set_aside_sigmas · σ` is set aside and one set aside
under `readmit_sigmas · σ` is taken back, the mismatch test's bounds (5 and
4 σ), and the last scale's solve runs again; this repeats until the test
changes nothing, at most `max_set_aside_rounds` times. A test that would leave
fewer than `min_observations` observations of finite points changes nothing.
The loss alone leaves a mismatch a pull bounded but not zero; setting it aside
removes it.

**Fitting or stuck.** An image whose last solve converged is `Fitting` where at
least `stuck_fraction` of its observations (0.5, the image classes'
`stuck_fraction`) are within `inlier_sigmas · σ` (5, the image classes'
inlier test) at its pose, and `Stuck` otherwise: a refinement from a start
too far off converges to the nearest minimum, which the soft-L1 loss makes a
minimum of the cost whether or not the observations agree with it, and a pose
the passes would class stuck is not one to report as fitting. The words are
the image classes' (`ImageClass`), each at the same test as there, the
threshold read at the pose the refinement reached. The image subset
adjustment reads the inlier counts and this test at a noise level of its own,
its [placement noise
level](image-subset-adjustment.md#the-placement-noise-level), since the σ
its points were placed at understates the noise of the images it refines. An
image whose
last solve ran out of its budget is `NotConverged`.

**The report.** `start_cost` and `cost` are one function at two poses: the
soft-L1 cost at the last loss scale over every observation read, set aside
or not, an observation with no valid residual at the adjuster's penalty. The
inlier counts are over the same observations. `used` is the last solve's
observations and `set_aside` the rest; `down_weighted` counts those kept whose
residual norm is over the last loss scale, where the loss is nearer to linear
than to quadratic. `iterations` counts linearizations and `evaluations` cost
evaluations, each over the image's observations in its solve, so a caller can
compare the work with another method's.

## Implementation notes

The projection and its derivative by the camera-frame point are the adjuster's,
not a second camera model: the pixel and `∂(u, v)/∂p_cam` come from
`project_with_jac`, which is the camera's `ray_to_pixel_with_jacobian` (with the rolling shutter, when the
image has rates) or a central difference for a model without an analytic
Jacobian. The pose block is that of the pose refinements' step,
`Jπ · [−[x_cam]ₓ | I]` from `compose_pose_jacobian`, where the adjuster turns a
camera about [the scene's middle](bundle-adjustment.md#the-point-a-camera-turns-about)
rather than its own centre; the translation columns are zero for a direction.
The loss and its scaling are the adjuster's `rho` and `robust_scales`. Whether the camera sees a point
is the rule of `pose_residual`, the one the stuck resection's keep test and
`refine_absolute_pose` read: never for a pixel with no ray, and otherwise
`z < 0` for the perspective family and positive range along the observed ray
for a ray-path model.

The adjuster's solve reads the same projection, so a pose-only solve through
`bundle_adjust_solve` with every point held minimizes the same cost at the
same loss scale, and the measurements find the two at the same poses where
the solve's one damping factor for every image does not let an image run
away; what the refinement saves is the reduced camera system over
all images, the point blocks and the per-round decisions, since each image's
normal equations are a 6×6 matrix it factors by Cholesky.

## Determinism and precision

The arithmetic is in `f64`, as the adjuster's is: the normal equations of a
pose square the Jacobian, and world coordinates can be far from the origin.
Each image's solves read nothing another image writes, and each sum runs over
the image's observations in observation order, so the result is bit-identical
for every thread count and every order of `images`, and a call over a subset
of the images gives those images' rows of the call over all of them.

## Parameters

The defaults are `ImagePoseRefinementOptions::default` in
[pose_refinement.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/pose_refinement.rs).

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `loss_scale_sigmas` | `[40, 16, 8]` | The solves' loss scales in units of σ, run in turn; `DEFAULT_PASS_LOSS_SCALE_SIGMAS`. At least one, each positive and finite. |
| `set_aside_sigmas` | `5` | An observation in the solve over this many σ is set aside. Positive; `+∞` sets nothing aside. |
| `readmit_sigmas` | `4` | A set-aside observation under this many σ is taken back. Positive and at most `set_aside_sigmas`. |
| `max_set_aside_rounds` | `3` | The most set-aside tests, each followed by a solve. 0 runs the schedule alone. |
| `inlier_sigmas` | `5` | The bound of the inlier counts and of the placement test, in σ. Positive; `+∞` counts every valid residual. |
| `stuck_fraction` | `0.5` | A converged image with under this share of its observations within the inlier bound is stuck. In `[0, 1]`. |
| `max_iters` | `50` | Each solve's iteration budget. At least 1. |
| `min_observations` | `6` | The fewest observations of finite points an image is refined from. At least 3. |

## Python bindings

`sfmtool.geometry.refine_image_poses(cameras, image_camera,
quaternions_wxyz, translations, points, uv, obs_image, obs_point, images,
sigma_px, *, point_at_infinity=None, image_adjustments=None,
image_radial_bspline_adjustments=None, image_rolling_shutter_rates=None,
rolling_shutter_scanlines=None, loss_scale_sigmas=[40.0, 16.0, 8.0],
set_aside_sigmas=5.0, readmit_sigmas=4.0, max_set_aside_rounds=3,
inlier_sigmas=5.0, stuck_fraction=0.5, max_iters=50, min_observations=6,
progress=None)` takes the arrays as `bundle_adjust_solve` does, and `images`
as a `uint32` array. It returns a dict of `quaternions_wxyz` (n_img, 4) and
`translations` (n_img, 3), the poses after the call, and `refined`, one dict
per entry of `images` with the report's fields and `end` as one of
`"fitting"`, `"stuck"`, `"not_converged"`, `"unconstrained"` and
`"cancelled"`; no argument is changed. Every `ImagePoseRefinementError` is a
`ValueError`, and a cancelled `progress` raises `InterruptedError`.

```python
import numpy as np
from sfmtool.geometry import refine_image_poses

out = refine_image_poses(
    cameras, image_camera, quaternions_wxyz, translations, points, uv,
    obs_image, obs_point, np.asarray(rest, dtype=np.uint32), sigma_px,
    point_at_infinity=point_at_infinity,
)
to_resect = [r["image"] for r in out["refined"] if r["end"] != "fitting"]
```

## Testing

[pose_refinement/tests.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/pose_refinement/tests.rs)
holds the points of the four test-data ground truths and perturbs every pose by
0.2° and 0.5% of the extent of the camera centres:

- every image of each ground truth fits, at the pose the refinement reaches
  from the ground truth's own poses, and within 0.03° and 0.03% of the extent
  of its ground-truth pose (0.25° on Kerry Park, where the refinement's own
  minimum is that far from one image's ground-truth rotation);
- the seoul bull's `_v02` ground truth, with per-image focal, principal-point,
  radial and rolling-shutter adjustments, is placed several times more closely
  read through them than read through its camera alone;
- directions added to Kerry Park's fisheye rig are read, counted apart from
  the finite points and not set aside, and with them an image left with six
  finite points still has its rotation placed;
- with a third of each dino image's observations moved to other pixels, the
  images are placed as closely as without, the moved observations set aside,
  where a least-squares fit is pulled far off;
- an image with too few observations is reported and keeps its pose, and an
  image started half a turn away is reported stuck, while the rest of the
  batch fits;
- a cancel before the call or after the first image leaves every image not
  finished at its start, and each image is counted;
- the result is the same, bit for bit, for one thread and four, for the
  images in either order, and for a subset of them;
- the seoul bull restated in units that are powers of two from `2⁻²⁰` to `2⁴⁰`
  gives the same rotations, reports and costs to the bit, and the translations
  times the unit;
- the seoul bull moved 10⁶ units gives the same cameras within `1e-5` rad and
  units, with the same ends and inlier counts;
- each `ImagePoseRefinementError` is returned for the input that breaks its
  rule, and nothing is written.

The Python binding is tested in
[test_image_pose_refinement_rust_bindings.py](../../../tests/rust_bindings/geometry/test_image_pose_refinement_rust_bindings.py).

The agreement with the bundle adjuster with every point held, and the work
each does, are measured in
[image-pose-refinement-measurements.md](image-pose-refinement-measurements.md).

## Non-goals

It does not resect an image from no pose; `resect_pose` and
`resect_stuck_images` do. It does not move the points or the intrinsics;
`bundle_adjust_solve` and the passes do.
