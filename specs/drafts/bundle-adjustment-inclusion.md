# Deciding what takes part in a bundle adjustment, between solves

**Status:** Draft. Amends
[core/geometry/bundle-adjustment.md](../core/geometry/bundle-adjustment.md)
(the staged loop's trim) and
[core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)
(the schedule, `check_schedule`, and the points that do not come back). Nothing
here is decided. The measurements below are taken; the interface is a
proposal shaped by them.

A bundle adjustment moves camera poses and 3D points until the points project
as closely as they can onto the pixels where they were observed. Before it can
do that it has to decide which observations, points and images take part: a
mismatched keypoint should be left out, while an image or a point that starts
in the wrong place should be kept and moved. Today the solve makes that
decision itself, round by round, by comparing each observation's reprojection
error with a fixed number of pixels. This draft proposes splitting it out: the
solve adjusts over the observations it is given, and separate steps, run
between solves, decide what is given, with every threshold in units of the
noise the residuals measure rather than in pixels. The steps compose into an
adjustment that runs in passes, and each reports what it decided, so a person
editing a solve can see which observations, points and images were set aside.

A later revision of
[the scaling draft](bundle-adjustment-scaling.md) (PR #1720) builds its subset
pipeline, which solves a subset of the images first and then all of them, as
a composition of these steps. That draft is not changed here.

## The problem

### The schedule decides inclusion inside the solve

The kernel, `bundle_adjust` in
[bundle_adjust.rs](../../crates/sfmtool-core/src/geometry/bundle_adjust.rs),
runs a schedule of rounds, each a `BaSchedule { trim_px, loss_scale }`. Before
each round it keeps the observations whose residual norm is under `trim_px`,
then drops the points left with fewer than `min_track` kept observations, then
solves the rest under a soft-L1 loss of scale `loss_scale`; every round after
the first first re-triangulates every point from all supplied observations
([bundle-adjustment.md § The staged loop](../core/geometry/bundle-adjustment.md#the-staged-loop)).
`DEFAULT_SCHEDULE`, defined in the same file, is three rounds: trims of 50,
12 and 4 px with loss scales of 5, 2 and 1 px. Growth's own adjustments run
`GROW_SCHEDULE`, (30 px, 3 px) then (8 px, 1.5 px), in
[reconstruction_growth.rs](../../crates/sfmtool-core/src/geometry/reconstruction_growth.rs).

That puts three decisions in one place, made the same way:

- **By residual alone.** A large residual does not say why it is large. A
  mismatched observation, two keypoints that are not the same scene point,
  should be left out. An image whose pose starts in the wrong place, or a
  point that does, has *every* observation large; leaving those out removes
  exactly the observations that would pull it back, and the trim leaves it
  where it started. On the 85-image object capture below, images stayed about
  0.55% of the scene's extent off under the default schedule in every run,
  where keeping every observation moved them to the reference.
- **On a fixed timetable.** The trim tightens from 50 to 4 px over three
  rounds whatever the solve has reached by then, so an image whose
  observations are still over 4 px at the last round loses them for that
  round.
- **In pixels.** A fixed pixel bound means a different thing on each capture.
  At the noise σ each capture's residuals measure (the per-axis σ of
  [The noise estimate](#b-the-noise-estimate)), the final 4 px trim is:

  | Capture | σ (px) | 4 px in units of σ |
  |---------|--------|--------------------|
  | a 360×640 capture | 0.048 | 82 |
  | a 3840×2160 walking video | 0.135 | 30 |
  | a 3840×2160 close-range tabletop capture | 1.02 | 3.9 |
  | a 200-megapixel 16320×12240 capture | 0.44 | 9 |

  On the tabletop capture it leaves out ordinary noise; on the 360×640
  capture it keeps residuals no noise explains.

Pixel bounds are also used outside the solve. The rotation initialisation
counts each image's observations under the default's last trim
(`DEFAULT_SCHEDULE.last()`, in
[rotation_init.rs](../../crates/sfmtool-core/src/geometry/rotation_init.rs)),
and the adjustment step counts inliers under `inlier_px`, 3 px by default
([point-subset-adjustment.md](../core/geometry/point-subset-adjustment.md)).
A 4 px cut over all observations, used to score candidate solves, scored
wrong solves below the right one: under the cost over all observations, one
such wrong solve cost 13.9 million against 696 for the optimum.

### The other decisions inside the solve

The solve makes other decisions about its observations and points. Each
either stays in the solve or moves out:

| Decision | Where it is specified | Proposal |
|----------|-----------------------|----------|
| The residual trim, per round | [bundle-adjustment.md § The staged loop](../core/geometry/bundle-adjustment.md#the-staged-loop), step 2 | Moves out: the mismatch step. |
| `min_track` survivors per point | the same step | Moves out: the track step. |
| Re-triangulation between rounds, which re-admits trimmed observations | the same section, step 1 | Moves out: the passes re-triangulate the points whose observations changed, and the mismatch step re-tests every observation each pass. |
| The in-front floor and a projection that fails | [bundle-adjustment.md § The in-front floor](../core/geometry/bundle-adjustment.md#the-in-front-floor) | Stays: an observation with no valid residual cannot take part in any solve. The solve reports it, and the steps read it as not fitting. |
| The degenerate exit under `min_obs` | the staged loop, step 2 | Stays, read over the observations given. |
| The storage decision of a free point, a position or a direction | [bundle-adjustment.md § The storage decision](../core/geometry/bundle-adjustment.md#the-storage-decision) | Stays: it decides a point's representation, not whether it takes part. It reads the observations given rather than the final round's kept set. |
| The scanlines race | [bundle-adjust.md § The rolling-shutter scanlines](../core/reconstruction/bundle-adjust.md#the-rolling-shutter-scanlines) | Stays: it chooses a camera model. Both solves are given the same observations, so the costs compare over one set, and the early stop's clause for rounds that kept different counts no longer arises. |
| The per-image prior's derived widths, which make a one-round schedule run twice (`rounds_run`) | [bundle-adjustment.md § The per-image release](../core/geometry/bundle-adjustment.md#the-per-image-release) | Stays inside one solve ([open question](#open-questions)). |
| Protected observations, never trimmed and solved at a wider loss | [bundle-adjustment.md § Protected observations](../core/geometry/bundle-adjustment.md#protected-observations) | The wider loss stays in the solve; the steps never set aside a protected observation. |

## The proposed interface

The functions would live beside the kernel, in a new
`crates/sfmtool-core/src/geometry/bundle_adjust/inclusion.rs`, with the
reconstruction-level adjustment in
[reconstruction/bundle_adjust.rs](../../crates/sfmtool-core/src/reconstruction/bundle_adjust.rs)
calling the composite. Every step takes the kernel's observation arrays
(`uv`, `obs_img`, `obs_pt`) and its point rows with their `point_at_infinity`
mask, so points at infinity take part in every step as they do in the solve:
a direction's observation has a residual like any other.

### Words

An observation or a point the steps leave out of the next solve is
**set aside**; an image is never set aside, only classified. A set-aside
observation or point stays in the reconstruction and is tested again on every
pass, and a set-aside observation that fits again is **re-admitted**. The
words are not *trim*, which is the schedule's word this replaces, nor
*retire*, which removes an observation from the reconstruction
([GLOSSARY.md](../GLOSSARY.md)), nor *rejected*, which the resection and the
Track Table already use for images and points. The noise estimate is not
called the *reprojection noise*, which names the gated RMS of
[reprojection_noise.rs](../../crates/sfmtool-core/src/analysis/reprojection_noise.rs);
it is a median, and is named for it.

### The shared state

```rust
/// Which observations, points and images the next solve takes.
pub struct Inclusion {
    pub observations: Vec<bool>, // n_obs: given to the solve
    pub points: Vec<bool>,       // n_pt: false sets the point and its observations aside
    pub images: Vec<ImageClass>, // n_img
}

pub enum ImageClass {
    Fitting,       // enough observations, and enough of them within the inlier test
    Stuck,         // enough observations, too few of them within the inlier test
    Unconstrained, // no observations, or too few to place the image
}

impl Inclusion {
    /// Every observation, every point, every image fitting: the first
    /// pass's start. The solve itself leaves out a residual that is not valid.
    pub fn everything(n_obs: usize, n_pt: usize, n_img: usize) -> Inclusion;
}

/// The one error of the steps: an array not as long as what it is parallel
/// to, an index out of range, or an option out of its range.
pub enum InclusionInputError { /* Length, Index, Option variants */ }
```

`Inclusion` is a value the caller holds between passes, so a caller can run
any step alone, run them in another order, or edit the masks by hand between
two solves. No step panics on its input: each checks lengths and indexes
first and returns an `InclusionInputError`.

### (a) The solve

```rust
pub struct BundleSolveOptions {
    pub loss_scale_sigmas: f64, // the soft-L1 scale, in units of σ
    pub guard_sigmas: f64,      // a residual over this at the start is set aside; ∞ = no guard
    pub max_iters: usize,       // LM iterations (60)
    pub min_obs: usize,         // the degenerate exit (12)
}

pub fn bundle_adjust_solve(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    included: &[bool],              // n_obs: the observations to solve over
    sigma_px: f64,                  // the σ the loss and guard are read in
    // … the kernel's constraints, free-point policy, protected mask,
    // release flags and image prior, unchanged
    options: &BundleSolveOptions,
    progress: &Progress<'_>,
) -> Result<BundleAdjustment, BaInputError>;
```

One robust Levenberg–Marquardt solve over the observations `included` marks,
at a loss scale of `loss_scale_sigmas · sigma_px`. It runs no schedule: no
trim between rounds, no `min_track`, no re-triangulation. The only inclusion
decision left is the guard, applied once from the residuals at the start, and
off by default ([open question](#open-questions)). `BundleAdjustment` is the
kernel's result; its `final_round.kept` becomes the set the solve ran over,
the given set less the guard's and the invalid residuals. Its
`residual_norms` cover every supplied observation, included or not, and are
what the steps below read; `final_round.residuals` covers only the kept
observations, so it cannot re-test a set-aside one. A function of this
size takes a `Progress`, as the kernel does
([STANDARDS.md § Long-running functions take a Progress](../STANDARDS.md#long-running-functions-take-a-progress)).

### (b) The noise estimate

```rust
pub struct MedianNoise {
    pub sigma_px: Option<f64>,            // the capture's, per axis: included observations
                                          // of fitting images and of points in the solve
    pub image_sigma_px: Vec<Option<f64>>, // n_img, each image's, never under sigma_px;
                                          // read by the mismatch test alone
    pub observations: usize,              // what sigma_px is measured over
}

pub struct MedianNoiseOptions {
    pub min_image_observations: usize, // fewer: the image reads `sigma_px`
    pub keypoint_scale: bool,          // divide each residual by its keypoint's scale (off)
}

pub fn median_noise(
    residual_norms: &[f64],          // n_obs, BundleAdjustment::residual_norms; +∞ where invalid
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,           // the masks and the classes the last pass left
    keypoint_scales: Option<&[f64]>, // n_obs; needed under keypoint_scale
    keypoint_resolution_px: f64,     // the least σ may be
    options: &MedianNoiseOptions,
) -> Result<MedianNoise, InclusionInputError>;
```

The capture's per-axis σ is the median residual norm over the included
observations of fitting images and of points in the solve, divided by
1.1774, `√(2 ln 2)`, the median norm of a two-dimensional Gaussian residual of
unit per-axis spread. The median comes from
`sfmtool_core::numeric` ([numeric.md](../core/numeric.md)). It is measured
again after every solve, since the residuals shrink as the solve improves,
and the images and points the last pass left out do not count toward it. It is
never under the keypoint resolution, for the reason the reprojection noise is
not ([batch-triangulation-api.md § The measured noise level](../core/reconstruction/batch-triangulation-api.md#the-measured-noise-level)).
It is a median rather than the reprojection noise's gated RMS because it
decides which residuals are noise: the RMS keeps a tail up to 30 robust
spreads (`OUTLIER_GATE`), and that tail is what the steps test.

A per-image σ is the same median over one image's included observations,
never under the capture's σ: `max(σ_image, σ)`. Only the mismatch test reads
it, so that an image with a blurred or rolling-shutter frame is not judged by
the capture's sharpest, while the floor keeps a sharp image's own small σ from
setting aside ordinary noise. An image with fewer than
`min_image_observations` reads the capture's σ. The image classes and the
resection's comparison read the capture's σ instead, because an image's own
median cannot judge the image: a median norm is 1.1774 times the per-axis
σ, so at least half of any image's residuals lie within about 1.18 of its own
σ, and a misplaced image, whose residuals are all large, raises its own σ
with them and would never test as stuck. `keypoint_scale` divides each
residual by its keypoint's detection scale first, which made σ similar across
captures but no steadier within one ([measurements](#keypoint-scale-normalisation)),
so it is off by default.

### (c) Image classification

```rust
pub struct ImageClassOptions {
    pub inlier_sigmas: f64,      // the inlier test, in units of σ (5)
    pub stuck_fraction: f64,     // the share within the test below which an image is stuck
    pub leave_stuck_fraction: f64, // the higher share a stuck image needs to be fitting again
    pub min_observations: usize, // fewer observations of finite points: unconstrained
}

pub struct ImageClassification {
    pub classes: Vec<ImageClass>,   // n_img
    pub observations: Vec<usize>,   // n_img, included observations of finite points
    pub inlier_fraction: Vec<f64>,  // n_img, within inlier_sigmas · σ, the capture's; NaN with none
}

pub fn classify_images(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: &[bool],
    inclusion: &Inclusion,
    noise: &MedianNoise,
    options: &ImageClassOptions,
) -> Result<ImageClassification, InclusionInputError>;
```

An image is **unconstrained** when it has fewer than `min_observations`
included observations of finite points: no adjustment can place it, since
nothing in the solve corroborates its pose, and an observation of a direction
constrains its rotation but not its centre. It is not stuck, is never
resected by these steps, and is reported so that a person can add
observations to it or remove it. An image with no observation at all is the
*untracked* image of the resection's words ([GLOSSARY.md](../GLOSSARY.md)).
An image is **stuck** when it has enough observations but the share within
`inlier_sigmas · σ`, at the capture's σ, is under `stuck_fraction`
(see [The noise estimate](#b-the-noise-estimate) for why not the image's
own): its observations agree
with the points poorly as a whole, which says the pose is wrong rather than
the observations. Every other image is **fitting**. The pass over the
observations is linear in their count and takes no `Progress`.

### (d) Resecting stuck images from scratch

```rust
pub struct StuckResectionOptions {
    pub resect: ResectPoseOptions, // the RANSAC's consensus floor and seed
    pub inlier_sigmas: f64,        // the count a new pose must beat, in units of the capture's σ (5)
}

pub struct StuckResection {
    pub image: usize,
    pub inliers_before: usize, // within inlier_sigmas · σ, the capture's, at the pose it had
    pub inliers_after: usize,  // at the RANSAC pose, 0 with none
    pub kept: bool,            // the new pose replaced the old
}

pub fn resect_stuck_images(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &[[f64; 3]],
    point_at_infinity: &[bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    classes: &ImageClassification,
    noise: &MedianNoise,
    options: &StuckResectionOptions,
    progress: &Progress<'_>,
) -> Result<Vec<StuckResection>, InclusionInputError>;
```

Each stuck image is resected by `resect_pose`
([resect_pose.rs](../../crates/sfmtool-core/src/geometry/resect_pose.rs),
[absolute-pose.md](../core/geometry/absolute-pose.md)) with no initial pose,
so the RANSAC starts from nothing rather than from the pose that is stuck,
through the image's own intrinsics (`ImageSet::image_intrinsics`) and over
its observations of finite points, as `gather_image_correspondences`
([growth-steps.md](../core/geometry/growth-steps.md)) gathers them. The new
pose is kept only where more of the image's observations fall within
`inlier_sigmas · σ`, at the capture's σ, at it than at the old one; the
image's own σ would grow with a bad pose and flatter it. `resect_pose`'s own
inlier fraction counts within a fixed 3 px and is not read here. A stuck image
whose new pose is not kept keeps its pose, its class and its observations,
and is listed. The call takes a `Progress` because it runs one RANSAC per
stuck image.

### (e) Setting mismatches aside

```rust
pub struct MismatchOptions {
    pub set_aside_sigmas: f64, // an observation over this is set aside (5)
    pub readmit_sigmas: f64,   // a set-aside observation under this is re-admitted
}

pub struct MismatchReport {
    pub set_aside: Vec<usize>,  // observation indexes, newly set aside this pass
    pub readmitted: Vec<usize>, // newly re-admitted
}

pub fn test_mismatches(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    classes: &ImageClassification,
    noise: &MedianNoise,
    inclusion: &mut Inclusion,
    options: &MismatchOptions,
) -> Result<MismatchReport, InclusionInputError>;
```

An observation is a mismatch when its residual is over `set_aside_sigmas ·
max(σ_image, σ)` while its image is fitting and its point is in the solve: the
image and the point agree with their other observations, so this one is the
odd one out. Observations of a stuck or unconstrained image are never tested,
so a misplaced image keeps the observations that would pull it back. Every
set-aside observation is tested again on every pass, at the residual its point
and image have then, so a later pass that moves either can re-admit it.

### (f) Track consistency

```rust
pub struct TrackReport {
    pub set_aside: Vec<usize>,  // point indexes newly set aside
    pub readmitted: Vec<usize>,
}

pub fn test_tracks(
    obs_pt: &[u32],
    inclusion: &mut Inclusion,
    min_track: usize, // 2
) -> Result<TrackReport, InclusionInputError>;
```

A point left with fewer than `min_track` included observations is set aside,
with its observations; a set-aside point that has `min_track` again is
re-admitted. The passes re-triangulate each re-admitted point, and each point
whose included observations changed, through the retriangulation operation
the kernel's rounds use today
([triangulation-rules.md](../core/reconstruction/triangulation-rules.md)),
before the next solve.

### (g) A margin before a decision reverses

`readmit_sigmas` is under `set_aside_sigmas`, and the image classes use the
same kind of margin: an observation set aside at 5σ is re-admitted only below
a smaller multiple, and an image leaves the stuck class only above a higher
share than the one that put it there. Without the margin, an observation near
the bound changes side as the solve moves it by a fraction of σ. In the
measurements below, a version of the passes changed 0.1 to 0.3% of its
observation set on every pass and ran until its 5-pass cap.

### (h) The passes

```rust
pub struct AdjustmentPassesOptions {
    pub solve: BundleSolveOptions,
    pub noise: MedianNoiseOptions,
    pub classes: ImageClassOptions,
    pub resection: StuckResectionOptions,
    pub mismatch: MismatchOptions,
    pub min_track: usize,
    pub max_passes: usize,
    pub settled_fraction: f64, // a pass that changes fewer decisions than this share stops
}

pub enum PassesEnd {
    Settled,   // a pass changed no image's class and fewer decisions than settled_fraction
    PassLimit, // max_passes ran
    Stopped,   // cancelled through the Progress
}

pub struct AdjustmentPasses {
    pub solve: BundleAdjustment, // the last pass's
    pub inclusion: Inclusion,    // as the last pass left it
    pub passes: Vec<PassReport>,
    pub end: PassesEnd,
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
    // … as bundle_adjust_solve
    inclusion: Inclusion,
    options: &AdjustmentPassesOptions,
    progress: &Progress<'_>,
) -> Result<AdjustmentPasses, AdjustmentPassesError>; // a BaInputError or an InclusionInputError
```

Each pass: measure σ, classify the images and record the classes in the
`Inclusion`, resect the stuck ones, test the mismatches, test the tracks,
re-triangulate the points whose observations changed, then solve. The passes
stop when one changes no image's class and fewer than `settled_fraction` of
the observation and point decisions, or at `max_passes`. A cancel returns the
state reached, with `end: Stopped`, as the kernel returns a stopped solve.
With `max_passes: 1` and every test off, the call is one plain solve over
`inclusion`.

### (i) What each step reports

```rust
pub struct PassReport {
    pub sigma_px: f64,
    pub observations: usize,        // included in the pass's solve
    pub set_aside: Vec<usize>,      // observations, newly this pass
    pub readmitted: Vec<usize>,
    pub points_set_aside: Vec<usize>,
    pub points_readmitted: Vec<usize>,
    pub stuck: Vec<usize>,          // images
    pub unconstrained: Vec<usize>,
    pub resected: Vec<StuckResection>,
    pub largest_rotation_deg: f64,  // the largest change of an image's rotation in the pass
}
```

The lists are what a person editing a solve needs: the observations a viewer
could show as set aside in Track View, the points it could select, and the
stuck and unconstrained images it could list in the report with a button to
select each. A count alone says that something is wrong but not where.

### Example

```rust
use sfmtool_core::geometry::{
    bundle_adjust_in_passes, AdjustmentPassesOptions, BaCameras, Inclusion,
};
use sfmtool_core::progress::Progress;

let start = Inclusion::everything(uv.len(), points.len(), quats.len());
let out = bundle_adjust_in_passes(
    &BaCameras::shared(&cam, quats.len()),
    &mut quats, &mut trans, &mut points, &uv, &obs_img, &obs_pt, None,
    /* … */ start, &AdjustmentPassesOptions::default(), &Progress::none(),
)?;
for image in &out.passes.last().unwrap().stuck {
    println!("image {image} does not fit its observations");
}
```

### The reconstruction-level adjustment

`BundleAdjustOptions` loses `schedule` and `min_track` and gains `passes:
AdjustmentPassesOptions`; `BundleAdjustReport` gains the last pass's σ, the
pass count and how the passes ended, and the lists, in the reconstruction's
own image and point indexes. The points still set aside when the passes end
are removed, as step 5 of
[bundle-adjust.md](../core/reconstruction/bundle-adjust.md#5-the-points-that-do-not-come-back)
removes the points the solve cannot support today, and the report lists them.
The set-aside observations stay in their tracks, as trimmed ones do today.

## Callers and migration

| Caller | Today | Would call |
|--------|-------|------------|
| The reconstruction-level adjustment, `sfmtool_core::bundle_adjust` | the kernel under `BundleAdjustOptions::schedule`, `DEFAULT_SCHEDULE` by default, run through the scanlines race where a camera's scanlines are unknown | `bundle_adjust_in_passes`, each race's two solves being `bundle_adjust_solve` over one inclusion |
| The viewer's Bundle Adjust dialog ([gui/edits/bundle-adjust.md](../gui/edits/bundle-adjust.md), [bundle_adjust_prompt.rs](../../crates/sfm-explorer/src/bundle_adjust_prompt.rs)) | a Schedule box with the presets *Default (trims outliers)* and *Keep every observation*, checked by `check_schedule`; the Action Log names a schedule that is not the default ([state/edits.rs](../../crates/sfm-explorer/src/state/edits.rs)) | the passes, with a checkbox for the decision steps in place of the Schedule box (off is one plain solve, the *Keep every observation* case); the report lists the set-aside observations and points and the stuck and unconstrained images |
| The MCP tool `bundle_adjust` ([mcp/tools.rs](../../crates/sfm-explorer/src/mcp/tools.rs)) | a `schedule` argument of `(trim_px, loss_scale)` pairs | the same switch as the dialog, and the lists in its answer |
| `sfm xform --bundle-adjust`, sfmtool path ([_bundle_adjust.py](../../src/sfmtool/xform/_bundle_adjust.py), [xform-command.md](../cli/reconstruction/xform/xform-command.md)) | `EditedReconstruction.bundle_adjust` at the default schedule | the same binding at the default passes, printing σ and the counts. The pycolmap path is unchanged |
| The bindings `sfmtool.geometry.bundle_adjust`, `EditedReconstruction.bundle_adjust`, `bundle_adjust_point_subset` and `bundle_adjust_point_subset_at_focals` | a `schedule` argument | `bundle_adjust_solve` and `bundle_adjust_in_passes` bound beside them, then the `schedule` argument removed |
| The adjustment step, `bundle_adjust_point_subset`, and `bundle_adjust_point_subset_at_focals` ([point-subset-adjustment.md](../core/geometry/point-subset-adjustment.md)) | `PointSubsetAdjustmentOptions::schedule` and `inlier_px` (3 px) | the passes over the point subset, and an inlier count in units of σ |
| Growth's adjustments and finishing adjustment, `grow_reconstruction` ([grow-reconstruction.md](../core/geometry/grow-reconstruction.md)) | `GROW_SCHEDULE` through the adjustment step every few images; `DEFAULT_SCHEDULE` for the finishing adjustment | the adjustment step as above: a short pass limit for the growth adjustments, the default passes for the finish |
| The rotation initialisation's finishing adjustment, `rotation_init` ([rotation-init.md](../core/geometry/rotation-init.md)) | `DEFAULT_SCHEDULE`, and each image's observations counted under its last trim, 4 px | the passes, and the count within the inlier test |
| [examples/scanlines_race.rs](../../crates/sfmtool-core/examples/scanlines_race.rs) and [scripts/scanlines_race_early_stop.py](../../scripts/scanlines_race_early_stop.py) | the default schedule or one `(inf, 1000)` round | the passes, or one plain solve |

The measurements' scripts are not in the repository, so none of them is a
caller to migrate.

**What happens to the schedule's types.** `BaSchedule`, `DEFAULT_SCHEDULE`,
`GROW_SCHEDULE`, `check_schedule` and the refusals `EmptySchedule`,
`ScheduleTrim` and `ScheduleLossScale` remain while any caller runs the
schedule, and are deleted in the last step, with the kernel's `schedule` and
`min_track` arguments. The trim and loss scale in pixels become
`guard_sigmas` and `loss_scale_sigmas`, checked as positive (the guard may be
infinite) by the options' own refusals.

**Parity.** A one-round schedule `(∞, s)` with no derived prior already is a
plain solve: its round has no re-triangulation, and its trim leaves out only
the residuals that are not valid, the observations under the in-front floor
and the tracks under `min_track`. So
`bundle_adjust_solve` over the mask that round keeps, at `sigma_px ·
loss_scale_sigmas = s`, must return the kernel's answer bit for bit. That is
the first step's test, on the kernel's test scenes.

**Tests of the steps.** Each step on a synthetic scene with what it must find:
injected mismatches in fitting images (set aside), an observation set aside
while its point was displaced (re-admitted once the point is moved back), an
image displaced far from its pose (stuck, resected, then fitting), an image
with three observations (unconstrained, never resected), a track with one
consistent observation (set aside), a borderline observation over several
passes (no reversal inside the margin), and points at infinity in each. Then
the passes on the test data's ground truths from perturbed starts, against the
ground truths.

**The `.sfmr` format is not affected.** The decisions live in the call's
`Inclusion` and its report; no column records them, and the reconstruction
written back has the columns it has today.

## Measurements

These were taken with scripts that are not in the repository, on six
captures: a 333-image walking video (3840×2160), an 85-image object capture,
a 337-image close-range tabletop capture (3840×2160), a 349-image object
capture, a 36-image 200-megapixel street capture in eight hand-edited
versions, and a 143-image 200-megapixel early-stage capture. Three
configurations were compared: the default schedule; keeping everything, one
round with a trim of 10⁶ px; and passes of the steps above, the noise-scaled
outer loop. The passes measured the stuck share and the resection's
comparison against the capture's σ, re-estimated after each solve over the
observations of fitting images and of points in the solve, and read the
per-image σ, floored at the capture's, only in the mismatch test.

### From perturbed starts

Each capture's reference was perturbed, rotations by about 0.2° and centres by
about 0.5% of the scene's extent (a tenth of that on the 349-image and 200 MP
captures), then adjusted in full. The figure is the largest rotation
difference of any image from the reference, with the time where it was
recorded.

| Capture | Default schedule | Keep everything | Passes |
|---------|------------------|-----------------|--------|
| Walking video, 333 images | 0.048°, 83 s | 0.070°, 121 s | 0.005°, 57 s |
| Object, 85 images | 1.64° | 0.006°, 3 s | 0.011°, 2 s |
| Object, 349 images | 0.029°, 113 s | 0.016°, 96 s | 0.010°, 8 s |
| Tabletop, 337 images | 13.4°, 493 s | 10.8°, 600 s | 0.043°, 80 s |
| Street, 200 MP | 0.064° | 0.018° | 0.017°, 4 s |

Keeping everything frees the images the trim had kept off: on the 85-image
capture they stayed about 0.55% of the extent off under the default schedule
in every run. It also lets one gross outlier image drag the rest: a subset
pipeline on the walking video that started from 6 images ended 11.4° and 35%
off even after a full adjustment.

### Subset pipelines

With the passes as the final adjustment, subset pipelines reach the same
answer from every subset size tested: 0.005° on the walking video from 6
images, 0.010° on the 349-image capture at every size, and 0.044° on the
tabletop from 8 and from 34 images. With the default schedule as the final
adjustment, the same pipelines choosing their subset by consensus ended up to
37.8° off, and those that added images a few at a time ended 82° to 168° off.

### From sound references

Started from the references themselves, the passes move them by at most
0.004° at the median and 0.041° for the worst image. They set aside 0.5% to
4% of the observations, and end 0.005° to 0.06° from the solve that keeps
every observation.

### The early-stage capture

The 143-image capture has 7 posed images with no observations, one of them
about 29 km from the rest, and about 30 with fewer than 10. No adjustment can
move those. Re-resection never triggered. The approaches disagreed by 0.10° to
0.24° at the median and 1.6° to 8.8° for the worst images, all among the
weakly observed ones. The subset pipeline failed on one or two of three seeds.
On a later version of the capture the passes named 773 inconsistent
observations and 145 points. The default schedule moved the most stuck images
into place on this capture.

### The eight versions of the street capture

The versions that removed points without adjusting again were less settled
each time: the cost of each at its own state rose from 39.6 thousand to 80.2
thousand. A version that cut one image to 7 observations was the least
settled: an adjustment moved it by 1.2°. The version that changed the camera
model lowered σ from 1.39 to 0.36 px, and every version after it moved by
0.02° or less under an adjustment.

### Keypoint-scale normalisation

Dividing each residual by its keypoint's scale brought σ to 0.18 to 0.30
across six captures, against 0.048 to 0.82 px without it, but made σ no
steadier within a capture.

### What is not measured

- The 5σ inlier test and the per-image σ of the mismatch test, floored at the
  capture's, were chosen after seeing the 85-image capture. They need
  checking on captures that were not used to choose them.
- The rule for resecting stuck images on an early solve: it never triggered
  on the early-stage capture, so it is untested where it would matter most.
- The defaults of `stuck_fraction`, `min_observations`, `readmit_sigmas`,
  `guard_sigmas` and `settled_fraction`.
- The passes inside growth, where σ is measured over few images.

## Open questions

- **Holding a stuck image out.** A stuck image whose new pose is not kept
  stays in the solve under the robust loss. Whether it should instead be held
  out of the next solve, so that it cannot drag the rest, is open.
- **The guard.** Whether the solve needs `guard_sigmas` at all once the
  passes run, and its value if it does.
- **The per-image prior.** Whether the derived widths stay inside one solve,
  which runs a single round twice, or are derived once per pass.
- **Why re-resection never triggered on the early-stage capture.** No RANSAC
  pose beat an image's current one there. Whether that was the rule's
  comparison at the capture's σ, the weakly observed images raising the
  capture's σ, or the capture itself is unmeasured.
- **Early in growth.** Whether σ from a few images is good enough, or the
  growth adjustments need a floor or the keypoint-scale prior there.
- **Pixel bounds outside the solve.** The resection's 3 px inlier fraction,
  `pose_inlier_fraction`'s 3 px force-accept bound in growth, and the
  adjustment step's `inlier_px`: which of them move to units of σ, and when.
- **The viewer's lists.** Where the report's lists are shown, and whether a
  set-aside observation is drawn differently in Track View.
- **Names.** `bundle_adjust_solve`, `bundle_adjust_in_passes`, *set aside*
  and `MedianNoise` are proposals, to be settled in the glossary.

## Steps

1. **The plain solve beside the schedule.** `bundle_adjust_solve`, with the
   parity test against a one-round `(∞, s)` schedule.
2. **The decision steps and the passes.** `median_noise`, `classify_images`,
   `resect_stuck_images`, `test_mismatches`, `test_tracks` and
   `bundle_adjust_in_passes`, with the tests above, bound in Python, and
   measured again on the test data and on captures not used to choose the
   defaults.
3. **Switch the callers**, one at a time in the order of the table: the
   reconstruction-level adjustment with the viewer, the MCP tool and
   `sfm xform --bundle-adjust`, then the adjustment step with growth, then the
   rotation initialisation. The viewer's lists come with the first.
4. **Drop the schedule**: `BaSchedule`, `DEFAULT_SCHEDULE`, `GROW_SCHEDULE`,
   `check_schedule`, the schedule refusals and the kernel's `schedule` and
   `min_track` arguments.
