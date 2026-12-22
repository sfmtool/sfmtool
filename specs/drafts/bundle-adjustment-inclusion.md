# Deciding what takes part in a bundle adjustment, between solves

**Status:** Draft. Amended
[core/geometry/bundle-adjustment.md](../core/geometry/bundle-adjustment.md)
(the schedule's trim) and
[core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)
(the schedule, `check_schedule`, and the points that do not come back). Every
step below is built and specified in those specs; what this draft still holds
is its measurements and § "Open questions". Its
first step, the plain solve, is built and specified in
[bundle-adjustment.md § The plain solve](../core/geometry/bundle-adjustment.md#the-plain-solve),
and the first three parts of its second, the shared state, the decision steps
(b), (c), (e) and (f), the resection of stuck images (d) and the passes (h)
and (i), in
[bundle-adjustment.md § Deciding inclusion between solves](../core/geometry/bundle-adjustment.md#deciding-inclusion-between-solves).
Their Python bindings, the fourth part, are built and specified in
[bundle-adjustment.md § The solve, the steps and the passes](../core/geometry/bundle-adjustment.md#the-solve-the-steps-and-the-passes),
and the measurements of their defaults, the fifth, are in
[bundle-adjustment-measurements.md § The passes' defaults](../core/geometry/bundle-adjustment-measurements.md#the-passes-defaults).
The first part of the callers' switch, the reconstruction-level adjustment
and `sfm xform --bundle-adjust` (step 3a), is built and specified in
[core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)
and [cli/reconstruction/xform/xform-command.md](../cli/reconstruction/xform/xform-command.md);
its second, the viewer's dialog and its wire tool (step 3b), in
[gui/edits/bundle-adjust.md](../gui/edits/bundle-adjust.md) and
[gui/mcp-server.md](../gui/mcp-server.md#resect_camera_image--bundle_adjust).
The first part of its third, the adjustment step and its form at several
focals with their bindings (step 3c-i), is built and specified in
[core/geometry/point-subset-adjustment.md](../core/geometry/point-subset-adjustment.md).
Its second part (step 3c-ii) moved the scanlines race example and its script
to the passes; growth and the rotation initialisation were run on the passes
and measured, and stayed on the schedule at first, for the reason
§ "A contaminated start" gives
([bundle-adjustment-measurements.md § Growth and the rotation initialisation on the passes](../core/geometry/bundle-adjustment-measurements.md#growth-and-the-rotation-initialisation-on-the-passes)).
The consensus start that answers it is built and specified in
[bundle-adjustment.md § The passes](../core/geometry/bundle-adjustment.md#the-passes)
and measured in
[bundle-adjustment-measurements.md § The consensus start on the passes](../core/geometry/bundle-adjustment-measurements.md#the-consensus-start-on-the-passes),
and the rotation initialisation's finishing adjustment now runs on the
passes, specified in [core/geometry/rotation-init.md](../core/geometry/rotation-init.md).
Growth's adjustments run on the passes too, a force-accept's verification
adjustment sparing the new image's observations from the guard, specified in
[core/geometry/grow-reconstruction.md](../core/geometry/grow-reconstruction.md)
and measured in
[bundle-adjustment-measurements.md § Growth on the passes](../core/geometry/bundle-adjustment-measurements.md#growth-on-the-passes).
The first half of the schedule's removal, step 4a, which takes the schedule
out of every caller and every binding, is built: the callers' specs above
describe them with no schedule, and
[bundle-adjustment.md § Bindings](../core/geometry/bundle-adjustment.md#bindings)
the plain solve's binding in place of the kernel's. Its second half, step 4b,
which removes the schedule's types from the kernel, is built:
[bundle-adjustment.md § The plain solve](../core/geometry/bundle-adjustment.md#the-plain-solve)
describes the solve taking its guard and loss scale directly. The
measurements below are taken, and the interface they shaped is built.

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

This section describes the kernel as it was when this draft was written; the
steps below removed what it describes. The kernel, `bundle_adjust` in
[bundle_adjust.rs](../../crates/sfmtool-core/src/geometry/bundle_adjust.rs),
ran a schedule of rounds, each a `BaSchedule { trim_px, loss_scale }`. Before
each round it kept the observations whose residual norm was under `trim_px`,
then dropped the points left with fewer than `min_track` kept observations,
then solved the rest under a soft-L1 loss of scale `loss_scale`; every round
after the first first re-triangulated every point from all supplied
observations. `DEFAULT_SCHEDULE`, defined in the same file, was three rounds:
trims of 50, 12 and 4 px with loss scales of 5, 2 and 1 px. Growth's own
adjustments ran `GROW_SCHEDULE`, (30 px, 3 px) then (8 px, 1.5 px), in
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

Pixel bounds were also used outside the solve. The rotation initialisation
under a schedule counted each image's observations under the schedule's last
trim, 4 px for `DEFAULT_SCHEDULE`
([rotation_init.rs](../../crates/sfmtool-core/src/geometry/rotation_init.rs)),
and the adjustment step under a schedule, as growth ran it, counted
inliers under `inlier_px`, 3 px by default
([point-subset-adjustment.md](../core/geometry/point-subset-adjustment.md)).
A 4 px cut over all observations, used to score candidate solves, scored
wrong solves below the right one: under the cost over all observations, one
such wrong solve cost 13.9 million against 696 for the optimum.

### The other decisions inside the solve

The solve makes other decisions about its observations and points. Each
either stays in the solve or moves out:

| Decision | Where it is specified | Proposal |
|----------|-----------------------|----------|
| The residual trim, per round | the kernel's schedule, removed in step 4b | Moves out: the mismatch step. |
| `min_track` survivors per point | the same step | Moves out: the track step. |
| Re-triangulation between rounds, which re-admits trimmed observations | the same section, step 1 | Moves out: the passes re-triangulate the points set aside, and the mismatch step re-tests every observation each pass. |
| The in-front floor and a projection that fails | [bundle-adjustment.md § The in-front floor](../core/geometry/bundle-adjustment.md#the-in-front-floor) | Stays: an observation with no valid residual cannot take part in any solve. The solve reports it, and the steps read it as not fitting. |
| The degenerate exit under `min_obs` | the kernel's rounds, step 2 | Stays, read over the observations given. |
| The storage decision of a free point, a position or a direction | [bundle-adjustment.md § The storage decision](../core/geometry/bundle-adjustment.md#the-storage-decision) | Stays: it decides a point's representation, not whether it takes part. It reads the observations given rather than the final round's kept set. |
| The scanlines race | [bundle-adjust.md § The rolling-shutter scanlines](../core/reconstruction/bundle-adjust.md#the-rolling-shutter-scanlines) | Stays: it chooses a camera model. Both solves are given the same observations, so the costs compare over one set, and the early stop's clause for rounds that kept different counts no longer arises. |
| The per-image prior's derived widths, which make a one-round schedule run twice (`rounds_run`) | [bundle-adjustment.md § The per-image release](../core/geometry/bundle-adjustment.md#the-per-image-release) | Stays inside one solve ([open question](#open-questions)). |
| Protected observations, never trimmed and solved at a wider loss | [bundle-adjustment.md § Protected observations](../core/geometry/bundle-adjustment.md#protected-observations) | The wider loss stays in the solve; the steps never set aside a protected observation. |
| A free point's inverse-depth anchor, the centroid of the cameras observing it | [bundle-adjustment.md § The parametrisation](../core/geometry/bundle-adjustment.md#the-parametrisation) | Stays, read over the observations given less the guard's, so that one left out does not pull it ([The plain solve](../core/geometry/bundle-adjustment.md#the-plain-solve)). |
| The in-front floor's median, a scene length | [bundle-adjustment.md § The in-front floor](../core/geometry/bundle-adjustment.md#the-in-front-floor) | Stays, read over every supplied observation as the schedule reads it: the observations it is read over change no verdict ([The plain solve](../core/geometry/bundle-adjustment.md#the-plain-solve)). |
| A released spline's reach target, past each camera's farthest observation | `SplineTrendOptions` in [bundle_adjust.rs](../../crates/sfmtool-core/src/geometry/bundle_adjust.rs) | Stays, read over every supplied observation, so that the map still reaches the pixel of a set-aside observation the next pass tests again ([The plain solve](../core/geometry/bundle-adjustment.md#the-plain-solve)). |

## The proposed interface

The functions live beside the kernel, in
[bundle_adjust/inclusion.rs](../../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion.rs),
which holds the plain solve, the steps and the passes, with the
reconstruction-level adjustment in
[reconstruction/bundle_adjust.rs](../../crates/sfmtool-core/src/reconstruction/bundle_adjust.rs)
calling the composite. The steps that read residuals take the solve's
residual norms with the kernel's `obs_img` and `obs_pt`, and the resection
takes the kernel's `uv` and point rows; each takes the `point_at_infinity`
mask where it needs to tell a direction from a point, so points at infinity
take part in every step as they do in the solve: a direction's observation has
a residual in pixels like any other.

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

Built: `Inclusion`, `ImageClass`, `ObservationInclusion`, `PointInclusion`
and `InclusionInputError`, specified in
[bundle-adjustment.md § The shared state](../core/geometry/bundle-adjustment.md#the-shared-state).
`Inclusion` is a value the caller holds between passes, so a caller can run
any step alone, run them in another order, or edit the entries by hand
between two solves. No step panics on its input: each checks lengths, indexes,
residual norms, noise levels and settings first and returns an
`InclusionInputError`, writing nothing.

Building it changed the sketch this draft had. The masks `observations:
Vec<bool>` and `points: Vec<bool>` became one entry per observation and per
point that says why it is not included: `Mismatch` or `Inconsistent`, the
mismatch and track tests' own decisions, which they test again on every call,
or `Excluded`, the caller's, which no step re-admits. With a bare mask a hand
edit that set an observation aside would be undone by the next mismatch test
wherever its residual is small. `Inclusion::included_observations(obs_pt)`
gives the plain solve's `included` mask, an observation and its point both
included. The error's variants are `Length`, `ImageIndex`, `PointIndex`,
`ResidualNorm`, `NoiseLevel` and `Setting`.

### (a) The solve

Built: `bundle_adjust_solve` and `BundleSolveOptions`, one robust
Levenberg–Marquardt solve over the observations `included` marks, at a loss
scale of `loss_scale_sigmas · sigma_px`, with no trim between rounds, no
`min_track` and no re-triangulation, and the guard as its one inclusion
decision, off by default. Its interface, its result (`final_round.kept` is the
given set less the guard's and the invalid residuals; `residual_norms` cover
every supplied observation) and its parity with the schedule are in
[bundle-adjustment.md § The plain solve](../core/geometry/bundle-adjustment.md#the-plain-solve).
Two things were settled in building it. `BundleSolveOptions` has no `Default`:
`BundleSolveOptions::new(loss_scale_sigmas)` takes the loss scale and defaults
the rest (no guard, 60 iterations, a degenerate exit under 12), since no loss
scale in units of σ has been measured; `AdjustmentPassesOptions::default`
carries provisional ones per pass ([(h)](#h-the-passes)). And under a derived
per-image prior the solve runs its round twice, as the kernel does, but the
second run re-triangulates nothing and reads the guard no more
([open question](#open-questions)).

### (b) The noise estimate

Built: `median_noise`, `MedianNoise` and `MedianNoiseOptions`, specified in
[bundle-adjustment.md § The noise estimate](../core/geometry/bundle-adjustment.md#the-noise-estimate).
The capture's per-axis σ is the median residual norm over the included
observations of fitting images and of points in the solve, divided by
1.1774, `√(2 ln 2)`, and never under the keypoint resolution, with the median
from `sfmtool_core::numeric`. It is measured again after every solve, since
the residuals shrink as the solve improves, and the images and points the last
pass left out do not count toward it. A per-image σ is the same median over
one image's included observations, never under the capture's σ, and the
image classes read the capture's σ instead, because a misplaced image raises
its own σ with its residuals and would never test as stuck.

Building it changed the sketch in four ways:

- **No keypoint-scale option.** The sketch had `keypoint_scale: bool` and a
  `keypoint_scales` argument, dividing each residual by its keypoint's
  detection scale first. It is not built: the measurements found it made σ
  no steadier within a capture
  ([Keypoint-scale normalisation](#keypoint-scale-normalisation)), it was off
  by default, and it would only be sound if every step divided the residuals
  it tests the same way. A later change can add it to every step at once if
  it is wanted.
- **`+∞` is not noise.** An observation with no valid residual is not counted
  in either median. With nothing to count, as after a solve's degenerate exit,
  `sigma_px` is `None`: the image classes then class no image stuck, and the
  mismatch and track tests test nothing.
- **The per-image σ is resolved.** `image_sigma_px` holds what the tests read
  for each image, the capture's σ where the image has fewer than
  `min_image_observations` observations in the data (every observation the
  caller has not excluded, of a point the caller has not excluded, set aside
  by the steps or not) or no included one with a valid residual, and
  `image_observations` holds the count each image's median read.
- **The track test reads the per-image σ too**, not the mismatch test alone
  (see [(f)](#f-track-consistency)).

### (c) Image classification

Built: `classify_images`, `ImageClassOptions` and `ImageClassification`,
specified in
[bundle-adjustment.md § The image classes](../core/geometry/bundle-adjustment.md#the-image-classes).
An image is **unconstrained** when it has fewer than `min_observations`
observations of finite points in the data: no adjustment can place it, and an
observation of a direction constrains its rotation but not its centre. It is
not stuck, is never resected by these steps, and is reported so that a person
can add observations to it or remove it. An image with no observation at all
is the *untracked* image of the resection's words ([GLOSSARY.md](../GLOSSARY.md)).
An image is **stuck** when it has enough observations but the share within
`inlier_sigmas · σ`, at the capture's σ, is under `stuck_fraction`. Every
other image is **fitting**.

Building it changed the sketch:

- **It writes the classes.** `classify_images` takes the `Inclusion` mutably,
  reads each image's previous class for the margin of
  [(g)](#g-a-margin-before-a-decision-reverses), and writes the new classes to
  `inclusion.images`. The report drops its `classes` field and gains
  `changed`, the images whose class the call changed, which the passes'
  settled test needs. Its count field is `observations_of_finite_points`.
- **Points at infinity in the share.** The share counts every included
  observation, of directions as of finite points, and a residual of `+∞` as
  outside the test, so an image turned until its points are behind it is
  stuck rather than unconstrained. `point_at_infinity` is an
  `Option<&[bool]>`, as the solve takes it.
- **With no capture σ** no image is stuck, and the shares are `NaN`.
- **The unconstrained count is of the data.** The sketch counted included
  observations, those still in the solve. Built that way, a fitting image
  that lost observations to the mismatch test could fall under
  `min_observations`, become unconstrained, and keep its set-aside
  observations for good, since the mismatch test did not test an
  unconstrained image's, while telling a person that the data cannot place an
  image the steps had taken observations from. The count is of every
  observation the caller has not excluded, of a point the caller has not
  excluded, whether the steps set it aside or not, for `min_observations` and
  `min_image_observations` alike, with the finite and infinite split as
  before. An image whose observations in the data are all set aside has a
  share of 0 for the stuck test.

### (d) Resecting stuck images from scratch

Built: `resect_stuck_images`, `StuckResectionOptions`, `StuckResection` and
`StuckResectionEnd`, specified in
[bundle-adjustment.md § The resection of stuck images](../core/geometry/bundle-adjustment.md#the-resection-of-stuck-images).
Each stuck image is resected by `resect_pose`
([absolute-pose.md](../core/geometry/absolute-pose.md)) with no initial pose,
so the RANSAC starts from nothing rather than from the pose that is stuck,
through the image's own intrinsics, and the new pose is kept only where
strictly more of the image's observations fall within `inlier_sigmas · σ`, at
the capture's σ, at it than at the old one; the image's own σ would grow with
a bad pose and flatter it. `resect_pose`'s own inlier fraction counts within a
fixed 3 px and is not read. A stuck image whose new pose is not kept keeps its
pose, its class and its observations, and is listed. The call takes a
`Progress` because it runs one RANSAC per stuck image, in parallel.

Building it settled the four questions the sketch left open:

- **What it reads.** Every observation of the image the caller has not
  excluded, of a point that is included: the set-aside `Mismatch`
  observations too, since an image whose observations are all set aside is
  stuck by its data and has no other observations to be resected from, and
  the RANSAC leaves out what does not agree with its pose. Not a point set
  aside as `Inconsistent`, whose position fewer than `min_track` of its
  observations agreed with. The RANSAC reads the observations of finite
  points, as `gather_image_correspondences`
  ([growth-steps.md](../core/geometry/growth-steps.md)) gathers them; the P3P
  estimator cannot take a direction, which constrains the rotation alone, so
  an observation of a point at infinity is not a correspondence, but the keep
  test counts it.
- **The floor.** `StuckResectionOptions::resect` is a `ResectPoseOptions`,
  whose `min_consensus` defaults to growth's `P3P_MIN_CONSENSUS_GROW`, 12.
  An image with fewer correspondences than `max(min_consensus, 6)`, the
  estimator's own floor, is not attempted and is reported
  `TooFewCorrespondences` with its counts, never passed over in silence, so a
  stuck image of 6 to 11 observations of finite points is listed for a person
  to see. Every other way an image is not attempted or not kept has its own
  `StuckResectionEnd`: `NoCaptureSigma`, `Cancelled`, `NoConsensus` and
  `NotBetter`.
- **The intrinsics and the threads.** Each image is read through its camera
  with its `BaCameras::image_adjustments` entry applied, focal, principal
  point, radial correction and rolling-shutter rates on the camera's
  scanlines, as `ImageSet::image_intrinsics` builds it; the rates are held.
  Each image's RANSAC is seeded from `(seed, image)` as the batch resection's
  is, so the images run in parallel and the result does not depend on the
  thread count. A cancel is read before each image: one whose resection had
  begun is written, one not begun keeps its pose and is reported `Cancelled`.
- **The record.** The call reads `inclusion` and does not write it. A
  resected image stays stuck until the next pass classifies it at the
  residuals of the solve that follows; classed fitting at once, the mismatch
  test of the same pass would judge its observations at the residuals the last
  solve measured at the old pose, and set them all aside.

### (e) Setting mismatches aside

Built: `decide_mismatches`, `MismatchOptions` and `MismatchReport`, specified in
[bundle-adjustment.md § The mismatch test](../core/geometry/bundle-adjustment.md#the-mismatch-test).
An observation is a mismatch when its residual is over `set_aside_sigmas ·
max(σ_image, σ)` while its image is fitting and its point is in the solve: the
image and the point agree with their other observations, so this one is the
odd one out. Included observations of a stuck or unconstrained image are
never set aside, so a misplaced image keeps the observations that would pull
it back. Every set-aside observation is tested again on every pass, whatever
its image's class and its point's state, at the residual its point and image
have then, so a later pass that moves either can re-admit it.

Building it changed the sketch:

- **No `classes` argument.** The test reads the classes from
  `inclusion.images`, where `classify_images` writes them, so the two cannot
  disagree.
- **Protected observations.** It takes the solve's `protected` mask. A
  protected observation is never set aside, and one found set aside as a
  mismatch is re-admitted, as the kernel's trim never trims one.
- **Re-admission reads every class and state.** Setting aside reads only
  fitting images and points in the solve, but a set-aside observation is
  re-admitted once it fits whatever its image's class and its point's state,
  so no class an image passes through and no point set aside keeps it out.
  An observation the caller excluded is never tested.

### (f) Track consistency

Built: `decide_tracks`, `TrackOptions` and `TrackReport`, specified in
[bundle-adjustment.md § The track test](../core/geometry/bundle-adjustment.md#the-track-test).
A point with fewer than `min_track` consistent observations is set aside,
with its observations, and a set-aside point with `min_track` again, under the
re-admission bound, is re-admitted. A set-aside point is tested again on every
call whatever its images' classes.

Building it changed the sketch, which took only `obs_pt`, the `Inclusion` and
`min_track`, and counted a point's included observations:

- **It reads the residuals.** A track with one consistent observation, the
  case this draft's tests name, can have several included observations that
  do not fit it, so a count of included observations would not find it. A
  consistent observation is one within `inlier_sigmas · max(σ_image, σ)` in a
  fitting image, the same per-image σ the mismatch test reads, with a valid
  residual. It takes the residuals, the `MedianNoise` and the `protected`
  mask, and its settings are `TrackOptions { min_track, inlier_sigmas,
  readmit_sigmas }`.
- **Stuck and unconstrained images are not judged.** Their included
  observations with a valid residual count as consistent, as the mismatch test
  leaves them in: their residuals say the image's pose is wrong, not the
  point, and setting the point aside would take from a stuck image the
  observations that would pull it back.
- **Protected observations.** An included protected observation counts as
  consistent whatever its residual, and its point is never set aside, since
  that would set the protected observation aside with it.

The passes re-triangulate each set-aside point, through the retriangulation
operation the kernel's rounds use today
([triangulation-rules.md](../core/reconstruction/triangulation-rules.md)),
before the next solve ([(h)](#h-the-passes)).

### (g) A margin before a decision reverses

Built in (c), (e) and (f). `readmit_sigmas` is under `set_aside_sigmas` and
under the track test's `inlier_sigmas`, and the image classes use the same
kind of margin: an observation set aside at 5σ is re-admitted only below
4σ, and an image leaves the stuck class only at a share of 0.6, above the
0.5 that put it there. Without the margin, an observation near the bound
changes side as the solve moves it by a fraction of σ. In the measurements
below, a version of the passes changed 0.1 to 0.3% of its observation set on
every pass and ran until its 5-pass cap. Step 2c-iii measured the margins:
re-admission bounds of 3 to 5σ gave the same answers, so 4 is kept, and the
leaving share of 0.6 changed nothing on the captures measured and stays
provisional
([bundle-adjustment-measurements.md § The passes' defaults](../core/geometry/bundle-adjustment-measurements.md#the-passes-defaults)).

### (h) The passes

Built: `bundle_adjust_in_passes`, `AdjustmentPassesOptions`, `PassesEnd`,
`AdjustmentPasses` and `AdjustmentPassesError`, specified, with an example
call, in
[bundle-adjustment.md § The passes](../core/geometry/bundle-adjustment.md#the-passes).
Building it changed the sketch, which measured σ, classified, resected, tested
the mismatches and the tracks, re-triangulated and then solved, and which
stopped when a pass changed no image's class:

- **The order.** A pass resects the images the last pass found stuck and
  re-triangulates the points it set aside, then solves, then measures σ,
  classifies and tests at that solve's residuals. What moves the state comes
  before the solve and the decisions after it move nothing, so the state
  returned is always a solve's, its residual norms at the poses and points
  handed back, and the decisions never read the start's residuals, at which a
  perturbed start would look like mismatches everywhere.
- **The first σ** is read at the start, over the caller's inclusion: a
  perturbed start gives a loose first loss scale and guard, as in the
  measurements.
- **The consensus start.** Built: before the first pass, with
  `consensus_start` on, the default, every point in the solve but a held one
  is placed again by the consensus fit at the current poses, at a bound of
  `mismatch.set_aside_sigmas` times σ read in up to four rounds from the
  start's σ down, and the observations it names as disagreeing and the free
  points it finds no consensus for are set aside before the first solve, for
  the mismatch and track tests to re-admit. A ranged point keeps its
  distance, and an image most of whose observations disagree keeps them. It
  answers a start whose points were placed through mismatches, whose σ read
  many times the noise and loosened the first solve to near least squares
  ([bundle-adjustment.md § The
  passes](../core/geometry/bundle-adjustment.md#the-passes),
  [bundle-adjustment-measurements.md § The consensus start on the
  passes](../core/geometry/bundle-adjustment-measurements.md#the-consensus-start-on-the-passes)).
- **The solve's settings.** `AdjustmentPassesOptions` holds a loss scale per
  pass, `loss_scale_sigmas`, 40, 16 and then 8 times σ, the default
  schedule's 5, 2 and 1 px at σ = 1/8 px, and a guard of 20σ, the values the
  measurements ran, with the iteration budget and the degenerate exit, in place
  of one `BundleSolveOptions`. Step 2c-iii measured both and kept them.
- **The guard holds a stuck image out.** The steps leave a stuck image's
  observations included, and the guard leaves out of each solve those its
  start puts far off: a stuck image whose resection finds nothing better takes
  no part, and does not drag the rest.
- **Re-triangulation.** Only set-aside points are re-triangulated, from their
  observations in fitting images, the set-aside ones among them, and a point
  in the solve is never moved: the next solve starts it where the last left
  it. A set-aside point would otherwise be tested again at the position it had
  when it was set aside, and a point that started far off would never come
  back. This settles the open question of testing a set-aside point again.
- **Stopping.** The passes settle after a pass that resected no image,
  classed no image newly stuck and changed no more than `settled_fraction` of
  the observations in the data as members of the solve's set (0.003, raised
  from 0.001 by the measurements of step 2c-iii), or stop at `max_passes` (8,
  measured). Since step 2c-iii the settling pass must also have read the last
  entry of `loss_scale_sigmas` and seen σ fall by no more than
  `settled_sigma_fall` (0.1) over its solve, so that the passes do not settle
  on a first solve that ended with σ far above the noise. Other class changes
  do not hold the passes open: the mismatch test reads the classes the same
  pass wrote. `PassesEnd` gains `Degenerate`, for a solve's degenerate exit or
  a start with no residual to measure σ over, and `AdjustmentPasses::solve`
  is an `Option`, `None` where no solve ran.
- **The error** gains `Setting`, for the passes' own settings. Every setting
  of every step is checked before anything moves.

### (i) What each step reports

Built: `PassReport`, specified in
[bundle-adjustment.md § The passes](../core/geometry/bundle-adjustment.md#the-passes).
Besides the sketch's lists it holds what each pass's solve did, the σ it was
read in, its loss scale, the observations given and solved over, its cost
before and after and how its round ended, the points re-triangulated, the
images whose class changed and the share of the observations whose
membership changed. `largest_rotation_deg` includes the resection's moves.

The lists are what a person editing a solve needs: the observations a viewer
could show as set aside in Track View, the points it could select, and the
stuck and unconstrained images it could list in the report with a button to
select each. A count alone says that something is wrong but not where.

### The reconstruction-level adjustment

Built in step 3a
([core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)):
`BundleAdjustOptions` gains `passes: AdjustmentPassesOptions`, and its
`schedule` became an `Option`, `None` by default, which ran the passes; step
4a removed it, with `max_iters`, `min_track` and `min_obs`, which only the
kernel read. `BundleAdjustReport` gains `passes: BundleAdjustPasses`: σ at the answer, how the passes ended,
each pass's report, the final `Inclusion` with the maps from its entries to
the reconstruction's images and track rows, and the lists, in the
reconstruction's own image, point and track-row indexes. A race's two solves
are plain solves over the passes' final inclusion, after the passes have run
with the raced cameras' rates held at zero. The points still set aside when the passes end
are removed, as step 5 of
[bundle-adjust.md](../core/reconstruction/bundle-adjust.md#5-the-points-that-do-not-come-back)
removes the points the solve cannot support today, and the report lists them.
The set-aside observations stay in their tracks, as trimmed ones do today.

## Callers and migration

| Caller | Today | Would call |
|--------|-------|------------|
| The reconstruction-level adjustment, `sfmtool_core::bundle_adjust` | built (step 3a): `bundle_adjust_in_passes` by default, each race's two solves being `bundle_adjust_solve` over the passes' final inclusion; no schedule (step 4a) | — |
| The viewer's Bundle Adjust dialog ([gui/edits/bundle-adjust.md](../gui/edits/bundle-adjust.md), [bundle_adjust_prompt.rs](../../crates/sfm-explorer/src/bundle_adjust_prompt.rs)) | built (step 3b): the passes, with the checkbox *Set aside observations and points that do not fit* for the decision steps, off being one pass of the plain solve whose steps decide nothing (`passes_options`); the Action Log entry counts the set-aside observations and points and the stuck and unconstrained images, and its breakdown lists them ([state/edits/bundle_adjust_passes.rs](../../crates/sfm-explorer/src/state/edits/bundle_adjust_passes.rs)) | — |
| The MCP tool `bundle_adjust` ([mcp/tools.rs](../../crates/sfm-explorer/src/mcp/tools.rs)) | built (step 3b): `decision_steps` in place of `schedule`, which is refused by name as an unknown argument, and the lists in the reply's `passes` | — |
| `sfm xform --bundle-adjust`, sfmtool path ([_bundle_adjust.py](../../src/sfmtool/xform/_bundle_adjust.py), [xform-command.md](../cli/reconstruction/xform/xform-command.md)) | built (step 3a): `EditedReconstruction.bundle_adjust` at the default passes, printing σ and the counts. The pycolmap path is unchanged | — |
| The bindings `sfmtool.geometry.bundle_adjust`, `EditedReconstruction.bundle_adjust`, `bundle_adjust_point_subset` and `bundle_adjust_point_subset_at_focals` | built (step 4a): `sfmtool.geometry.bundle_adjust`, the kernel under a schedule, removed, with `bundle_adjust_solve` and `bundle_adjust_in_passes` bound in its place; the other three run the passes, take their settings as `passes=`, and take no `schedule`, `min_track` or `inlier_px` | — |
| The adjustment step, `bundle_adjust_point_subset`, and `bundle_adjust_point_subset_at_focals` ([point-subset-adjustment.md](../core/geometry/point-subset-adjustment.md)) | built (step 3c-i): the passes over the point subset by default, the points they do not name excluded and those out of the solve at the end unplaced, and the inlier count within the passes' inlier test, 5σ at the adjusted state, at several focals at the smallest σ of the focals; no schedule (step 4a) | — |
| Growth's adjustments and finishing adjustment, `grow_reconstruction` ([grow-reconstruction.md](../core/geometry/grow-reconstruction.md)) | built (step 3c-ii): the adjustment step in passes, at most three (`GROW_MAX_PASSES`) in each growth adjustment and the default passes in the finishing adjustment, with the consensus start; every growth adjustment spares the nearest half of each image's observations from the guard (`PointSubsetAdjustmentOptions::guard_spared`) and has a set-aside floor (`AdjustmentPassesOptions::set_aside_floor_fraction`; § "Early in growth"); no schedule (step 4a) | — |
| The rotation initialisation's finishing adjustment, `rotation_init` ([rotation-init.md](../core/geometry/rotation-init.md)) | built (step 3c-ii): the passes at their defaults, with the consensus start, the far-field clusters started at the direction of their observed rays, the points the passes set aside unplaced, and each image's observations counted within the passes' inlier test, 5σ at the adjusted state; no schedule (step 4a) | — |
| [examples/scanlines_race.rs](../../crates/sfmtool-core/examples/scanlines_race.rs) and [scripts/scanlines_race_early_stop.py](../../scripts/scanlines_race_early_stop.py) | built (step 3c-ii): `--solve passes`, the default, runs the passes and each race's solves over their final inclusion; `--solve plain` is one pass of the plain solve whose steps decide nothing, at 8000σ with no guard; the script names the solve where it named the schedule | — |

The measurements' scripts are not in the repository, so none of them is a
caller to migrate.

**What happens to the schedule's types.** `GROW_SCHEDULE`, growth's own
schedule, went with `GrowOptions::schedule` in step 4a, since nothing else
read it. `BaSchedule`, `DEFAULT_SCHEDULE`, `check_schedule` and the refusals
`EmptySchedule`, `ScheduleTrim` and `ScheduleLossScale` went in step 4b, with
the kernel's `schedule` and `min_track` arguments. The trim and loss scale in
pixels became `guard_sigmas` and `loss_scale_sigmas`, checked as positive (the
guard may be infinite) by the options' own refusals.

**Parity.** A one-round schedule `(∞, s)` with no derived prior already is a
plain solve: its round has no re-triangulation, and its trim leaves out only
the residuals that are not valid, the observations under the in-front floor
and the tracks under `min_track`. `bundle_adjust_solve` over the mask that
round keeps, at `sigma_px · loss_scale_sigmas = s`, returns the kernel's
answer bit for bit, and so does it over every observation where `min_track`
is one; the first step's tests check both on the kernel's test scenes
([bundle-adjustment.md § The plain solve](../core/geometry/bundle-adjustment.md#the-plain-solve)).
Step 4b removed the schedule and with it those parity tests; it kept the
plain solve and the passes bit for bit.

**Tests of the steps.** Each step on a synthetic scene with what it must find:
injected mismatches in fitting images (set aside), an observation set aside
while its point was displaced (re-admitted once the point is moved back), an
image displaced far from its pose (stuck, resected, then fitting), an image
with three observations (unconstrained, never resected), a track with one
consistent observation (set aside), a borderline observation over several
passes (no reversal inside the margin), and points at infinity in each. Then
the passes on the test data's ground truths from perturbed starts, against the
ground truths. The steps that read residuals are tested on synthetic residual
norms rather than scenes, each with the answer known, and the resection on a
synthetic scene with an image displaced 20° from its pose, which it brings
back. The tests that need a solve between two steps, a misplaced point set
aside, re-triangulated and re-admitted and the displaced image resected and
fitting again, are the passes' own, on synthetic scenes
([bundle-adjustment.md § Testing requirements](../core/geometry/bundle-adjustment.md#testing-requirements)).
The passes on the ground truths from perturbed starts were measured in step
2c-iii, and one of them, the seoul bull ground truth with three images
displaced, is a test of the binding.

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

### The defaults, measured in step 2c-iii

Every default was varied on its own on the four test-data ground truths and
on three captures not used to choose any of them, a 156-image hilltop
capture and a 62-image capture, both from a two-fisheye 360° camera, and a
260-image subset of a 2,078-image walk, from the references and from
perturbed starts, with pixels of their own and with synthetic pixels whose
truth is known
([bundle-adjustment-measurements.md § The passes' defaults](../core/geometry/bundle-adjustment-measurements.md#the-passes-defaults)).
The 5σ inlier test, the 5σ mismatch bound over the per-image σ, the loss
scales of 40, 16 and 8σ, the 20σ guard, both re-admission bounds of 4σ,
`min_image_observations` 10, `min_track` 2 and `max_passes` 8 are kept on
that evidence, and `settled_fraction` is raised from 0.001 to 0.003, which
settles one or two passes sooner with the same answers. The moves of Kerry
Park's weakest image and of a seoul bull image from their references are the
passes correcting a mismatch the reference was solved with and the
capture's own precision.

### What is not measured

- The stuck share of 0.5, the leaving share of 0.6 and the resection's
  consensus floor of 12 changed nothing on the captures measured, where no
  image was stuck but those displaced on purpose, and no value of them kept
  the resection from replacing sound poses on the 62-image capture, whose
  camera model fails over the outer ring of each image. They stay
  provisional. The resection's keep test now also asks for a share of 0.6
  within it at the new pose (`keep_fraction`), which keeps no pose on that
  capture's sound images, and the passes do not resect again an image whose
  kept pose the next solve left stuck. Whether stuck images of 6 to 11
  correspondences, which the floor reports and does not resect, are common
  enough to need a lower floor is not measured: none of the captures had one.
- `min_observations` 6: no capture measured had an image near it.
- The rule for resecting stuck images on an early solve: it never triggered
  on the early-stage capture, so it is untested where it would matter most.
- The passes inside growth on captures with a mismatch rate a matcher
  gives, rather than keypoints moved to random pixels: step 3c-ii measured
  the second, and no real matcher's tracks.

## Open questions

- **The guard.** The passes rely on it to hold out a stuck image whose new
  pose is not kept, which stays included under the steps. Its value, 20σ, is
  measured, and without it the 62-image capture's sound images moved further;
  whether a stuck image should be held out by the inclusion instead, so that
  the guard is not needed, is open.
- **The per-image prior.** Whether the derived widths stay inside one solve,
  which runs a single round twice, or are derived once per pass. The plain
  solve keeps them inside, without re-triangulating between the two runs.
- **Why re-resection never triggered on the early-stage capture.** No RANSAC
  pose beat an image's current one there. Whether that was the rule's
  comparison at the capture's σ, the weakly observed images raising the
  capture's σ, or the capture itself is unmeasured.
- **A contaminated start.** Answered by the consensus start. The passes
  read σ at the start over the observations they are given, and scale the
  first solve's loss and guard by it. When more than about half of those
  residuals are not noise, as in growth's refilled points, which
  `triangulate_unplaced_points` places through every observation of the
  cluster, mismatches included, σ is inflated many times (16.7 px and 57 px
  on the dino ground truth's tracks with 30% of keypoints moved to random
  pixels, against a median residual of 0.6 px without), the first solve is
  close to least squares over the mismatches, and the reconstruction slides
  to where no later pass brings it back. Step 3c-ii measured this in growth,
  in the finishing adjustment on its own and in the rotation initialisation
  ([bundle-adjustment-measurements.md § Growth and the rotation initialisation on the passes](../core/geometry/bundle-adjustment-measurements.md#growth-and-the-rotation-initialisation-on-the-passes)).
  Of the remedies it listed, the passes now re-place every point that is not
  held before the first solve, by the consensus fit at the mismatch bound
  read in rounds from the start's σ down, and set aside what the fit names
  (§ "(h) The passes", "The consensus start"). With it the passes hold the
  contaminated starts measured on the dino, Kerry Park, seattle and seoul
  bull `_v01` tracks and the rotation initialisation's two-image cores, and
  leave the reconstruction-level adjustment's clean starts within about its
  own reach, though on clean growth tracks the start raised the worst rotation
  error on the seoul bull `_v01` and solve file
  ([bundle-adjustment-measurements.md § The consensus start on the passes](../core/geometry/bundle-adjustment-measurements.md#the-consensus-start-on-the-passes)).
  Each round's bound is read in the lower of σ at the residuals' median and
  σ at their lower quartile: on growth's synthetic arcs with 30% of keypoints
  moved, a start where most residuals came from points placed through moved
  keypoints read σ of 178.7 px at the median, a bound of five times it passed
  nearly every pixel, σ fell by 8% and the start ended there, and growth on
  the passes lost images; at the quartile's σ, 0.76 px, it reached the noise
  in one round. Growth on the passes, with the guard sparing a newly
  force-accepted image (§ "Early in growth"), then registered every image on
  67 of 72 draws against the schedule's 70, and on the test data's tracks
  with keypoints moved held as many images within 5° as the schedule
  ([bundle-adjustment-measurements.md § The consensus start's bound from the lower quartile](../core/geometry/bundle-adjustment-measurements.md#the-consensus-starts-bound-from-the-lower-quartile)).
  The rotation initialisation moved to the passes on the earlier runs, once
  its far-field clusters started at the direction of their observed rays
  rather than at the midpoints the passes do not re-triangulate, which on
  its two-image cores had raised σ at the start as much as the mismatches
  did
  ([bundle-adjustment-measurements.md § The rotation initialisation on the passes](../core/geometry/bundle-adjustment-measurements.md#the-rotation-initialisation-on-the-passes));
  growth moved on these runs, with the guard sparing a newly force-accepted
  image (§ "Early in growth").
- **Early in growth.** Answered for the guard; whether σ from a few images is
  good enough, or the growth adjustments need a floor or the keypoint-scale
  prior there, stays open. On growth's synthetic scenes and the test data's
  tracks without mismatches the passes register every image, so σ from the
  seed's three images was good enough there. A second effect of a small σ:
  the guard, 10σ or 20σ of about 0.2 px, left out most observations of an
  image a force-accept had just posed, so its verification adjustment could
  not pull it in, and growth rejected it (an image of the seoul bull solve,
  its tracks with 20% of keypoints moved, at 13% within 3 px after the
  passes with the guard at 10σ and 59% after the schedule). Each such image
  had no P3P consensus and was posed by the neighbour-initialised fallback,
  18 to 50 px off in median residual. The consensus start did not change
  this
  ([bundle-adjustment-measurements.md § The consensus start on the passes](../core/geometry/bundle-adjustment-measurements.md#the-consensus-start-on-the-passes)).
  Step 3c-ii had the guard spare all the new image's observations in a
  force-accept's verification adjustment. That let the image's far
  mismatches pull its pose, and a set-aside bound of 5σ, under a pixel, set
  aside good observations while the reconstruction was partial. Every growth
  adjustment's guard now spares the nearest half of each image's
  observations, by the image's own residuals, and its mismatch and track
  tests set aside nothing nearer than a sixtieth of the image
  ([bundle-adjustment-measurements.md § Growth's guard and set-aside floor](../core/geometry/bundle-adjustment-measurements.md#growths-guard-and-set-aside-floor)).
  Nothing else exempts them. Protecting them instead let the image move its own points and
  accepted wrong poses, and sparing every image posed since the last
  adjustment did no better than the schedule; with the rule growth on the
  passes holds as many images within 5° as the schedule on the test data's
  tracks with keypoints moved
  ([bundle-adjustment-measurements.md § Growth on the passes](../core/geometry/bundle-adjustment-measurements.md#growth-on-the-passes)).
- **Pixel bounds outside the solve.** The resection's 3 px inlier fraction,
  `pose_inlier_fraction`'s 3 px force-accept bound in growth, and the
  adjustment step's `inlier_px`, which growth reads only under
  `GrowOptions::schedule`: which of them move to units of σ, and when. The adjustment step
  counts in units of σ under the passes since step 3c-i, and the rotation
  initialisation since step 3c-ii.
  `resect_stuck_images` keeps by a test in units of σ, but the RANSAC it runs
  still finds its consensus within 4 px and trims its refinement at 3 px, as
  `resect_pose` does: about 4σ on the tabletop capture and 80σ on the 360×640
  one.
- **The viewer's lists.** Step 3b shows them as counts in the Action Log
  entry and as lists in its breakdown, by image name and point index. Whether
  a set-aside observation is drawn differently in Track View, or the stuck
  images are selectable from the entry, is open.
- **A pass that settles with changes.** The state returned is the last
  solve's, over a set that can differ from the returned inclusion by up to
  `settled_fraction` of the observations. Whether a settled pass that changed
  anything should run one more solve is open.

## Steps

1. **The plain solve beside the schedule.** Built: `bundle_adjust_solve`,
   with the parity test against a one-round `(∞, s)` schedule
   ([bundle-adjustment.md § The plain solve](../core/geometry/bundle-adjustment.md#the-plain-solve)).
   Its Python binding came with step 2c-ii.
2. **The decision steps and the passes**, in three parts:
   1. *The steps that read residuals* (2a). Built: the shared state
      `Inclusion`, `median_noise`, `classify_images`, `decide_mismatches` and
      `decide_tracks`, with their margins, protected observations and points at
      infinity, tested on synthetic residuals
      ([bundle-adjustment.md § Deciding inclusion between solves](../core/geometry/bundle-adjustment.md#deciding-inclusion-between-solves)).
   2. *Resecting stuck images* (2b). Built: `resect_stuck_images`, with the
      displaced-image test above, the observations it reads and does not, its
      floor, each image's intrinsics, threads and cancellation
      ([bundle-adjustment.md § The resection of stuck images](../core/geometry/bundle-adjustment.md#the-resection-of-stuck-images)).
   3. *The passes* (2c), in three parts:
      1. *The passes themselves* (2c-i). Built: `bundle_adjust_in_passes`,
         with the tests on synthetic scenes, and the decision on what
         observations outside the solve's set shape: its per-round anchors
         read the given set less the guard's, its in-front floor and spline
         reach every supplied observation
         ([bundle-adjustment.md § The passes](../core/geometry/bundle-adjustment.md#the-passes)).
      2. *The Python bindings* (2c-ii). Built: `bundle_adjust_solve`,
         `Inclusion` as `uint8` codes with the names of each, `median_noise`
         and its `MedianNoise`, `classify_images`, `decide_mismatches`,
         `decide_tracks`, `resect_stuck_images` and `bundle_adjust_in_passes`
         in `sfmtool.geometry`
         ([bundle-adjustment.md § The solve, the steps and the passes](../core/geometry/bundle-adjustment.md#the-solve-the-steps-and-the-passes)).
      3. *The measurements* (2c-iii). Built: every default varied on the
         test data's ground truths from perturbed starts and on captures not
         used to choose the defaults, `settled_fraction` raised to 0.003, the
         rest kept or left provisional, and a test of the binding on a
         ground truth
         ([bundle-adjustment-measurements.md § The passes' defaults](../core/geometry/bundle-adjustment-measurements.md#the-passes-defaults)).
3. **Switch the callers**, one at a time in the order of the table, in three
   parts:
   1. *The reconstruction-level adjustment* (3a). Built: the passes by
      default, the schedule an explicit option, the race's solves plain
      solves over the passes' inclusion, the passes' decisions in the report
      and the binding, and `sfm xform --bundle-adjust` at the default passes
      ([core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md),
      [bundle-adjustment-measurements.md § The reconstruction-level adjustment in passes](../core/geometry/bundle-adjustment-measurements.md#the-reconstruction-level-adjustment-in-passes)).
   2. *The viewer and its wire tool* (3b). Built: the dialog's checkbox and
      the MCP tool's `decision_steps` in place of the schedule, off being one
      pass of the plain solve whose steps decide nothing, and the lists in
      the Action Log entry's breakdown and the tool's reply
      ([gui/edits/bundle-adjust.md](../gui/edits/bundle-adjust.md),
      [gui/mcp-server.md](../gui/mcp-server.md#resect_camera_image--bundle_adjust)).
   3. *The other callers* (3c), in two parts:
      1. *The adjustment step* (3c-i). Built: `bundle_adjust_point_subset`
         and `bundle_adjust_point_subset_at_focals` run the passes over the
         point subset by default, the schedule an explicit option, the inlier
         count within the passes' inlier test at σ (at several focals at the
         smallest σ of the focals), the points out of the solve unplaced, the
         passes' decisions in the result, and their bindings' `passes=`;
         growth passed its schedules explicitly, its results unchanged
         ([core/geometry/point-subset-adjustment.md](../core/geometry/point-subset-adjustment.md)).
      2. *Growth and the rest* (3c-ii). Built: the scanlines race
         example runs the passes or one plain solve (`--solve`), and its
         script names the solve. Growth's adjustments and finishing
         adjustment and the rotation initialisation's finishing adjustment
         were run on the passes and measured, and stayed on the schedule,
         since the passes lost images and poses from a contaminated start
         where the schedule did not
         ([bundle-adjustment-measurements.md § Growth and the rotation initialisation on the passes](../core/geometry/bundle-adjustment-measurements.md#growth-and-the-rotation-initialisation-on-the-passes)).
         With the consensus start, which § "A contaminated start"
         describes, the rotation initialisation's finishing adjustment runs
         on the passes by default, its far-field clusters started at the
         direction of their observed rays, and the schedule under an
         explicit `RotationInitOptions::schedule`
         ([core/geometry/rotation-init.md](../core/geometry/rotation-init.md),
         [bundle-adjustment-measurements.md § The rotation initialisation on the passes](../core/geometry/bundle-adjustment-measurements.md#the-rotation-initialisation-on-the-passes)).
         Growth's adjustments run on the passes, at most three in each
         growth adjustment and the default passes in the finishing one, the
         growth adjustments' guard sparing part of each image's
         observations (§ "Early in growth"), and the
         schedules under an explicit `GrowOptions::schedule`
         ([core/geometry/grow-reconstruction.md](../core/geometry/grow-reconstruction.md),
         [bundle-adjustment-measurements.md § Growth on the passes](../core/geometry/bundle-adjustment-measurements.md#growth-on-the-passes)).
4. **Drop the schedule**, now that growth runs the passes, in two halves:
   1. *From the callers and the bindings* (4a). Built:
      `BundleAdjustOptions::schedule` with `max_iters`, `min_track` and
      `min_obs`, which only the kernel read, and `BundleAdjustReport::passes`
      no longer an `Option`; `PointSubsetAdjustmentOptions::schedule` with
      `max_iters`, `min_track`, `min_obs` and `inlier_px`, the step's
      `Schedule` and `InlierBound` refusals, and `PointSubsetAdjustment::passes`
      no longer an `Option`; `RotationInitOptions::schedule`, with the
      rotation initialisation's `BA_MAX_ITERS`, `BA_MIN_TRACK` and
      `BA_MIN_OBS` and its `Schedule` refusal; `GrowOptions::schedule`, with
      growth's `BA_MAX_ITERS`, `BA_MIN_TRACK`, `BA_MIN_OBS` and
      `GROW_SCHEDULE`; the binding `sfmtool.geometry.bundle_adjust`, which was
      the kernel under a schedule, and its default-schedule helper, its
      argument readers kept for `bundle_adjust_solve` and
      `bundle_adjust_in_passes`; the `schedule` argument of
      `EditedReconstruction.bundle_adjust`, `bundle_adjust_point_subset` and
      `bundle_adjust_point_subset_at_focals`, with their `min_track` and the
      point-subset bindings' `inlier_px`; and the callers' tests of the
      schedule. A caller's test that compared with the schedule to pin
      something the passes also do asserts it through the passes or the plain
      solve instead
      ([core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md),
      [core/geometry/point-subset-adjustment.md](../core/geometry/point-subset-adjustment.md),
      [core/geometry/rotation-init.md](../core/geometry/rotation-init.md),
      [core/geometry/grow-reconstruction.md](../core/geometry/grow-reconstruction.md),
      [bundle-adjustment.md § Bindings](../core/geometry/bundle-adjustment.md#bindings)).
   2. *From the kernel* (4b). Built. It deleted `BaSchedule`,
      `DEFAULT_SCHEDULE`, `check_schedule`, the refusals `EmptySchedule`,
      `ScheduleTrim` and `ScheduleLossScale`, the kernel under a schedule
      with its `schedule` and `min_track` arguments, and the staged loop's
      re-triangulation and track count between rounds; `bundle_adjust_solve`
      runs its round, or its two under a derived prior, with its guard and
      loss scale taken directly, and the reconstruction-level adjustment reads
      its "before" residuals through the kernel's projection rather than
      through an empty schedule. The kernel's own tests that passed a
      schedule, in `geometry/bundle_adjust/tests.rs` and its `tests/` modules,
      run the plain solve or the passes, and the passes' comparison with the
      default schedule in `inclusion/passes/tests.rs` compares with one plain
      solve; the tests of the schedule itself, the parity tests against a
      one-round schedule among them, were deleted
      ([core/geometry/bundle-adjustment.md](../core/geometry/bundle-adjustment.md),
      [core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)).
