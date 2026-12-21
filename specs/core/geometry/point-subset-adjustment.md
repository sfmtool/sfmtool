# The Adjustment Step

## Purpose

A loop that grows a reconstruction image by image runs a bundle adjustment
every few images, refining camera poses and 3D points together so that small
errors from each new image do not accumulate. The adjustment step is that
bundle adjustment as one call on the arrays a growth loop holds: it chooses
which observations the adjustment is given, runs the adjustment over them, and
measures how well the adjusted state fits, with a score that compares between
adjustments that start from different focal lengths or different
triangulations. Beside it, `bundle_adjust_point_subset_at_focals` runs the
step from the same poses at each of several focal lengths, which is how a
caller scans for the focal (§ "The adjustment step at several focals"). It is
built on the adjustment step and on `triangulate_points_from_observations`.

The arrays it reads and writes, the observations, the points with their
placed/unplaced and point-at-infinity rules, and the poses, are the state every
piece of reconstruction growth shares
([reconstruction-growth.md](reconstruction-growth.md) § "The state a growth
loop holds"). The step is built on `select_point_subset_of_tracks`, which
chooses a bundle adjustment's observations
([point-subset.md](../reconstruction/point-subset.md)), and on the adjustment
in passes `bundle_adjust_in_passes`
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)), or,
under an explicit schedule, on the kernel `bundle_adjust`
([bundle-adjustment.md](bundle-adjustment.md)); a loop that needs what the
step does not offer, such as point constraints or protected observations,
calls those itself.

## The adjustment step

A loop's bundle adjustment is three operations run one after the other:
choose which observations the adjustment is given, adjust, and measure how
well the adjusted state fits. `bundle_adjust_point_subset`, in
[point_subset_adjustment.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/point_subset_adjustment.rs),
re-exported from `sfmtool_core::geometry` and bound in `sfmtool.geometry` by
[point_subset_adjustment.rs](../../../crates/sfmtool-py/src/geometry/point_subset_adjustment.rs),
is that composition on the arrays the other steps read. It chooses the
observations as a point subset
([point-subset.md](../reconstruction/point-subset.md)), adjusts over them in
passes ([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)),
and counts the inliers, within the passes' inlier test, against a denominator
that stays the same from one adjustment to the next.

```rust
pub struct PointSubsetAdjustmentOptions<'a> {
    pub release: CameraRelease,             // default HELD
    pub free_points: FreePointPolicy,       // default CROSS
    pub schedule: Option<&'a [BaSchedule]>, // default None: the passes
    pub passes: AdjustmentPassesOptions,    // default AdjustmentPassesOptions::default()
    pub guard_spared: Option<&'a [bool]>,   // default None; one per observation; the passes'
    pub max_iters: usize,                   // default 60; the schedule's
    pub min_track: usize,                   // default 2; the schedule's
    pub min_obs: usize,                     // default 12; the schedule's
    pub inlier_px: f64,                     // default 3.0; the schedule's
}

pub struct PointSubsetAdjustment {
    pub camera: CameraIntrinsics,
    pub point_at_infinity: Vec<bool>,          // one per point
    pub observation_in_adjustment: Vec<bool>,  // one per observation
    pub residual_norms: Vec<f64>,              // one per observation
    pub inlier_bound_px: Option<f64>,
    pub inlier_count: usize,
    pub inlier_denominator: usize,
    pub inlier_fraction: f64,
    pub free_point_decision: Option<FreePointDecision>,
    pub passes: Option<PointSubsetPasses>,     // None under a schedule
}

pub struct PointSubsetPasses {
    pub sigma_px: Option<f64>,
    pub end: PassesEnd,
    pub consensus_start: Option<ConsensusStart>, // its observations in the caller's rows
    pub passes: Vec<PassReport>,       // observations in the caller's rows
    pub set_aside: Vec<usize>,         // rows still set aside as mismatches
    pub points_set_aside: Vec<usize>,  // points still set aside, unplaced
    pub stuck: Vec<usize>,
    pub unconstrained: Vec<usize>,
}

pub enum PointSubsetAdjustmentError {
    Length { array: &'static str, len: usize, reference: &'static str, expected: usize },
    Schedule(String),
    Passes(AdjustmentPassesError),
    InlierBound { inlier_px: f64 },
    FocalNotReleasable { camera_model: &'static str },
    DistortionNotReleasable { camera_model: &'static str },
    PerImageRelease,
    Selection(PointSubsetError),
    Adjustment(BaInputError),
    Cancelled,
}

pub fn bundle_adjust_point_subset(
    camera: &CameraIntrinsics,
    point_indexes: &[u32],               // nondecreasing over the candidates
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    candidates: Option<&[bool]>,         // one per observation; None is all
    quaternions: &mut [UnitQuaternion<f64>],
    translations: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    order: &PointOrder,
    subset: &PointSubsetOptions,         // its `images`: the images to adjust
    options: &PointSubsetAdjustmentOptions<'_>,
    progress: &Progress<'_>,
) -> Result<PointSubsetAdjustment, PointSubsetAdjustmentError>;
```

A fixed-focal adjustment of the posed images, over at most 3000 points and 250
observations an image taken in the caller's rank:

```rust
let adjusted = bundle_adjust_point_subset(
    &camera, &point_indexes, &image_indexes, &uv, None,
    &mut quaternions, &mut translations, &mut points, Some(&at_infinity),
    &PointOrder::Rank(rank),
    &PointSubsetOptions {
        max_points: Some(3000),
        max_observations_per_image: Some(250),
        min_observations_per_image: 0,
        images: Some(posed.clone()),
        ..PointSubsetOptions::default()
    },
    &PointSubsetAdjustmentOptions::default(),
    &Progress::none(),
)?;
at_infinity = adjusted.point_at_infinity;
triangulate_unplaced_points(
    &camera, &point_indexes, &image_indexes, &uv,
    &quaternions, &translations, &posed, &mut points, Some(&mut at_infinity),
)?;
```

```python
out = bundle_adjust_point_subset(
    camera, point_indexes, image_indexes, uv, quaternions, translations, points,
    max_points=3000, max_observations_per_image=250, min_observations_per_image=0,
    order="rank", rank=rank, images=posed)
quaternions, translations, points = out["quaternions_wxyz"], out["translations"], out["points"]
```

**Which observations the adjustment is given.** An observation is a
**candidate** unless `candidates` leaves it out. The adjustment is given the
point subset of the candidates whose point is placed, taken in `order` under
`subset`: `select_point_subset_of_tracks` on those rows, with the point count
`points.len()` and the image count `quaternions.len()`. The step takes the
selection's own `PointOrder` and `PointSubsetOptions` rather than fields of
its own, so every choice the selection offers (the caps, the per-image floor,
the minimum track length, the images) is available and means what it means
there. `subset.images` names the images to adjust, and a loop passes the posed
ones, or a window of them; with `None` an image that has no pose yet is
adjusted from whatever its pose row holds. Placement is applied by the step,
not left to `candidates`, because every loop needs it: an observation of a
point with no estimate has no valid residual, which no solve can take part
in, so under a cap such an observation would take a place from one that
constrains the poses.
`candidates` is for a restriction that is
the caller's own, such as the observations a loop has quarantined; an
observation it leaves out is not read, so its indexes need not be valid. The
spread order is refused (`PointSubsetError::SpreadWithoutPositions`), since
an unplaced point has no position to spread by.

**What moves.** The poses and the points are adjusted in place, as the passes
adjust them and as `triangulate_unplaced_points` writes its rows: the
function refines the poses of the images and the rows of the points the
chosen observations name, and leaves every other pose as it is. Every other
point row comes back unplaced: it was estimated at poses the adjustment moved,
so it no longer goes with them. So does every point the passes still set
aside when they end (below). A loop then calls `triangulate_unplaced_points`
([growth-steps.md](growth-steps.md)). The representation each point ends with
comes back in the result rather than through a mutable mask, as the solve
returns it: with the default crossing the adjustment can store a point as a
direction when the caller passed no mask, and a result field cannot be
dropped the way a `None` argument would drop it. A flag is `false` for a row
left unplaced, so the returned flags and `points` are in the form every step
reads.

**The passes over a point subset.** The passes run over the chosen
observations alone, with the arrays the kernel would take: every pose, every
point row, and the observations the selection kept. Their first `Inclusion`
includes every chosen observation and every point those observations name,
and excludes every other point, so no decision step tests a point the
adjustment was not given. Between solves the passes set aside the
observations that do not fit their image and point (the mismatch test), set
aside the points fewer than `passes.tracks.min_track` of whose observations
agree with them (the track test), and resect the images too few of whose
observations fit (stuck images), all in units of the noise level σ the
residuals measure ([bundle-adjustment.md § Deciding inclusion between
solves](bundle-adjustment.md#deciding-inclusion-between-solves)). The step
takes no point constraints and no protected observations, so any point and
any observation it adjusts may be set aside. `guard_spared`, one flag per
observation of the caller's, marks the observations every solve's guard
spares (`bundle_adjust_in_passes`' `guard_spared`, renumbered to the chosen
observations): a chosen observation it marks is solved over however far its
start is, and is tested by the steps as any other. `grow_reconstruction`
spares a force-accepted image's observations in its verification adjustment
this way. When the passes end:

- an observation still set aside as a mismatch stays among those the
  adjustment was given, keeps its residual norm at the adjusted state, and is
  not an inlier; its row is in `PointSubsetPasses::set_aside`;
- a point still set aside comes back unplaced, with its flag `false`, and its
  observations' residual norms are `+∞`, as the reconstruction-level
  adjustment removes such a point
  ([bundle-adjust.md § 5](../reconstruction/bundle-adjust.md#5-the-points-that-do-not-come-back));
  it is in `PointSubsetPasses::points_set_aside`, for the loop to triangulate
  again;
- an image the adjustment was given no observation of, such as one
  `subset.images` leaves out, is classed unconstrained, and stays where it
  was; the stuck and unconstrained images are listed.

`PointSubsetPasses` carries σ at the adjusted state (the median estimate over
the observations still in the solve), how the passes ended and each pass's
report, its observations renumbered to the caller's rows. A cancelled call
returns `Cancelled`; a degenerate one returns its state with every residual
norm `+∞` and no inlier, as a schedule's degenerate exit does.

**Under an explicit schedule.** `schedule: Some(..)` runs the kernel
`bundle_adjust` over the chosen observations instead, under that schedule,
`max_iters`, `min_track` and `min_obs`, and counts the inliers under
`inlier_px`. Every point row it was given no observation of comes back as the
kernel leaves it: unplaced once a second round has run, since each round after
the first estimates every point again from the observations it was given, and
as it went in after a one-round schedule or a first round that exits
degenerate. `passes` and `guard_spared` are not read and the result's
`passes` is `None`. `grow_reconstruction` runs its adjustments this way under
an explicit `GrowOptions::schedule`, and the option goes with the schedule's
types.

**The camera.** `release` is the kernel's `CameraRelease`: held, the focal,
the focal and the distortion (`k1` or the radial spline, whichever the model
carries), the principal point. A release the camera's model cannot take is
refused (`FocalNotReleasable`, `DistortionNotReleasable`) rather than held
silently, as the reconstruction-level adjustment refuses it, so that
`camera` in the result always holds what the caller asked to solve. A
per-image release is refused (`PerImageRelease`): the steps read every image
through one camera and hold no per-image adjustments to release.

**The score.** `residual_norms` has one entry per observation: the residual
norm at the adjusted state for an observation the adjustment was given, and
`+∞` for any other. `inlier_count` is how many of the observations the
adjustment was given, but those still set aside as mismatches, have a
residual norm strictly below `inlier_bound_px`. Under the passes that bound is
their inlier test, `passes.classes.inlier_sigmas` (5) times σ at the adjusted
state, the test the image classes read, so an inlier means
the same on a capture whose σ is 0.05 px and on one whose σ is 1 px, where a
fixed 3 px is 60σ on the first and 3σ on the second. With no σ measured, as
after a degenerate solve, the bound is `None` and no observation is an
inlier. Under a schedule the bound is `inlier_px`. `inlier_denominator` is how
many observations the **reference
selection** keeps: the same selection over every candidate, whether or not its
point is placed, with a minimum track length of 1. It reads no point and no
pose, so it is one number for a given set of candidates, images, order and
caps, and `inlier_fraction = inlier_count / max(inlier_denominator, 1)`
compares between adjustments of the same observations that start from
different focals or different triangulations, counted under one bound. Each
adjustment in passes measures its own σ, which grows with its misfit, so a
caller comparing adjustments counts their `residual_norms` under one bound,
as the step at several focals does (below). A fraction over the
observations the adjustment was given would not: a focal that triangulates
fewer points would be scored over fewer observations and could score higher
for it. The minimum track length is 1 in the reference selection so that a
point seen by one of the images counts as an observation the state failed to
explain. The reference selection and the adjustment's are separate walks
under the caps, so the count is not a bound on the adjusted observations in
every case; the fraction is a score, not a proportion of a fixed population.

**`max_iters`, `min_track` and `min_obs`** are the kernel's own, passed
through under a schedule: the iteration budget of a round, the trim survivors
a point needs within a round, and the floor below which a round exits
degenerate. They are options, with the kernel binding's defaults, because the
selection's `min_track_length` is a different quantity (the observations a
point is selected with, before any trim). The passes take their iteration
budget and floor from `passes.max_iters` and `passes.min_obs`, and their
minimum track from `passes.tracks.min_track`.

**Errors, cancellation and cost.** Every refusal is returned before anything
moves. The step checks the lengths that are its own (`image_indexes`, `uv`,
`candidates` and `guard_spared` against `point_indexes`; `translations` against
`quaternions`; `point_at_infinity` against `points`), the passes' settings
(`AdjustmentPassesOptions::check`, as `Passes`) or, under a schedule, the
schedule (`reconstruction::bundle_adjust::check_schedule`, with its words) and
the inlier bound, and the release. The selection checks the candidates'
indexes and order, the rank, the image flags and the caps, and its error
comes back as `Selection`, with a row it names numbered in the caller's
arrays; the solve checks the camera, and its error comes back as
`Adjustment`. The step takes a `&Progress` because a bundle adjustment runs
for seconds on a large reconstruction. It reports `Select reference
observations`, `Select observations` and `Adjust poses and points`, with the
selection's phases and the passes' (or the kernel's rounds) under them, and a
cancelled `Progress` returns `Cancelled`; when the adjustment was the one
stopped, the poses and points are the state it had reached. The bindings raise
`InterruptedError` for that and `ValueError` for every refusal. The two
selections are linear in the observations, so the cost is the adjustment's:
on the seoul bull, Kerry Park and dino ground truths under the caps of the
tests below, the passes took 0.02 to 0.5 s against 0.04 to 0.8 s for the
default schedule (§ "Measurements").

`grow_reconstruction`'s growth adjustments and its finishing adjustment are
this step in passes, at most three in a growth adjustment and the passes'
defaults in the finishing one, with a force-accepted image's observations
spared by the guard in its verification adjustment
([grow-reconstruction.md](grow-reconstruction.md) § "Bounded adjustments",
§ "Finishing").

## The adjustment step at several focals

A solver that does not know the focal length solves poses at one focal and
then asks how well the same poses fit at others: it scans a few focals for
the one the observations fit best, or reads the spread of the scores as a
measure of whether the observations fix the focal at all.
`bundle_adjust_point_subset_at_focals`, in
[point_subset_adjustment_at_focals.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/point_subset_adjustment_at_focals.rs),
re-exported from `sfmtool_core::geometry` and bound in `sfmtool.geometry` by
[point_subset_adjustment_at_focals.rs](../../../crates/sfmtool-py/src/geometry/point_subset_adjustment_at_focals.rs),
is that evaluation for a list of focals. It takes poses solved under a
reference camera and, for each camera of the list, moves the poses to that
camera's focal, triangulates every point again, and runs the adjustment step.
It returns each focal's adjusted poses, points and score, and changes none of
its arguments.

```rust
pub const MAX_ADJUSTED_POINTS: usize = 1 << 21;
pub const MAX_ADJUSTED_POINTS_ACROSS_CAMERAS: usize = 1 << 23;

pub struct PointSubsetAdjustmentAtFocal {
    pub translation_scale: f64,
    pub quaternions: Vec<UnitQuaternion<f64>>,  // one per image
    pub translations: Vec<Vector3<f64>>,        // one per image
    pub points: Vec<[f64; 3]>,                  // one per point
    pub adjustment: PointSubsetAdjustment,
}

pub enum PointSubsetAdjustmentAtFocalsError {
    PointCountTooLarge { point_count: usize },
    PointsAcrossCamerasTooLarge { point_count: usize, camera_count: usize },
    OutOfMemory { point_count: usize },
    FocalRatio { camera: usize, focal: f64, reference_focal: f64 },
    FocalRatiosDiffer { camera: usize, ratio_x: f64, ratio_y: f64 },
    Adjustment(PointSubsetAdjustmentError),
}

pub fn bundle_adjust_point_subset_at_focals(
    cameras: &[CameraIntrinsics],        // the camera at each focal
    reference_camera: &CameraIntrinsics, // the camera the poses were solved under
    point_indexes: &[u32],               // nondecreasing
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    quaternions: &[UnitQuaternion<f64>],
    translations: &[Vector3<f64>],
    point_count: usize,
    order: &PointOrder,
    subset: &PointSubsetOptions,         // its `images`: the posed images
    options: &PointSubsetAdjustmentOptions<'_>,
    progress: &Progress<'_>,
) -> Result<Vec<PointSubsetAdjustmentAtFocal>, PointSubsetAdjustmentAtFocalsError>;
```

The inlier fraction at each of five focals around the solved one, with the
camera held and 25 iterations a solve:

```rust
let focals: Vec<f64> = [0.8, 0.9, 1.0, 1.1, 1.2].iter().map(|r| r * solved_focal).collect();
let cameras: Vec<CameraIntrinsics> = focals.iter().map(|&f| camera_at(f)).collect();
let at_focals = bundle_adjust_point_subset_at_focals(
    &cameras, &camera_at(solved_focal),
    &point_indexes, &image_indexes, &uv, &quaternions, &translations, point_count,
    &PointOrder::Rank(rank),
    &PointSubsetOptions {
        max_points: Some(3000),
        max_observations_per_image: Some(250),
        min_observations_per_image: 0,
        images: Some(posed.clone()),
        ..PointSubsetOptions::default()
    },
    &PointSubsetAdjustmentOptions {
        passes: AdjustmentPassesOptions { max_iters: 25, ..Default::default() },
        ..Default::default()
    },
    &Progress::none(),
)?;
let best = (0..focals.len())
    .max_by(|&a, &b| {
        at_focals[a].adjustment.inlier_fraction.total_cmp(&at_focals[b].adjustment.inlier_fraction)
    })
    .unwrap();
// The poses and points to continue from at the best focal:
let (quaternions, translations, points) =
    (&at_focals[best].quaternions, &at_focals[best].translations, &at_focals[best].points);
```

```python
outs = bundle_adjust_point_subset_at_focals(
    [camera_at(f) for f in focals], camera_at(solved_focal),
    point_indexes, image_indexes, uv, quaternions, translations, point_count,
    max_points=3000, max_observations_per_image=250, min_observations_per_image=0,
    order="rank", rank=rank, images=posed, max_iters=25)
fractions = [out["inlier_fraction"] for out in outs]
```

**What one focal's evaluation is.** For each camera, independently of the
others:

1. Every translation is multiplied by `translation_scale`, the camera's focal
   over the reference camera's, and the rotations are kept.
2. Every point is triangulated from its observations in the posed images
   through the camera: `triangulate_points_from_observations` with every rule
   off ([triangulation-rules.md](../reconstruction/triangulation-rules.md)),
   over those observations in row order. A point with fewer than two such
   observations is unplaced.
3. `bundle_adjust_point_subset` runs on those poses and points with every
   observation a candidate, in `order` under `subset` and `options`.

A result is those three calls made one after the other, bit for bit, but for
its inlier count under the passes, which is made again at the bound the
cameras share (**One bound for every focal**, below).

**Why the translations are scaled.** For a fixed set of observed pixels, a
camera with `s` times the focal sees through a field `1 / s` as wide, so the
scene that explains the pixels is `s` times as deep for its width. Multiplying
every translation by `s` moves each camera to `s` times its distance from the
world origin along the same direction, which is that change of depth to first
order. The adjustment then starts near the poses that fit at the new focal,
where an adjustment from the unscaled poses would start a focal ratio away
from them in depth. The rule is one reason the evaluation is a function and
not three calls in each caller: it is stated once, here, and every caller
applies the same one. The other is that the focals are evaluated in
parallel.

**Why the cameras are the caller's.** The function reads a focal from each
camera and from the reference camera and builds no camera. A camera at
another focal is not always the reference camera with one number replaced: a
caller whose model carries a radial spline stamps a spline domain that
depends on the focal. The scale is taken from the cameras, not passed beside
them, so the translations cannot be scaled by a number other than the ratio of
the focals the points are then triangulated through. A ratio that is not a
positive finite number is refused (`FocalRatio`). A camera with two focals is
scaled by the one ratio both give, and is refused when `fx / fx_ref` and
`fy / fy_ref` differ by more than `1e-9` of the first (`FocalRatiosDiffer`),
since no one depth scale fits a change of aspect. Nothing else is compared:
the cameras may differ from the reference camera in any other parameter.

**The posed images.** The images whose observations triangulate are the
images the adjustment adjusts: the ones `subset.images` marks, and every
image when it is `None`. One argument names both so that they cannot
disagree. The pose of an image that is not posed is not used; its translation
comes back scaled and its rotation normalised.

**No points go in.** Step 2 estimates every point from its rays, so the
function takes no `points` and no `point_at_infinity`, and `point_count` is
how many points the observations index. A point the caller holds as a
direction is triangulated as a position like any other. A point ends as a
direction where the adjustment's storage decision stores it as one
(`options.free_points`), and `adjustment.point_at_infinity` marks it, so the
returned `points` and flags are in the form every step reads. A caller that
restricts the observations, as `candidates` does in the adjustment step,
passes the restricted arrays.

**The rotations.** The triangulation reads each rotation as it is given, and
the adjustment starts from it normalised (`q / |q|`). Those are what the
bindings `triangulate_points` and `bundle_adjust_point_subset` each do with a
rotation, so a Python caller that made the three calls itself gets the bits
this function returns. The binding refuses a posed image's quaternion whose
norm is not 1 within `1e-9`, as `triangulate_points` does.

**Several focals in one call.** Every caller evaluates more than one focal
from the same poses, so the function takes a list and returns one result per
camera, in order. The cameras are evaluated in parallel. Each evaluation
reads only the shared inputs and writes only its own result, and the
triangulation and the adjustment collect their own parallel work in a fixed
order, so a camera's result is the same bits whether it is evaluated alone,
with others or on another number of threads, but for its inlier count under
the passes. The inlier denominator reads no point, no pose and no camera, so
it is the same number in every result.

**One bound for every focal.** Under the passes every camera's inliers are
counted at one bound, `inlier_bound_px`: the passes' inlier test
(`passes.classes.inlier_sigmas`) times the smallest σ any camera's adjustment
ended at, the one that fits the observations best. Each adjustment's own σ
grows with its misfit, so counted at its own bound a wrong focal would be
scored under a looser one, and the fractions would barely tell the focals
apart: on the seoul bull ground truth at 0.8 to 1.25 times its focal, the
fractions at each focal's own bound were 0.86, 0.90, 0.95, 0.96 and 0.94, the
peak not at the true focal, and on Kerry Park 0.82, 0.79, 0.94, 0.81 and 0.81
(§ "Measurements"). The count, the fraction and the bound are therefore those
of the cameras evaluated together, and every other number of a result, its
own σ (`passes.sigma_px`) among them, is the camera's alone. Under a schedule
each camera is counted under `inlier_px`, as the step counts it, and its
whole result is its own. Either way the inlier fractions compare. Which
focals to evaluate, in what window, how to read a peak at the edge of the
window and what to do with the best one are the caller's.

**Errors, cancellation and cost.** The function checks the array lengths,
`point_count`, its product with the number of cameras (both below), each
camera's focal ratio, its rolling shutter
(`CameraIntrinsics::check_rolling_shutter`, since the triangulation projects
through the camera before the kernel would refuse it) and the options against
each camera, and then runs the adjustment step's reference selection once,
which checks every observation's indexes, the order of the point indexes, the
rank, the image flags and the caps. Every refusal of the adjustment step
comes back as `Adjustment`, before any focal is evaluated; a camera whose
rolling shutter the projection cannot apply is named by its index in
`cameras`. When several cameras are refused the error is the first one's in
`cameras`. `progress` reports
`Select reference observations` and `Adjust at each focal`, the second with
a count of the focals finished. The adjustments run at the same time, so
each is given the cancellation and reports no phases of its own. A cancelled
`Progress` returns `Adjustment(Cancelled)`. The bindings raise
`InterruptedError` for that and `ValueError` for every refusal. The cost is
one triangulation and one adjustment per camera.

Memory grows with `point_count`, not with the observations. `point_count` is
the one size here that is the caller's number rather than the length of an
array, and the triangulation, the selection and the adjustment each hold
arrays with one entry per point, whether or not an observation names the
point. Measured through the binding as the process's peak committed memory,
on the seoul bull's 1220 observations with `point_count` padded to 2²¹ and
2²², evaluating one camera takes about 500 bytes per point. The cameras are
evaluated in parallel and every camera's result is held until the call
returns, so the call's peak is that cost times the cameras evaluated at once,
plus the results. Two bounds follow:

- `point_count` above `MAX_ADJUSTED_POINTS`, 2²¹ (2,097,152), is
  `PointCountTooLarge`. At the cap one camera's evaluation takes about 1 GiB.
- `point_count` times the number of cameras above
  `MAX_ADJUSTED_POINTS_ACROSS_CAMERAS`, 2²³ (8,388,608), is
  `PointsAcrossCamerasTooLarge`. That is four cameras at the cap, about
  4 GiB (3.3 GiB measured), 76 cameras at 110,000 points and 2796 at 3000.
  The rule reads the two numbers and nothing else, so what is refused does
  not depend on the data or on the number of threads, and an accepted call
  evaluates its cameras in the same order and with the same parallelism
  whatever the product.

The bounds limit what a call asks for. They do not make an allocation
failure impossible on a machine with less memory. The function allocates one
per-point array itself, each camera's `points`, and returns `OutOfMemory`
when the allocator refuses it, the first such camera's in `cameras` when
there are several. The triangulation, the selection and the adjustment
allocate their per-point arrays without a check, so a call within the bounds
can still abort the process where the memory is not there. The binding raises
`ValueError` for `OutOfMemory` as for the two bounds.

## Python bindings

`sfmtool.geometry.bundle_adjust_point_subset(camera, point_indexes,
image_indexes, uv, quaternions_wxyz, translations, points, *,
point_at_infinity=None, candidates=None, max_points=None,
max_observations_per_image=None, min_observations_per_image=None,
min_track_length=2, order="random", seed=0, rank=None, images=None,
opt_f=False, opt_distortion=False, opt_pp=False, free_points_cross=True,
schedule=None, passes=None, guard_spared=None, max_iters=60, min_track=None,
min_obs=12, inlier_px=None, progress=None)` (a dict of `camera`, `quaternions_wxyz`,
`translations`, `points`, `point_at_infinity`, `observation_in_adjustment`,
`residual_norms`, `inlier_bound_px`, `inlier_count`, `inlier_denominator`,
`inlier_fraction`, `free_point_decision` and `passes`, `None` under a
schedule and otherwise a dict of `sigma_px`, `end`, `passes` (one dict per
pass, as `bundle_adjust_in_passes` reports it), `set_aside`,
`points_set_aside`, `stuck` and `unconstrained`; it returns new arrays and
changes no argument; its selection keywords are
`select_point_subset_of_tracks`'s and its release keywords
`EditedReconstruction.bundle_adjust`'s) and
`sfmtool.geometry.bundle_adjust_point_subset_at_focals(cameras, reference_camera,
point_indexes, image_indexes, uv, quaternions_wxyz, translations,
point_count, *, max_points=None, max_observations_per_image=None,
min_observations_per_image=None, min_track_length=2, order="random", seed=0,
rank=None, images=None, opt_f=False, opt_distortion=False, opt_pp=False,
free_points_cross=True, schedule=None, passes=None, guard_spared=None,
max_iters=60, min_track=None, min_obs=12, inlier_px=None, progress=None)` (a
list with one
dict per camera, each the dict `bundle_adjust_point_subset` returns and
`translation_scale`; it changes no argument, and its keywords are
`bundle_adjust_point_subset`'s), NumPy in/out, following the geometry
submodule's conventions.

The adjustment's keywords are `EditedReconstruction.bundle_adjust`'s
([bundle-adjust.md](../reconstruction/bundle-adjust.md)): `passes` is a dict
of `bundle_adjust_in_passes`' keyword arguments other than `max_iters` and
`min_obs` (`loss_scale_sigmas`, `guard_sigmas`, `noise`, `classes`,
`resection`, `mismatch`, `tracks`, `max_passes`, `settled_fraction` and
`settled_sigma_fall`), each at its default where it is missing; `max_iters`
and `min_obs` go to the passes or the schedule, whichever runs; and a
`schedule` runs the kernel under it. `passes` or `guard_spared` with a
`schedule`, and `min_track` or `inlier_px` without one, are refused with `ValueError` naming
what to give instead, since only the schedule reads them; under a schedule
they default to 2 and 3 px.

`bundle_adjust_point_subset` normalises every
quaternion, as `bundle_adjust` does, so that the two bindings solve from the
same bits. `bundle_adjust_point_subset_at_focals` does both what
`triangulate_points` and what `bundle_adjust_point_subset` do with a
quaternion: its triangulation takes a posed image's quaternion as given,
refusing one whose norm is not 1 within `1e-9`, and its adjustment starts
from every quaternion normalised (§ "The adjustment step at several focals").

## Measurements

The tests' scenes on the ground truths: the observations of the first camera,
two thirds of its images posed, the translations moved by 1 mm, every third
point unplaced and the points at infinity unplaced, adjusted at a fixed focal
with the crossing off, in rank order under caps of 3000 points and 250
observations an image, which do not bind, and of 120 and 40, which do. The
dino capture's ground truth is added. Before is the default schedule with its
3 px bound, after is the passes with theirs.

| Scene, caps | Inlier fraction before | after | σ after (px) | Bound after (px) | Set aside after: observations, points | Time before | after |
|---|---|---|---|---|---|---|---|
| seoul bull, 3000 / 250 | 0.652 | 0.633 | 0.134 | 0.67 | 7, 1 | 0.04 s | 0.03 s |
| seoul bull, 120 / 40 | 0.973 | 0.950 | 0.119 | 0.59 | 6, 1 | 0.04 s | 0.02 s |
| Kerry Park, 3000 / 250 | 0.644 | 0.632 | 0.099 | 0.50 | 11, 2 | 0.06 s | 0.05 s |
| Kerry Park, 120 / 40 | 0.978 | 0.973 | 0.106 | 0.53 | 1, 0 | 0.07 s | 0.04 s |
| dino, 3000 / 250 | 0.856 | 0.833 | 0.447 | 2.24 | 346, 7 | 0.83 s | 0.48 s |
| dino, 120 / 40 | 0.990 | 0.924 | 0.186 | 0.93 | 38, 3 | 0.18 s | 0.07 s |

Every run settled, in 3 passes but dino's uncapped one, in 6. The fractions
fall because the bound is five noise levels rather than 3 px, a third of a
pixel to two pixels here, and because the observations set aside are not
inliers.

The step at several focals, on the same scenes uncapped, at 0.8, 0.9, 1.0,
1.12 and 1.25 times the ground truth's focal, from its poses, 25 iterations a
solve:

| Scene | Default schedule, 3 px | Passes, each focal's own bound | Passes, one bound |
|---|---|---|---|
| seoul bull | 0.86, 0.93, 0.98, 0.98, 0.97 | 0.86, 0.90, 0.95, 0.96, 0.94 | 0.70, 0.87, 0.95, 0.93, 0.82 |
| Kerry Park | 0.36, 0.64, 0.96, 0.66, 0.45 | 0.82, 0.79, 0.94, 0.81, 0.81 | 0.06, 0.14, 0.94, 0.21, 0.07 |

Each focal's σ was 0.30, 0.17, 0.13, 0.18 and 0.26 px on the seoul bull and
1.80, 1.01, 0.10, 0.85 and 1.66 px on Kerry Park, the smallest at the ground
truth's focal on both, which is why the step counts every focal at the
smallest σ's bound. The binding's tests check that bound at 0.9, 1.0 and
1.12 times the focal: the ground truth's focal has the smallest σ and the
highest fraction, by more than 0.02, where the default schedule ties 1.0 and
1.12 on the seoul bull.

## Testing requirements

- The adjustment step, in Rust, on a synthetic scene of six cameras, 60
  positions and six directions: by default its poses, points and residual
  norms equal, bit for bit, the point subset of the placed candidates
  followed by `bundle_adjust_in_passes` on those rows with every point they
  do not name excluded, the points out of the solve at the end unplaced, and
  its inlier count and bound are five times `median_noise`'s σ at that state,
  with caps that bind, an image left out (and listed unconstrained), unplaced
  points, observations that are not candidates and a placed point whose
  observations are not, which comes back unplaced, and a gross mismatch,
  which is set aside in the caller's row with its residual norm and is not an
  inlier; under an explicit schedule its poses, points and residual norms
  equal, bit for bit, the same subset followed by the kernel on those rows,
  and an observation whose residual norm equals the inlier bound is not an
  inlier; the denominator is the reference selection's count, is the same
  with other points unplaced and smaller with candidates left out; a held
  camera comes back as it went in and a released focal that starts 5% off
  ends within 1% of the true one; a direction stays a unit direction with its
  flag, a point the adjustment was not given comes back unplaced with no
  flag, and with the crossing on the result carries the storage decision;
  each `PointSubsetAdjustmentError`, the passes' settings among them, with
  nothing moved and a row named in the caller's numbering, and the schedule's
  inlier bound not read under the passes; the three phases with one phase per
  pass under them, and `Cancelled` for a `Progress` cancelled before the
  call, at the second selection and at the adjustment.
- The adjustment step's binding, on the seoul bull and Kerry Park ground
  truths, under caps that bind and caps that do not: by default it equals,
  bit for bit, `select_point_subset_of_tracks` over the placed rows,
  `bundle_adjust_in_passes` with one camera on the rows it keeps and the
  points they do not name excluded, the points out of the solve unplaced, and
  the count within five times `median_noise`'s σ, at a fixed focal and with
  the focal released, with its lists in the call's rows; a point set aside or
  not named comes back unplaced, a set-aside observation keeps its residual
  norm and is not an inlier, and an image not posed is unconstrained. Under
  an explicit schedule it equals, bit for bit, the three calls a Python
  solver makes in its place (`select_point_subset_of_tracks` over the placed
  rows, `bundle_adjust` with one camera on the rows it keeps, and the count of
  residuals under 2 px over the rows a second selection with
  `min_track_length=1` keeps), at a fixed focal with two schedules, with the
  focal released, with the focal and the spline released, with candidates
  left out and with directions handed in, and with the inlier bound set to
  one observation's residual norm. `passes` with a schedule, `min_track` and
  `inlier_px` without one, and the passes' settings out of range or not
  theirs raise `ValueError`. Both sides run the same solve in one process,
  so they are compared for equal bits.
- The adjustment step at several focals, in Rust, on a synthetic scene of six
  cameras imaged at one focal, 60 near points, six points 10⁹ units away and
  one point seen by one posed image, under the passes and under a schedule:
  each result equals, bit for bit, the translations times the focal ratio,
  `triangulate_points_from_observations` over the posed images' observations
  and `bundle_adjust_point_subset`, with its inliers counted again under the
  passes at five times the smallest σ of the focals, with caps that bind and
  an image left out, whose translation comes back scaled and whose point
  stays unplaced; under the passes a focal off the true one measures a σ more
  than 1.5 times the true one's; a focal evaluated with four others, and in
  the reverse order, equals the focal evaluated alone but for the inlier
  count under the passes, which is the one alone counted again at the shared
  bound; of five focals the one the scene was imaged at has the highest
  inlier fraction, by more than 0.03, over one denominator and one bound
  (under the passes with the crossing on, since a far point held as a
  position 10⁹ units away does not fit within the noise level of the true
  focal and is set aside); with the crossing off no point is a direction, a
  far point being kept as a position or, under the passes, set aside and
  unplaced, and with it on the far points of a scene observed without noise
  are unit directions with their flags; a camera with two focals is scaled
  by their one ratio and refused when they give two; each
  `PointSubsetAdjustmentAtFocalsError`, with a `point_count` above its cap
  and a product with the number of cameras above its bound refused without
  an allocation and a product at the bound passed, each refusal of the
  adjustment step it passes on, a camera whose rolling shutter the
  projection cannot apply (rates on a model that takes none, and a rate that
  is not finite), and an index that is not below its count in an observation
  of an image that is not posed; no cameras give no results; the two phases
  and a count of the focals finished that increases to their number, with no
  phase of an adjustment, and `Adjustment(Cancelled)` for a `Progress`
  cancelled before the call and as the focals start.
- The binding of the adjustment step at several focals, on the seoul bull and
  Kerry Park ground truths: by default each result equals the adjustment
  step's binding on the rescaled poses and the points triangulated at its
  focal, its inliers counted again at five times the smallest σ, and the
  ground truth's focal has the smallest σ and the highest inlier fraction, by
  more than 0.02; under a schedule it equals, bit for bit, the lines a Python
  solver evaluates one focal with (`translations * (f / f_reference)`,
  `triangulate_points` on the rows of the posed images,
  `select_point_subset_of_tracks` over the rows whose point that placed,
  `bundle_adjust` with one camera at a fixed focal, and the count of
  residuals under 2 px over the reference selection's rows), at three
  focals, with 25 and 60 iterations a round, under caps that bind and caps
  that do not; a reference that triangulates from normalised rotations gives
  other bits; a focal evaluated with others, in another order and twice in
  one call equals the focal evaluated alone, under the passes but for its
  inlier count; a `point_count` above its cap and a product above its bound
  raise `ValueError` with the core error's words.
