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
([point-subset.md](../reconstruction/point-subset.md)), and on the kernel
`bundle_adjust` ([bundle-adjustment.md](bundle-adjustment.md)); a loop that
needs what the step does not offer, such as point constraints or protected
observations, calls those two itself.

## The adjustment step

A loop's bundle adjustment is three operations run one after the other:
choose which observations the adjustment is given, adjust, and measure how
well the adjusted state fits. `bundle_adjust_point_subset`, in
[point_subset_adjustment.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/point_subset_adjustment.rs),
re-exported from `sfmtool_core::geometry` and bound in `sfmtool.geometry` by
[point_subset_adjustment.rs](../../../crates/sfmtool-py/src/geometry/point_subset_adjustment.rs),
is that composition on the arrays the other steps read. It chooses the
observations as a point subset
([point-subset.md](../reconstruction/point-subset.md)), runs the kernel
([bundle-adjustment.md](bundle-adjustment.md)) over them, and counts the
inliers against a denominator that stays the same from one adjustment to the
next.

```rust
pub struct PointSubsetAdjustmentOptions<'a> {
    pub release: CameraRelease,        // default HELD
    pub free_points: FreePointPolicy,  // default CROSS
    pub schedule: &'a [BaSchedule],    // default DEFAULT_SCHEDULE
    pub max_iters: usize,              // default 60
    pub min_track: usize,              // default 2
    pub min_obs: usize,                // default 12
    pub inlier_px: f64,                // default 3.0
}

pub struct PointSubsetAdjustment {
    pub camera: CameraIntrinsics,
    pub point_at_infinity: Vec<bool>,          // one per point
    pub observation_in_adjustment: Vec<bool>,  // one per observation
    pub residual_norms: Vec<f64>,              // one per observation
    pub inlier_count: usize,
    pub inlier_denominator: usize,
    pub inlier_fraction: f64,
    pub free_point_decision: Option<FreePointDecision>,
}

pub enum PointSubsetAdjustmentError {
    Length { array: &'static str, len: usize, reference: &'static str, expected: usize },
    Schedule(String),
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
observations an image taken in the caller's rank, scored at 2 px:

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
    &PointSubsetAdjustmentOptions { inlier_px: 2.0, ..Default::default() },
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
    order="rank", rank=rank, images=posed, inlier_px=2.0)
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
not left to `candidates`, because every loop needs it: the kernel's first
round trims every observation of a point with no estimate, so under a cap such
an observation would take a place from one that constrains the poses.
`candidates` is for a restriction that is
the caller's own, such as the observations a loop has quarantined; an
observation it leaves out is not read, so its indexes need not be valid. The
spread order is refused (`PointSubsetError::SpreadWithoutPositions`), since
an unplaced point has no position to spread by.

**What moves.** The poses and the points are adjusted in place, as the kernel
adjusts them and as `triangulate_unplaced_points` writes its rows: the
function refines the poses of the images and the rows of the points the
chosen observations name, and leaves every other pose as it is. Every other
point row comes back as the kernel leaves a point it was given no observation
of: unplaced once a second round has run, since each round after the first
estimates every point again from the observations it was given, and as it
went in after a one-round schedule or a first round that exits degenerate. A
loop then calls `triangulate_unplaced_points`
([growth-steps.md](growth-steps.md)). The
representation each point ends with comes back in the result rather than
through a mutable mask, as the kernel returns it: with the default crossing
the adjustment can store a point as a direction when the caller passed no
mask, and a result field cannot be dropped the way a `None` argument would
drop it. A flag is `false` for a row left unplaced, so the returned flags and
`points` are in the form every step reads.

**The camera.** `release` is the kernel's `CameraRelease`: held, the focal,
the focal and the distortion (`k1` or the radial spline, whichever the model
carries), the principal point. A release the camera's model cannot take is
refused (`FocalNotReleasable`, `DistortionNotReleasable`) rather than held
silently, as the reconstruction-level adjustment refuses it, so that
`camera` in the result always holds what the caller asked to solve. A
per-image release is refused (`PerImageRelease`): the steps read every image
through one camera and hold no per-image adjustments to release.

**The score.** `residual_norms` has one entry per observation: the kernel's
residual norm at the adjusted state for an observation the adjustment was
given, and `+∞` for any other. `inlier_count` is how many are strictly below
`inlier_px`. `inlier_denominator` is how many observations the **reference
selection** keeps: the same selection over every candidate, whether or not its
point is placed, with a minimum track length of 1. It reads no point and no
pose, so it is one number for a given set of candidates, images, order and
caps, and `inlier_fraction = inlier_count / max(inlier_denominator, 1)`
compares between adjustments of the same observations that start from
different focals or different triangulations. A fraction over the
observations the adjustment was given would not: a focal that triangulates
fewer points would be scored over fewer observations and could score higher
for it. The minimum track length is 1 in the reference selection so that a
point seen by one of the images counts as an observation the state failed to
explain. The reference selection and the adjustment's are separate walks
under the caps, so the count is not a bound on the adjusted observations in
every case; the fraction is a score, not a proportion of a fixed population.

**`min_track` and `min_obs`** are the kernel's own, passed through: the trim
survivors a point needs within a round, and the floor below which a round
exits degenerate. They are options, with the kernel binding's defaults,
because the selection's `min_track_length` is a different quantity (the
observations a point is selected with, before any trim).

**Errors, cancellation and cost.** Every refusal is returned before anything
moves. The step checks the lengths that are its own (`image_indexes`, `uv`
and `candidates` against `point_indexes`; `translations` against
`quaternions`; `point_at_infinity` against `points`), the schedule
(`reconstruction::bundle_adjust::check_schedule`, with its words), the inlier
bound and the release. The selection checks the candidates' indexes and
order, the rank, the image flags and the caps, and its error comes back as
`Selection`, with a row it names numbered in the caller's arrays; the kernel
checks the camera, and its error comes back as `Adjustment`. The step takes a
`&Progress` because a bundle adjustment runs for seconds on a large
reconstruction. It reports `Select reference observations`, `Select
observations` and `Adjust poses and points`, with the selection's phases and
the kernel's rounds under them, and a cancelled `Progress` returns
`Cancelled`; when the kernel was the one stopped, the poses and points are the
state it had reached. The bindings raise `InterruptedError` for that and
`ValueError` for every refusal. The two selections are linear in the
observations, so the cost is the kernel's.

`grow_reconstruction`'s growth adjustments and its finishing adjustment are
this step ([grow-reconstruction.md](grow-reconstruction.md) § "Bounded
adjustments", § "Finishing").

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
camera held and 25 iterations a round:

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
    &PointSubsetAdjustmentOptions { max_iters: 25, inlier_px: 2.0, ..Default::default() },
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
    order="rank", rank=rank, images=posed, max_iters=25, inlier_px=2.0)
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

A result is those three calls made one after the other, bit for bit.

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
triangulation and the kernel collect their own parallel work in a fixed
order, so a camera's result is the same bits whether it is evaluated alone,
with others or on another number of threads. The inlier denominator reads no
point, no pose and no camera, so it is the same number in every result and
the inlier fractions compare. Which focals to evaluate, in what window, how
to read a peak at the edge of the window and what to do with the best one
are the caller's.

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
schedule=None, max_iters=60, min_track=2, min_obs=12, inlier_px=3.0,
progress=None)` (a dict of `camera`, `quaternions_wxyz`,
`translations`, `points`, `point_at_infinity`, `observation_in_adjustment`,
`residual_norms`, `inlier_count`, `inlier_denominator`, `inlier_fraction` and
`free_point_decision`; it returns new arrays and changes no argument; its
selection keywords are `select_point_subset_of_tracks`'s and its release
keywords `SfmrReconstruction.bundle_adjust`'s) and
`sfmtool.geometry.bundle_adjust_point_subset_at_focals(cameras, reference_camera,
point_indexes, image_indexes, uv, quaternions_wxyz, translations,
point_count, *, max_points=None, max_observations_per_image=None,
min_observations_per_image=None, min_track_length=2, order="random", seed=0,
rank=None, images=None, opt_f=False, opt_distortion=False, opt_pp=False,
free_points_cross=True, schedule=None, max_iters=60, min_track=2, min_obs=12,
inlier_px=3.0, progress=None)` (a list with one dict per camera, each the
dict `bundle_adjust_point_subset` returns and `translation_scale`; it changes
no argument, and its keywords are `bundle_adjust_point_subset`'s), NumPy
in/out, following the geometry submodule's conventions.

`bundle_adjust_point_subset` normalises every
quaternion, as `bundle_adjust` does, so that the two bindings solve from the
same bits. `bundle_adjust_point_subset_at_focals` does both what
`triangulate_points` and what `bundle_adjust_point_subset` do with a
quaternion: its triangulation takes a posed image's quaternion as given,
refusing one whose norm is not 1 within `1e-9`, and its adjustment starts
from every quaternion normalised (§ "The adjustment step at several focals").

## Testing requirements

- The adjustment step, in Rust, on a synthetic scene of six cameras, 60
  positions and six directions: its poses, points and residual norms equal,
  bit for bit, the point subset of the placed candidates followed by the
  kernel on those rows, with caps that bind, an image left out, unplaced
  points and observations that are not candidates; the denominator is the
  reference selection's count, is the same with other points unplaced and
  smaller with candidates left out; an observation whose residual norm equals
  the inlier bound is not an inlier; a held camera comes back as it went in
  and a released focal that starts 5% off ends within 1% of the true one; a
  direction stays a unit direction with its flag, a point the adjustment was
  not given comes back unplaced with no flag, and with the crossing on the
  result carries the storage decision; each `PointSubsetAdjustmentError`,
  with nothing moved and a row named in the caller's numbering; the three
  phases, and `Cancelled` for a `Progress` cancelled before the call, at the
  second selection and at the adjustment.
- The adjustment step's binding equals, bit for bit, the three calls a
  Python solver makes in its place (`select_point_subset_of_tracks` over the
  placed rows, `bundle_adjust` with one camera on the rows it keeps, and the
  count of residuals under 2 px over the rows a second selection with
  `min_track_length=1` keeps), on the seoul bull and Kerry Park ground
  truths, at a fixed focal with two schedules, with the focal released, with
  the focal and the spline released, with candidates left out and with
  directions handed in, under caps that bind and caps that do not, and with
  the inlier bound set to one observation's residual norm. Both
  sides run the same kernel in one process, so they are compared for equal
  bits.
- The adjustment step at several focals, in Rust, on a synthetic scene of six
  cameras imaged at one focal, 60 near points, six points 10⁹ units away and
  one point seen by one posed image: each result equals, bit for bit, the
  translations times the focal ratio, `triangulate_points_from_observations`
  over the posed images' observations and `bundle_adjust_point_subset`, with
  caps that bind and an image left out, whose translation comes back scaled
  and whose point stays unplaced; a focal evaluated with four others, and in
  the reverse order, equals the focal evaluated alone; of five focals the one
  the scene was imaged at has the highest inlier fraction, by more than 0.03,
  over one denominator; with the crossing off no point is a direction, and
  with it on the far points of a scene observed without noise are unit
  directions with their flags; a camera with two focals is scaled by their
  one ratio and refused when they give two; each
  `PointSubsetAdjustmentAtFocalsError`, with a `point_count` above its cap
  and a product with the number of cameras above its bound refused without
  an allocation and a product at the bound passed, each refusal of the adjustment step
  it passes on, a camera whose rolling shutter the projection cannot apply
  (rates on a model that takes none, and a rate that is not finite), and an
  index that is not below its count in an observation
  of an image that is not posed; no cameras give no results; the two phases
  and a count of the focals finished that increases to their number, with no
  phase of an adjustment, and
  `Adjustment(Cancelled)` for a `Progress` cancelled before the call and as
  the focals start.
- The binding of the adjustment step at several focals equals, bit for bit,
  the lines a Python solver evaluates one focal with (`translations * (f /
  f_reference)`, `triangulate_points` on the rows of the posed images,
  `select_point_subset_of_tracks` over the rows whose point that placed,
  `bundle_adjust` with one camera at a fixed focal, and the count of
  residuals under 2 px over the reference selection's rows), on the seoul
  bull and Kerry Park ground truths, at three focals, with 25 and 60
  iterations a round, under caps that bind and caps that do not; a reference
  that triangulates from normalised rotations gives other bits; a focal
  evaluated with others, in another order and twice in one call equals the
  focal evaluated alone; a `point_count` above its cap and a product above
  its bound raise `ValueError` with the core error's words.
