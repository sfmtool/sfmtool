# Reconstruction Growth

## Purpose

Reconstruction growth is incremental Structure-from-Motion from a seed: it
starts from a reconstruction in which only a few images have camera poses
and adds the rest of the images to it one at a time. Its input
correspondences are clusters of matched features, each cluster a group of
feature positions in several images that likely show the same surface point
(a candidate track, such as the clusters stored in a `.matches` file). The
caller supplies poses for a few seed images and a focal length. Growth then
repeats three operations until no remaining image passes its acceptance check:
it finds the pose of a new camera from the 3D points already in the
reconstruction (resection), triangulates a point for each cluster once two
or more posed cameras see it, and every few images runs a bundle adjustment
that refines cameras and points together. With a frontier window set, each
of those adjustments refines a bounded subset of the posed cameras (the most
recently posed ones, or periodically a subset spread over all of them), so
growth over thousands of images costs the same per image however many
images are already posed.

This spec covers three things in `sfmtool-core`'s
`geometry::reconstruction_growth` and `geometry::batch_resection`:

- **The growth steps**, five public functions of the observation arrays and
  the current points that a loop is written from: they count each image's
  observations of points that have a position, gather one image's 2D-3D
  correspondences, score a pose against correspondences, triangulate the
  points that have no estimate yet, and run a bundle adjustment over a chosen
  subset of the observations and score it. With them a caller can write its
  own loop with its own order, gates and adjustment cadence (§ "Steps").
  Beside them, `bundle_adjust_point_subset_at_focals` runs the last of the
  five from the same poses at each of several focal lengths, which is how a
  caller scans for the focal (§ "The adjustment step at several focals").
- **`grow_reconstruction`**, one such loop, built from those steps: the caller
  supplies poses for a few images and a focal, and it grows the reconstruction
  image by image until no further image clears its acceptance gate
  (§ "`grow_reconstruction`").
- **`resect_images_batch`**, the registration of many images against fixed
  points, each independently (§ "Batch registration").

## Steps

A growth loop holds observations and points in the same form throughout, and
every step reads that form:

- **Observations** are parallel arrays with one entry per observation:
  `point_indexes` (the point observed), `image_indexes` (the image observing
  it) and `uv` (the observed pixel, full image coordinates). A cluster of
  matched features is a point here, whether or not it has been triangulated.
- **Points** are one `[f64; 3]` row per point. A row whose first coordinate is
  not finite (NaN, or positive or negative infinity) is **unplaced**: the
  point has no estimate yet. Any other row is
  **placed**, and is a position, or a unit world-frame direction where the
  `point_at_infinity` flags mark it (a point at infinity, `w = 0`). A placed
  position is a **finite point**. This is the form the bundle adjustment
  kernel takes and returns (`points` with `point_at_infinity`), so a loop
  passes the same arrays to every call.
- **Poses** are world-to-camera in the canonical frame, `x_cam = R·X + t`.

The first four steps are in
[steps.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/steps.rs),
re-exported from `sfmtool_core::geometry`, and bound in `sfmtool.geometry` by
[reconstruction_growth.rs](../../../crates/sfmtool-py/src/geometry/reconstruction_growth.rs).
The fifth, `bundle_adjust_point_subset`, is § "The adjustment step" below. The
other call a loop makes is `resect_pose`
([absolute-pose.md](absolute-pose.md) § "Resect a pose"). The adjustment step
is built on `select_point_subset_of_tracks`, which chooses a bundle
adjustment's observations
([point-subset.md](../reconstruction/point-subset.md)), and on the kernel
`bundle_adjust` ([bundle-adjustment.md](bundle-adjustment.md)); a loop that
needs what the step does not offer, such as point constraints or protected
observations, calls those two itself. `bundle_adjust_point_subset_at_focals`
(§ "The adjustment step at several focals") is built on the adjustment step
and on `triangulate_points_from_observations`.

```rust
pub enum GrowthStepError {
    Length { array: &'static str, len: usize, reference: &'static str, expected: usize },
    PointIndex { index: usize, point: u32, point_count: usize },
    ImageIndex { index: usize, image: u32, image_count: usize },
    PointIndexesDecrease { index: usize },
    Camera(String),
    ImageCountTooLarge { image_count: usize },
    OutOfMemory { image_count: usize },
}

/// The most images `count_observations_of_finite_points` counts.
pub const MAX_COUNTED_IMAGES: usize = 1 << 27;

/// Per image, its observations of finite points; 0 for an image `images`
/// leaves out.
pub fn count_observations_of_finite_points(
    point_indexes: &[u32],
    image_indexes: &[u32],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    images: Option<&[bool]>,
    image_count: usize,
) -> Result<Vec<usize>, GrowthStepError>;

pub struct ImageCorrespondences {
    pub observation_indexes: Vec<usize>,   // ascending
    pub uv: Vec<[f64; 2]>,
    pub points: Vec<[f64; 3]>,
}

/// One image's observations of finite points, with pixel and position.
pub fn gather_image_correspondences(
    image: u32,
    point_indexes: &[u32],
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
) -> Result<ImageCorrespondences, GrowthStepError>;

/// The fraction of correspondences within `threshold_px` under a pose.
pub fn pose_inlier_fraction(
    camera: &CameraIntrinsics,
    rotation: &UnitQuaternion<f64>,
    translation: &Vector3<f64>,
    uv: &[[f64; 2]],
    points: &[[f64; 3]],
    threshold_px: f64,
) -> Result<f64, GrowthStepError>;

/// Triangulate the unplaced points seen by two or more posed images, in
/// place; returns how many points it placed.
pub fn triangulate_unplaced_points(
    camera: &CameraIntrinsics,
    point_indexes: &[u32],               // nondecreasing
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    quaternions: &[UnitQuaternion<f64>], // one pose per image
    translations: &[Vector3<f64>],
    posed: &[bool],
    points: &mut [[f64; 3]],
    point_at_infinity: Option<&mut [bool]>,
) -> Result<usize, GrowthStepError>;
```

One round of a loop, registering the image with the most correspondences:

```rust
let unposed: Vec<bool> = posed.iter().map(|&p| !p).collect();
let counts = count_observations_of_finite_points(
    &point_indexes, &image_indexes, &points, Some(&at_infinity), Some(&unposed), posed.len(),
)?;
let image = (0..counts.len()).max_by_key(|&i| counts[i]).unwrap();
let found = gather_image_correspondences(
    image as u32, &point_indexes, &image_indexes, &uv, &points, Some(&at_infinity),
)?;
if let Some(pose) = resect_pose(&camera, &found.uv, &found.points, &[], &ResectPoseOptions::default())? {
    quaternions[image] = pose.rotation;
    translations[image] = pose.translation;
    posed[image] = true;
    triangulate_unplaced_points(
        &camera, &point_indexes, &image_indexes, &uv,
        &quaternions, &translations, &posed, &mut points, Some(&mut at_infinity),
    )?;
}
// ... after a bundle adjustment has moved the pose and the points:
let found = gather_image_correspondences(
    image as u32, &point_indexes, &image_indexes, &uv, &points, Some(&at_infinity),
)?;
let fraction = pose_inlier_fraction(
    &camera, &quaternions[image], &translations[image], &found.uv, &found.points, 3.0,
)?;
```

The same round in Python, on NumPy arrays:

```python
counts = count_observations_of_finite_points(
    point_indexes, image_indexes, points, image_count, images=~posed)
image = int(np.argmax(counts))
found = gather_image_correspondences(image, point_indexes, image_indexes, uv, points)
pose = resect_pose(camera, found["uv"], found["points"])
if pose is not None:
    quaternions[image], translations[image] = pose["quaternion_wxyz"], pose["translation"]
    posed[image] = True
    points = triangulate_unplaced_points(
        camera, point_indexes, image_indexes, uv, quaternions, translations, posed, points
    )["points"]
```

**What a step reads as a correspondence.** The count, the gathering and
through it the inlier fraction all apply one rule: an observation is a 2D-3D
correspondence when its point is a finite point. An unplaced point has no
position, and a direction has no position for a camera centre to be solved
against, so neither can constrain a resection. `point_at_infinity` is `None`
for a caller that keeps no such flags, and every placed row is then read as a
position.

**`count_observations_of_finite_points`.** The count is how a loop ranks the
images it could resect next, and how it tells that none is left. It takes the
images to count as a mask rather than taking the posed images, because which
images are candidates is the caller's decision: the images with no pose, or
those minus the ones it has deferred, or a pool another stage nominated. The
count needs no order of the observations. `image_count` is the one size in
the steps that is the caller's number rather than the length of an array, so
the function bounds it: more than `MAX_COUNTED_IMAGES` (2²⁷, one GiB of
counts, the size `MAX_GRID_CELLS` allows one grid in
[observation-coverage.md](../analysis/observation-coverage.md)) is
`GrowthStepError::ImageCountTooLarge`, and counts the allocator refuses are
`GrowthStepError::OutOfMemory`. The cap is there as well as the checked
allocation because an operating system that overcommits memory grants an
allocation it cannot back.

**`gather_image_correspondences`.** It returns the pixels and positions that
`resect_pose` and `pose_inlier_fraction` take, with the observation index of
each, so that a caller can map a resection's consensus back to its
observations. Its length for an image is that image's count.

**`pose_inlier_fraction`.** At 3 px it is the score `resect_pose` returns,
for any pose and any correspondences. A loop reads it after a bundle
adjustment has moved a newly registered image and the points, to decide
whether the image stays: the correspondences are gathered again, because the
adjustment changes which points are placed. A correspondence whose point is
not finite, is behind the camera or is outside the camera model's domain is
counted and is not an inlier, and the bound is strict. It takes the pose and
the gathered correspondences rather than an image index and the observation
arrays, so that it also scores a pose against correspondences the caller
chose some other way.

**`triangulate_unplaced_points`.** It writes only unplaced rows: a placed
position or direction is left bit for bit as it is. An unplaced point with
two or more observations in posed images gets the least-squares point of
their rays ([batch-triangulation-api.md](../reconstruction/batch-triangulation-api.md)),
as a position with its `point_at_infinity` flag cleared, with no cheirality,
angle or reprojection test; with fewer it stays unplaced. Where the solve
gives no finite point, as with a posed image whose translation is not finite,
the row is written with values that are not finite, so the point stays
unplaced. The function returns how many points it placed: the rows that were
unplaced before the call and are placed after it. The pose of an image
that is not posed is not read. A loop calls it after each resection, when the
new image gives more points a second view, and after each bundle adjustment
given a subset of the observations, because the adjustment returns every
point outside that subset unplaced. It is a function of its own, beside
`triangulate_points`
([triangulation-rules.md](../reconstruction/triangulation-rules.md)), because
that operation estimates every track afresh into a new homogeneous array and
this one reads and writes the loop's own point rows and flags, choosing the
points by their rows and the observations by which images are posed; both end
in the same batch solve, and with every rule off `triangulate_points` on the
unplaced points' observations in posed images gives the same rows bit for
bit. `point_indexes` must be nondecreasing so that each point's observations
are one run.

**Errors and cost.** Each of these four steps checks its arrays before
computing anything and returns a `GrowthStepError` naming the array whose
length differs from the one it is parallel to, the first index that is not below its count,
the first point index that decreases, the reason a camera's rolling
shutter cannot be applied, or the image count it will not allocate counts
for; the bindings raise each as `ValueError`. Each of the four is
one pass over the observations, a few milliseconds on a reconstruction of
tens of thousands of observations, so none of them takes a `Progress`; the
adjustment step below does.

`grow_reconstruction` and `resect_images_batch` run the same loops as these
functions, through the unchecked functions beside them in `steps.rs`, on
arrays they check once: `grow_reconstruction` keeps each image's observation
rows and each observation's bearing from its start, and gathers and resects
through those instead of scanning the arrays and converting the pixels again.

### The adjustment step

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
loop then calls `triangulate_unplaced_points`. The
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
this step (§ "Bounded adjustments", § "Finishing").

### The adjustment step at several focals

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

## Batch registration

`resect_images_batch` is the standalone registration primitive: pose-only
resection of many images against fixed structure, each image independent
(no adjustment, no cross-image coupling), parallelized across images.
The held-out resection behind the viewer's *Resect Image*
(`geometry::resect_images`, [../../gui/edits/resect-image.md](../../gui/edits/resect-image.md))
does not call this primitive. It re-estimates poses against two sources whose
roles differ, the reconstruction's tracks and the clusters of a
cluster-patches `.matches` file: its RANSAC draws minimal samples from the
tracks alone when a target has at least three finite ones, and scores points
at infinity by angle. This primitive treats every observation alike and reads
finite points only, so the resection carries its own estimator. That
estimator keeps this primitive's P3P consensus floor (8), its trimmed
refinement schedule (five rounds keeping 60%) and its 3 px inlier bound, so an
inlier means the same thing in both.

For each requested image independently: gather its observations of
clusters that currently have a finite point; below `min_obs` skip.
Estimate the pose by RANSAC P3P over the 2D–3D candidates and polish by
trimmed pose-only refinement on the consensus subset; if the minimal
estimate fails, fall back to trimmed refinement initialized from the
poses of the image's most-covisible registered neighbours. Those
neighbour poses are an input — the all-or-none `posed_quaternions_wxyz` /
`posed_translations` / `posed_indexes` triple — and with them omitted the
primitive is P3P-only, since the fallback has nothing to initialize from.
Score the result by the all-observation inlier fraction at 3 px; accept
at or above the gate. Images are independent — the kernel runs them in
parallel and returns poses, per-image inlier fractions, and the accepted
mask.

```rust
pub fn resect_images_batch(
    cluster_indexes: &[u32],              // nondecreasing
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    camera: &CameraIntrinsics,
    points: &[[f64; 3]],                  // indexed by cluster id
    image_list: &[u32],                   // the images to register
    posed_quaternions_wxyz: &[[f64; 4]],  // registered poses, or empty …
    posed_translations: &[[f64; 3]],
    posed_indexes: &[u32],                // … and the images they belong to
    options: &ResectOptions,              // min_obs, accept_gate, seed
) -> Result<BatchResection, BatchResectionError>;
```

It checks its input before computing anything and returns a
`BatchResectionError` for what it refuses: `Length` when `image_indexes` or
`positions_xy` is not as long as `cluster_indexes`, or a pose array is not
as long as `posed_indexes`; `ClusterIndexesDecrease`; `ClusterIndex` for a
cluster `points` has no row for; `ImageIndexTooLarge` for an image index of
`MAX_RESECTION_IMAGES` or more in `image_indexes`, `image_list` or
`posed_indexes`; `PosedIndexRepeats` when `posed_indexes` names an image
twice; `InvalidPose` for a registered pose with a component that is not
finite or a quaternion of zero norm; `Camera` for a rolling shutter the
projection cannot apply; and `FractionOption` for an `accept_gate` that is
`NaN` or outside `0..=1`. A quaternion of another norm is normalised.

The call keeps arrays with an entry for every image index up to the largest
it is given, whether or not that image has an observation or a pose: 81
bytes an image (the header of its list of observations, a rotation, a
translation and a flag). `verify_poses` then keeps 97 bytes an image and
`repair_poses` 89, each after the arrays of the step before it are freed.
`MAX_RESECTION_IMAGES` (2²³, 8,388,608 images) is the bound all three put on
an image index, chosen so that the largest of these, 97 bytes an image, is
776 MiB at the bound and the per-image arrays of a call stay under one GiB.
The bound limits what a call asks for and does not make the allocation
succeed: each of these arrays is allocated with a checked reservation, and
one the allocator refuses is `BatchResectionError::OutOfMemory`. An
operating system that overcommits memory can still grant an allocation it
cannot back. The other allocations of the three functions are sized by the
lengths of the caller's arrays (the observations in each image's list, the
rows of the result), or by `MAX_DENSE_IMAGES` for the covisibility counts,
and are not checked.

`image_list` can repeat an image, which gives equal rows, and can name an
image with no observations, which is skipped. A `min_obs` of zero is
accepted and means no floor. A `points` row whose first coordinate is finite
and another is not, and an observation whose pixel is not finite, are read
as they are: neither is within 3 px of anything, so each counts against its
image's inlier fraction. `verify_poses` and `repair_poses`
([pose-verification.md](pose-verification.md)) take the same observations,
points, camera and poses, and one function, `check_resection_inputs`, checks
them for all three.

## `grow_reconstruction`

`grow_reconstruction`, in
[reconstruction_growth.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth.rs),
is a growth loop with its own policy for the choices the steps leave open:
which image to resect next (the one with the largest count), what to do with
an image whose resection is weak (defer it, then try it under a verification
adjustment and undo that if it fails), when to adjust and over which cameras
and points, and how to finish (release the focal). The policy's own state,
the deferred and tried sets, the adjustment-set mask and the saved state a
rejected force-accept restores, is private to it.

### Inputs

Flat cluster-observation arrays (`cluster_indexes`, `image_indexes`,
`positions_xy` in full pixels), the shared camera intrinsics at a fixed
focal, seed poses (`quaternions_wxyz`, `translations`, and the posed-image
index list), and options:

- `ba_window` (default 0 = unbounded): the number of most-recently-posed
  cameras each growth adjustment refines. 0 refines every posed camera.
- `anchor_every` (default 0 = never): every `anchor_every`-th growth
  adjustment instead refines a covisibility-spread subset of all posed
  cameras (capped at 150), so cameras far apart in registration order but
  covisible in space are periodically re-coupled and accumulated drift is
  pulled back. Anchoring modifies the frontier window, so it only bites
  where there is one: at `ba_window = 0`, or while the posed count is
  still inside the window, every adjustment already refines every posed
  camera and `anchor_every` has nothing to change.
- `ba_cluster_cap` (default 0 = all): the adjustments are restricted to
  the best-`cap` clusters by span (distinct observing images, ties to the
  lower cluster id); resection, triangulation, and the next-best-view
  count always see every cluster. The per-observation adjustment-set mask
  the cap produces is maintained whether or not the cap binds — at
  `cap = 0` it simply starts all-true — because the force-accept path
  below edits it.
- `min_obs` (default 8), `accept_gate` (default 0.35), `seed` for the
  RANSAC.
- `free_points` (default `FreePointPolicy::CROSS`): whether the adjustments'
  storage decision may store a point as a direction, and a direction as a
  position again ([bundle-adjustment.md](bundle-adjustment.md) § "Free points:
  inverse depth and the storage decision"). `FreePointPolicy::NO_CROSS` keeps every
  triangulated point a position.

`grow_reconstruction` returns a `GrowError` before it computes anything
when `image_indexes` or `positions_xy` is not as long as `cluster_indexes`,
`quaternions_wxyz` or `translations` is not as long as `posed_indexes`,
`cluster_indexes` decreases, or the camera carries a rolling shutter the
projection cannot apply. The binding raises each as `ValueError`.

Its last argument is a `&Progress`
([python-progress.md](../../python-progress.md)). It reports a `Register
images` phase, with a count of posed images in the unit `image` that starts at
the seed count and a note of how many images were registered; under it a
`Growth adjustment` phase for each bundle adjustment; and then a `Finishing
adjustment` phase. Each adjustment is passed its phase, so the adjustment
step's three phases, and under them the selection's phases and the kernel's
rounds and iterations, are reported under it. The registration takes the
first 0.9 of the fraction, by posed images over all images, and the finishing
adjustment the rest. A cancelled `Progress` stops the call with
`GrowError::Cancelled`: it is checked before each candidate, and the
adjustment under way stops between its iterations. The binding raises that as
`InterruptedError`. Reporting changes no bit of the result.

### Next-best-view growth

Repeatedly pose the un-posed image with the most observations of finite
points (`count_observations_of_finite_points` over the un-posed images that
are not deferred) — at least `min_obs` of them, the same floor the batch
primitive applies — by the same estimate-then-refine ladder as batch
registration (`resect_pose`'s, on the image's gathered correspondences)
with one coupling addition: an image whose inlier fraction falls below
`accept_gate ×` the median accepted-so-far fraction is deferred rather
than rejected. That bar is a median over the growth images accepted so
far, which leaves the first resection after the seed ungated: there are
no accepted samples to take a median of yet.

When every candidate is deferred, one adjustment + retriangulation pass
re-arms them; if growth still stalls, the strongest deferred candidate is
force-accepted without building points from it, the adjustment runs, and
the candidate is kept if either its all-observation inlier fraction rose
into the accepted band or at least half of its P3P consensus
observations survive the adjustment as inliers. The consensus test is
what makes verification meaningful for an image whose observations are
mostly wrong matches: its consensus clusters are promoted whole into the
adjustment set and its non-consensus observations quarantined out of it,
so the adjustment measures the registration claim rather than the junk.
A rejected force-accept restores the poses, the points, the
adjustment-set mask and the adjustment cadence exactly as they were — the
verification adjustment leaves nothing behind — and the image stays
un-posed for good.

After each accepted image, clusters that now have two or more posed views
are triangulated in (`triangulate_unplaced_points`). The inlier fraction a
force-accepted image is judged by is `pose_inlier_fraction` at 3 px over its
correspondences gathered after the adjustment.

### Bounded adjustments

A growth adjustment runs every few accepted images. It is the adjustment step
(§ "The adjustment step") with the camera held and a two-round schedule,
over the observations the adjustment-set mask keeps (its `candidates`) in the
cameras below (its `images`), with no cap and a minimum track length of 1, so
that the point subset is every such observation of a placed cluster. Its
camera set is bounded:

- **Frontier:** the `ba_window` most-recently-posed cameras (registration
  order, force-rejected images removed). Refines where growth is
  happening; cost is constant per adjustment regardless of total posed
  count.
- **Anchor:** every `anchor_every`-th adjustment refines a
  covisibility-spread subset of all posed cameras instead (the
  covisibility thinning's banded selection, capped at 150), once the
  posed count has outgrown the window. Spread cameras include pairs that
  are far apart in registration order but observe the same clusters,
  which is what re-couples a long loop and bounds drift.

After every adjustment, points for clusters outside the adjustment's
observation set are re-triangulated from the full observation set at the
updated poses (the adjustment re-triangulates only what it was given, and
the next-best-view count must see full connectivity).

Each cluster carries a representation beside its row, a position or a
direction. Triangulation writes positions; an adjustment hands each point in
its observation set in at the representation it holds, and under the default
crossing its storage decision stores it as a direction where its rays give no
depth at the noise the adjustment measures, and as a position again where a
later adjustment finds one. A direction is a unit world-frame row: a
resection reads positions only, so resection, the next-best-view count and the
acceptance inlier fractions leave the directions out, while every adjustment
keeps them, and the refill does not overwrite them. A residual of a direction
is read through the rotation alone, as the kernel reads it. The crossing
reaches only the clusters inside an adjustment's observation set: a direction
outside it is wiped by the adjustment and refilled as a midpoint position, as
under `FreePointPolicy::NO_CROSS`. With a binding `ba_cluster_cap`, the crossing
decides only the clusters the cap keeps, which are the ones seen by the most
images; the far clusters it leaves out are triangulated as positions by the
refill and never decided. With `ba_window` 4, `anchor_every` 2 and a cap of 150
on a scene of about 280 clusters, the cap keeps no far cluster, so windowed
growth stores no far point as a direction, as with the crossing off; with a cap
of 280 it keeps nearly all of them and they are decided. With far points stored as directions, an image whose
observations are mostly of the far field has fewer correspondences to resect
against, which is what the crossing costs growth; on a synthetic orbit with a
far field 10⁶ units out every image still registers, as many as with the
crossing off. Every adjustment growth runs ends with a converged final round on
the real tracks measured (49 adjustments over the seoul bull, seattle, dino
and Kerry Park solves and the Kerry Park ground truth), so the storage decision
is read at a converged level, and growth with the crossing takes 0.43 to 0.87 of the time it takes
with the crossing off
([bundle-adjustment-measurements.md](bundle-adjustment-measurements.md#cost)).

Everything covisibility-driven here rests on the dense cluster
covisibility, which is only built up to `MAX_DENSE_IMAGES` (4096) images.
Past that bound the kernel degrades instead of failing: neighbour ranking
for the resection fallback falls back to the first posed image, the
anchor subset to the frontier window, and the finishing subset to every
posed camera.

### Finishing

A final adjustment, the same step with the focal released where the camera's
model admits it and the default schedule, runs on a covisibility-spread subset of
the posed cameras (capped at 120; the focal is a single global parameter,
so a spread subset conditions it) — at or below that many posed cameras,
and wherever the covisibility is unavailable, the subset is every posed
camera. It is followed by the same refill the growth adjustments use, at
the released focal: only the clusters the finishing adjustment wiped are
re-triangulated, and the clusters inside its observation set keep the
positions it refined. Outputs are computed from the full observation set.

### Output

`quaternions_wxyz`, `translations`, the posed mask, `points` (NaN rows
for never-triangulated clusters), `point_at_infinity` (which rows are unit
directions), the released `focal`, and per-observation residual norms at the
final state (inf where invalid). `resect_images_batch`
returns per-image poses, inlier fractions, and the accepted mask.

## Binding

`grow_reconstruction` and the steps live in
[reconstruction_growth.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth.rs)
and the `steps.rs`, `point_subset_adjustment.rs` and
`point_subset_adjustment_at_focals.rs` under it, and `resect_images_batch` in
[batch_resection.rs](../../../crates/sfmtool-core/src/geometry/batch_resection.rs),
bound by
[reconstruction_growth.rs](../../../crates/sfmtool-py/src/geometry/reconstruction_growth.rs),
[point_subset_adjustment.rs](../../../crates/sfmtool-py/src/geometry/point_subset_adjustment.rs)
and
[point_subset_adjustment_at_focals.rs](../../../crates/sfmtool-py/src/geometry/point_subset_adjustment_at_focals.rs).
They build on absolute-pose estimation and refinement
([absolute-pose.md](absolute-pose.md)), batch triangulation
([batch-triangulation-api.md](../reconstruction/batch-triangulation-api.md)),
the staged bundle adjustment ([bundle-adjustment.md](bundle-adjustment.md)),
and cluster covisibility
([cluster-covisibility.md](../features/cluster-covisibility.md)).

`sfmtool.geometry.grow_reconstruction(cluster_indexes,
image_indexes, positions_xy, camera, quaternions_wxyz, translations,
posed_indexes, *, ba_window=0, anchor_every=0, ba_cluster_cap=0,
min_obs=8, accept_gate=0.35, seed=0, free_points_cross=True,
progress=None)` (its dict carrying `point_at_infinity`),
`count_observations_of_finite_points(point_indexes, image_indexes, points,
image_count, *, point_at_infinity=None, images=None)` (an `int64` array),
`gather_image_correspondences(image, point_indexes, image_indexes, uv,
points, *, point_at_infinity=None)` (a dict of `observation_indexes`, `uv`
and `points`), `pose_inlier_fraction(camera, quaternion_wxyz, translation,
uv, points, threshold_px)`, `triangulate_unplaced_points(camera,
point_indexes, image_indexes, uv, quaternions_wxyz, translations, posed,
points, *, point_at_infinity=None)` (a dict of `points`,
`point_at_infinity` and `placed`; it returns copies and changes no argument),
`bundle_adjust_point_subset(camera, point_indexes, image_indexes, uv,
quaternions_wxyz, translations, points, *, point_at_infinity=None,
candidates=None, max_points=None, max_observations_per_image=None,
min_observations_per_image=20, min_track_length=2, order="random", seed=0,
rank=None, images=None, opt_f=False, opt_distortion=False, opt_pp=False,
free_points_cross=True, schedule=None, max_iters=60, min_track=2, min_obs=12,
inlier_px=3.0, progress=None)` (a dict of `camera`, `quaternions_wxyz`,
`translations`, `points`, `point_at_infinity`, `observation_in_adjustment`,
`residual_norms`, `inlier_count`, `inlier_denominator`, `inlier_fraction` and
`free_point_decision`; it returns new arrays and changes no argument; its
selection keywords are `select_point_subset_of_tracks`'s and its release
keywords `SfmrReconstruction.bundle_adjust`'s),
`bundle_adjust_point_subset_at_focals(cameras, reference_camera,
point_indexes, image_indexes, uv, quaternions_wxyz, translations,
point_count, *, max_points=None, max_observations_per_image=None,
min_observations_per_image=20, min_track_length=2, order="random", seed=0,
rank=None, images=None, opt_f=False, opt_distortion=False, opt_pp=False,
free_points_cross=True, schedule=None, max_iters=60, min_track=2, min_obs=12,
inlier_px=3.0, progress=None)` (a list with one dict per camera, each the
dict `bundle_adjust_point_subset` returns and `translation_scale`; it changes
no argument, and its keywords are `bundle_adjust_point_subset`'s)
and
`resect_images_batch(cluster_indexes, image_indexes, positions_xy,
camera, points, image_list, *, posed_quaternions_wxyz=None,
posed_translations=None, posed_indexes=None, min_obs=8,
accept_gate=0.30, seed=0)`, NumPy in/out, following the geometry
submodule's conventions. The three `posed_*` arguments are all-or-none:
passing some but not all of them is a `ValueError`, as is every
`BatchResectionError`. `resect_images_batch`
reads every finite `points` row as a position, so a caller passing growth's
`points` to it sets the rows `point_at_infinity` marks to `NaN` first.

`pose_inlier_fraction` normalises the quaternion it is given, as
`reprojection_residuals` does. `triangulate_unplaced_points` takes a posed
image's quaternion as given and refuses one whose norm is not 1 within
`1e-9`, as `triangulate_points` does, so that it reproduces that operation's
rows bit for bit; the quaternion of an image that is not posed is not read
and can hold anything. `bundle_adjust_point_subset` normalises every
quaternion, as `bundle_adjust` does, so that the two bindings solve from the
same bits. `bundle_adjust_point_subset_at_focals` does both: its
triangulation takes a posed image's quaternion as given, refusing one whose
norm is not 1 within `1e-9`, and its adjustment starts from every quaternion
normalised (§ "The adjustment step at several focals").

## Testing requirements

- Each step, in Rust: a position, a direction and an unplaced row are told
  apart, with and without `point_at_infinity`; empty inputs; each
  `GrowthStepError`, with an `image_count` above the cap refused without
  an allocation; `triangulate_unplaced_points` changes no placed
  row, clears the flag of a row it writes, writes nothing on an error,
  does not read the pose of an image that is not posed, and leaves out of
  its count a row it writes that is not finite.
- Each step's binding equals, bit for bit, the NumPy a Python growth loop
  runs for that step (a `bincount` of the un-posed images' observations of
  placed points, a boolean-mask row gather, `reprojection_residuals` then
  `inlier_fraction`, and `triangulate_points` on the unplaced points'
  observations in posed images), on the seoul bull and Kerry Park ground
  truths, whose points hold no infinite value, so that NumPy's `isnan` and
  the steps' "not finite" choose the same rows; a row whose first coordinate
  is infinite is unplaced; an `image_count` above the cap raises
  `ValueError`; and a loop written on the bindings registers the same images in the
  same order with the same poses and points as the loop written on NumPy.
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
- `grow_reconstruction` reports the phases and the count above, gives the
  same bits with and without a `Progress`, and returns `GrowError::Cancelled`
  for a `Progress` cancelled before the call, at a growth adjustment or at
  the finishing adjustment.
- Synthetic orbit (known poses, known focal): a small seed grows to full
  registration; camera errors under similarity alignment within tight
  bounds; released focal near truth.
- `ba_window` at or above the posed count reproduces the unbounded
  adjustment's result on the same input; a bounded window still registers
  the full synthetic orbit.
- `anchor_every` on a synthetic loop long enough to outrun the finishing
  adjustment's 120-camera spread subset yields lower final camera error
  than a frontier-only window of the same size. Below that length the
  finishing pass is effectively global and the two configurations
  converge to the same answer up to platform float noise, so the
  default-run test asserts only that anchoring does not degrade an
  already-converged loop; the discriminative 140-camera comparison is a
  minutes-scale `#[ignore]`d test run by hand.
- `resect_images_batch` matches one-at-a-time resection of the same
  images against the same fixed structure, and its parallel execution is
  deterministic for a fixed seed; each `BatchResectionError` is returned,
  with the exact variant, for the input that breaks its rule.
- Gates: images with junk-dominated observations are deferred, then
  force-accepted only when verification passes; a rejected force-accept
  leaves poses, structure and the adjustment set unchanged.
- Degenerate inputs (no seed poses, no triangulable clusters, all images
  below `min_obs`) return the input state with empty growth, not an error.
- The crossing: on the synthetic orbit with a far field 10⁶ units out, every
  image registers, as with the crossing off; at least 80% of the far clusters
  come back unit directions with finite residuals under a pixel, and no near
  point does; with the crossing off no point is a direction. On the orbit
  alone no point is a direction.
- Directions and resection: the one test of what a resection can use (a
  position, not a direction or a `NaN` row) holds for the gathered
  correspondences, the next-best-view count and the acceptance inlier
  fraction, each checked on a position, a direction and a `NaN` row; an image
  that sees only far clusters the adjustments stored as directions is not
  registered while every other image is, over five draws; and a rejected
  force-accept restores each cluster's representation with the poses, the
  structure and the adjustment set, checked on the saved state directly and
  through growth with a far field present.
- The representation that comes back is the one the last adjustment left: on
  a far field 10⁵ units out where the finishing adjustment stores a point in
  the other representation than growth left it in, and on every far-field
  test above, a row is a unit direction exactly where `point_at_infinity` is
  set.

## Non-goals

Seed construction (rotation initialization and factorization seeding are
separate kernels), focal estimation (the caller supplies it), confidence
flagging and attempt arbitration (caller policy), and loop-closure-style
global relaxation beyond the anchor adjustments (a final global solve is
the downstream consumer's concern).
