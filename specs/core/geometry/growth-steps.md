# Growth Steps

## Purpose

Incremental Structure-from-Motion adds images to a reconstruction one at a
time: it picks an image that sees enough points that already have a position,
finds that image's camera pose from those 2D-3D correspondences, scores the
pose, and triangulates the points that the new image gives a second view. The
growth steps are four small functions that do those parts of one round, each a
function of the observation arrays and the current points, so that a caller
can write its own growth loop with its own order, gates and adjustment
cadence. They count each image's observations of points that have a position,
gather one image's 2D-3D correspondences, score a pose against
correspondences, and triangulate the points that have no estimate yet.

The arrays the steps read, the observations, the points with their
placed/unplaced and point-at-infinity rules, and the poses, are the state every
piece of reconstruction growth reads and writes, and are defined in
[reconstruction-growth.md](reconstruction-growth.md) § "The state a growth
loop holds". The adjustment step, the fifth function a loop calls, has its own
spec ([point-subset-adjustment.md](point-subset-adjustment.md)).

## Rust API

The four steps are in
[steps.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/steps.rs),
re-exported from `sfmtool_core::geometry`, and bound in `sfmtool.geometry` by
[reconstruction_growth.rs](../../../crates/sfmtool-py/src/geometry/reconstruction_growth.rs).

```rust
pub enum GrowthStepError {
    Length { array: &'static str, len: usize, reference: &'static str, expected: usize },
    PointIndex { index: usize, point: u32, point_count: usize },
    ImageIndex { index: usize, image: u32, image_count: usize },
    PointIndexesDecrease { index: usize },
    Camera(String),
    ImageCountTooLarge { image_count: usize },
    OutOfMemory { image_count: usize },
    // Returned only by `resect_images_most_correspondences_first`
    // (most-correspondences-first-resection.md), which shares this error.
    CovisibilityImageCount { covisibility_images: usize, image_count: usize },
    NonFinitePose { image: usize },
    AcceptGate { value: f64 },
    AcceptedInlierFraction { index: usize, value: f64 },
    Cancelled,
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

One round of a loop written from these steps, in Rust, is in
[reconstruction-growth.md](reconstruction-growth.md) § "A loop written from the
pieces". The same round in Python, on NumPy arrays:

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

## What each step does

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
not finite or that the camera does not see (its pixel has no ray, or the
point is not in front of the camera for its observation, or is outside the
camera model's domain, as
[absolute-pose.md](absolute-pose.md#definitions) defines) is counted and is
not an inlier, and the bound is strict. For a fisheye or equirectangular
camera, in front is positive range along the observed ray, so a point on the
far side of that ray is not an inlier even where the projection puts it on
the observation. It takes the pose and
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
point outside that subset unplaced, and with it every point the adjustment in
passes set aside as one its observations do not support
([point-subset-adjustment.md](point-subset-adjustment.md) § "The adjustment
step"). It is a function of its own, beside
`triangulate_points`
([triangulation-rules.md](../reconstruction/triangulation-rules.md)), because
that operation estimates every track afresh into a new homogeneous array and
this one reads and writes the loop's own point rows and flags, choosing the
points by their rows and the observations by which images are posed; both end
in the same batch solve, and with every rule off `triangulate_points` on the
unplaced points' observations in posed images gives the same rows bit for
bit. `point_indexes` must be nondecreasing so that each point's observations
are one run.

## Errors and cost

Each of these four steps checks its arrays before
computing anything and returns a `GrowthStepError` naming the array whose
length differs from the one it is parallel to, the first index that is not below its count,
the first point index that decreases, the reason a camera's rolling
shutter cannot be applied, or the image count it will not allocate counts
for; the bindings raise each as `ValueError`. Each of the four is
one pass over the observations, a few milliseconds on a reconstruction of
tens of thousands of observations, so none of them takes a `Progress`; the
adjustment step ([point-subset-adjustment.md](point-subset-adjustment.md))
does.

## Python bindings

`sfmtool.geometry.count_observations_of_finite_points(point_indexes,
image_indexes, points, image_count, *, point_at_infinity=None, images=None)`
(an `int64` array),
`gather_image_correspondences(image, point_indexes, image_indexes, uv,
points, *, point_at_infinity=None)` (a dict of `observation_indexes`, `uv`
and `points`), `pose_inlier_fraction(camera, quaternion_wxyz, translation,
uv, points, threshold_px)` and `triangulate_unplaced_points(camera,
point_indexes, image_indexes, uv, quaternions_wxyz, translations, posed,
points, *, point_at_infinity=None)` (a dict of `points`,
`point_at_infinity` and `placed`; it returns copies and changes no argument),
NumPy in/out, following the geometry submodule's conventions.

`pose_inlier_fraction` normalises the quaternion it is given, as
`reprojection_residuals` does. `triangulate_unplaced_points` takes a posed
image's quaternion as given and refuses one whose norm is not 1 within
`1e-9`, as `triangulate_points` does, so that it reproduces that operation's
rows bit for bit; the quaternion of an image that is not posed is not read
and can hold anything.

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
