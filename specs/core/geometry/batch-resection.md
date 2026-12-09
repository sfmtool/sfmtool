# Batch Resection

## Purpose

Batch resection finds the camera poses of many images at once against 3D
points that are held fixed: each image's pose is estimated from its own 2D-3D
correspondences, independently of every other image, with no bundle
adjustment and nothing shared between images, so the images run in parallel.
It is the standalone registration primitive of reconstruction growth
([reconstruction-growth.md](reconstruction-growth.md)): where a growth loop
registers one image at a time and adjusts as it goes, batch resection
registers a set of images against structure that is already settled, and
reports for each whether its pose cleared an acceptance gate.

## Batch resection

`resect_images_batch`, in
[batch_resection.rs](../../../crates/sfmtool-core/src/geometry/batch_resection.rs),
bound in `sfmtool.geometry` by
[reconstruction_growth.rs](../../../crates/sfmtool-py/src/geometry/reconstruction_growth.rs),
is the standalone registration primitive: pose-only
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
mask. It gathers an image's correspondences through `gather_rows` in
[steps.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/steps.rs),
the loop behind `gather_image_correspondences`, and resects through
`resect_one` in
[reconstruction_growth.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth.rs),
the ladder behind `resect_pose`, the same two functions `grow_reconstruction`
calls ([grow-reconstruction.md](grow-reconstruction.md) § "Inputs").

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

## Python bindings

`sfmtool.geometry.resect_images_batch(cluster_indexes, image_indexes,
positions_xy, camera, points, image_list, *, posed_quaternions_wxyz=None,
posed_translations=None, posed_indexes=None, min_obs=8,
accept_gate=0.30, seed=0)`, NumPy in/out, following the geometry
submodule's conventions. The three `posed_*` arguments are all-or-none:
passing some but not all of them is a `ValueError`, as is every
`BatchResectionError`. `resect_images_batch`
reads every finite `points` row as a position, so a caller passing growth's
`points` to it sets the rows `point_at_infinity` marks to `NaN` first.

## Testing requirements

- `resect_images_batch` matches one-at-a-time resection of the same
  images against the same fixed structure, and its parallel execution is
  deterministic for a fixed seed; each `BatchResectionError` is returned,
  with the exact variant, for the input that breaks its rule.
