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

`sfmtool-core` offers growth as primitives that a pipeline builds its own loop
from, and as one composite built from those primitives. This spec is the map:
the state every piece reads and writes, the pieces and the spec that describes
each, how they compose into a loop, and what stays the caller's policy. Each
piece's interface, errors, cost, binding and tests are in its own spec.

## The state a growth loop holds

A growth loop holds observations and points in the same form throughout, and
every piece reads that form:

- **Observations** are parallel arrays with one entry per observation:
  `point_indexes` (the point observed), `image_indexes` (the image observing
  it) and `uv` (the observed pixel, full image coordinates). A cluster of
  matched features is a point here, whether or not it has been triangulated.
- **Points** are one `[f64; 3]` row per point. A row whose first coordinate is
  not finite (NaN, or positive or negative infinity) is **unplaced**: the
  point has no estimate yet. Any other row is
  **placed**, and is a position, or a unit world-frame direction where the
  `point_at_infinity` flags mark it (a point at infinity, `w = 0`). A placed
  position is a **finite point**, the only kind a resection can use. This is
  the form the bundle adjustment kernel takes and returns (`points` with
  `point_at_infinity`), so a loop passes the same arrays to every call.
- **Poses** are world-to-camera in the canonical frame, `x_cam = R·X + t`.

## The pieces

| Piece | What it does | Spec |
|-------|--------------|------|
| The growth steps | Four functions of the observation arrays and the points: `count_observations_of_finite_points` ranks the images a loop could resect next, `gather_image_correspondences` gathers one image's 2D-3D correspondences, `pose_inlier_fraction` scores a pose against them, and `triangulate_unplaced_points` places the unplaced points that two or more posed images see. | [growth-steps.md](growth-steps.md) |
| The adjustment step | `bundle_adjust_point_subset`: choose a bundle adjustment's observations as a point subset, adjust poses, points and any released camera parameters over them, and score the result against a denominator that stays the same between adjustments. | [point-subset-adjustment.md](point-subset-adjustment.md) |
| The adjustment step at several focals | `bundle_adjust_point_subset_at_focals`: from poses solved under a reference camera, run the adjustment step from the same poses at each of several focal lengths, which is how a caller scans for the focal. | [point-subset-adjustment.md](point-subset-adjustment.md) § "The adjustment step at several focals" |
| Resection most correspondences first | `resect_images_most_correspondences_first`: the registration between two adjustments, built from the steps and `resect_pose`'s ladder. It resects the candidate with the most correspondences, gates it against the median of the accepted inlier fractions, triangulates the points it places, and repeats up to a limit or until no candidate clears a floor, returning the images it posed and those it set aside. | [most-correspondences-first-resection.md](most-correspondences-first-resection.md) |
| Batch resection | `resect_images_batch`: pose-only resection of many images against fixed points, each image independent, in parallel. | [batch-resection.md](batch-resection.md) |
| `grow_reconstruction` | A complete growth loop built from the resection most correspondences first and the adjustment step, with its own policy for order, gates, adjustment windows and finishing. | [grow-reconstruction.md](grow-reconstruction.md) |

The other call a loop makes is `resect_pose`
([absolute-pose.md](absolute-pose.md) § "Resect a pose"), which fits one
image's pose to the correspondences the steps gather. The adjustment step is
built on `select_point_subset_of_tracks`
([point-subset.md](../reconstruction/point-subset.md)) and on the adjustment in
passes `bundle_adjust_in_passes`
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)), or
under an explicit schedule the kernel `bundle_adjust`; a loop that needs what
the step does not offer, such as point constraints or protected observations,
calls those itself. `bundle_adjust_point_subset_at_focals`
is built on the adjustment step and on `triangulate_points_from_observations`
([triangulation-rules.md](../reconstruction/triangulation-rules.md)).

## A loop written from the pieces

One round of a loop, registering the image with the most correspondences,
then adjusting and scoring the new image again:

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
// Every few images: adjust the posed images, then place again the points
// the adjustment left unplaced.
let adjusted = bundle_adjust_point_subset(
    &camera, &point_indexes, &image_indexes, &uv, None,
    &mut quaternions, &mut translations, &mut points, Some(&at_infinity),
    &PointOrder::Random { seed: 0 },
    &PointSubsetOptions { images: Some(posed.clone()), ..PointSubsetOptions::default() },
    &PointSubsetAdjustmentOptions::default(),
    &Progress::none(),
)?;
at_infinity = adjusted.point_at_infinity;
triangulate_unplaced_points(
    &camera, &point_indexes, &image_indexes, &uv,
    &quaternions, &translations, &posed, &mut points, Some(&mut at_infinity),
)?;
// The adjustment has moved the pose and the points, so gather again and score.
let found = gather_image_correspondences(
    image as u32, &point_indexes, &image_indexes, &uv, &points, Some(&at_infinity),
)?;
let fraction = pose_inlier_fraction(
    &camera, &quaternions[image], &translations[image], &found.uv, &found.points, 3.0,
)?;
```

The order of the calls is what the state requires: a resection reads finite
points only, so a new image's points are triangulated before the next count;
the adjustment returns every point outside its observations unplaced, and
every point it set aside, so
`triangulate_unplaced_points` follows it; and the adjustment changes which
points are placed, so a pose is scored on correspondences gathered after it.

The first half of that round, repeated, is one call:
`resect_images_most_correspondences_first` counts, chooses, gathers, resects,
gates and triangulates until it has resected a given number of images or no
candidate clears its floor
([most-correspondences-first-resection.md](most-correspondences-first-resection.md)).
A loop that resects in that order calls it between its adjustments, passing
the inlier fractions it has accepted and deciding what to do with the images
it sets aside.

## `grow_reconstruction`: one such loop

`grow_reconstruction` is a loop of this shape with its own policy for the
choices the steps leave open: it registers images through
`resect_images_most_correspondences_first`, the images between two adjustments
at a time, so the image with the largest count goes first; it
defers an image whose resection is weak and later tries it under a
verification adjustment that it undoes if the image fails, runs its
adjustments over every posed camera or, with a window set, over a frontier
window of the most recently posed cameras with periodic anchor adjustments
over a spread subset, and finishes with an adjustment that releases the focal
where the camera's model admits it ([grow-reconstruction.md](grow-reconstruction.md)).
`resect_images_batch` is not a loop: it resects a set of images once against
points it does not change ([batch-resection.md](batch-resection.md)).

Neither calls the four public growth steps or `resect_pose`: both run the
loops of those they use, and `resect_pose`'s ladder, through crate-private
functions that skip the checks
([grow-reconstruction.md](grow-reconstruction.md) § "Inputs"), and
`grow_reconstruction` calls the resection most correspondences first the same
way, through the unchecked function beside the public one. It does call the
public adjustment step for each of its adjustments.

## What stays the caller's policy

The pieces compute; a loop decides. Which images are candidates for the next
resection is a mask the caller passes to the count, so a loop can leave out
the images it has deferred or take a pool another stage nominated. Which
observations an adjustment may use is the caller's `candidates` mask, such as
one that leaves out the observations a loop has quarantined, and which images
it adjusts is the selection's `images`. The order of resection, the acceptance
gate and its threshold, how often to adjust and over which cameras, whether to
release the focal, and when to stop are all the loop's; `grow_reconstruction`
is one set of those choices.

## Where the code is

The steps, the adjustment step, its form at several focals, the resection
most correspondences first and `grow_reconstruction` live in
[reconstruction_growth.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth.rs)
and the
[steps.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/steps.rs),
[point_subset_adjustment.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/point_subset_adjustment.rs),
[point_subset_adjustment_at_focals.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/point_subset_adjustment_at_focals.rs)
and
[most_correspondences_first.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/most_correspondences_first.rs)
under it, and `resect_images_batch` in
[batch_resection.rs](../../../crates/sfmtool-core/src/geometry/batch_resection.rs),
all re-exported from `sfmtool_core::geometry` and bound in `sfmtool.geometry` by
[reconstruction_growth.rs](../../../crates/sfmtool-py/src/geometry/reconstruction_growth.rs),
[point_subset_adjustment.rs](../../../crates/sfmtool-py/src/geometry/point_subset_adjustment.rs),
[point_subset_adjustment_at_focals.rs](../../../crates/sfmtool-py/src/geometry/point_subset_adjustment_at_focals.rs)
and
[most_correspondences_first.rs](../../../crates/sfmtool-py/src/geometry/most_correspondences_first.rs).
They build on absolute-pose estimation and refinement
([absolute-pose.md](absolute-pose.md)), batch triangulation
([batch-triangulation-api.md](../reconstruction/batch-triangulation-api.md)),
the bundle adjustment in passes ([bundle-adjustment.md](bundle-adjustment.md#the-passes)),
and cluster covisibility
([cluster-covisibility.md](../features/cluster-covisibility.md)).

## Non-goals

Seed construction (rotation initialization and factorization seeding are
separate kernels), focal estimation (the caller supplies it), and confidence
flagging and attempt arbitration (caller policy).
