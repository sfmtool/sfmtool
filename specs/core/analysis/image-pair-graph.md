# Image pair graph: covisibility and frustum-intersection pairs

## Overview

Several pipelines need to know **which image pairs see the same part of the
scene**: `sfm analyze --coviz` / `--frustum` report the graphs directly,
`sfm densify` sweeps covisible (or frustum-overlapping) pairs, the
motion-discontinuity analysis (`motion/recon_discontinuity.py`) checks
whether temporally-adjacent images remain covisible, and the COLMAP DB
export (`colmap/db_export.py`) seeds a match table from covisibility. This
module builds those pair lists from a posed reconstruction, two ways:

1. **Covisibility** — pairs that share reconstructed 3D points (uses the
   track structure; cheap and exact for what the solver already found).
2. **Frustum intersection** — pairs whose viewing volumes overlap in 3D
   (uses only poses, intrinsics, and stored depth statistics; finds pairs
   the solver *should* have connected, even with no shared points yet).

Both filter candidate pairs by camera viewing angle: pairs whose world-space
look directions differ by more than `angle_threshold_deg` (90° typical;
`db_export` passes 180° to disable the filter) are dropped, since
near-opposite views rarely produce usable matches. Look directions come
from `compute_camera_directions`: for the canonical −Z-forward camera,
`direction = R_world_from_cam · (0, 0, −1)`, so an image with the identity
rotation looks along world −Z. Its reconstruction form,
`reconstruction_camera_directions(&recon)`, is bound as
`sfmtool.analysis.compute_camera_directions(recon)`, which returns an
`(N, 3)` float64 array of unit vectors; `sfm analyze --images` reads the
angle between images from it.

## Covisibility pairs (`build_covisibility_pairs`)

Both builders live in
[image_pair_graph.rs](../../../crates/sfmtool-core/src/analysis/image_pair_graph.rs),
with the frustum geometry in
[frustum.rs](../../../crates/sfmtool-core/src/camera/frustum.rs). Each takes
flat per-image and per-observation slices, and has a form that takes an
`SfmrReconstruction` and reads those slices from it:

```rust
let covisible = reconstruction_covisibility_pairs(&recon, 90.0)?;
let overlapping =
    reconstruction_frustum_intersection_pairs(&recon, &FrustumIntersectionOptions::default())?;
```

The reconstruction forms are bound as
`sfmtool.analysis.build_covisibility_pairs(recon, angle_threshold_deg=90.0)`
and `build_frustum_intersection_pairs(recon, near_percentile=5.0,
far_percentile=95.0, num_samples=100, angle_threshold_deg=90.0, seed=42)`,
which return lists of `(i, j, value)` tuples
([analysis/image_pair_graph.rs](../../../crates/sfmtool-py/src/analysis/image_pair_graph.rs)).
`FrustumIntersectionOptions` holds the frustum form's settings, with those
defaults.

Input: per-observation `track_point_indexes` / `track_image_indexes` plus
the image quaternions.

1. Invert the tracks into `point → [images observing it]`.
2. For every point, count each unordered image pair once (images
   deduplicated per point).
3. Drop pairs failing the viewing-angle test.
4. Return `(img_i, img_j, shared_point_count)` sorted by count descending.

It returns an `ImagePairGraphError` when the quaternions do not hold four
values per image (`ArrayLength`), the two track columns differ in length
(`TrackColumnLength`), or an observation names an image past the end
(`ImageIndexOutOfRange`).

## Frustum-intersection pairs (`build_frustum_intersection_pairs`)

Input: poses, per-image pinhole intrinsics (`fx, fy, cx, cy, width,
height`), and the per-image depth histograms stored in the `.sfmr`
(`depth_statistics` + `depth_histogram_counts`). Images without depth
statistics (`min_z = NaN`) are skipped.

Per image, a **view frustum** is built:

- Near/far planes come from the depth histogram at `near_percentile` /
  `far_percentile` (5 / 95 typical), via `estimate_z_from_histogram`
  (cumulative-count bin search, bin-center value). If the estimate
  inverts (`near ≥ far`), it falls back to the histogram's full
  `[min_z, max_z]` range.
- `camera/frustum.rs` supplies the geometry: `compute_frustum_corners`
  (8 world-space corners from the intrinsics and pose),
  `compute_frustum_planes` (the 6 bounding planes), and
  `compute_frustum_volume` (exact truncated-pyramid volume).

Then for every candidate pair (angle filter first):

1. **Separating-plane rejection** (`frustums_can_intersect`) — a cheap
   conservative test; pairs that cannot intersect are skipped.
2. **Monte Carlo volume estimate**
   (`estimate_frustum_intersection_volume`): sample `num_samples` (100
   typical) uniform points inside frustum A and count the fraction inside
   frustum B's planes, scaled by A's volume; the estimate is averaged over
   both directions (A→B and B→A).

Returns `(img_i, img_j, intersection_volume)` for pairs with positive
estimated overlap, sorted by volume descending. The pair loop is
rayon-parallel over the first image index, with a deterministic per-row RNG
(`seed + i`), so results are reproducible for a fixed `seed`.

It returns `ImagePairGraphError::ArrayLength` when an input does not hold its
share for each image: four quaternion values, three translation values, one
value of each intrinsic, width, height and histogram bound, and `num_bins`
histogram counts.

`reconstruction_frustum_intersection_pairs` reads each image's intrinsics
with its per-image adjustment applied, takes `fx, fy, cx, cy` from their
intrinsic matrix (the distortion is ignored), and gives an image whose depth
statistics hold no histogram range `min_z = NaN`. It returns
`ImagePairGraphError::NoDepthStatistics`, raised as `ValueError` by the
binding, when no image has a range, and before that
`ImagePairGraphError::NoFrustum`, raised the same way, when an image is taken
through an `EQUIRECTANGULAR` camera: a full panorama sees every direction, so it
has no view frustum. A reconstruction whose columns agree
gives neither form any of the other errors.

## CLI surface

`sfm analyze --coviz` and `--frustum` print these graphs;
`--near-percentile`, `--far-percentile`, and `--samples` map directly onto
the frustum-pair parameters (see
[`specs/cli/reconstruction/analyze-command.md`](../../cli/reconstruction/analyze-command.md)). `sfm densify`
uses both builders to choose sweep pairs.

## Testing

Sibling `tests.rs` under `analysis/image_pair_graph/` covers direction-sign
conventions (identity pose looks down world −Z), the reconstruction form of
the directions, covisibility counting and ordering, histogram percentile
estimation, frustum volume against the closed form, and intersection
estimates on known-overlap configurations.
