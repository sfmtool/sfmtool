# Point correspondence and merging across reconstructions

## Overview

Several commands need to know that point `i` in one reconstruction and point
`j` in another are the same physical 3D point: `sfm merge` collapses them into
one merged point, and `sfm compare` measures against them. (Alignment by
points does not use these pairs: it triangulates each reconstruction's tracks
through the other's cameras, see
[reconstruction-alignment.md](../analysis/reconstruction-alignment.md).) This module defines
how those pairs are found and how corresponding points and their tracks are
merged.

## Feature-index correspondence (`find_point_correspondences`)

The kernel lives in
[point_correspondence.rs](../../../crates/sfmtool-core/src/reconstruction/point_correspondence.rs),
bound as `sfmtool.analysis.find_point_correspondences` and
`merge_points_and_tracks`, and `merge_distance_annotations` and
`merge_edge_annotations` beside it
([analysis/core.rs](../../../crates/sfmtool-py/src/analysis/core.rs)). The Python
side wraps it twice: [_point_correspondence.py](../../../src/sfmtool/_point_correspondence.py)
for the pairwise finders, and
[merge/correspondences.py](../../../src/sfmtool/merge/correspondences.py) plus
[merge/reconstructions.py](../../../src/sfmtool/merge/reconstructions.py) for
multi-way grouping and merging.

The primary correspondence key is **shared feature observations**: if source
image A and target image B are the same photograph, and both reconstructions
observe feature index `k` of that photograph, then the 3D points those two
observations belong to correspond.

`find_point_correspondences(...)` takes the two reconstructions' track
columns (`image_indexes`, `feature_indexes`, `point_indexes`) plus parallel
`shared_images_source` / `shared_images_target` arrays naming the shared
image pairs, and:

1. Builds a nested map `image → (feature_index → point_id)` for each side.
2. For every shared image pair, intersects the two feature maps; each common
   feature index yields a `(source_point, target_point)` pair.
3. Applies **first-occurrence semantics**: a source point observed in several
   shared images keeps the target point from the first shared image that
   matched it (no voting; the map is not guaranteed one-to-one on the target
   side).

Returns parallel `source_ids` / `target_ids` vectors, or a
`PointCorrespondenceError` (raised as `ValueError` by the binding):
`TrackColumnLength` when one side's three track columns differ in length, and
`SharedImagesLength` when the two shared-image arrays do. Because the key is the
feature *index*, both reconstructions must reference the **same `.sift`
files** — two solves of the same workspace qualify; reconstructions built
with different feature backends do not. `embedded_patches` reconstructions
have no feature-index column and cannot use this path; the keypoint-position
matcher below serves both cases.

### Python wrapper (`_point_correspondence.py`)

`find_point_correspondences(source_recon, target_recon, shared_images)`
calls the binding, then **drops any pair whose source or target point is at
infinity** (`w = 0` stores a unit bearing, not a metric position — it cannot
anchor a similarity fit or positional comparison). Returns the
`{source_id: target_id}` dict plus the two `(N, 3)` position arrays. Zero
correspondences (or zero finite ones) is a `ValueError`.

## Keypoint-position correspondence (`find_point_correspondences_by_coordinate`)

For reconstructions from **different feature backends** (e.g. COLMAP SIFT vs
the sfmtool extractor) the same scene keypoint lands at nearly the same
pixel but under a different feature index, and an `embedded_patches`
reconstruction has no feature index at all. This matcher keys on the pixel
instead. The kernel lives in
[point_correspondence/by_coordinate.rs](../../../crates/sfmtool-core/src/reconstruction/point_correspondence/by_coordinate.rs),
bound as `sfmtool.analysis.find_point_correspondences_by_coordinate`:

```rust
pub fn find_point_correspondences_by_coordinate(
    source_track_image_indexes: &[u32],
    source_keypoints_xy: &[[f64; 2]],
    source_track_point_indexes: &[u32],
    target_track_image_indexes: &[u32],
    target_keypoints_xy: &[[f64; 2]],
    target_track_point_indexes: &[u32],
    shared_images_source: &[u32],
    shared_images_target: &[u32],
    options: &CoordinateCorrespondenceOptions, // pixel_threshold 2.0, min_votes 2
) -> Result<PointCorrespondenceResult, PointCorrespondenceError>
```

It takes the same layout as the feature-index finder, with one keypoint
position per observation in place of the feature index, so a caller holding
track columns passes them unchanged. It returns
`PointCorrespondenceError::KeypointColumnLength` when one side's three columns
differ in length and `SharedImagesLength` when the two shared-image arrays do;
the binding raises each as `ValueError`.

1. For every shared image pair, the two sides' observations of that image are
   matched by **mutual nearest keypoint**: each is the other's nearest
   keypoint, at most `pixel_threshold` px apart. The search sorts one image's
   keypoints by `x` and scans only those within the threshold in `x`, so an
   image with thousands of observations is not compared all against all.
2. Each match casts one vote for its `(source_point, target_point)` pair.
3. The votes are resolved greedily into a **one-to-one** mapping, most votes
   first, keeping pairs with at least `min_votes` votes and skipping a pair
   whose source or target point is already taken.

The result is deterministic: among equally near keypoints the one listed
first for its image wins, and pairs with equal votes are taken in the order
their first vote was cast (shared pairs in the order given, source
observations in row order). The pairs come back in the order they were
accepted. A non-finite position matches nothing. The function knows point ids
only, so a pair with a point at infinity is kept and the caller drops it.

### Python wrapper

`find_point_correspondences_by_coordinate(source_recon, target_recon,
shared_images, pixel_threshold=2.0, min_votes=2)` in `_point_correspondence.py`
gathers each side's observation positions per image (`observation_xy_by_image`:
the inline `keypoints_xy`, or, for a `sift_files` reconstruction without that
column, the positions in the workspace's `.sift` files, each checked to be
[the one the reconstruction was built from](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only))
and hands them to `_vote_point_correspondences`, which flattens
them into track columns and calls the binding. Then the same
points-at-infinity filter as the feature-index wrapper applies.

## Multi-way grouping for `sfm merge` (`merge/correspondences.py`)

`sfm merge` generalizes pairwise correspondences to N reconstructions:

1. For every reconstruction pair sharing images, run the Rust pairwise
   finder through `_finite_point_pairs` in `_point_correspondence.py`, the
   same helper the pairwise wrapper uses, which drops each pair with a point
   at infinity. Such a point's position is a unit direction, so it would
   distort the distance statistics in step 3.
2. Union the pairwise results transitively into **correspondence groups** —
   sets of `(recon_idx, point_id)` representing one physical point.
3. **Percentile-filter** the groups: for each multi-point group, compute the
   max distance of any member from the group centroid; groups above the
   `--merge-percentile` (default 95.0) percentile of that distribution are
   rejected as outliers (the inputs are pre-aligned, so a wide group means a
   bad correspondence).

## Merging points and tracks (`merge_points_and_tracks`)

`merge_points_and_tracks(reconstructions, correspondence_groups,
image_mapping)` produces the merged point set and track columns.
`image_mapping` has one entry per merged image, in merged image order, listing
the `(recon_idx, image_idx)` occurrences of that image; the binding takes it as
the `{image name: occurrences}` dict `merge/reconstructions.py` builds, in the
dict's order. The core inverts it into a per-reconstruction map from image
index to merged image index, keeping the first merged index an image is listed
under.

1. **Group points:** each correspondence group becomes one temp point with
   position/color/error **averaged** over its members (the averaged error is
   not the merged track's RMS, so `sfm merge` scores every point again once it
   has refined the poses), and the union of the
   members' observations remapped into merged-image indices through that
   map. An empty group is skipped.
2. **Unique points:** every point not in any group is carried over as its
   own temp point.
3. **Union-find over observations:** temp points that share an observation
   key `(merged_image_index, feature_index)` are transitively merged — this
   catches duplicates the pairwise finder missed (and duplicates *within*
   one reconstruction that share a feature).
4. Each final group is emitted as one merged point (averaged again over the
   temp points) with the union of observations as its track rows.

The merged points are returned as `positions_xyzw`, one homogeneous
`[x, y, z, w]` row per point, so points at infinity (`w = 0`) survive the
merge. Steps 1 and 4 average positions by one rule:

- When any point averaged is finite, the result is finite (`w = 1`), at the
  mean of the finite points' positions alone. A finite point carries a depth;
  a point at infinity sharing its observations does not contradict that
  depth, it only failed to measure one. The grouping step never puts a point
  at infinity into a correspondence group, so this case arises in step 3,
  when copies of a point share an observation, one finite and one at
  infinity. `sfm xform --classify-points-at-infinity` can decide such a point
  again on its merged track.
- When every point averaged is at infinity, the result is at infinity
  (`w = 0`), along the normalised sum of their unit directions; when the
  directions cancel to zero, along the first point's direction.

Colors and errors are averaged over every point, finite or not.

The merged points' normals are returned as `normals_xyz` and their confidences
as `normal_confidence`, each `None` when no input has the column. A normal is
copied from one of the points merged, with the confidence stored beside it,
and needs no rotation, since the inputs are aligned to one frame. It is not
averaged: a normal an input stores may be a placeholder, such as a mean viewing
direction, which an average would mix into a fitted normal, and no input's
confidence describes an average. The point is chosen from those that are
finite and have a normal (not the zero row that marks a missing one) by, in
order:

1. the highest confidence. An input without the column counts as `0`, the
   value the format gives a normal of
   [unknown provenance](../../formats/sfmr-file-format.md#points3dnormal_confidencenuint8zst-optional);
2. the most observations in the point's own input, since more views
   constrain a normal better;
3. the earliest input, then the lowest point index in it, so that the choice
   does not depend on the order in which points are merged.

A merged point with no such point, every one at infinity included, has a zero
normal and a confidence of `0`.

Each track row carries its pixel, `keypoints_xy`, and its
[readings](../../formats/sfmr-file-format.md#observation-readings-optional),
`observation_readings` (`None` when no input has any):

- **The keypoint** is the one stored by the first input that holds the
  observation. A stored keypoint may have been moved from the `.sift` file's
  detection, and it is where that input says the observation is, so it is not
  read from the `.sift` file again.
- **The readings** come from the first input that has readings and holds the
  observation at that same pixel, exactly. A reading describes a render at one
  keypoint, so one taken at another input's keypoint is not used and the row
  is not measured. Only inputs whose readings stand under the options of the
  first input with readings count. The two scores are `NaN`, since they were
  read against an input point's stored bitmap.

Where one input observes a feature of an image in two points, which step 3
merges, the first of its rows counts.

Errors are a `MergePointsAndTracksError`, raised as `ValueError` by the
binding. `ReconstructionIndexOutOfRange`, `ImageIndexOutOfRange` and
`PointIndexOutOfRange` name an entry of `image_mapping` or
`correspondence_groups` that refers to a reconstruction, image or point that
does not exist. `MissingKeypoints` and `FeatureIndexCount` name an input
without an inline keypoint or a feature index for each observation.
Because the merge keys observations on `(image, feature_index)`
identity, `embedded_patches` inputs are **rejected** with `EmbeddedPatches` —
they have no feature indexes, and substituting a placeholder would collapse
distinct observations within an image. `sfm merge` refuses such an input
before it starts
([merge-command.md](../../cli/reconstruction/merge-command.md#inputs)), so
the binding's rejection guards other callers.

`merge/reconstructions.py` stores the rows as homogeneous positions, and
its pose refinement ([merge/pose_refinement.py](../../../src/sfmtool/merge/pose_refinement.py))
fits each image to the merged `keypoints_xy` and leaves the observations of a
point at infinity out of PnP, which takes Euclidean positions only.

## Merging distances (`merge_distance_annotations`)

`merge_distance_annotations(reconstructions, image_mapping)`, in
[point_correspondence/distance_annotations.rs](../../../crates/sfmtool-core/src/reconstruction/point_correspondence/distance_annotations.rs)
and bound as `sfmtool.analysis.merge_distance_annotations`, gives the
[distances](../../formats/sfmr-file-format.md#distances-annotationsdistance)
of a merge: the first input's rows, then the rows each later input adds, with
their image indexes mapped through the `image_mapping` that
`merge_points_and_tracks` takes. It reads no point and no pose.

A measurement is identified by the two pixels it joins, its `float32`
coordinates compared exactly, and the order of the two does not matter. Exact
equality is right because a measurement reaches a second file by being copied:
two people who measure the same two corners pick different pixels, and both of
their measurements are kept. A later input's row that joins the same pixels as
a kept row is

- a **repeat**, counted, when it states the same length or none. Lengths are
  compared in metres to one part in a million, more than the rounding of a
  `float32` in either unit and less than any tape resolves;
- a **repeat that gives its length** and unit to the earlier row, when that
  row states none;
- a **conflict**, listed with the row kept, when it states another length.
  The earlier input's row is kept, as the merge keeps the first input's pose
  for an image.

A row with an absent endpoint does not say which measurement it is, so it is
a repeat only of a row equal to it in every column. Rows are compared between
inputs, never within one, since an input may state two readings of one
distance. A row on an image that `image_mapping` leaves out is dropped and
counted, as an image subset drops it; `sfm merge` maps every image. An entry
of `image_mapping` out of range is the `MergePointsAndTracksError` that
`merge_points_and_tracks` gives for it.

`merge/reconstructions.py` prints the counts and the conflicts
([merge-command.md](../../cli/reconstruction/merge-command.md#distance-measurements)).

## Merging edges (`merge_edge_annotations`)

`merge_edge_annotations(reconstructions, image_mapping)`, in
[point_correspondence/edge_annotations.rs](../../../crates/sfmtool-core/src/reconstruction/point_correspondence/edge_annotations.rs)
and bound as `sfmtool.analysis.merge_edge_annotations`, gives the
[edges](../../formats/sfmr-file-format.md#edges-annotationsedge) of a merge:
the first input's edges, then the edges each later input adds, each vertex's
image index mapped through the `image_mapping` that `merge_points_and_tracks`
takes. It reads no point and no pose.

```rust
pub fn merge_edge_annotations(
    reconstructions: &[&SfmrReconstruction],
    image_mapping: &[Vec<(usize, u32)>],
) -> Result<MergedEdgeAnnotations, MergePointsAndTracksError>;

pub struct MergedEdgeAnnotations {
    pub edge: Option<EdgeAnnotationsData>, // None when no edge is kept
    pub repeated: usize,         // edges left out: an earlier input holds the same edge
    pub dropped_vertices: usize, // vertices in an image the mapping leaves out
    pub dropped_edges: usize,    // edges left with fewer than two vertices
}
```

A vertex keeps its pixel, its tangent and its side flags: they are stated in
its image's own pixel axes, and a merged image is the photograph it was in its
input. A vertex in an image that `image_mapping` leaves out is dropped, and an
edge left with fewer than two vertices is dropped whole, the rule of an image
subset
([stored-annotations.md](stored-annotations.md#what-each-operation-does-to-the-edges));
`sfm merge` maps every image. `dropped_vertices` counts the vertices in
unmapped images only, not the mapped vertices of an edge dropped whole. The
report of an image subset counts both, since it compares
`edge_vertex_count` before and after, so the two counts differ for an edge
dropped whole that had a vertex in a kept image.

Two edges are the same edge when they have the same vertices in the same
order: each vertex in the same merged image, with the same pixel and tangent,
their `float32` values compared exactly, and the same side flags. The labels
are not compared. Exact equality is right for the reason it is for a
measurement: an edge reaches a second file by being copied, and two people
who draw one edge of the scene place its vertices at different pixels. A
later input's edge that an earlier input holds is a **repeat**: it is left
out and counted, and the earlier edge keeps its label. An edge is compared as
it is after its unmapped vertices are dropped. Every other edge is added. In
particular the merge does not join two edges that hold one polyline in
opposite orders, with other tangents or flags, or one with further vertices
in other images: it keeps both. Edges are compared between inputs, never
within one. An entry of `image_mapping` out of range is the
`MergePointsAndTracksError` that `merge_points_and_tracks` gives for it.

`merge/reconstructions.py` passes the merged distances and edges to the merged
reconstruction as one `annotations` dict and prints the counts
([merge-command.md](../../cli/reconstruction/merge-command.md#edges)).

## Consumers

| Consumer | Path |
|----------|------|
| `sfm merge` | `merge/reconstructions.py` → grouping + the `merge_points_and_tracks` binding → PnP pose refinement |
| `sfm compare` | `compare/_core.py` → pairwise finder (feature-index or coordinate-based; `--by-feature-index` refuses an `embedded_patches` input) |

See [`specs/cli/reconstruction/merge-command.md`](../../cli/reconstruction/merge-command.md)
for the CLI surface.

## Testing

Sibling `tests.rs` under `reconstruction/point_correspondence/` covers the
nested-map construction, first-occurrence semantics, the rule for merging
points at infinity (with a finite point, with each other, with cancelling
directions, and inside a correspondence group), the choice of a merged point's
normal and confidence, and of an observation's keypoint and readings, and the
`embedded_patches` rejection.
`point_correspondence/distance_annotations/tests.rs` covers the merge of the distance
measurements: the image mapping, repeats in either endpoint order and unit,
conflicts, an absent length and an absent endpoint.
`point_correspondence/edge_annotations/tests.rs` covers the merge of the edges:
the image mapping, a repeat, an edge that differs in one part of one vertex or
in the order of its vertices, edges of one input, a vertex in an unmapped
image and an edge left with too few, and columns that disagree in length.
`point_correspondence/by_coordinate/tests.rs` covers the keypoint-position
matcher: the threshold, mutual nearest keypoints, vote counting, the
one-to-one resolution and its tie orders, non-finite positions, and agreement
with an all-pairs reference on about 1,500 observations a side.
Python-side behavior (infinity filtering, coordinate voting through the
binding, `sfm merge` keeping points at infinity) is covered in `tests/` via
the merge and compare test modules and
`tests/test_point_correspondence_coordinate.py`.
