# `sfm merge` Command

## Overview

Merges multiple aligned `.sfmr` reconstructions into a single unified reconstruction. Input
reconstructions should be pre-aligned to a common coordinate frame (e.g., via `sfm align`).

## Command Syntax

```bash
sfm merge <RECONSTRUCTION1.sfmr> <RECONSTRUCTION2.sfmr> [MORE...] --output <OUTPUT.sfmr> [OPTIONS...]
```

## Inputs

The merge matches and combines observations by feature index, so it takes only
reconstructions that carry feature indexes into one set of `.sift` files. The
keypoints are the ones the inputs store, not read from those files. It checks
every input once they are loaded and before it prints or runs any step of the
merge, and stops with an error naming the inputs, writing nothing, when:

- there are fewer than two inputs;
- an input is an `embedded_patches` reconstruction, which stores each
  observation's keypoint in the file and has no feature indexes. Every input
  must be `sift_files`. No command turns an `embedded_patches` reconstruction
  back into a `sift_files` one, so the error says to merge the `sift_files`
  reconstructions it was made from, if there are any, and convert the result
  with `sfm xform --to-embedded-patches`;
- the inputs record different feature folders (`feature_prefix_dir` in their
  workspace metadata), such as one solved before `sfm ws init --force` and
  one after; the error names each input's folder. The merged reconstruction
  records the first input's folder;
- an input carries no keypoints, as a version 16 file written without them
  does when its `.sift` files could not supply them as it was loaded;
- two cameras that took the same image vary different parameters per image
  (their `per_image_adjustments`, see
  [sfmr-file-format.md](../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional))
  or have different `rolling_shutter_scanlines` settings, since step 1 below
  makes them one camera; the error names the image and both cameras;
- some inputs have rig frames and others do not, or an input's rig frames do
  not fit the reference's rigs. The reference is the first input with rigs:
  the merged reconstruction keeps its rigs, sensors and sensor cameras, and
  each image keeps its frame's rig index and its sensor index. So every rig an
  input's images use must exist in the reference with the same sensor count
  and sensor offset, and each image's camera must merge (step 1) into the
  same camera as the reference's camera for its sensor. Which sensor is a
  rig's reference sensor may differ: an image's sensor index counts over all
  sensors whatever the reference sensor, which only sets how the sensor poses
  are expressed, and the merge takes those from the reference while each
  image keeps its own pose. An input
  may define fewer rigs than the reference, or rigs no image of it uses: a
  solve of rig frames and single images, which adds a single-sensor rig for
  the single images after the `.camrig` rig, merges with a solve of the rig
  frames alone. The cameras of step 1 are merged with the checks, before any
  step prints;
- the first input's workspace is version 1 (the error naming sfmtool 0.4.1),
  since saving the merged file reads the
  [image readings](../../formats/sfmr-file-format.md#image-readings) that the
  inputs do not supply from the `.sift` files there;
- two inputs record different
  [content hashes](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only)
  for the `.sift` file of an image both have, so their feature indexes do not
  refer to the same features. The error names the inputs and the image.

Points at infinity are accepted (step 5 says how they merge). The checks live
in `_check_inputs` in
[merge/reconstructions.py](../../../src/sfmtool/merge/reconstructions.py),
which `merge_reconstructions` runs first; called from Python, it raises
`ValueError` (`Version1WorkspaceError` for the workspace) with the same
message, naming each input by number and, when `input_names` is given, by
name.

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--output / -o` | path | required | Output `.sfmr` file path |
| `--merge-percentile` | float | 95.0 | Percentile of correspondence distances for merge threshold |

## Merge Process

1. **Deduplicate cameras** — Merge camera intrinsics across reconstructions:
   two cameras that took the same image become one, which keeps the first
   input's intrinsics. The input checks above have made sure such cameras
   vary the same parameters per image and have the same
   `rolling_shutter_scanlines` setting, since the merged camera's
   rolling-shutter rates are read on it. The merged camera varies what they
   vary and has their setting.
2. **Merge images** — Combine image sets, handling duplicates. An image in
   several inputs takes its pose and its intrinsic adjustment from the first:
   its focal scale, its principal-point offset, its radial correction and its
   rolling-shutter rates.
3. **Find correspondences** — Match 3D points across reconstructions via shared feature
   observations, then group the matched pairs transitively: each group is a
   connected component of the graph whose edges are the pairs.
4. **Filter by percentile** — Reject point correspondences with distances above the
   percentile-based threshold.
5. **Merge points and tracks** — Average corresponding point positions, combine observation
   lists. Points at infinity are kept: a merged point is finite when any
   point merged into it is finite, and at infinity otherwise. A merged point
   takes the normal, and its confidence, of one of the points merged into it
   ([point-correspondence.md](../../core/reconstruction/point-correspondence.md#merging-points-and-tracks-merge_points_and_tracks)
   gives both rules). A merged observation is an image and a feature, and its
   keypoint is the one stored by the first input that holds it, whether that
   input left it at the `.sift` file's detection or moved it.
6. **Refine poses** — Run PnP+RANSAC on a pool of threads, one per CPU, to refine
   camera poses in the merged reconstruction, each image through its own intrinsics: its merged camera with
   its adjustment applied. The keypoints are the merged ones of step 5, which
   the merged file stores and step 8 scores the points against, so the poses
   are fitted to the observations the file holds. Points at infinity are left
   out of PnP, which takes Euclidean positions only. pycolmap has no model for an `SFMTOOL_PINHOLE`
   camera, the only one whose images carry a radial correction or rates, so
   such an image's refinement fails and it keeps its pose, as any image whose
   refinement fails does.
7. **Combine tracks** — Build the final unified track data. Where an input
   carries [observation readings](../../formats/sfmr-file-format.md#observation-readings-optional),
   each merged observation takes the row of the first input that holds it at
   its merged keypoint, among the inputs whose readings stand under the
   options of the first input that has readings. The merge renders nothing,
   and a reading describes a render at one keypoint, so an observation that no
   such input holds at that keypoint is not measured. The row has
   its two scores cleared to `NaN`, since they were read against an input
   point's stored bitmap and the merged file stores none of those bitmaps.
8. **Score the points** — Each point's RMS reprojection error is computed
   over its merged track at the refined poses (`recompute_point_errors`),
   replacing the average of the merged points' stored errors that step 5
   carries.

The merged file has normals when any input has them, and the
`normal_confidence` column when any input has that. A finite point left without
a normal gets its mean viewing direction when the file is saved, as in any
[save](../../formats/sfmr-file-format.md#points3dnormals_xyzn3float32zst-optional),
and its confidence, where the column is present, is `0`.

The merged file has none of these optional columns, whatever the inputs hold,
since an input's columns are for that input's points and tracks:

- the patch frames, and with them the patch bitmaps, the reference
  observations, the patches' parents and the patch surface: a merged point is at
  the mean position of its points, and the merge renders nothing;
- the point constraints: every merged point is free;
- `observation_confidence`, which scores an observation against its point's
  stored bitmap.

The merged file keeps the
[colour model](../../formats/sfmr-file-format.md#11-colour-model-version-19)
of the first input only, and does not combine it with another input's:

- a camera of the first input that the merge leaves with its own images
  keeps its vignetting curve, at whatever index it has in the merged file,
  and its images keep their colour records;
- a camera the merge fuses from two cameras of the first input has no
  curve, since no one curve was fitted with all of its images, and its
  images are not calibrated;
- every image another input brings is not calibrated, whatever record it
  had there;
- the first input's calibration record stays while one of its images is
  still calibrated;
- no merged point has a
  [view-direction term](../../formats/sfmr-file-format.md#the-view-direction-term),
  whatever terms the inputs' points have.

When an input other than the first holds a calibrated image or a camera's
curve, the command prints, in its last step:

```
  Colour model: kept from the first reconstruction only. The images the other reconstructions bring are not calibrated, whatever colour records they had.
```

It prints nothing about the colour model otherwise
([core/reconstruction/colour-model.md § The operations](../../core/reconstruction/colour-model.md#the-operations)).

### Distance measurements

The merged file holds the
[distances](../../formats/sfmr-file-format.md#distances-annotationsdistance)
of every input
([`merge_distance_annotations`](../../core/reconstruction/point-correspondence.md#merging-distances-merge_distance_annotations)):
the first input's rows in order, then the rows each later input adds, their
images those of the merged file. The merge keeps every image of every input,
so no measurement loses its image. A row of a later input is compared with
the rows kept from the earlier ones, where two rows are the same measurement
when they join the same two pixels of the same images, in either order:

- a measurement no earlier input holds is added;
- one an earlier input holds with the same length, in whatever unit, is left
  out, as is one that states no length; the earlier row keeps its label;
- where the earlier row states no length and the later one does, the earlier
  row takes the later one's length and unit;
- where the two state different lengths, the earlier row is kept;
- a row with an absent endpoint is left out only when an earlier input holds
  an equal row.

Rows of one input are never compared with each other, so an input that states
two lengths between the same two pixels keeps both, also where the first of
them gave its length to an earlier row.

When the merged file has a measurement, the command prints, in its last step,
how many it holds and what it left out, naming each measurement left out for
stating another length:

```
  Distance measurements: 3 (2 from the first reconstruction, 1 from the others)
    Left out 1 that an earlier reconstruction also holds
    Left out 1 for which an earlier reconstruction states another length between the same two pixels:
      "shelf" is 43 cm in input 2 (b.sfmr); kept "shelf", 0.42 m, of input 1 (a.sfmr)
```

A measurement's endpoint is a place on a patch, and the merged file has no
patch frames, so a length is not compared with the reconstruction's scale
until patches are made for the merged file.

### Edges

The merged file holds the
[edges](../../formats/sfmr-file-format.md#edges-annotationsedge) of every
input
([`merge_edge_annotations`](../../core/reconstruction/point-correspondence.md#merging-edges-merge_edge_annotations)):
the first input's edges in order, then the edges each later input adds. Each
vertex takes the index its image has in the merged file and keeps its pixel,
its tangent and its side flags, which are stated in that image's own pixel
axes. The merge keeps every image of every input, so no vertex loses its
image.

An edge of a later input is left out when an earlier input holds the same
edge: the same vertices in the same order, each in the same image with the
same pixel, tangent and side flags. The labels are not compared, and the
earlier edge keeps its label. Every other edge is added. So two inputs that
hold one polyline with its vertices in the opposite order, with other
tangents or flags, or one with further vertices, both keep their edge in the
merged file. Edges of one input are never compared with each other.

When an input stores an edge, the command prints, in its last step, how many
the merged file holds, of how many the inputs store together, and how many it
left out:

```
  Edges: 3, of the 4 the inputs store
    Left out 1 that an earlier reconstruction also holds
```

`merge_edge_annotations` drops a vertex whose image its image mapping leaves out,
and an edge left with fewer than two vertices, as an image subset does. The
command's mapping names every image, so it drops none; if the counts it gets
back are not zero, it prints them on a further line:

```
    Dropped 1 vertex in an image the merged reconstruction does not hold, and 0 edges left with fewer than two vertices
```

It prints nothing about edges when no input stores one.

### World-space unit

The inputs are aligned to one frame and the merge scales nothing, so the
merged file declares the first input's `world_space_unit`, or none when the
first input declares none. An input that declares no unit is taken to be in
the first's, and nothing is printed for it. An input that declares another
unit than the first is not refused, since the unit it declares may be from
before it was aligned; the command prints, in its last step, a line naming
each such input:

```
  World-space unit: m, as in the first reconstruction, but input 2 (b.sfmr) declares mm. The merge scales nothing, so check that the reconstructions are aligned and which unit is right.
```

A measurement's length is a physical one in the measurement's own unit, so it
is copied as stated whatever units the inputs declare.

## Usage Examples

```bash
# Merge two aligned reconstructions
sfm merge aligned/part_a.sfmr aligned/part_b.sfmr -o merged.sfmr

# Stricter correspondence threshold
sfm merge aligned/a.sfmr aligned/b.sfmr aligned/c.sfmr -o merged.sfmr --merge-percentile 80
```
