# Per-point reprojection errors

Every 3D point of a reconstruction carries one number that says how well it
agrees with the photographs: its reprojection error, the root mean square of
the pixel distances between where each of its observations was detected and
where the point projects into that image through the image's camera and pose.
This spec is about how the library computes that number and which operation
computes it for which points. A reconstruction keeps the number true by
scoring a point again whenever something it depends on changes, and keeping it
otherwise, so a reader of a saved file can judge any point by it. What the
stored column means, byte for byte, is the `.sfmr` format's
([sfmr-file-format.md § `points3d/reprojection_errors`](../../formats/sfmr-file-format.md#points3dreprojection_errorsnfloat32zst));
this spec says how the library meets that definition.

## Rust API

The functions are methods of `SfmrReconstruction` in
[recompute.rs](../../../crates/sfmtool-core/src/reconstruction/data/recompute.rs),
and each point's value is `Point3D::rms_reprojection_error`.

```rust
impl SfmrReconstruction {
    /// Score every point again.
    pub fn recompute_point_errors(&mut self) -> Result<(), ReconstructionError>;

    /// Score every point at infinity again; finite points keep their values.
    pub fn recompute_infinity_point_errors(&mut self) -> Result<(), ReconstructionError>;

    /// One `(id, error_px)` pair per observation in one image, `f32::NAN`
    /// where the camera cannot image the point or the observation's keypoint
    /// cannot be found.
    pub fn compute_observation_reprojection_errors(
        &self,
        image_index: usize,
    ) -> Result<Vec<(u32, f32)>, ReconstructionError>;
}
```

The error is `ReconstructionError::SiftRead`, naming the file, when a `.sift`
file the call needs cannot be read or is not
[the one the reconstruction was built from](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only).
A call that fails part way may have
changed some points' values. `compute_observation_reprojection_errors` returns
`ReconstructionError::ImageIndexOutOfRange` for an index past the images.

The edits that change some points and know which do not score every point;
they call one of two crate-private methods with a mask, one entry per point,
so an edit that touches a few points of a large reconstruction pays only for
their observations:

- `rescore_points_from_inline_keypoints(&mut self, points: &[bool]) -> bool`
  scores the marked points from the inline `keypoints_xy` column. It reads no
  `.sift` file: on a value without the column it changes nothing and returns
  `false`.
- `rescore_points(&mut self, points: &[bool], progress: &Progress<'_>) ->
  Result<(), ReconstructionError>`
  scores them from the inline column when the value has one, and otherwise
  from the `.sift` files of the images the marked points are seen in. It
  counts the `images` whose file it reads and then the marked `points` it
  scores, reads the cancel flag before each file and between blocks of 65,536
  observations, and writes the errors once all are computed, so a call that
  fails or is cancelled changes no point.

Both, and `recompute_point_errors` on a value with the inline column, compute
each point through `rms_reprojection_error_px`, which measures each
observation through `observation_reprojection_error`, the function the
`.sift` path of `compute_observation_reprojection_errors` measures with too,
so a point these methods score holds the statistic a full recompute stores
for it. On a value with the inline column the two are the same number; on the
`.sift` path a full recompute rounds each observation's error to `f32` before
squaring it, so they can differ in the last bits.

```rust
use sfmtool_core::{ReconstructionError, SfmrReconstruction};

fn worst_point_error(recon: &mut SfmrReconstruction) -> Result<f32, ReconstructionError> {
    recon.recompute_point_errors()?;
    Ok(recon
        .point_set
        .points
        .iter()
        .map(|p| p.rms_reprojection_error)
        .fold(0.0f32, f32::max))
}
```

## The statistic

A point's value is `sqrt(mean(e_k²))` over its observations `k`, where `e_k` is
the pixel distance from the observation's keypoint to the point's projection
into the observing image, through that image's intrinsics with its per-image
adjustment applied (`image_intrinsics(i)`). A finite point projects
`R·p + t`. A point at infinity (`w = 0`) projects its bearing through the
rotation and the intrinsics alone, so its error is defined like a finite
point's and the points-at-infinity test can calibrate its noise from it.

An observation the camera cannot image is left out. Whether the camera can
image a point is the camera model's decision, `CameraIntrinsics::ray_to_pixel`
returning `None`: behind a perspective camera, outside the invertible branch
of its distortion, outside the sphere a fisheye images. A fisheye observation
more than 90° off axis is therefore scored like any other. A point with no
observation left stores `0.0`. The squares are summed in `f64`, since a point
can have many observations, and the result is stored as `f32`, as the format
stores it.

## Where the keypoints come from

The inline `keypoints_xy` column holds one keypoint per observation. Every
`embedded_patches` reconstruction carries it, and so does a `sift_files` one
loaded or built from data whose `.sift` files can supply it. When the column
is there every path above reads it and no `.sift` file. Without it,
`recompute_point_errors`, `recompute_infinity_point_errors` and
`rescore_points` read each needed image's `.sift` positions, up to the
highest feature index any observation in that image names; a feature index
past the end of its file leaves that observation out.
`recompute_infinity_point_errors` reads only the images that observe a point
at infinity.

`recompute_point_errors` replaces whatever the points held. A COLMAP import
needs this: COLMAP stores the mean of the observation errors rather than their
RMS, and the standalone GLOMAP binary stores it in normalized image
coordinates rather than pixels.

## Which operation scores which points

A point's value holds for the keypoints, tracks, cameras and poses the
reconstruction holds, so an operation scores again every point for which it
changes any of those, and keeps the value of every other point.

**Every point.** `SfmrReconstruction.from_data` in Python runs
`recompute_point_errors`, so every `sfm solve` (incremental, global and rig),
`sfm from-colmap-bin`, `sfm densify` and `sfm undistort` stores the RMS. A
COLMAP import does not keep COLMAP's per-point error: `colmap_binary_to_rust_sfmr`
and `pycolmap_to_rust_sfmr` pass zeros and `from_data` scores every point.
Both then drop the repeat observations of each point and score the points that
lost one again over the observations they keep
([drop-repeat-observations.md](drop-repeat-observations.md)). These Python
paths also call `recompute_point_errors` themselves:

- `sfm xform --bundle-adjust` through pycolmap, after the solve;
- `sfm embed-patches` and `sfm xform --localize-keypoints`, on the keypoints
  they write, in `compact_to_embedded_patches`;
- `sfm xform --refine-keypoints`, once it moves the keypoints
  ([refine-keypoints-command.md](../../cli/reconstruction/xform/refine-keypoints-command.md));
- `sfm merge`, once the merged poses are refined, replacing the average of the
  merged points' stored errors that the point merge carries
  ([merge-command.md](../../cli/reconstruction/merge-command.md)).

**The points an edit touches.** Each edit below scores again the points it
names and keeps every other point's value. They differ in where they read the
keypoints when the value has no inline column.

- From the inline column alone, so a `sift_files` value without it keeps the
  values it had: `materialize_points_at_infinity`, for the bearings it places;
  Move Camera, for every track the moved image observes, moved or kept
  ([move-camera.md](move-camera.md)); Resect Image, for every point a target
  image observes; Retriangulate, for the points it moves
  ([triangulation-rules.md](triangulation-rules.md)); Add Image to Tracks, for
  the points that gain an observation
  ([add-image-to-tracks.md](add-image-to-tracks.md)); Drop Image Adjustments,
  for every point the camera's images observe
  ([drop-image-adjustments.md](drop-image-adjustments.md)); Prune Covered
  Observations ([prune-covered-observations.md](prune-covered-observations.md))
  and an image subset (`sfm xform`'s image filters, the `--range` options,
  Delete Image), for the points that lose an observation.
- From the inline column, or else the `.sift` files, refusing when neither can
  be read: `classify_points_at_infinity`, for the points it changes; Switch
  Camera Model, for the points its cameras see
  ([switch-camera-model.md](switch-camera-model.md)); a point subset, for the
  points that lose an observation ([point-subset.md](point-subset.md)); Drop
  Repeat Observations, for the points that lose one.
- From the `.sift` files, since only a `sift_files` value has features to
  search: `find_points_at_infinity`, for the bearings it adds.
- From the inline column, refusing a value without it: sfmtool's own bundle
  adjustment, for the points it solves ([bundle-adjust.md](bundle-adjust.md)).
- From the errors the bench's track stage measured: the bench's commit, for
  the point it commits, as the RMS of those errors at the observations the
  commit keeps, against the position it writes. Refit All Points and Refine
  All Normals commit each point they rewrite through it. The commit and both
  runs refuse a `sift_files` value, with or without the inline column.

**Nothing a point's value depends on changes, so every value is kept.** A
similarity transform of the whole reconstruction (`sfm xform`'s rotate, scale,
translate and alignment operations, `sfm align`) moves points and cameras
together. A point filter or a delete removes whole points with their tracks.
`to_embedded_patches` and `to_minimal` carry the keypoints as they are.

A new operation that changes keypoints, tracks, cameras, poses or positions
scores the points it changes through `rescore_points_from_inline_keypoints` or
`rescore_points`, or all of them through `recompute_point_errors`, and is added
to this list.

## Python bindings

`SfmrReconstruction.recompute_point_errors()` and
`SfmrReconstruction.recompute_infinity_point_errors()` change the
reconstruction in place and raise `OSError` when a `.sift` file cannot be
read. Each clears the cached `rms_reprojection_errors` array first, so the next
read gathers the new values and an array read before keeps the values it was
read with ([python-bindings.md](../../python-bindings.md)).
`SfmrReconstruction.from_data` runs `recompute_point_errors` on the value it
builds. A Python writer that changes keypoints, tracks, cameras, poses or
positions through `clone_with_changes` calls `recompute_point_errors` on the
result.

## Testing

The Rust tests are in
[data/tests.rs](../../../crates/sfmtool-core/src/reconstruction/data/tests.rs):
the stored value is the RMS of the per-observation errors, on the inline path
and on the `.sift` path; a point with nothing that projects stores `0.0`;
`recompute_infinity_point_errors` matches a full recompute on the points at
infinity; a `sift_files` value prefers its inline column to its `.sift` files;
scoring marked points gives each the value a full recompute gives it and
leaves the other points' values; a fisheye keeps observations past 90°; and
one observation's error is the gnomonic expression bit for bit for a pinhole
and rejects a distorted projection outside the invertible branch. Each edit's
own tests check the points it scores again.
