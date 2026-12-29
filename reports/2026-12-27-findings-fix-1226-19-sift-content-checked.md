# Findings: fix-1226-19-sift-content-checked

Findings made while making every reader that looks a feature up by its index
check that the `.sift` file is the one the reconstruction was built from, on
branch `fix-1226-19-sift-content-checked`, outside that change.

## Hygiene

**pycolmap's bundle adjustment needs the `.sift` files for pixels the reconstruction holds inline**

- **Location:** `_apply_pycolmap` in
  [`xform/_bundle_adjust.py`](../src/sfmtool/xform/_bundle_adjust.py), through
  `save_colmap_binary` in
  [`colmap/io.py`](../src/sfmtool/colmap/io.py).
- **Problem:** It uses only the positions of tracked features, which a current
  `.sfmr` holds in `keypoints_xy`. It writes COLMAP files that list every
  feature of each `.sift` file, reads them back and solves with the tracked
  ones. So after the images' features are extracted again,
  `sfm xform --bundle-adjust` on a camera pycolmap knows stops with an error
  that names the `.sift` file, though the input holds what it needs.
- **Proposed fix:** Give `save_colmap_binary` a form that writes only the
  tracked keypoints, renumbered, for the round trip.
- **Effort:** Medium.
- **Risk:** Medium: the feature indexes of the round trip must be mapped back.

**`SfmrReconstruction::sift_path_for_image` panics on an image index past the images**

- **Location:** `sift_path_for_image` in
  [`reconstruction/data.rs`](../crates/sfmtool-core/src/reconstruction/data.rs).
- **Problem:** It is public and indexes the image list with the caller's index,
  which "Caller input never panics" in
  [STANDARDS.md](../specs/STANDARDS.md) forbids. `checked_sift_path`,
  `check_sift_content` and `read_sift_positions` beside it return
  `ReconstructionError::ImageIndexOutOfRange`.
- **Proposed fix:** Return that error from it too, and pass it on in its
  callers.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-28): **Done** — confirmed with tests that panicked before
> the change. `sift_path_for_image` returns `ImageIndexOutOfRange`, and a caller
> that holds the image takes the path from the new `sift_path_for_image_name`,
> which has no index. `compute_observation_reprojection_errors` had the same
> defect and returns the same error, and `move_camera::pose_of` takes the image
> rather than its index. `image_intrinsics` has it too and is recorded in
> `2026-12-27-findings-fix-1226-22-sift-path-index.md`. Branch
> `fix-1226-22-sift-path-index`._

## GUI

**`get_point` reports pixel (0, 0) for an observation whose `.sift` file cannot be used, though the reconstruction holds its keypoint**

- **Location:** `observation_xy` in
  [`mcp/read.rs`](../crates/sfm-explorer/src/mcp/read.rs), called by `get_point`
  and, for Image Detail's `point` target, `point_observation_xy`; and
  `track_ray_instances` in
  [`scene_renderer/upload/track_rays.rs`](../crates/sfm-explorer/src/scene_renderer/upload/track_rays.rs).
- **Problem:** For a `sift_files` reconstruction both take an observation's
  pixel from the `.sift` cache, and ignore the inline `keypoints_xy` column,
  which a current file carries. When the `.sift` file is missing, unreadable or
  another extraction, `observation_xy` gives `(0, 0)`, so `get_point` returns
  `"xy": [0.0, 0.0]` with a `reproj_error` measured from that pixel and says
  nothing of the file, and the 3D view draws no ray for the observation. Read in
  the code, not run.
- **Proposed fix:** Take the inline keypoint first and the `.sift` feature only
  without it, as `sfmtool-core` does, and report `xy` and `reproj_error` as null
  when neither can be read.
- **Effort:** Small.
- **Risk:** Low: `xy` becomes nullable in the tool's reply.

> _Status (2026-12-27): **Done** — confirmed with tests that failed before the
> change. `get_point`, Image Detail's `point` target and the track rays read an
> observation's pixel through one function, `state::observation_xy`: the inline
> keypoint, then the `.sift` feature. Where neither can be read, `get_point`
> gives a null `xy` and `reproj_error` with an `xy_unavailable_reason`, and the
> `point` target is refused with that reason. Image Detail's feature overlay
> had the same defect and now draws the inline keypoints of an image whose
> `.sift` file gives nothing. Branch `fix-1226-21-observation-pixel-inline`._
