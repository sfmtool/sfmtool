# Findings: fix-1226-19-sift-content-checked

Findings made while making every reader that looks a feature up by its index
check that the `.sift` file is the one the reconstruction was built from, on
branch `fix-1226-19-sift-content-checked`, outside that change.

## Hygiene

**`sfm merge` and pycolmap's bundle adjustment need the `.sift` files for pixels the reconstruction holds inline**

- **Location:** `_refine_single_camera_pose` in
  [`merge/pose_refinement.py`](../src/sfmtool/merge/pose_refinement.py) and
  `_create_merged_reconstruction` in
  [`merge/reconstructions.py`](../src/sfmtool/merge/reconstructions.py);
  `_apply_pycolmap` in
  [`xform/_bundle_adjust.py`](../src/sfmtool/xform/_bundle_adjust.py), through
  `save_colmap_binary` in
  [`colmap/io.py`](../src/sfmtool/colmap/io.py).
- **Problem:** Both use only the positions of tracked features, which a current
  `.sfmr` holds in `keypoints_xy`. The merge reads them from the `.sift` files
  again, and passes no keypoints on to the merged reconstruction. The bundle
  adjustment writes COLMAP files that list every feature of each `.sift` file,
  reads them back and solves with the tracked ones. So after the images'
  features are extracted again, `sfm merge` and `sfm xform --bundle-adjust` on a
  camera pycolmap knows stop with an error that names the `.sift` file, though
  the input holds what they need, and with no `.sift` file at all the merge
  refines no pose.
- **Proposed fix:** Merge: carry each merged observation's keypoint from its
  source observation, matched as `_merged_readings` matches readings, refine
  the poses from those, and write them as the merged `keypoints_xy`; read the
  `.sift` files only for an input without the column. The inputs must still
  record the same files, since features are matched by index. Bundle adjustment:
  give `save_colmap_binary` a form that writes only the tracked keypoints,
  renumbered, for the round trip.
- **Effort:** Medium.
- **Risk:** Medium: it changes what the merge reads and what its refinement does
  without `.sift` files, and the feature indexes of the round trip must be
  mapped back.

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
