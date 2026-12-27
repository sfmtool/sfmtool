# Findings: fix-1226-19-sift-content-checked

A finding made while making every reader that looks a feature up by its index
check that the `.sift` file is the one the reconstruction was built from, on
branch `fix-1226-19-sift-content-checked`, outside that change.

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
