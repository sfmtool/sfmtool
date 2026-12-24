# Findings: fix-1220-49-equirectangular-full-sphere

Findings made while making `EQUIRECTANGULAR` COLMAP's model of that name, the
full panorama of a camera's image size, on branch
`fix-1220-49-equirectangular-full-sphere`, and outside that change.

## Hygiene

**The bundle adjustment sets aside an observation whose keypoint and projection are on two sides of a panorama's seam** (low priority)
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust.rs`, the four places that subtract the keypoint from `ray_to_pixel`: `residual_norms_depths`, `kept_residuals`, the cost and the normal equations.
- Problem: the left and right edges of an `EQUIRECTANGULAR` image are the same direction, but the residual there is a plain difference, so a keypoint 0.02 px inside one edge and a projection 0.02 px inside the other are a whole image width apart, and the trim removes the observation. Every other reprojection residual uses `CameraIntrinsics::pixel_offset`, which takes `x` the shorter way round. On an eight-image panorama solve of 22161 observations, turning each image so that one good observation (under 0.05 px of error) was astride the seam lowered the count the adjustment solved over from 18953 to 18946; the poses still converged. SIFT keypoints keep a border of about 5 px from the image edge, so a panorama solved from SIFT features rarely has one.
- Proposed fix: use `pixel_offset` in the four places, with a test like `residuals_wrap_across_a_panorama_s_seam` in `geometry/reprojection.rs`. The analytic projection the adjustment uses on the other models is unaffected.
- Effort: small.
- Risk: low.

**Four kernels that compare keypoints by image distance, with no camera, do not compare them across a panorama's seam** (low priority)
- Location: `crates/sfmtool-core/src/analysis/observation_adjacency.rs` (the pair search and `vet_pair`), `crates/sfmtool-core/src/spatial/keypoint_reach.rs` (read by `covered_by_finer`), `crates/sfmtool-core/src/reconstruction/point_correspondence/by_coordinate.rs` (`ImageKeypoints::nearest`), and `crates/sfmtool-core/src/features/cluster_match/covisibility.rs` (the mean displacement between two images).
- Problem: each takes keypoint positions and no camera, so on an `EQUIRECTANGULAR` image two keypoints just inside the two edges are a whole width apart. The first three miss the pair: two points that are neighbours are not joined, an observation that a finer one across the seam covers is kept, and two reconstructions' keypoints that a sub-pixel move put on two sides of the seam are not matched. The fourth counts such a match as a displacement of nearly the width. The first three answers are incomplete; the fourth is too large.
- Proposed fix: give each an optional period per image, from `CameraIntrinsics`, and wrap the search and the difference there.
- Effort: medium, since three of them are also Python bindings.
- Risk: low.

**The depth statistics of a panorama count only the points ahead of its image plane** (low priority)
- Location: `crates/sfmtool-sfmr-format/src/depth_stats.rs`, and `specs/formats/sfmr-file-format.md` § "Per-image depth statistics and histogram", which defines depth as `−z`.
- Problem: on an `EQUIRECTANGULAR` image, and past 90 degrees on a fisheye, a point the image observes can have `z ≥ 0`, and it is left out of that image's depth statistics and histogram. The file does as the format says; what is wrong for these cameras is the definition.
- Proposed fix: decide whether the statistics of a camera that sees behind its image plane are of the distance instead, which changes the format's version.
- Effort: small, plus the format version.
- Risk: medium, since a file's derived values change.

**A track built at a fisheye pixel, and an epipolar curve in a fisheye image, stop at 90 degrees off the camera's axis** (low priority)
- Location: `crates/sfmtool-core/src/bench/track_at_pixel/neighbourhood.rs`, `ViewCamera::project` and `ViewCamera::depth`; `crates/sfmtool-core/src/camera/epipolar.rs`, `plot_epipolar_curve`.
- Problem: `ViewCamera` works in depth along the axis, `−z`, and refuses to project a point with none, for every model but a panorama. Neighbours and other views past 90 degrees off a fisheye's axis are therefore left out. The epipolar curve has the same test, as its spec says. The answers are incomplete, not wrong.
- Proposed fix: use the distance from the centre there, as it does for a panorama. That changes the track-at-pixel results of every fisheye, so it needs the harness's comparison.
- Effort: small, plus the comparison.
- Risk: medium.

**`render-patches` does not draw a square more than 90 degrees off a fisheye's axis** (low priority)
- Location: `src/sfmtool/visualization/_patch_renderer.py`, `_render_image`, the test `depth > 0`.
- Problem: `kerry_park`'s fisheyes see past 90 degrees, and 236 of its ground truth's 3602 observations are there, whose squares are left out. Dropping the test alone makes the picture worse: a lens model also gives a pixel to a corner far past the image circle, so squares the lens never saw are drawn, some over a quarter of the image.
- Proposed fix: draw a square past 90 degrees only where the image observes its point, or within the largest angle the image's observations reach.

**`inspect --strips` reads a point at infinity's image radius and feature size as if it were at one unit** (low priority)
- Location: `src/sfmtool/strips/_solve.py`, `image_radius` and `world_feature_size`.
- Problem: both subtract the camera centre from the stored position, which for a point at infinity is a direction, so the radius is that of another point and the size is of no meaning. `reproj_error` beside them handles `w = 0`. It is so for every camera model.
- Proposed fix: project the rotated direction in `image_radius`, and return nothing, or an angle, for the feature size.
- Effort: small.
- Risk: low.

**The far-field sweep does not read a window that crosses a panorama's seam** (low priority)
- Location: `crates/sfmtool-core/src/bench/nearby/grey.rs`, `read_grey`.
- Problem: a sample past the left or right edge has no value, so a pixel within the window's radius of the seam gets no far-field reading. The answer is missing, not wrong.
- Proposed fix: wrap the samples' `x` for a panorama.
- Effort: small.
- Risk: low.
