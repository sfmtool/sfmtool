# Findings: fix-1220-49-equirectangular-full-sphere

Findings made while making `EQUIRECTANGULAR` COLMAP's model of that name, the
full panorama of a camera's image size, on branch
`fix-1220-49-equirectangular-full-sphere`, and outside that change.

## Hygiene

**The bundle adjustment sets aside an observation whose keypoint and projection are on two sides of a panorama's seam** (low priority)
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust.rs`, the four places that subtract the keypoint from `ray_to_pixel`: `residual_norms_depths`, `kept_residuals`, the cost and the normal equations.
- Problem: the left and right edges of an `EQUIRECTANGULAR` image are the same direction, but the residual there is a plain difference, so a keypoint 0.02 px inside one edge and a projection 0.02 px inside the other are a whole image width apart, and the trim removes the observation. Every other residual uses `CameraIntrinsics::pixel_offset`, which takes `x` the shorter way round. On an eight-image panorama solve of 22161 observations, turning each image so that one good observation (under 0.05 px of error) was astride the seam lowered the count the adjustment solved over from 18953 to 18946; the poses still converged. SIFT keypoints keep a border of about 5 px from the image edge, so a panorama solved from SIFT features rarely has one.
- Proposed fix: use `pixel_offset` in the four places, with a test like `residuals_wrap_across_a_panorama_s_seam` in `geometry/reprojection.rs`. The analytic projection the adjustment uses on the other models is unaffected.
- Effort: small.
- Risk: low.

**A search for what is near a pixel of a panorama does not look across its seam** (low priority)
- Location: `crates/sfmtool-core/src/bench/track_at_pixel/neighbourhood.rs`, `ObservationIndex` and `MatchesClusters::near`, whose point clouds are searched by plain image distance.
- Problem: on an `EQUIRECTANGULAR` image, observations and clusters just inside the other edge are near the pixel in direction but are not found, so a track built at a pixel beside an edge starts from fewer neighbours. The answer is incomplete, not wrong.
- Proposed fix: where `x_period()` is `Some` and the radius reaches an edge, search again at the pixel moved by the period and merge the two.
- Effort: small.
- Risk: low.
