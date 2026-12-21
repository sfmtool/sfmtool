# Findings: fix-1220-12-reprojection-noise-progress

Findings made while giving the reprojection noise a `Progress`, on the branch
`fix-1220-12-reprojection-noise-progress`, outside that change.

## Hygiene

**`classify_points_at_infinity` and `point_or_bearing_scores` take no `Progress`**

- **Location:** `SfmrReconstruction::classify_points_at_infinity` in
  [`crates/sfmtool-core/src/analysis/infinity/convert.rs`](../crates/sfmtool-core/src/analysis/infinity/convert.rs)
  and `SfmrReconstruction::point_or_bearing_scores` in
  [`crates/sfmtool-core/src/analysis/point_or_bearing.rs`](../crates/sfmtool-core/src/analysis/point_or_bearing.rs),
  and their bindings in
  [`crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs`](../crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs).
- **Problem:** Each reads the pixels of every observation, from the `.sift`
  files where there is no inline column, and scores every point asked for
  (every point by default), but takes no `&Progress`. Where no `sigma_px` is
  given each measures the reprojection noise, which now takes a `Progress`,
  and passes it `&Progress::none()` because it has none of its own; their
  bindings take no `progress` argument. A loop over every point and the read
  of whole `.sift` files are above the threshold
  [STANDARDS.md § "Long-running functions take a Progress"](../specs/STANDARDS.md#long-running-functions-take-a-progress)
  names.
- **Proposed fix:** Take a `&Progress` in both, report the pixel read and the
  points scored, check for cancellation, pass it to
  `reprojection_noise_from_pixels`, and give the bindings `progress=None`
  through `progress::run`.
- **Effort:** Small to medium (the Python `xform` step and the analysis
  helper that call them pass one).
- **Risk:** Low.
