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
  Their callers then cannot report or stop the work either:
  `SfmrReconstruction::inspect_point`
  ([`analysis/point_inspect.rs:178`](../crates/sfmtool-core/src/analysis/point_inspect.rs)),
  which scores one point with no `sigma_px` and so measures the noise over
  the whole reconstruction, and the COLMAP import's reclassification
  ([`src/sfmtool/colmap/io.py:479`](../src/sfmtool/colmap/io.py)), which
  calls `classify_points_at_infinity()` on every imported reconstruction.
- **Proposed fix:** Take a `&Progress` in both, report the pixel read and the
  points scored, check for cancellation, pass it to `observation_pixels` and
  `reprojection_noise_from_pixels`, and give the bindings `progress=None`
  through `progress::run`.
- **Effort:** Small to medium (the Python `xform` step, the analysis helper,
  `inspect_point` and the COLMAP import that call them pass one).
- **Risk:** Low.

**`filter_observations_by_mask` cannot be cancelled while it reads `.sift` files**

- **Location:** `SfmrReconstruction::filter_observations_by_mask` in
  [`crates/sfmtool-core/src/reconstruction/point_subset.rs`](../crates/sfmtool-core/src/reconstruction/point_subset.rs)
  and `SfmrReconstruction::rescore_points` in
  [`crates/sfmtool-core/src/reconstruction/data/recompute.rs`](../crates/sfmtool-core/src/reconstruction/data/recompute.rs).
- **Problem:** `filter_observations_by_mask` takes a `&Progress`, but its
  `Score points again` phase calls `rescore_points`, which takes none. Where
  there is no inline column, `rescore_points` reads the `.sift` file of every
  image that sees a rescored point, through `observation_pixels` with
  `&Progress::none()`, so these reads report no count and a cancel waits for
  the last of them.
- **Proposed fix:** Take a `&Progress` in `rescore_points`, pass it to
  `observation_pixels`, pass it the `Score points again` phase, and check that
  a cancelled read reaches the caller as its own cancellation.
- **Effort:** Small (`rescore_points` is `pub(crate)` and has one caller).
- **Risk:** Low.

## Spec

**The bundle-adjustment spec's account of `median_noise_px` omits the `.sift` read count**

- **Location:** [`specs/core/geometry/bundle-adjustment.md`](../specs/core/geometry/bundle-adjustment.md)
  § on the median noise (the paragraph citing `reprojection_noise.rs`, near line 744).
- **Problem:** It says `median_noise_px` reports a `read pixels` phase and a
  `residuals` phase and reads the cancel flag before each and between blocks
  of observations. Since this branch the `read pixels` phase also counts the
  `images` whose `.sift` file is read and reads the cancel flag before each
  read, and the two phases take 0.8 and 0.2 of the range. The spec was out of
  bounds for this branch, which another branch was changing at the time.
- **Proposed fix:** Add the `images` count, the cancel before each `.sift`
  read and the two shares to that sentence.
- **Effort:** Small.
- **Risk:** None.
