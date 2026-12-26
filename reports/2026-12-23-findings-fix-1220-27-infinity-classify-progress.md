# Findings: fix-1220-27-infinity-classify-progress

Findings made while giving the infinity classification, the point-or-bearing
scores and the rescoring of points a `Progress`, on the branch
`fix-1220-27-infinity-classify-progress`, outside that change.

## Hygiene

**`recompute_depth_statistics` takes no `Progress`**

- **Location:** `SfmrReconstruction::recompute_depth_statistics` in
  [`crates/sfmtool-core/src/reconstruction/data/recompute.rs`](../crates/sfmtool-core/src/reconstruction/data/recompute.rs),
  called by `filter_observations_by_mask` in
  [`crates/sfmtool-core/src/reconstruction/point_subset.rs`](../crates/sfmtool-core/src/reconstruction/point_subset.rs),
  by the repeat-observation drop in
  [`crates/sfmtool-core/src/reconstruction/repeat_observations.rs`](../crates/sfmtool-core/src/reconstruction/repeat_observations.rs)
  and by the binding `SfmrReconstruction.from_data` in
  [`crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs`](../crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs).
- **Problem:** It loops over every observation and can neither report nor be
  cancelled. In `filter_observations_by_mask` it is the
  `Compute depth statistics` phase, which reports no count and reads the
  cancel flag only before it starts. On 49,720 points with 937,280
  observations (the `dino_dog_toy` ground truth repeated 40 times, with inline
  keypoints) that phase took 0.39 s of the call's 0.47 s, so a cancel during it
  waits up to that long, and the time grows with the observations: at the same
  rate it passes a second at about 2.4 million. Breaks
  [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- **Proposed fix:** Take a `&Progress`, count the `images` or `points` handled,
  check for cancellation between blocks of them, and pass it the phase in
  `filter_observations_by_mask`.
- **Effort:** Small to medium (the derivation is in `sfmtool-sfmr-format`,
  which does not depend on `sfmtool-progress`).
- **Risk:** Low.

> _Status (2026-12-25): **Done** — `recompute_depth_statistics` and the format crate's `compute_depth_statistics` under it take a `&Progress`, count the `images` whose statistics are done, read the cancel flag between blocks of 65,536 observations, and leave the reconstruction unchanged when cancelled. `filter_observations_by_mask` and `drop_repeat_observations` pass them a phase `Compute depth statistics`, and the bindings `from_data` and `drop_repeat_observations` take `progress`. The pass no longer searches an image's points once per observation, which made its time grow with the square of the observations per image, branch `fix-1220-57-depth-stats-progress`._

**The pycolmap bundle adjustment step classifies points without a `Progress`**

- **Location:** the `refined.classify_points_at_infinity()` call in
  [`src/sfmtool/xform/_bundle_adjust.py`](../src/sfmtool/xform/_bundle_adjust.py).
- **Problem:** The other callers of `classify_points_at_infinity` pass a
  `Progress` and print a count line every 5 s while it runs. This one passes
  none, so on a large reconstruction the step prints nothing while it
  classifies.
- **Proposed fix:** Run the call inside `_poll_counts(print)` from
  [`src/sfmtool/_progress.py`](../src/sfmtool/_progress.py) and pass its
  `progress`, as
  [`src/sfmtool/xform/_find_points_at_infinity.py`](../src/sfmtool/xform/_find_points_at_infinity.py)
  does.
- **Effort:** Small.
- **Risk:** Low.
