# Findings: fix-1220-57-depth-stats-progress

Findings made while giving the depth statistics a `Progress`, on the branch
`fix-1220-57-depth-stats-progress`, outside that change.

## Hygiene

**`recompute_point_errors` takes no `Progress`**

- **Location:** `SfmrReconstruction::recompute_point_errors` and
  `recompute_infinity_point_errors` in
  [`crates/sfmtool-core/src/reconstruction/data/recompute.rs`](../crates/sfmtool-core/src/reconstruction/data/recompute.rs),
  their bindings and `from_data` in
  [`crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs`](../crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs),
  and `DemoScene::reconstruction` in
  [`crates/sfmtool-core/src/reconstruction/data/demo_scene/value.rs`](../crates/sfmtool-core/src/reconstruction/data/demo_scene/value.rs).
- **Problem:** Each scores every observation it covers, and without inline
  keypoints reads a `.sift` file per image, and can neither report nor be
  cancelled. As the last step of `from_data`, `recompute_point_errors` runs
  after the last read of the cancel flag. It was not timed itself; the filter's
  rescoring, which measures the same errors, took about 0.9 s on 5 million
  observations with inline keypoints. Breaks
  [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- **Proposed fix:** Take a `&Progress`, count the `images` read and the
  `points` scored as `rescore_points` does, and write the errors once all are
  computed; `from_data` passes the share of its range it already sets aside.
- **Effort:** Small to medium.
- **Risk:** Low.

**`select_rows` takes no `Progress`**

- **Location:** `SfmrReconstruction::select_rows` in
  [`crates/sfmtool-core/src/reconstruction/data/select_rows.rs`](../crates/sfmtool-core/src/reconstruction/data/select_rows.rs),
  called by
  `filter_observations_by_mask` in
  [`crates/sfmtool-core/src/reconstruction/point_subset.rs`](../crates/sfmtool-core/src/reconstruction/point_subset.rs)
  and by `drop_repeat_observations` in
  [`crates/sfmtool-core/src/reconstruction/repeat_observations.rs`](../crates/sfmtool-core/src/reconstruction/repeat_observations.rs),
  among others.
- **Problem:** It copies every per-point and per-observation column and can
  neither report nor be cancelled. As the filter's phase `Take out rows` it
  took 1.0 to 1.2 s on 266,002 points with 5,014,448 observations (the
  `dino_dog_toy` ground truth repeated 214 times, with inline keypoints), the
  longest stretch of the filter in which a cancel waits. Breaks
  [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- **Proposed fix:** Find which column takes the time first, since the copy may
  be made fast enough to need no `Progress`; otherwise read the cancel flag and
  move the fraction between columns.
- **Effort:** Small to medium.
- **Risk:** Low.

**A cancelled save is `SfmrError::Io`, not `SfmrError::Cancelled`**

- **Location:** `SfmrReconstruction::save` and `keypoints_for_save` in
  [`crates/sfmtool-core/src/reconstruction/data/conversion.rs`](../crates/sfmtool-core/src/reconstruction/data/conversion.rs),
  and `rewrite_sfmr` in
  [`crates/sfmtool-core/src/workspace/upgrade.rs`](../crates/sfmtool-core/src/workspace/upgrade.rs).
- **Problem:** `SfmrError` has a `Cancelled` variant, but a cancelled save
  returns `SfmrError::Io` of kind `Interrupted`, and `rewrite_sfmr` matches
  only that, so a `Cancelled` from a save would be reported as a failed write.
  No save returns one today, since the writer takes no `Progress`.
- **Proposed fix:** Return `SfmrError::Cancelled` from the three places in
  `conversion.rs`, match it in `rewrite_sfmr`, and update the doc comment of
  `save` and the two tests in `image_readings/tests.rs`.
- **Effort:** Small.
- **Risk:** Low.
