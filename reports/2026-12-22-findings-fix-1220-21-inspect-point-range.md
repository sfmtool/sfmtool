# Findings: fix-1220-21-inspect-point-range

Findings made while making `SfmrReconstruction::inspect_point` return an error
for a point index past the points, on the branch
`fix-1220-21-inspect-point-range`, outside that change.

## Hygiene

**A reconstruction can be built with camera indexes, observation counts or point indexes that name nothing, and its methods then panic**

- **Location:** `SfmrReconstruction::from_sfmr_data` in
  [`crates/sfmtool-core/src/reconstruction/data/conversion.rs`](../crates/sfmtool-core/src/reconstruction/data/conversion.rs),
  `PointSet::validate_observation_columns` in
  [`crates/sfmtool-core/src/reconstruction/data/point_set.rs`](../crates/sfmtool-core/src/reconstruction/data/point_set.rs),
  and the `observation_counts` keyword of `clone_with_changes` in
  [`crates/sfmtool-py/src/reconstruction/clone.rs`](../crates/sfmtool-py/src/reconstruction/clone.rs).
- **Problem:** `from_sfmr_data` returns `Ok` for a camera index past the
  cameras (its adjustment check skips such an image), for observation counts
  whose sum is not the observation count or that give a point another point's
  observations, and for a track row whose point index is past the points.
  Methods that index by them then panic, or read another point's
  observations as the point's own. From Python, on the seoul_bull ground truth, `SfmrReconstruction.from_data` with
  `camera_indexes[0] = 9`, or with 5 added to the last `observation_counts`
  entry, raises `PanicException` from the error recomputation it ends with.
  `clone_with_changes(observation_counts=...)` with the same counts returns a
  reconstruction, which `inspect_point` refuses with `ValueError`; which of
  its other methods panic was not surveyed. Breaks
  [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- **Proposed fix:** Have `validate_observation_columns`, which both paths
  already run, check that `observation_counts` has one entry per point and
  sums to the observation count and that every track row names the point whose
  run it is in, and have `from_sfmr_data` refuse a camera index past
  the cameras. `check_inspectable` in
  [`analysis/point_inspect.rs`](../crates/sfmtool-core/src/analysis/point_inspect.rs)
  then has less to check.
- **Effort:** Small to medium (check every caller of
  `validate_observation_columns` for a state it is run on before the counts
  are settled).
- **Risk:** Low.
