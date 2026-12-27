# Findings: fix-1226-01-merge-measurements-keypoints

Findings made while making `sfm merge` keep every input's distance
measurements and keypoints, on the branch
`fix-1226-01-merge-measurements-keypoints`, outside that change.

## Spec

**A transform that scales a reconstruction keeps its `world_space_unit`, so an aligned file can declare the wrong unit**

- **Location:** `SfmrReconstruction::apply_se3_transform` in
  [`crates/sfmtool-core/src/reconstruction/edit.rs`](../crates/sfmtool-core/src/reconstruction/edit.rs),
  which clones the metadata whatever the scale, and its callers
  `sfm align`
  ([`src/sfmtool/align/multi.py`](../src/sfmtool/align/multi.py)) and
  `sfm xform --scale`, `--align-to` and `--align-to-input`, and the viewer's
  Bake Transform. The primitives table of
  [`xform-command.md`](../specs/cli/reconstruction/xform/xform-command.md)
  states that the unit passes through, and
  [`bake-transform.md`](../specs/gui/edits/bake-transform.md) lists what the
  unit should be after a scale as an open question.
- **Problem:** [`sfmr-file-format.md`](../specs/formats/sfmr-file-format.md#world-space-unit)
  says an operation that changes scale should clear `world_space_unit` unless
  the caller sets it. The transform keeps it. Confirmed on a subset of
  the Seoul Bull images scaled to millimetres and declaring `mm`, aligned by
  `sfm align` to a reference in `m`: the aligned file is scaled by 0.001 to
  metres and still declares `mm`. Every length read from it in its unit is
  then 1000 times too small. `sfm merge` prints a note when its inputs declare
  different units, which this makes common for inputs that are correctly
  aligned.
- **Proposed fix:** Clear the unit where the transform's scale is not 1. For
  an alignment, declare the reference's unit instead, which may be none, since
  the result is in the reference's frame. Correct the two specs with it.
- **Effort:** Small.
- **Risk:** Low: a file scaled by `--scale` alone then declares no unit.

## Hygiene

**Two runs of `sfm merge` on the same inputs write the points in different orders and slightly different poses**

- **Location:** `merge_points_and_tracks` in
  [`crates/sfmtool-core/src/reconstruction/point_correspondence.rs`](../crates/sfmtool-core/src/reconstruction/point_correspondence.rs),
  which numbers the merged points by iterating `point_groups`, a `HashMap`.
- **Problem:** The iteration order differs from run to run, so the merged
  points and tracks do too. The pose refinement's RANSAC samples the
  observations in that order, so the poses also differ. Confirmed by merging
  two overlapping subsets of the Seoul Bull images twice in one process: the
  same number of points, in another order, and camera translations up to
  1.7e-5 m apart.
- **Proposed fix:** Number the groups in the order of their first point, and
  each point's observations in a fixed order.
- **Effort:** Small.
- **Risk:** Low.

**`merge_points_and_tracks` panics on a Rust caller's reconstruction whose offsets or normal confidences do not match its points**

- **Location:** `merge_points_and_tracks` and `NormalSource::of_point` in
  [`crates/sfmtool-core/src/reconstruction/point_correspondence.rs`](../crates/sfmtool-core/src/reconstruction/point_correspondence.rs).
- **Problem:** The function checks each input's feature indexes and keypoints
  against its observations, but not `observation_offsets`,
  `observation_counts` or `normal_confidence`, which are public fields. Offsets
  that are too short, or that point past the tracks, panic where they are
  indexed or at the `expect` on `observations_for_point`, and a short
  `normal_confidence` panics where it is indexed.
  [`STANDARDS.md`](../specs/STANDARDS.md) says input to a library crate's
  public API never panics. Found by reading the code, not by running it.
  `clone_with_changes` checks the length of `normal_confidence`, so `sfm merge`
  is not known to reach this.
- **Proposed fix:** In the loop that checks each input, call
  `PointSet::validate_observation_offsets` and compare the lengths of
  `observation_counts` and `normal_confidence` with the point count, returning
  an error.
- **Effort:** Small.
- **Risk:** Low.
