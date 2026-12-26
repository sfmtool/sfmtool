# Findings: fix-1220-63-merge-normals

Findings made while giving each point of a merge the normal of a point it is
made from, on the branch `fix-1220-63-merge-normals`, outside that change.

## Hygiene

**`sfm merge` replaces the keypoints of observations that only a later input holds with the `.sift` detections**

- **Location:** `_create_merged_reconstruction` in
  [`src/sfmtool/merge/reconstructions.py`](../src/sfmtool/merge/reconstructions.py)
  and `carry_sift_keypoints` in
  [`crates/sfmtool-py/src/reconstruction/clone.rs`](../crates/sfmtool-py/src/reconstruction/clone.rs).
- **Problem:** The merge passes `clone_with_changes` no `keypoints_xy`, so an
  observation the first input holds keeps that input's keypoint and every
  other observation gets the `.sift` file's detection. Where another input's
  keypoints were moved from the detections, those positions are lost without a
  message. Confirmed on two overlapping subsets of the `seoul_bull_workspace`
  reconstruction: with every keypoint of the second moved by 0.25 px, each of
  the 1384 observations only it holds is back at its detection in the merge.
  The pose refinement (`refine_camera_poses`) reads the `.sift` positions for
  every image, so it does not use the inputs' keypoints either.
- **Proposed fix:** Take each merged observation's keypoint from the first
  input that holds the observation, as `_merged_readings` does for the
  readings, and decide whether the pose refinement should read the same
  positions.
- **Effort:** Small to medium.
- **Risk:** Low to medium: it changes the refined poses if they read them.

**`sfm merge` drops the distance measurements of every input but the first without a message**

- **Location:** `_create_merged_reconstruction` in
  [`src/sfmtool/merge/reconstructions.py`](../src/sfmtool/merge/reconstructions.py).
- **Problem:** The merge passes no `measurements`, so the result holds those
  of the first input, whose images keep their indexes in the merge, and none
  of another input's. Confirmed with one measurement in the second input
  alone: the merge has none. Neither the command's output nor
  [`merge-command.md`](../specs/cli/reconstruction/merge-command.md) says so.
- **Proposed fix:** Add the other inputs' measurements with their image
  indexes mapped to the merged images, leaving out a repeated one, or print a
  note as the merge does for the colour model, and say which in the spec.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-26): **Done** — `merge_measurements` in the Rust core merges every input's
> measurements, and the command prints what it leaves out, branch
> `fix-1226-01-merge-measurements-keypoints`._
