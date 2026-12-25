# Findings: fix-1220-54-reconstruction-columns

Findings made while making a reconstruction refuse camera indexes, observation
counts and track point indexes that name nothing, on the branch
`fix-1220-54-reconstruction-columns`, outside that change.

## Hygiene

**A reconstruction's rig and frame indexes are not checked when it is built or saved**

- **Location:** `SfmrReconstruction::from_sfmr_data` in
  [`crates/sfmtool-core/src/reconstruction/data/conversion.rs`](../crates/sfmtool-core/src/reconstruction/data/conversion.rs),
  the `rig_frame_data` keyword of `clone_with_changes` in
  [`crates/sfmtool-py/src/reconstruction/clone.rs`](../crates/sfmtool-py/src/reconstruction/clone.rs),
  and the writer's validation in
  [`crates/sfmtool-sfmr-format/src/write.rs`](../crates/sfmtool-sfmr-format/src/write.rs).
- **Problem:** On kerry_park, `clone_with_changes(rig_frame_data=...)` accepts
  an `image_frame_indexes` entry of 999, and likewise an
  `image_sensor_indexes`, `rig_indexes` or `sensor_camera_indexes` entry that
  names nothing. `subset_by_image_indices` refuses the frame index
  and columns that are too short, and no other method tried panicked, but the
  value is only found to be wrong when an operation reads it.
- **Proposed fix:** Check the rig and frame columns where the value is built
  and in the writer. First settle which states are valid: the COLMAP binary
  import was read as able to give rigs with no frames and frame index 0 for
  every image, and a check must not refuse a model that loads today.
- **Effort:** Small to medium.
- **Risk:** Medium: a rule that is too strict refuses a valid model.

**`sfm merge` keeps the first input's normals on points they do not belong to**

- **Location:** `_create_merged_reconstruction` in
  [`src/sfmtool/merge/reconstructions.py`](../src/sfmtool/merge/reconstructions.py).
- **Problem:** The merge renumbers the points and passes `clone_with_changes`
  no `normals`, so where the inputs have normals, each merged point gets the
  normal the first input stores at the same index, and a point past the first
  input's count gets a zero one, which a save fills with the mean viewing
  direction. Confirmed by merging two image subsets of the seoul_bull ground
  truth, made into `sift_files` values: the median cosine between a merged point's normal and the true one is 0.15.
- **Proposed fix:** Give each merged point the normal of one of the input
  points it is made from, unchanged, since the inputs are already aligned to
  one frame. `normal_confidence`, which the merge drops, could then be carried
  with it.
- **Effort:** Small to medium.
- **Risk:** Low.

> _Status (2026-12-24): **Done** — `merge_points_and_tracks` copies each merged
> point's normal and its confidence from one of the points merged into it, and
> the merge drops the first input's patch frames, point constraints and
> observation confidences, branch `fix-1220-63-merge-normals`._
