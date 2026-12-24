# Findings: view-direction-term-stored-format

Findings made while storing the points' view-direction terms in the `.sfmr`
file, on branch `view-direction-term-stored-format`, outside that change.

## Hygiene

**`sfm merge` keeps the first input's per-point columns by index, on merged points they do not belong to**
- Location: `src/sfmtool/merge/reconstructions.py` (`_create_merged_reconstruction`, and the docstring of `_merged_readings`); `crates/sfmtool-py/src/reconstruction/clone.rs` (`"positions"`, `check_patch_rows`, `apply_point_constraints`); `specs/cli/reconstruction/merge-command.md` § "Merge Process", step 7.
- Problem: the merge renumbers the points and builds its result with `clone_with_changes(positions=...)` on the first input, passing no other per-point column but the colours and errors. `source_point_indexes`, which it passes as all `-1`, is read only for the patch surface and the view-direction terms, so every other per-point column of the first input stays in its row. Measured on the 792-point `seoul_bull_workspace` reconstruction and image subsets of it, with the pose refinement replaced by a function that returns its input:
  - the normals: row `p` of the result has the normal of the first input's point `p`, while 789 to 791 of 792 rows hold another position where the counts are equal; with a first input of 375 points, the first 375 rows have its normals and the other 417 a zero normal. This needs no optional column, so it affects every merge of a reconstruction with normals.
  - `normal_confidence`: kept by index at an equal count. At another count the column keeps its old length, and saving the result fails with "normal_confidence len 375 != point_count 792".
  - the point constraints: kept by index at an equal count (dropped at another).
  - the patch frames (a `sift_files` reconstruction can hold them): kept by index at an equal count. At another count the merge stops at its last step with "the patch frames have 375 rows but the result has 792 points". The patch bitmaps and reference observations go with the frames (read in the code, not run).
  - The docstring of `_merged_readings` says that the merge "writes no patch frame", and the merge spec that the merged file stores none of the inputs' bitmaps. Neither is true at an equal count.
- Proposed fix: have the merge state every per-point column: `patches=None`, `normal_confidence=None`, the three constraint columns `None`, and either the normal of a source point or none. A merged point's normal could be taken from its source points in `merge_points_and_tracks`, which knows them. Test it at an equal and at another point count, saving the result. Consider making `clone_with_changes` move the normals, confidences, constraints and frames by `source_point_indexes` too, so that one argument covers them all.
- Effort: small to medium.
- Risk: low: the values dropped are wrong ones.
