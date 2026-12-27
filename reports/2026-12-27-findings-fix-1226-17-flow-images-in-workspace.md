# Findings: fix-1226-17-flow-images-in-workspace

Findings made while making `sfm flow` require its images to be inside one
workspace, on branch `fix-1226-17-flow-images-in-workspace`, outside that
change.

## Hygiene

**`sfm flow --reconstruction` fails on an `embedded_patches` reconstruction with an error about array dimensions**

- **Location:** `draw_flow_visualization` and `_get_shared_feature_pairs` in
  [`src/sfmtool/visualization/_flow_display.py`](../src/sfmtool/visualization/_flow_display.py).
- **Problem:** The comparison reads `track_feature_indexes`, which an
  `embedded_patches` reconstruction does not have. Confirmed on a copy of
  `seoul_bull_sculpture`, with its images' `.sift` files extracted and
  `seoul_bull_sculpture_ground_truth_v01.sfmr`: the command ends with `Error:
  all the input array dimensions except for the concatenation axis must match
  exactly, but along dimension 0, the array at index 0 has size 1277 and the
  array at index 1 has size 1`. Without the `.sift` files it says that one is
  not found, and extracting them leads to the first error. Neither names the
  cause, and
  [flow-command.md](../specs/cli/image-processing/flow-command.md) does not say
  that a `sift_files` reconstruction is needed.
- **Proposed fix:** Refuse it with `require_sift_files` of
  [`src/sfmtool/_feature_source.py`](../src/sfmtool/_feature_source.py), as
  `sfm epipolar --sweep-with-max-features` does, and say so in the spec.
- **Effort:** Small.
- **Risk:** Low.

**`sfm sift --draw --filter-sfm` refuses an image in a folder of the workspace that links to storage outside it**

- **Location:** `get_used_features_from_reconstruction` in
  [`src/sfmtool/sift/file.py`](../src/sfmtool/sift/file.py).
- **Problem:** It follows the links of the image path before it measures the
  path against the reconstruction's workspace, so an image reached through such
  a folder raises `ValueError` ("is not relative to workspace"), though
  [workspace.md](../specs/workspace/workspace.md#workspace-discovery) says that
  the image belongs to the workspace around the link. Confirmed by calling the
  function on an image in a junction of the workspace; not confirmed by running
  the command. It also compares names by exact letter case, which `sfm epipolar`
  and `sfm flow` do not on Windows.
- **Proposed fix:** Find the image with `image_names_at_path` of
  [`src/sfmtool/_workspace.py`](../src/sfmtool/_workspace.py), which `sfm
  epipolar` and `sfm flow` use.
- **Effort:** Small.
- **Risk:** Low.
