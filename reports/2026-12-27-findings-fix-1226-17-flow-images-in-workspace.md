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

> _Status (2026-12-27): **Done** — `sfm flow` refuses it with
> `require_sift_files` before a photograph is read, and the spec says that a
> `sift_files` reconstruction is needed, branch
> `fix-1226-18-sift-files-checked`._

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
- **Proposed fix:** Find the image as `_resolve_recon_image_index` in
  [`src/sfmtool/visualization/_flow_display.py`](../src/sfmtool/visualization/_flow_display.py)
  does, moving that function to a module both use.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-27): **Done** — confirmed by running the command. The image
> is found by `image_index_at_path` of `src/sfmtool/_workspace.py`, which `sfm
> flow` uses too. The command also draws the `.sift` file that the
> reconstruction records, refuses one with another content hash, and refuses an
> `embedded_patches` reconstruction, branch `fix-1226-18-sift-files-checked`._

**`sfm epipolar` reads a `.sift` file that is not the one the reconstruction was built from**

- **Location:** `_observed_pixels` and `_require_sift_path` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** The `.sift` file of a `sift_files` reconstruction's image is only
  checked to exist, not compared with the reconstruction's
  `sift_content_hashes`, so features at the wrong pixels are drawn without an
  error after another extraction. Confirmed on seoul_bull with image 06's
  `.sift` file in place of image 01's: the command draws "141 shared features"
  and exits with status 0. `sfm flow --reconstruction` refuses such a file.
  Other commands that read the `.sift` files of a `.sfmr` were not checked.
- **Proposed fix:** Compare the hash in `_require_sift_path` with
  `sift_file_has_content` of
  [`src/sfmtool/sift/file.py`](../src/sfmtool/sift/file.py).
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-27): **Done** — `checked_sift_path_from_recon` of
> `src/sfmtool/sift/file.py` compares the hash for `sfm epipolar`, in every
> mode, `sfm flow --reconstruction` and `sfm sift --draw --filter-sfm`. The
> other commands that do not check it are a finding of
> [2026-12-27-findings-fix-1226-18-sift-files-checked.md](2026-12-27-findings-fix-1226-18-sift-files-checked.md),
> branch `fix-1226-18-sift-files-checked`._

**A damaged `.sift` file gives an error that does not name the file**

- **Location:** `read_sift_metadata` in
  [`crates/sfmtool-sift-format/src/read.rs`](../crates/sfmtool-sift-format/src/read.rs).
- **Problem:** `sfm flow` with a truncated, empty or non-ZIP `.sift` file ends
  with only "ZIP error: invalid Zip archive: Could not find EOCD". Confirmed by
  runs with each. The other readers of that file were not run.
- **Proposed fix:** Name the path in the error where the archive is opened, in
  that crate, for each of its readers.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-27): **Done** — every reader of the crate, and `verify_sift`,
> names the file, with `SiftError::InFile`, branch
> `fix-1226-18-sift-files-checked`._

## Spec

**An `embedded_patches` file without `feature_prefix_dir` is not read, though the format spec calls the field optional**

- **Location:** [sfmr-file-format.md](../specs/formats/sfmr-file-format.md),
  the paragraph that starts "An `embedded_patches` file is self-contained", and
  `WorkspaceContents` in
  [`crates/sfmtool-archive-io/src/lib.rs`](../crates/sfmtool-archive-io/src/lib.rs).
- **Problem:** The spec says that the file's workspace `feature_prefix_dir` is
  optional. The field of `WorkspaceContents` is a required `String`, so
  `write_sfmr` refuses a dict without it, and loading a copy of the seoul_bull
  ground truth with the field taken out of `metadata.json` fails with ``JSON
  error: missing field `feature_prefix_dir` ``. An empty string is written and
  read.
- **Proposed fix:** Say in the spec that the field is present and may be empty,
  or give it a default in the reader, which is a change to the format.
- **Effort:** Small.
- **Risk:** Low.
