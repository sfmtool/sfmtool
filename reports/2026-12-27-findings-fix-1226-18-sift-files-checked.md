# Findings: fix-1226-18-sift-files-checked

Findings made while making `sfm epipolar` and `sfm sift --draw` check the
`.sift` files they read, on branch `fix-1226-18-sift-files-checked`, outside
that change.

## Hygiene

**Ten commands and the viewer read a `.sift` file by feature index without checking that it is the reconstruction's**

- **Location:** In Python, `save_colmap_binary` in
  [`colmap/io.py`](../src/sfmtool/colmap/io.py), `heatmap` in
  [`_commands/heatmap.py`](../src/sfmtool/_commands/heatmap.py),
  `undistort_reconstruction_images` in
  [`_undistort_images.py`](../src/sfmtool/_undistort_images.py),
  `densify_reconstruction` and `triangulate_new_tracks` in
  [`_densify.py`](../src/sfmtool/_densify.py), `_refine_single_camera_pose` in
  [`merge/pose_refinement.py`](../src/sfmtool/merge/pose_refinement.py),
  `_observation_xy_by_image` in
  [`_point_correspondence.py`](../src/sfmtool/_point_correspondence.py),
  `_sizes_from_sift_files` in
  [`xform/_point_filters.py`](../src/sfmtool/xform/_point_filters.py) and
  `_image_feature_sizes` in
  [`strips/_solve.py`](../src/sfmtool/strips/_solve.py). In Rust, the readers
  of [`patch/cloud.rs`](../crates/sfmtool-core/src/patch/cloud.rs) and
  [`reconstruction/embed.rs`](../crates/sfmtool-core/src/reconstruction/embed.rs),
  [`infinity/discover.rs`](../crates/sfmtool-core/src/analysis/infinity/discover.rs),
  and in the viewer `ensure_sift_cached` in
  [`state.rs`](../crates/sfm-explorer/src/state.rs) and
  [`camera_model_proposal/observations.rs`](../crates/sfm-explorer/src/camera_model_proposal/observations.rs).
  Four more in `sfmtool-core` look up a track's feature in the file only for a
  reconstruction without inline keypoints (`keypoints_xy`): `tracked_sift_positions` in
  [`reconstruction/data/recompute.rs`](../crates/sfmtool-core/src/reconstruction/data/recompute.rs)
  (reprojection errors and the noise level), `read_sift_positions` in
  [`geometry/resect_images.rs`](../crates/sfmtool-core/src/geometry/resect_images.rs),
  `observation_pixels` in
  [`reconstruction/switch_camera_model.rs`](../crates/sfmtool-core/src/reconstruction/switch_camera_model.rs)
  and `outermost_keypoints` in
  [`reconstruction/outermost_keypoint.rs`](../crates/sfmtool-core/src/reconstruction/outermost_keypoint.rs),
  which also measures the outermost detected feature from the unchecked file of
  any `sift_files` reconstruction.
- **Problem:** The tracks of a `sift_files` reconstruction hold indexes of
  features of the `.sift` files it was built from, whose content hashes it
  records in `sift_content_hashes`. After another extraction of a photograph,
  these commands read other features at those indexes and exit with status 0 and
  no message. Confirmed on seoul_bull with the features of image 01's `.sift`
  file in reverse order: the output of `sfm heatmap`, `undistort`,
  `to-colmap-bin`, `to-nerfstudio --include-colmap`, `merge`, `densify`,
  `embed-patches`, `inspect --strips`, `compare --strips --strips-rank
  feature-size`, and `xform` with `--remove-large-features`,
  `--to-embedded-patches` or `--find-points-at-infinity` differs from that with
  the right file. `sfm compare --by-coordinate` reads the file unchecked too;
  its output did not change in that run. The viewer was read, not run, and so
  were the four readers for a reconstruction without inline keypoints. Such a
  reconstruction is a version 16 file whose load did not fill the column, and
  the load does not fill it when a `.sift` file has another content hash
  (`fill_keypoints_from_sift`), so these readers then use the very file that the
  load refused.
- **Proposed fix:** In the Python functions, use `checked_sift_path_from_recon`
  of [`sift/file.py`](../src/sfmtool/sift/file.py) in place of
  `get_sift_path_from_recon`; the pose refinement of `sfm merge` runs in a
  worker that turns an error into an unrefined pose, so check before it starts.
  In Rust, add the same check beside `sift_path_for_image`, and use it in the
  readers above.
- **Effort:** Medium.
- **Risk:** Medium: a workspace whose features were extracted again stops
  working with commands that now give wrong output for it.

> _Status (2026-12-27): **Done** — every reader listed checks the stored content
> hash first: in `sfmtool-core` through `SfmrReconstruction::checked_sift_path`
> or `check_sift_content`, in Python through `checked_sift_path`. The commands
> stop with an error that names the file, except `sfm heatmap` and the point
> matching of `sfm compare`, which take the positions from the inline keypoints
> and read the files only without them; the patch sizing, the outermost
> detected keypoint and the viewer treat the file as a missing one. `sfm merge`
> checks its inputs before its first step, and `sfm compare` no longer reports
> such an error as "no corresponding points", branch
> `fix-1226-19-sift-content-checked`._

**A damaged `.sfmr`, `.matches`, `.camrig` or `.kdf` file gives an error that does not name the file**

- **Location:** The readers and verifiers of `sfmtool-sfmr-format`,
  `sfmtool-matches-format`, `sfmtool-camrig-format` and `sfmtool-kdf-format`,
  where they open the archive.
- **Problem:** `read_sfmr`, `read_matches`, `read_camrig`, `read_kdf_metadata`
  and `verify_kdf` on a file cut short raise `OSError` with only "ZIP error:
  invalid Zip archive: Could not find EOCD", and `sfm inspect` prints only that
  for the first three formats. Confirmed by a run of each.
- **Proposed fix:** Give each crate's error the `InFile` variant that
  `SiftError` has in
  [`sfmtool-sift-format`](../crates/sfmtool-sift-format/src/types.rs), added in
  one function that opens the archive, as its `with_archive` does.
- **Effort:** Medium.
- **Risk:** Low.
