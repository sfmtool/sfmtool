# Findings: write-sfmr-refuse-unknown-keys

Findings made while making `write_sfmr` and `SfmrReconstruction.from_data`
refuse an unknown key of their dict, on the branch
`write-sfmr-refuse-unknown-keys`, outside that change.

## Hygiene

**Four other writers of `sfmtool.fileio` ignore a key of their dict that they do not know, and `write_camrig` one of its cameras' dicts**

- **Location:** `write_matches` and `write_clusters_matches` in
  [`matches.rs`](../crates/sfmtool-py/src/fileio/matches.rs), `write_sfmr_patch`
  in [`sfmr_patch.rs`](../crates/sfmtool-py/src/fileio/sfmr_patch.rs),
  `write_colmap_binary` in
  [`colmap_binary.rs`](../crates/sfmtool-py/src/fileio/colmap_binary.rs),
  `write_colmap_db` in
  [`colmap_db.rs`](../crates/sfmtool-py/src/fileio/colmap_db.rs), and
  `write_camrig` in [`camrig.rs`](../crates/sfmtool-py/src/fileio/camrig.rs).
- **Problem:** Each looks up the keys it knows, so a misspelled optional key is
  lost with no error. The `write_matches` case of `has_cluster_patches` was
  confirmed by running; the rest was read from the code:
  - `write_matches`: `has_cluster_patches` where `metadata` leaves its own flag
    of that name out too, which writes a file with no cluster patches (with the
    flag `True` in `metadata`, the writer refuses the mismatch); and the
    `member_cell_*` columns where all four are misspelled. An unknown key of
    `metadata`, of the `workspace` in it, of `tvg_metadata`, and of the
    `workspace` argument of `write_clusters_matches`, is dropped.
  - `write_sfmr_patch`: `normal_confidence`, `patch_bitmap_y_x_rgba`,
    `reference_observation`, the patch surface's `patch_surface_status`,
    `patch_height_codes_y_x` and `patch_visibility_y_x`, and `content_xxh128`
    and `world_space_unit` in `source`.
  - `write_colmap_binary`: `rig_frame_data`.
  - `write_colmap_db`: `descriptor_dim`, `pose_priors` and
    `two_view_geometries`, and in each two-view geometry `matches`, `f_matrix`,
    `e_matrix`, `h_matrix`, `qvec_wxyz` and `tvec`.

  `write_camrig` takes its values as keyword arguments, and every key of a
  camera's dict is required, so there an extra key is dropped but no value is
  lost by a misspelling. `write_sift` refuses an unknown key of its two
  metadata dicts; every other key of its dict is required but `content_hash`,
  which it ignores.
- **Proposed fix:** Call `refuse_unknown_keys` and
  `refuse_unknown_nested_keys` of
  [`helpers.rs`](../crates/sfmtool-py/src/helpers.rs), as `write_sfmr` does,
  after listing the keys that callers add to each dict.
- **Effort:** Small for each writer.
- **Risk:** Low: a caller that carries keys of its own in the dict is refused.

**`EditedReconstruction` ignores a key of a point record that it does not know**

- **Location:** `record_from_dict` in
  [`edited.rs`](../crates/sfmtool-py/src/reconstruction/edited.rs), which
  `replace_point`, `add_point` and `point_edit_hash` call.
- **Problem:** It looks up the keys it knows, and only `position` and
  `image_indexes` are required, so any other key misspelled is lost with no
  error. Confirmed by running: a record of `point` with its `color` renamed
  `colour` is taken by `replace_point`, and the point becomes black. The keys
  of the record's `observation_readings` are checked.
- **Proposed fix:** Call `refuse_unknown_keys` of
  [`helpers.rs`](../crates/sfmtool-py/src/helpers.rs) with the keys that
  `record_from_dict` reads, after checking that `record_to_dict` gives no other.
- **Effort:** Small.
- **Risk:** Low: a caller that carries keys of its own in the record is refused.

**`sfm solve` and `sfm from-colmap-bin` record nothing about their inputs in the file**

- **Location:** `_save_reconstructions` in
  [`_incremental_sfm.py`](../src/sfmtool/_incremental_sfm.py) and
  [`from_colmap_bin.py`](../src/sfmtool/_commands/from_colmap_bin.py).
- **Problem:** Both passed an `inputs` dict to `build_metadata`, which put it in
  the metadata as a key the `.sfmr` format does not define, so no file ever held
  it: the solve's image directory and its count of input images, and the import's
  COLMAP directory. The change on this branch removes the dict, which changes no
  file. The number of images a solve was given, against the number it
  registered, is not in its output.
- **Proposed fix:** A design decision for the maintainer: record them in
  `tool_options`, which holds any keys, or leave them out. An absolute path of
  the COLMAP directory would name a place on the machine that ran the import.
- **Effort:** Small.
- **Risk:** Low.
