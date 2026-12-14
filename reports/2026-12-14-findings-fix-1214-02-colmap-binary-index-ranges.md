# Findings: fix-1214-02-colmap-binary-index-ranges

Findings found while making the change on the branch
`fix-1214-02-colmap-binary-index-ranges` (`write_colmap_binary` refuses
out-of-range track point and feature indexes).

## Hygiene

**Refuse a camera with no COLMAP model in `write_colmap_binary` before writing any file**

- **Location:** [`crates/sfmtool-colmap/src/colmap_io/write.rs`](../crates/sfmtool-colmap/src/colmap_io/write.rs),
  `write_colmap_binary`, `validate_write_data` and `write_cameras_bin`.
- **Problem:** `validate_write_data` checks array lengths and index ranges
  but not the camera models. A camera whose model has no COLMAP counterpart,
  such as `SFMTOOL_PINHOLE`, is refused with `UnknownModelName` only inside
  `write_cameras_bin`, after the output directory has been created and
  `cameras.bin` opened and its camera count written. Running
  `sfm to-colmap-bin` on a copy of
  `seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr` (one
  `SFMTOOL_PINHOLE` camera) fails with "Unknown camera model name:
  SFMTOOL_PINHOLE" and leaves an 8-byte `cameras.bin` in the output
  directory. A COLMAP reader given that directory finds a truncated file
  rather than no model. Other refusals of the writer happen before any file
  is written, as its doc comment says for `InvalidData`.
- **Proposed fix:** check each camera's model (`colmap_model_id` and
  `camera_params_to_array`) in `validate_write_data`, so every refusal of
  the call comes before the directory is created, and say so in
  `specs/formats/colmap-interop.md` § "What each direction stores and drops".
- **Effort:** Small.
- **Risk:** Low.
