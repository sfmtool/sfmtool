# Findings: fix-1212-01-colmap-writer-array-checks

Findings found while making the change on the branch
`fix-1212-01-colmap-writer-array-checks` (the COLMAP writers check the
arrays they are given before indexing them).

## Hygiene

**Refuse out-of-range track point and feature indexes in `write_colmap_binary`**

- **Location:** [`crates/sfmtool-colmap/src/colmap_io/write.rs`](../crates/sfmtool-colmap/src/colmap_io/write.rs),
  `validate_write_data`, `write_images_bin` (the `keypoint_to_point3d` map)
  and `write_points3d_bin` (the `pt_idx < num_points` skip).
- **Problem:** `validate_write_data` checks the camera and track image
  indexes but not `track_point3d_indexes` against the number of points or
  `track_feature_indexes` against each image's keypoint count. Neither
  panics, but both write inconsistent files: an observation whose point
  index is out of range is dropped from `points3D.bin` while `images.bin`
  still names the point ID, and an observation whose feature index is out of
  range is kept in the point's track in `points3D.bin` while `images.bin`
  holds no such 2D point. Read from the code, not reproduced.
  [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics)
  asks for an error on bad input, and a malformed output file is worse than
  a refusal.
- **Proposed fix:** check both ranges in `validate_write_data`, returning
  `ColmapIoError::InvalidData` naming the array, the entry and the bound,
  drop the silent skip in `write_points3d_bin`, and say so in
  `specs/formats/colmap-interop.md` § "What each direction stores and drops".
- **Effort:** Small.
- **Risk:** Low; a caller that relied on the silent skip gets an error.

> _Status (2026-12-14): **Done** — `validate_write_data` refuses a track point index at or past the number of points and a track feature index at or past its image's keypoint count with `ColmapIoError::InvalidData` naming the array, entry and bound, before any file is written; `write_points3d_bin` no longer skips an out-of-range point; `specs/formats/colmap-interop.md` § "What each direction stores and drops" says so. Branch `fix-1214-02-colmap-binary-index-ranges`._
