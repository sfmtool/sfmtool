# Findings, branch `fix-1216-23-patch-binding-names`

These are the findings made while bringing the sibling patch bindings' names
and docs into line on branch `fix-1216-23-patch-binding-names`.

## Hygiene

**One helper for the per-patch view lists the patch bindings build**
- Location: `crates/sfmtool-py/src/patches/localize_keypoints.rs:234-264`, `refine_keypoints.rs:234-262`, `member_coherence.rs:258-310`, `select_views.rs:158-190`.
- Problem: four bindings build their per-patch view lists the same way. Each starts from `track_views_from_reconstruction` (or empty lists for a `CameraViews` scene), refuses a map entry with an image index past the scene's images with the same message ("… contains image index {bad} out of range for this scene's {n_images} views"), replaces the lists of the points in the map, and clears those `point_indexes` excludes. `member_coherence` and `select_views` also do the same for the stored keypoints. Neither the code nor the error message is shared.
- Proposed fix: one `args.rs` helper that takes the reconstruction, the cloud, the map and its keyword name, `point_indexes` and the image count, and returns the lists and the selection mask, called from all four. Combine it with the `patch::run_over_cloud` item in `reports/2026-11-13-hygiene-audit.md`, which covers the same four bindings.
- Effort: low.
- Risk: low. The error messages stay the same, and tests already cover them.
