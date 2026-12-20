# Findings from branch `fix-1219-05-keypoint-channel-counts`

Findings made while making the keypoint kernels refuse views whose
photographs differ in channel count, on branch
`fix-1219-05-keypoint-channel-counts`, outside that change.

## Hygiene

**Spawning and the cloud bitmap render panic on caller images that differ in channel count**
- Location: `crates/sfmtool-core/src/patch/spawn.rs`, `spawn_candidate_tracks` (the `panic!` on `LocalizeError::Input` after `localize_patch_cloud_keypoints`, and `expect_photograph` after `refine_patch_cloud_keypoints`); `crates/sfmtool-core/src/patch/stored_bitmap.rs`, `render_patch_cloud_bitmaps_in` (`expect_photograph` after `render_patch_bitmap`, for a point whose stored reference is `-1`).
- Problem: `localize_patch_keypoints`, `refine_patch_keypoints` and `render_reference` refuse views whose photographs differ in channel count, as `PatchInputError::ChannelCounts`. `spawn_candidate_tracks` and `render_patch_cloud_bitmaps` build those kernels' input from their own caller's views and treat an `Input` error as a bug of their own, so a view set whose photographs differ in channel count panics there. The photograph cache decodes every image file to RGB, so a reconstruction read from disk never reaches this; the Python bindings `spawn_candidate_tracks` and `PatchCloud.render_bitmaps` take a list of HxW or HxWxC arrays and pass a mixed list through. Before this branch the same input panicked too, in `resolve_reference` or on `render_reference`'s `TileMismatch`. Found by reading; not confirmed by running. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: have `check_spawn_requests` and `check_cloud_render` (or the two kernels, before reading) refuse views whose photographs differ in channel count with an error of their own, which needs the views rather than their count, so the bindings' early checks change shape too.
- Effort: low to medium.
- Risk: low.
