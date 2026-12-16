# Findings from branch `fix-1216-05-bench-channel-count`

Findings made while making the bench refuse a track whose photographs differ
in channel count, on branch `fix-1216-05-bench-channel-count`, outside that
change.

## Hygiene

**The keypoint refinement kernel assumes every view has the first view's channel count**
- Location: `crates/sfmtool-core/src/patch/keypoint_subpixel.rs`, `refine_patch_keypoints_impl` (`let channels = views[states[0].idx as usize].source.channels()`), and `crates/sfmtool-core/src/patch/keypoint_subpixel/kernels/render.rs`, `core_value` (`debug_assert_eq!(tile.channels, channels)`).
- Problem: `refine_patch_keypoints` is public and takes views whose photographs can have any channel count (`TiledPhotograph::from_image` and `TiledPhotograph::cut` keep it). It sizes every view's buffers by the first view's channel count, so views of a grey and a colour photograph trip the `debug_assert` in a debug build, and in a release build read one view's tile with another's channel stride. Found by a test on this branch, whose fit reached it before the bench checked channel counts: a debug build panicked at `render.rs:1064` with `left: 3, right: 1`. The bench now refuses such tracks before it calls the kernel, so only a direct Rust caller reaches it. Other public kernels that read several views together, such as `select_patch_views`, which the bench's geometry search calls without the bench's channel check, were not checked. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: have the kernel refuse views of different channel counts as a `PatchInputError` before reading, as `read_track` does with `TileMismatch`, and check the other multi-view kernels for the same assumption.
- Effort: low to medium.
- Risk: low.
