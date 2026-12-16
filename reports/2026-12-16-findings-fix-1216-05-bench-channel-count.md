# Findings from branch `fix-1216-05-bench-channel-count`

Findings made while making the bench refuse a track whose photographs differ
in channel count, on branch `fix-1216-05-bench-channel-count`, outside that
change.

## Hygiene

**The keypoint kernels panic, or misread a tile, on views whose photographs differ in channel count**
- Location: `crates/sfmtool-core/src/patch/keypoint_subpixel.rs`, `refine_patch_keypoints_impl` (`let channels = views[states[0].idx as usize].source.channels()`), and `crates/sfmtool-core/src/patch/keypoint_subpixel/kernels/render.rs`, `core_value` (`debug_assert_eq!(tile.channels, channels)`); `crates/sfmtool-core/src/patch/keypoint_localize/align.rs`, `resolve_reference` (its `expect_photograph` after `render_reference`).
- Problem: `refine_patch_keypoints` is public and takes views whose photographs can have any channel count (`TiledPhotograph::from_image` and `TiledPhotograph::cut` keep it). It sizes every view's buffers by the first view's channel count, so views of a grey and a colour photograph trip the `debug_assert` in a debug build, and in a release build read one view's tile with another's channel stride. Found by a test on this branch, whose fit reached it before the bench checked channel counts: a debug build panicked at `render.rs:1064` with `left: 3, right: 1`. The bench now refuses such tracks before it calls the kernel, but the Python binding `PatchCloud.refine_keypoints` takes a list of HxW or HxWxC arrays with no check that they share a channel count: run in a release build on `seoul_bull_sculpture_ground_truth_v01.sfmr` with image 0 in colour and the rest grey, it raised `PanicException` from `resolve_reference` ("tiles[1] is 12 x 12 with 1 channels where tiles[0] is 12 x 12 with 3; the tiles must match"), which turns `render_reference`'s `PatchInputError::TileMismatch` into a panic. `resolve_reference` is also called by `localize_patch_keypoints` and the bench's grid and grown plane normal steps, which run the bench's channel check first. `select_patch_views`, which the bench's geometry search calls over every view, takes mixed channel counts by design: it stacks the fewest channels any kept view has, and scores a candidate only on the reference channels it holds. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: have `refine_patch_keypoints` and `localize_patch_keypoints` refuse views of different channel counts as a `PatchInputError` before reading, as `read_track` does with `TileMismatch`, or have the Python bindings that take image lists refuse a list of mixed channel counts, and check the other multi-view kernels for the same assumption.
- Effort: low to medium.
- Risk: low.
