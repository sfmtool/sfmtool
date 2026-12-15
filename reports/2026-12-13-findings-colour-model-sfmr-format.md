# Findings from branch `colour-model-sfmr-format`

Found while making the change on branch `colour-model-sfmr-format`, which
stores the colour model in the `.sfmr` file as format version 19
(`crates/sfmtool-sfmr-format/src/colour_model.rs`) and has a reconstruction
hold it and carry it through the operations that change its images. These
findings are outside that change.

## Hygiene

**`ImageSet`'s image and camera lists are public fields, so a caller can change them without the state that is parallel to them**
- Location: `crates/sfmtool-core/src/reconstruction/data/image_set.rs` (`ImageSet::images`, `ImageSet::cameras`, and the columns parallel to them: `per_image_adjustments`, `depth_statistics.images`, `depth_histogram_counts`, `thumbnails_y_x_rgb`, `measurements`, `rig_frame_data` and, with this change, the colour model). 66 lines under `crates/` assign to or resize `image_set.images` or `image_set.cameras` in place; 59 of them are in tests and test fixtures, which take `SfmrReconstruction::demo` and replace its lists, and the other 7 are `add_images` (1), a test module inside `reconstruction/thumbnail.rs` (1) and the binding's `clone_with_changes` in `crates/sfmtool-py/src/reconstruction/clone.rs` (5).
- Problem: nothing makes an edit of the lists keep the parallel state in step. Each column is handled where it is written: `to_sfmr_data` sizes the depth histograms from the image count, a save recomputes the depth statistics, `clone_with_changes` resets the histograms when the image count changed and validates the measurements at the end. The colour model added one more case: `ImageSet::colour_model_in_step` lets an identity model of other counts stand for the identity model of the lists as they are, and a save refuses a fitted model of other counts. That is safe, since a record is never written against the wrong image, but an edit that changes the lists and forgets the model turns into a refused save, found only when the value is written, and a column that has no such check is silently wrong. No standard in `specs/STANDARDS.md` names this; it is a gap the change met: the rule that an edit of the images carries every per-image column holds only where each edit remembers it.
- Proposed fix: make `images` and `cameras` private to `sfmtool-core`, with read accessors and the few edits that exist as methods that carry every parallel column (append images, select and reorder images, replace a camera in place, replace the camera list with a map from old to new). The test fixtures that build a small image set get a constructor that takes the cameras and images and makes the parallel columns for them.
- Effort: large (66 edit sites and every read of the two fields outside the crate).
- Risk: medium. The change is mechanical, but it touches the binding's `clone_with_changes`, whose keyword arguments resize the lists one at a time.

**`SfmrCamera::pinhole_params` panics on a camera without the keys it reads, and nothing calls it**
- Location: `crates/sfmtool-sfmr-format/src/types.rs` (`SfmrCamera::pinhole_params`).
- Problem: the function is public, indexes `self.parameters` with `["focal_length_x"]`, `["focal_length_y"]`, `["principal_point_x"]` and `["principal_point_y"]`, and its doc comment says it panics when neither focal convention is present. A camera read from a file can lack any of them, so this is a panic on caller input in a library crate's public API ([Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics)). A search of `crates/`, `src/` and `tests/` for `pinhole_params` finds the definition and no caller.
- Proposed fix: remove the function. If a caller appears, it reads the intrinsics through `CameraIntrinsics`, which the camera model registry builds with an error for a missing parameter.
- Effort: small.
- Risk: low. It is unused in the workspace; it is a public item of a published crate, so an outside user of `sfmtool-sfmr-format` would lose it.

> _Status (2026-12-14): **Done** — removed `SfmrCamera::pinhole_params`, which nothing in `crates/`, `src/`, `tests/`, `scripts/` or the docs repository called; `specs/gui/camera-views.md` § "Intrinsic access", which quoted it, now names the `CameraIntrinsics::focal_lengths` and `principal_point` calls the frustum upload makes. The crate is not published from this repository (no workflow runs `cargo publish`) and the repository keeps no changelog, branch `fix-1214-10-pinhole-params-panic`._

**A save of a reconstruction whose camera count changed fails unless it stamps an operation**
- Location: `crates/sfmtool-core/src/reconstruction/data/conversion.rs` (`SfmrReconstruction::to_sfmr_data`), `crates/sfmtool-core/src/reconstruction/minimal.rs` (`stamp_save`), `crates/sfmtool-py/src/reconstruction/clone.rs` (the `cameras` keyword argument).
- Problem: `to_sfmr_data` brings `metadata.image_count`, `point_count`, `observation_count` and `infinity_point_count` to the arrays it writes, with the comment that in-memory editors such as `clone_with_changes` can change the array sizes without touching the metadata. It does not do the same for `metadata.camera_count`, which only `stamp_save` and `EditedReconstruction::materialize` set. So `recon.clone_with_changes(cameras=cameras + [cameras[0]], camera_indexes=...).save(path)` raises `ValueError: Shape mismatch: cameras count 2 != camera_count 1`, while the same save with `operation="..."` passes, because the stamp sets the count. The outcome depends on an argument that has nothing to do with the cameras. Confirmed by running, on a copy of the `seoul_bull_sculpture` ground truth, in the test `test_a_clone_leaves_an_image_of_another_name_or_camera_not_calibrated` before it passed an operation.
- Proposed fix: set `metadata.camera_count` from the camera list in `to_sfmr_data`, beside the other counts, and add a test that saves a clone with one more camera and no operation.
- Effort: small.
- Risk: low.

> _Status (2026-12-14): **Done** — `to_sfmr_data` sets `metadata.camera_count` from the camera list beside the other counts; the Rust test `a_save_writes_the_camera_count_of_an_edited_camera_list` saves and reads back a value with one more and then one fewer camera with no stamp, and `test_a_clone_leaves_an_image_of_another_name_or_camera_not_calibrated` now saves its clones without an operation, branch `fix-1214-03-save-camera-count`._
