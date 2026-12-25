# Findings: op-python-functions

Findings made on branch `op-python-functions` while giving each op a function
in `sfmtool.ops`, outside that change.

## Hygiene

**`test_checkout_describe_reads_a_real_checkout` can fail on a loaded machine**
- Location: `tests/test_version_command.py`, `test_checkout_describe_reads_a_real_checkout`; `src/sfmtool/_version.py`, `_git` and `GIT_TIMEOUT_S`.
- Problem: the test failed once in two full runs of the Python suite, with the workspace's Rust tests running beside it: its second `checkout_describe` returned `None` where `v0.3-0-g3a0655c-dirty` was expected. `checkout_describe` returns `None` when git runs longer than `GIT_TIMEOUT_S`, which is the likely cause. The cause is not confirmed, since `_git` returns `None` for a git that fails or cannot start too, and does not say which happened.
- Proposed fix: have the test set a `GIT_TIMEOUT_S` as long as the 30 s it allows its own git calls.
- Effort: small.
- Risk: low.

**Sixteen other loops over a caller's dict panic when it changes while it is read**
- Location: in `crates/sfmtool-py/src/`, the `dict.iter()` loops of `extras_to_csr` (`analysis/adjacency_surfel_normals.rs`), `far_field_sweep` (`bench/far_field.rs`), `depth_layers` (`bench/layers.rs`), `with_overrides` (`bench/nearby.rs`), `find_nearby_tracks` (`bench/nearby_tracks.rs`), `build_track_at_pixel` (`bench/track_at_pixel.rs`), `widths_from_py` and `image_prior_from_py` (`geometry/bundle_adjust.rs`), `read_options` (`geometry/bundle_adjust_in_passes.rs`), `CameraIntrinsics.from_dict` (`geometry/camera_intrinsics.rs`), `refinement_options_from_py` (`geometry/image_subset_adjustment.rs`), `options_from_py` (`readings.rs`), `camera_release_from_py` (`reconstruction/edited.rs`), the `tool_options` of `SfmrReconstruction.save` (`reconstruction/sfmr_reconstruction.rs`), `object_from_dict` (`sift/extract.rs`) and `record_json` (`workspace.rs`). PyO3's own conversion of a dict argument to a `HashMap` or `BTreeMap` loops the same way: the `params` of `CameraIntrinsics(...)`, and `patch_views`, `patch_keypoints`, `reference_images` and `track_views` in `patches/`.
- Problem: PyO3's dict iterator panics when the dict changes size during the iteration, and each loop runs Python code of the keys or values, such as `__float__` or `__index__` through `extract`, `item`, or the `items` of a dict subclass through `json.dumps`. `camera_release_from_py` does so only for a value whose class is named as numpy's bool is. `PanicException: dictionary changed size during iteration` was reproduced on each of the sixteen except `image_prior_from_py` and `build_track_at_pixel`, and on `CameraIntrinsics(...)`; the others were found by reading. It breaks [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: iterate over `dict.copy()?`, as `py_to_json` does, take the `HashMap` and `BTreeMap` arguments as a `PyDict` and convert a copy, and test each with such a value.
- Effort: medium.
- Risk: low.

**`py_to_json` limits how deep a settings value nests, but not how large it becomes**
- Location: `crates/sfmtool-py/src/helpers.rs`, `py_to_json` and `MAX_JSON_DEPTH`.
- Problem: a list that holds one list twice, which holds another twice, and so on, is a few small objects in Python and doubles in the JSON value with each level, and 32 levels are allowed. The time was measured to grow four times for two more levels, to 0.3 s at 18 levels, so about 30 levels would need tens of gigabytes, and a failed allocation ends the process where [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics) asks for an exception. That end was not run. `ops.run`, the functions of the ops and the `warm_start` of `masked_plane_normal` read their settings with it.
- Proposed fix: count the values converted and refuse more than a limit far above any settings, with a `ValueError`.
- Effort: small.
- Risk: low.
