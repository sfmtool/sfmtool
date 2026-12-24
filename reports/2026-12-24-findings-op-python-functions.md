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

**Six other loops over a caller's dict panic when it changes while it is read**
- Location: in `crates/sfmtool-py/src/`, the `dict.iter()` loops of `widths_from_py` and `image_prior_from_py` (`geometry/bundle_adjust.rs`), `read_options` (`geometry/bundle_adjust_in_passes.rs`), `CameraIntrinsics.from_dict` (`geometry/camera_intrinsics.rs`), `options_from_py` (`readings.rs`) and `object_from_dict` (`sift/extract.rs`).
- Problem: PyO3's dict iterator panics when the dict changes size during the iteration, and each loop runs Python code of the values: `__float__` through `extract`, or `item`. Reproduced on `CameraIntrinsics.from_dict` with a parameter whose `__float__` adds a key to the parameters: `PanicException: dictionary changed size during iteration`. The other five were found by reading. It breaks [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: iterate over `dict.copy()?`, as `py_to_json` does, and test each with such a value.
- Effort: small.
- Risk: low.
