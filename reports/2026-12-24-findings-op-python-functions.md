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

**`py_to_json` panics when a dict changes while it is read**
- Location: `crates/sfmtool-py/src/helpers.rs`, `py_to_json`, the `dict.iter()` loop.
- Problem: PyO3's dict iterator panics when the dict changes size during the iteration, and the loop calls the `tolist` method of the values, which is Python code. `ops.run("expand_all_track_views", edited, {"geometry": d})`, where `d` holds an object whose `tolist` adds keys to `d`, raises `PanicException: dictionary changed size during iteration`. It breaks [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics). Other bindings loop over a caller's dict with `dict.iter()` too, such as `geometry/bundle_adjust.rs` and `sift/extract.rs`; whether their loops can run Python code was not checked.
- Proposed fix: iterate over a copy of the dict (`dict.copy()?`), and test it with such an object.
- Effort: small.
- Risk: low.
