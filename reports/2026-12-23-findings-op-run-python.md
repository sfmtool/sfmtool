# Findings: op-run-python

Findings made on branch `op-run-python` while auditing the Python and `sfm
xform` surfaces of an op run by its id, outside that change.

## Hygiene

**`track_table` panics when it is called from inside an edit of its reconstruction**
- Location: `track_table` in `crates/sfmtool-py/src/analysis/track_table.rs`, `edited_ref = e.borrow()`.
- Problem: `borrow` panics while a method is changing the `EditedReconstruction`. `add_point` reads its record's values through Python, so a value whose `__float__` calls `track_table` on the same object raises a `PanicException`, confirmed by running it. Input to a binding must not panic: [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics). `sfmtool.ops.run` had the same fault and raises a `RuntimeError` now.
- Proposed fix: `try_borrow()?`, there and at the `r.borrow()` below it, with a test as `test_a_run_from_inside_an_edit_of_the_reconstruction_is_an_error` in `tests/rust_bindings/ops/test_ops_rust_bindings.py`. The other calls of `.borrow()` on an argument, in `geometry/se3_transform.rs`, `bench/nearby.rs` and `bench/track_at_pixel.rs`, were not run.
- Effort: small.
- Risk: low.
