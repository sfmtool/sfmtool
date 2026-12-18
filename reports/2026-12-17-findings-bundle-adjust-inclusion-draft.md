# Findings: bundle-adjust-inclusion-draft

Findings made while drafting the proposal to decide a bundle adjustment's
observations, points and images between solves
(`specs/drafts/bundle-adjustment-inclusion.md`), on branch
`bundle-adjust-inclusion-draft`, outside that change.

## Hygiene

**The kernel binding's default schedule is a second copy of `DEFAULT_SCHEDULE`**
- Location: `crates/sfmtool-py/src/geometry/bundle_adjust.rs` (the `#[pyo3(signature = …)]` of `sfmtool.geometry.bundle_adjust`, `schedule=vec![(50.0, 5.0), (12.0, 2.0), (4.0, 1.0)]`), with its docstring's `(default [(50, 5), (12, 2), (4, 1)])`.
- Problem: no standard in [STANDARDS.md](../specs/STANDARDS.md) names this case; it is a duplicated value. The binding writes the default schedule out as literals rather than reading `sfmtool_core::geometry::DEFAULT_SCHEDULE`, so a change to the constant would leave the Python default behind with nothing failing. `EditedReconstruction.bundle_adjust` and `bundle_adjust_point_subset` take `schedule=None` and fall back to the core default, so they do not have this problem. The Python tests `tests/rust_bindings/geometry/test_bundle_adjust_point_subset_rust_bindings.py` and `test_bundle_adjust_point_subset_at_focals_rust_bindings.py` also restate the default as a local `DEFAULT_SCHEDULE` tuple. Confirmed by reading the code, not by running.
- Proposed fix: take `schedule: Option<Vec<(f64, f64)>>` with `None` meaning `DEFAULT_SCHEDULE`, as the other two bindings do, or build the default from the constant. If the inclusion draft's last step removes the schedule first, this finding goes with it.
- Effort: small.
- Risk: low; the default's value does not change.

> _Status (2026-12-18): **Done** — the kernel binding's `schedule` default is now built from `DEFAULT_SCHEDULE`, and its `protected_loss_scale` default reads `DEFAULT_PROTECTED_LOSS_SCALE`; the two point-subset test modules keep their local tuple, the schedule those tests pass explicitly. Branch `bundle-adjust-inclusion-python`._
