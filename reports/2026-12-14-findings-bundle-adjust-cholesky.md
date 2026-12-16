# Findings: bundle-adjust-cholesky

Findings made while assembling the bundle adjustment's reduced camera system
one triangle at a time, factoring it by a blocked Cholesky factorization and
accumulating its normal equations in parallel, on the branch
`bundle-adjust-cholesky`. The findings below are outside that change.

## Hygiene

**The Schur elimination's lens task is one serial task that visits every point**

- **Location:** `crates/sfmtool-core/src/geometry/bundle_adjust/reduced_system.rs`,
  `eliminate_points`, whose lens task runs `eliminate_columns` over every
  point for the lens head's columns while each image's task runs in parallel;
  `camera_normal_equations` has the same shape over the observations.
- **Problem:** on the 333-image reconstruction in
  `specs/core/geometry/bundle-adjustment-measurements.md` § "Cholesky
  factorization and one-triangle assembly", the lens task took 0.040 s of the
  elimination's 0.10 s on a lightly loaded machine, but 0.18 s of its 0.20 s
  in a run under heavier load, where it was the elimination's longest path.
  The rung then took 0.30 s, so the lens task alone was more than half of it.
- **Proposed fix:** split the lens task's points into chunks of a fixed
  size, each accumulating its own copy of the lens columns, and add the
  copies in chunk order, so that the result stays the same whatever the
  thread count. The copies hold `n_shared × d` entries each, so the chunk
  count needs a cap for a solve with many released splines. Measure it under
  load before and after, since the gain shows only there.
- **Effort:** small; the chunked sum is local to `eliminate_points` and
  `camera_normal_equations`. The normal equations' test, which holds them to
  the serial loop bit for bit, would then compare to within rounding, as the
  elimination's test does.
- **Risk:** low; the lens columns change only by rounding, and the
  thread-count tests in `bundle_adjust/tests/parallel.rs` keep the result
  deterministic.
