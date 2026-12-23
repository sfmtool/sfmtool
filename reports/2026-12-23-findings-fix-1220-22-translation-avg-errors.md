# Findings: fix-1220-22-translation-avg-errors

Findings made while changing translation averaging and the sphere-point
functions to return errors for bad input, on branch
`fix-1220-22-translation-avg-errors`, and outside that change.

## Hygiene

**Give `average_translations` and `direction_reading` a `&Progress`**
- Location: `crates/sfmtool-core/src/geometry/translation_averaging.rs`, `average_translations` and `direction_reading`; their bindings in `crates/sfmtool-py/src/geometry/translation_averaging.rs`.
- Problem: each round decomposes a dense `3n × 3n` matrix, so the time grows with the cube of the frame count. Through Python, with ten edges per frame and the default five rounds, `average_translations` took 1.2 s for 200 frames and 9.4 s for 400 (one run each, on a machine with other work on it). Neither function takes a `Progress`, so a long call shows nothing and cannot be cancelled. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: `progress: &Progress` on both, `average_translations` counting `rounds` and checking for cancellation before each, a `Cancelled` variant of `TranslationAveragingError`, and `progress=None` on the bindings through `progress::run`. One decomposition cannot be interrupted, so a cancel waits for the round to end.
- Effort: low.
- Risk: low.

**Return an error from `SfmrReconstruction::demo` for a point count it cannot make** (low priority)
- Location: `crates/sfmtool-core/src/reconstruction/data/demo.rs`, `demo`.
- Problem: `demo` is public and takes any `num_points`. More than `MAX_SPHERE_POINTS` (2²⁴) panics in its `expect` on `evenly_distributed_sphere_points`; before that function returned an error, a count such as `1 << 62` panicked on the allocation instead. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics). Only tests call it, with small counts; the viewer's demo menu builds a `DemoScene`. Worked out from the code, not run.
- Proposed fix: return the `SpherePointsError`, or move `demo` out of the public interface into test support shared by the crates that use it.
- Effort: medium — several hundred test call sites.
- Risk: low.
