# Findings: normal-ops-surfaces

Findings made while making the MCP tools, the Python binding and `sfm xform`
run the normal ops through `sfmtool-ops`, on branch `normal-ops-surfaces`,
outside that change.

## Hygiene

**The Python optical flow functions take no `progress`**
- Location: `crates/sfmtool-py/src/flow/optical.rs`, the functions of
  `sfmtool.flow` that compute a flow.
- Problem: a dense flow of a large pair takes longer than a second at the
  `high_quality` preset, and
  [`specs/STANDARDS.md`](../specs/STANDARDS.md) asks for a `Progress` on such
  a function. The Rust functions now take one and stop on a cancel; the
  bindings pass `Progress::none()`, so Ctrl-C is not seen until they return.
- Proposed fix: a `progress=None` keyword on each, run through the binding
  crate's `progress::run` as the bench steps are.
- Effort: small.
- Risk: low; the keyword is optional.

> _Status (2026-12-25): **Done** — `compute_optical_flow`, `compute_optical_flow_with_init` and `compute_optical_flow_timed` take a keyword-only `progress=None` and run through `progress::run`, so a cancel raises `InterruptedError` and Ctrl+C stops them with or without a `Progress`, branch `fix-1220-32-flow-progress`._

**Core's typed choice of normal step has no caller outside its tests**
- Location: `crates/sfmtool-core/src/bench/refine_normals.rs`
  (`RefineNormalsStep`, `RefineNormalsOptions` and `refine_normals`).
- Problem: the viewer, the Python binding and `sfm xform` all call
  `refine_normals_by` with a configured op, so the closed enum of three steps
  and the function that takes it are used only by the tests of
  `sfmtool-core`, `sfmtool-ops` and `sfm-explorer`.
- Proposed fix: move the tests to `refine_normals_by` and delete the enum and
  the function, or keep them as the typed Rust entry point and say so in
  [`specs/core/bench/refine-normals.md`](../specs/core/bench/refine-normals.md).
- Effort: small.
- Risk: low; a Rust caller outside the workspace would have to change.

**A cancel test of the far field sweep can fail on a busy machine**
- Location: `crates/sfmtool-core/src/bench/nearby/tests.rs`,
  `a_cancel_while_the_sweep_refits_is_its_answer`.
- Problem: the test times one run, then sets the cancel flag of 40 more runs
  from a thread it starts for each, and asserts that at least one of them was
  cancelled. In one full `cargo test --workspace` on a machine that other work
  kept busy, it failed with "no cancel landed while the sweep ran"; it passed
  three times alone, where it takes 0.5 s. A thread that starts later than the
  sweep ends sets every flag too late, which would explain it; that cause was
  not confirmed by running.
- Proposed fix: set the flag from the run itself, at a counted event it
  reports, as other cancel tests do, so that where a cancel lands does not
  depend on when a thread starts.
- Effort: small.
- Risk: low; test code only.
