# Findings: normal-ops-surfaces

Findings made while making the MCP tools, the Python binding and `sfm xform`
run the normal ops through `sfmtool-ops`, on branch `normal-ops-surfaces`,
outside that change.

## Standards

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

## Hygiene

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
