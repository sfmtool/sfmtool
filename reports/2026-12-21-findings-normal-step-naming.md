# Findings: normal-step-naming

Findings made while renaming the normal steps' overlap and grid layout and
writing their unmeasured numbers as `None`, on branch `normal-step-naming`,
outside that change.

## GUI

**No viewer surface runs the nine-cell Grid Plane step**
- Location: `crates/sfm-explorer/src/bench.rs` (`NormalStep`, which has
  `FiniteDifference`, `GrownPlane`, `PairwiseFlow` and `MaskedPlane`),
  `crates/sfm-explorer/src/mcp/tools.rs` (`normal_step`, whose methods are
  `finite_difference`, `grown_plane`, `pairwise_flow` and `masked_plane`),
  `crates/sfm-explorer/src/track_view/body/mod.rs` (the Normal section's
  buttons).
- Problem: `sfmtool_core::bench::grid_plane_normal`, the nine-cell step that
  *grid plane* now names alone, is reachable only from Python
  (`sfmtool.bench.grid_plane_normal`). Track View's former *Grid Plane
  Normal* button and the MCP `method: "grid_plane"` ran Finite Difference
  with the grid layout, never this step; with that name freed, the MCP tool
  refuses `grid_plane` as an unknown method and no button runs it. Whether
  the viewer should offer the nine-cell step (a button, and `method:
  "grid_plane"` on `fit_bench_track_normal`) is a maintainer's decision;
  `specs/drafts/piece-gated-grid-normal.md` § "Why this shape" plans that
  Track View's button and `method` `grid_plane` call it.
  No rule in [`specs/STANDARDS.md`](../specs/STANDARDS.md) requires it.
- Proposed fix: decide whether the nine-cell step belongs in Track View and
  on the MCP tool; if so, add a `NormalStep::GridPlane(GridPlaneNormalOptions)`
  with its button, background operation, MCP method and spec rows.
- Effort: medium (a step, a button, an operation, an MCP method, tests and
  specs).
- Risk: low; it adds a surface and changes none.

> _Status (2026-12-22): **Superseded** — the maintainer decided to remove the
> nine-cell Grid Plane step, so there is no step to offer, branch `remove-grid-and-fd-normals`._
