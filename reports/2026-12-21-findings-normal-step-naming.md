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

## Spec

**The operations draft's table of constants leaves out Retriangulate All Points (consensus)**
- Location: `specs/drafts/operations.md` § "Every constant as an op", the
  table under "`Operation` has 37 constants";
  `crates/sfm-explorer/src/background/mod.rs`
  (`Operation::RETRIANGULATE_ALL_POINTS_CONSENSUS`).
- Problem: `Operation::ALL` has 37 constants, which the sentence states, but
  the table's counts sum to 36: no row names the consensus retriangulation,
  which replaces the reconstruction like the other slow ops. The drift
  predates this branch (at its base the sentence said 37 while `ALL` held
  38).
- Proposed fix: add "Retriangulate All Points (consensus)" to the first
  row and make its count 17.
- Effort: small.
- Risk: none; a draft table.

> _Status (2026-12-22): **Done** — the table names Retriangulate All Points
> (consensus) in its first row, and the sentence and the counts say 36, the
> number `ALL` holds without the finite difference normal, branch `remove-grid-and-fd-normals`._

**Raster and per-cell arrays in the normal reports still mark a missing sample with `NaN`**
- Location: `crates/sfmtool-core/src/bench/normal/grid_plane/detail.rs`
  (`GridPlaneTile::samples`), `crates/sfmtool-core/src/bench/normal/masked_plane/report.rs`
  (`MaskedPlaneState::heights`), and the `(3, 3)` and `(3, 3, N)` arrays
  `crates/sfmtool-py/src/bench/normal.rs` builds from the grid-plane detail
  record's per-cell `Option` fields (`shift`, `zncc`, `position`,
  `residual_px`, `sigma_px`, `normal_variance`), which write `NaN` where the
  Rust field is `None`.
- Problem: this branch makes every scalar a normal report leaves unmeasured
  an `Option` (`specs/drafts/operations.md` § "Values"), but a raster or
  per-cell array keeps `NaN` for a missing sample, since numpy has no
  `None` in a float array and the arrays are read as images and grids.
  When step 2 of the draft's migration plan places the `Params` derive on
  these reports, each such field needs a schema type: a float array whose
  `NaN` entries mean "not read" (`allow_non_finite`), or an array of
  optional numbers. The draft does not say which. No rule in
  [`specs/STANDARDS.md`](../specs/STANDARDS.md) covers it.
- Proposed fix: decide in the draft how a values schema describes an array
  with missing samples, before step 2 places the derive on the normal
  reports.
- Effort: small to decide.
- Risk: low.

> _Status (2026-12-22): **Partially done** — the grid-plane detail record and
> the arrays the binding built from it went with that step. Still open:
> `MaskedPlaneState::heights`, branch `remove-grid-and-fd-normals`._
