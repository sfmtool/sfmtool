# Findings: fix-1220-07-fill-gaps-dino-figures

Findings made while finding which changes moved the dino figures of
`specs/core/bench/fill-surface-gaps-measurements.md` and measuring them
again, on branch `fix-1220-07-fill-gaps-dino-figures`, outside that change.

## Spec

**`fill_surface_gaps`' default of three fits predates the step through a measured surface**
- Location: `FillSurfaceGapsOptions::max_fits` in `crates/sfmtool-core/src/bench/fill_surface_gaps.rs` (default `3`), with the default restated in `specs/core/bench/fill-surface-gaps.md` § "Parameters", `specs/cli/reconstruction/xform/fill-surface-gaps-command.md`, the help of `sfm xform --fill-surface-gaps` in `src/sfmtool/_commands/xform.py`, the binding's doc in `crates/sfmtool-py/src/bench/fill_surface_gaps.rs` and the `max_fits` description of the viewer's fill-surface-gaps MCP tool in `crates/sfm-explorer/src/mcp/tools/catalog/edit.rs`.
- Problem: the default was set at #1549, when every fit searched each view on the flat square. Since #1621 a view of a measured surface that is not flat gets the step through the surface alone, which moves it at most one grid px per fit (`specs/core/patch/patch-keypoint-localization.md` § "Through a measured patch surface"), so a fill-in whose views must move further takes more fits to settle. On the dino ground truth, read in core on the tree at #1794 (the photographs held in core by a build with `OUT_OF_CORE_LONG_SIDE` raised, so the input is the one #1549 measured), `max_fits` 3 drops 31 fill-ins as not converged, 5 drops 4 and 8 drops none: 904, 931 and 935 fill-ins are written, with 3.1%, 3.3% and 3.3% of their sides over `|z| = 3`, and the runs took about the same wall time (133, 109 and 137 s on a shared machine). `max_fits` 12 gives the same as 8. Most of the 31 had moved their centre by 0.05 to 0.09 half-extents in the third fit, just over `settled_half_extents`. On the seoul_bull ground truth with its flat squares marked measured (the binding test's input) the default of 3 drops 3 as not converged and 8 drops 2. No synthetic scene of `bench/tests/fill_surface_gaps.rs` was found that needs more than two fits (a flat plane at 0° to 50° of tilt, and a Gaussian bump of 0.03 to 0.6 units high and 0.12 to 0.35 wide between two patches, were tried), so a test that the default settles such a fill-in needs a scene built for it.
- Proposed fix: raise the default `max_fits` to 8 and restate it in the places above, with a test scene whose fill-in needs more than three fits, then measure the dino tables again with `scripts/fill_surface_gaps_measurements.py dino`.
- Effort: small to medium (the default and its five restatements; the test scene is the larger part).
- Risk: low; a fill-in that does not settle costs up to five more fits.
