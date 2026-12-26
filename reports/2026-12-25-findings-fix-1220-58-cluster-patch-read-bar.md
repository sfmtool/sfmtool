# Findings from branch `fix-1220-58-cluster-patch-read-bar`

Findings made while giving the read of the cluster patches in *Find Nearby
Tracks* and *Create Track Here* a share of the progress bar, on branch
`fix-1220-58-cluster-patch-read-bar`, outside that change.

## Hygiene

**Some stages with a share of the bar never report its end**
- Location: `covered_by_finer` in `crates/sfmtool-core/src/analysis/covered_by_finer.rs` (all three stages), `prune_covered_observations` in `crates/sfmtool-core/src/reconstruction/prune_covered.rs` (the overlay fold, the measurement and the write), `retriangulate_points` in `crates/sfmtool-core/src/reconstruction/triangulation/retriangulate.rs` (the gather and the solve), `cross_triangulate` in `crates/sfmtool-core/src/analysis/alignment/cross_triangulation.rs` (all three stages), the write-back of `expand_track_views`, `refit_points` and `fill_surface_gaps` in `crates/sfmtool-core/src/bench/`, the seed baseline of `rotation_init` in `crates/sfmtool-core/src/geometry/rotation_init.rs`, the atlases of `crates/sfmtool-core/src/web_export.rs`, and the switch in `crates/sfm-explorer/src/state/edits/switch_camera_model.rs` (`p_switch`).
- Problem: each splits its range between its stages, but these stages send no fraction and no caller calls `set_fraction(1.0)` on their shares, which `specs/gui/operation-progress.md` § "What the weights are, and are not" says is what moves the bar at the end of a silent stage. So the weights have no effect. A prune sends no fraction at all. A retriangulation sends none before its write, which counts only where the points hold patch surfaces, so its first 0.85 is never shown. A camera model switch followed by a retriangulation adds a share of 0.1 that is never shown. The write-backs of `expand_track_views` and `refit_points` also hand the calls inside them the whole run's `progress` rather than `p_write`, so a count there is mapped to the whole range. Found by reading every `split` in core and the viewer outside bundle adjustment and the colour test and model; not every stage whose callee reports was followed to its end, so the list may not be complete.
- Proposed fix: call `set_fraction(1.0)` on each of these shares when its stage returns, or have the stage count its rows. Do the core functions before the switch: with only the switch's share reported, the Background Tasks panel would show a bar standing at 0.1 through the retriangulation instead of the sliding band it shows for an operation that reports nothing.
- Effort: low.
- Risk: low; only the bar changes.
