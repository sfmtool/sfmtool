# Findings: fix-1214b-32-generic-median

Findings made while making `sfmtool_core::numeric`'s medians and quantiles
generic over `f32` and `f64`, on branch `fix-1214b-32-generic-median`,
outside that change.

## Hygiene

**The frame-pair step widens `f32` positions to `f64` with no reason left**
- Location: `crates/sfmtool-core/src/analysis/pick_images/frame_pair.rs` (`match_frame_pair_positions`, the `lengths` it takes the median of, and the `widen` helper), and `specs/core/analysis/frame-pair-matching.md` § "Determinism and precision".
- Problem: each match's two `f32` positions are widened to `f64` for the displacement whose median is the pair's step. The module docs gave the reason as "`numeric::median` takes `f64`", which is no longer true; this branch rewrote the reason as "the step it gives is `f64`", which says what the code does rather than why the precision is needed. [STANDARDS.md § "Numeric precision is the smallest the use justifies"](../specs/STANDARDS.md#numeric-precision-is-the-smallest-the-use-justifies) asks for the smallest precision the use justifies, with the reason stated. An `f32` `hypot` of pixel displacements under a few thousand pixels is good to about `10^-7` of the length, far below the step thresholds `pick-images` compares with.
- Proposed fix: compute the displacements and their median in `f32` and widen only the step, then check `pick-images`' tests and a pick on the test-data captures for unchanged picks; or state a reason the `f64` is needed.
- Effort: small.
- Risk: low; a step at a rounding boundary of `density`'s `round` could move one pick.
