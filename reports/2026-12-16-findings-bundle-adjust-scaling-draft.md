# Findings: bundle-adjust-scaling-draft

Findings made while writing the draft
[`specs/drafts/bundle-adjustment-scaling.md`](../specs/drafts/bundle-adjustment-scaling.md)
on branch `bundle-adjust-scaling-draft`, outside that change.

## Spec

**"Parallel and deterministic" leaves out two serial loops of the normal equations**
- Location: [`specs/core/geometry/bundle-adjustment.md`](../specs/core/geometry/bundle-adjustment.md), "Parallel and deterministic" in "The solve"; the code is `image_info_blocks` and the per-image prior's loop in the `normal equations` phase of `solve_lm` in [`crates/sfmtool-core/src/geometry/bundle_adjust.rs`](../crates/sfmtool-core/src/geometry/bundle_adjust.rs).
- Problem: the spec says the normal equations run on the rayon pool and names the serial parts of the solve as "the inversion of the point blocks, the pins and the triangular solves after the factorization", which "take a few milliseconds". In a solve where some camera releases a per-image parameter, the normal equations phase also runs `image_info_blocks`, a plain loop over the points that forms each released image's data-only block (a 14 × 3 by 3 × 3 by 3 × 14 product per observation in a solve with per-image corrections, about 3·10⁸ multiply-adds on a 333-image reconstruction with 461,633 observations), and the prior's loop over each camera's image pairs. Both are serial and neither is named. Confirmed by reading the code; their time is not measured.
- Proposed fix: name both in the bullet as serial, and say that `image_info_blocks` runs only where a per-image parameter is released; give its time once it is measured (step 1 of the draft's plan). If the draft's proposal 3 moves or parallelises it, the bullet follows that instead.
- Effort: small.
- Risk: none; a spec sentence.
