# Findings: fix-1216-20-fill-surface-gaps-script

Findings made while adding the script that reproduces the tables of
`specs/core/bench/fill-surface-gaps-measurements.md`, on branch
`fix-1216-20-fill-surface-gaps-script`, outside that change.

## Spec

**The dino tables of the fill-surface-gaps measurements no longer match the code**
- Location: `specs/core/bench/fill-surface-gaps-measurements.md` § "The dino ground truth" and § "A second run"; the figures the design spec `specs/core/bench/fill-surface-gaps.md` § "Why it is shaped this way" cites from them (3,594 pairs for 992 sites, 13,905 for 244).
- Problem: `scripts/fill_surface_gaps_measurements.py dino` on the tree at 679f7fd14 (2026-12-16) gives figures that differ from the ones measured at #1549. Two runs printed the same figures. `--to-patch-surfaces --refine-normals` now leaves 1,237 measured surfaces, not 1,239. The first run has 3,583 candidate pairs, 992 sites and 900 fill-ins, not 930; it drops 61 for too few views, 28 as not converged (5 before) and 3 for a small mask. 851 of the 900 agree with both neighbours within `|z| ≤ 3` (94.6%, was 97%). 3.9% of the sides are over `|z| = 3` (was 1.7%), and the `|z|` 90th and 99th percentiles are 1.96 and 5.16 (were 1.43 and 3.60). The worst fill-ins are between points 1128 and 1131 (`z` 9.1 and 13.8), 217 and 218, and 1078 and 1079, not 124 and 125. The second run has 13,499 pairs, 273 sites and 189 fill-ins. The spec's conclusions still hold in direction, but the agreement is measurably worse and the not-converged drops have grown more than fivefold. Which change between #1549 and now moved them (the normal refinement, a bench step or the fit) was not found; #1621, which scores a measured surface by its mask, and #1623, which turns a grazing bench row out, are among the changes to the bench since.
- Proposed fix: find the change that raised the not-converged drops and the share of sides over `|z| = 3`, and decide whether it is a regression. Then either fix it, or re-measure both sections with the script and restate their figures and conclusions, together with the ratios that `fill-surface-gaps.md` cites.
- Effort: medium (a bisection over a 2-minute run, or a re-measurement and a rewrite of two sections).
- Risk: low for the spec; the regression question decides the rest.
