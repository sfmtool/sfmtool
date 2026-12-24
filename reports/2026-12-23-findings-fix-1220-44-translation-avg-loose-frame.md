# Findings: fix-1220-44-translation-avg-loose-frame

Findings made while changing how `average_translations` tells which frames a
graph fixes, on branch `fix-1220-44-translation-avg-loose-frame`, and outside
that change.

## Hygiene

**Scale the centres of `average_translations` with the weights of the gauge that sets the scale** (low priority)
- Location: `crates/sfmtool-core/src/geometry/translation_averaging.rs`, `average_translations`, `let k = part.w.iter().sum::<f64>() / along`; `specs/core/geometry/translation-averaging.md`, "The objective".
- Problem: the spec and the doc comment give the scale gauge as `sum_ij w_ij d_ij . (c_j - c_i) = sum_ij w_ij`, "the weighted mean baseline projects to one". From the second round on, the left side is taken with the reweighted weights and the right side with the caller's, so the weighted mean baseline is more than one, by the ratio of the two sums. Only the overall scale is affected, which is a gauge. On an exact graph the residuals are round-off, so the scale is set by round-off as well: two frames joined by one edge can come back about two apart instead of one.
- Proposed fix: sum the same weights on both sides. The scale of every result of more than one round changes, and nothing else does.
- Effort: low.
- Risk: low.
