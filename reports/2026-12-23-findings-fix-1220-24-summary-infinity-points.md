# Findings: fix-1220-24-summary-infinity-points

Findings made while leaving points at infinity out of the position statistics
of the `sfm inspect` summary, on branch `fix-1220-24-summary-infinity-points`,
and outside that change.

## Hygiene

**Say in `sfm analyze --z-range` how many observed points are at infinity** (low priority)
- Location: `src/sfmtool/analyze/depth.py`, `print_z_range`, the `Observed:` line and the `Observed points per image` line.
- Problem: both print each image's `observed.count`, which leaves out points at infinity, and nothing in the output says that any were left out, though the file stores their number per image as `observed.infinity_count`. On `test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr`, image 01 prints `n=  86` and 6 more of its observed points are at infinity; the `3D points: 280` line does not say that 14 are at infinity either. The depths themselves are right. [Points at infinity are supported](../specs/STANDARDS.md#points-at-infinity-are-supported), which names points dropped with no count.
- Proposed fix: add `(N at infinity left out)` to an image's `Observed:` line when its `infinity_count` is not zero, and the `(N at infinity)` note to the `3D points` line, as `sfm inspect` prints it; a test on the seoul_bull ground truth.
- Effort: low.
- Risk: low.
