# Findings: fix-1220-20-covisibility-index-errors

Findings made while changing the covisibility queries to return errors for
out-of-range image indexes, on branch `fix-1220-20-covisibility-index-errors`,
and outside that change.

## Hygiene

**Keep `DisplacementNeighborhood`'s count of member pairs from overflowing** (low priority)
- Location: `crates/sfmtool-core/src/features/cluster_match/covisibility/displacement.rs`, `PairAccum::disp_n` and its `e.disp_n += 1` in `from_clusters`.
- Problem: `disp_n` is a `u32` that counts every accepted cross-image member pair of an image pair, and a cluster with `a` members in one image and `b` in the other adds `a·b`. One cluster of 131,072 members, half in each of two images, reaches 2³²: a debug build panics on the addition, and a release build wraps and divides the sums by the wrong count. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics). The cluster matcher caps a cluster at a few members, so only hand-built arrays reach it. Worked out from the code, not run.
- Proposed fix: a `u64` is the direct fix, and it grows `PairAccum` from 32 to 40 bytes: on 300,000 clusters over 1,500 images the build's best time went from 76.5 ms to 80.1 ms. Refusing input whose clusters could reach the count, with a check over `cluster_starts` before the loop, would leave the loop as it is.
- Effort: low.
- Risk: low.
