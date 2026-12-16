# Findings: fix-1214b-29-background-floor-progress

Findings made while giving `background_floor_clusters` a `&Progress` on the
branch `fix-1214b-29-background-floor-progress`. The finding below is outside
that change.

## Hygiene

**The in-memory forest's unordered batch searches take no `Progress`**

- **Location:** `crates/sfmtool-core/src/features/kdforest/mod.rs`,
  `KdForest::search_batch` and `KdForest::search_batch_with_distances`; the
  `KdForest.query` binding in `crates/sfmtool-py/src/spatial/kdforest.rs`,
  which runs `search_batch_with_distances` over every row it is given.
- **Problem:** `search_batch_with_distances_ordered` now takes a `&Progress`
  because a batch over a whole corpus is seconds of work, but the two
  unordered batches run the same per-query search over a batch of any size
  through a private helper called with `Progress::none()`, and
  `KdForest.query` takes no `progress`. A `query` over a corpus of a few
  million descriptors cannot be watched or cancelled.
  [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- **Proposed fix:** give both batches a `&Progress` and update their callers
  (`calibrate_max_leaf_checks`, the `NeighborIndex` impl, the constellation
  query, pick-images' frame pair, the benches), and give `KdForest.query` a
  `progress` run through `progress::run`.
- **Effort:** small to medium. **Risk:** low; signatures change at every
  caller.
