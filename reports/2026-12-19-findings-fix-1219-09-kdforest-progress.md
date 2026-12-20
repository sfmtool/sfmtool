# Findings: fix-1219-09-kdforest-progress

Findings made while giving the file-backed forest's batch searches, the
`NeighborIndex` trait's batch, the `LazyKdForest.query` and
`query_with_stats` bindings and the `KdForest` constructor a `Progress`, on
branch `fix-1219-09-kdforest-progress`. The findings below are outside that
change.

## Hygiene

**The constellation query runs its index batch and its fits with no `Progress`**

- **Location:** `constellation_query`, `constellation_from_keypoints` and
  `constellation_at_pixel` in
  `crates/sfmtool-core/src/features/kdforest/constellation.rs`;
  `search_descriptors` in `crates/sfmtool-core/src/bench/search.rs`, which
  calls `constellation_from_keypoints` inside its `query index` phase; the
  `constellation_query` bindings of `KdForest` and `LazyKdForest` in
  `crates/sfmtool-py/src/spatial/constellation_query.rs`.
- **Problem:** the `NeighborIndex` trait's batch now takes a `&Progress`, but
  `constellation_query` takes none and passes it `Progress::none()`, and its
  three-point affine RANSAC over every candidate image runs with no cancel
  check. `search_descriptors` has a `progress` and says in a comment that the
  forest query "is one call and runs to its end once entered", so a cancel
  waits for the whole query. A RANSAC run and any function that calls one
  that takes a `Progress` are above the threshold in
  [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
  Not done on this branch because `constellation_at_pixel`'s signature, its
  binding and the interface block of `specs/core/features/kdf-constellation-query.md`
  are being changed on branch `fix-1219-08-sift-read-progress`, which gives
  `constellation_at_pixel` a `progress` for its `.sift` read and is not merged.
- **Proposed fix:** once `fix-1219-08-sift-read-progress` is merged, give
  `constellation_query` and `constellation_from_keypoints` a `&Progress`,
  pass it to the trait batch and check it before each candidate image's fit,
  have `constellation_at_pixel` pass its own down, have `search_descriptors`
  pass its `query index` phase, and give the two `constellation_query`
  bindings `progress=None` through `progress::run`.
- **Effort:** small to medium. **Risk:** low; the signatures change at every
  caller, the constellation tests and the bench among them.
