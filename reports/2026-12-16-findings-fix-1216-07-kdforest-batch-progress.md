# Findings: fix-1216-07-kdforest-batch-progress

Findings made while giving the in-memory `KdForest`'s unordered batch
searches, `calibrate_max_leaf_checks` and the `KdForest.query` binding a
`Progress` on the branch `fix-1216-07-kdforest-batch-progress`. The findings
below are outside that change.

## Hygiene

**The file-backed forest's batch searches take no `Progress`**

- **Location:** `crates/sfmtool-core/src/features/kdforest/persistent.rs`,
  `LazyKdForest::search_batch_with_distances`,
  `search_batch_with_distances_ordered` and `search_batch_with_stats`; the
  `LazyKdForest.query` and `query_with_stats` bindings in
  `crates/sfmtool-py/src/spatial/kdf.rs`, which run `search_batch_with_stats`
  over every row they are given; and the `NeighborIndex` trait's
  `search_batch_with_distances` in `kdforest/neighbor_index.rs`, which the
  resident forest now runs under `Progress::none()` because the trait takes
  none.
- **Problem:** the in-memory forest's three batches and the file-backed
  forest's `self_join_with_distances` take a `&Progress`, but the file-backed
  forest's other batches do not, though a batch over a `.kdf` is the same
  per-query search plus reads of tree chunks and descriptor blocks from the
  file. A `LazyKdForest.query` over a few million descriptors cannot be
  watched or cancelled.
  [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- **Proposed fix:** give the three `LazyKdForest` batches a `&Progress`
  reporting the `descriptor` count as the in-memory batches do, with
  `KdfError::Cancelled` for a cancel; give `query` and `query_with_stats` a
  `progress` run through `progress::run`; and decide whether the
  `NeighborIndex` batch takes one too, which would let
  `constellation_query` pass its caller's down.
- **Effort:** small to medium. **Risk:** low; signatures change at every
  caller, the benches and `persistent/tests.rs` among them.

**The `KdForest` binding's constructor builds with no `Progress`**

- **Location:** `PyKdForest::new` in
  `crates/sfmtool-py/src/spatial/kdforest.rs`, which calls
  `KdForestU8::build(&data, n, dim, params, &Progress::none())` under
  `py.detach`.
- **Problem:** `KdForest::build` takes a `&Progress` and reports the points
  placed, but the Python constructor takes no `progress`, so a build over a
  corpus of a few million descriptors from Python cannot be watched or
  cancelled.
  [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- **Proposed fix:** give `KdForest(...)` a keyword-only `progress=None` run
  through `progress::run`, raising `InterruptedError` for a cancel, and add
  it to the constructor's line in
  `specs/core/features/randomized-kdtree-forest.md` § "Python bindings".
- **Effort:** small. **Risk:** low; the argument is new and optional.
