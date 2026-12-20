# Findings: fix-1219-16-constellation-query-progress

Findings made while giving `constellation_query` and
`constellation_from_keypoints` a `Progress`, and the `constellation_query`
bindings of `KdForest` and `LazyKdForest` a `progress`, on branch
`fix-1219-16-constellation-query-progress`. The findings below are outside
that change.

## Hygiene

**The origin scan in front of the constellation query takes no `Progress`**

- **Location:** `FeatureSources::image_feature_ids` in
  `crates/sfmtool-core/src/features/kdforest/constellation.rs`, called by
  `constellation_from_keypoints`, and so by `constellation_at_pixel` for an
  indexed image and by the bench's `search_descriptors`.
- **Problem:** the scan resolves the origin of every corpus feature, in chunks
  of 65,536 IDs, to find one image's feature IDs; for `LazyKdForest` that
  reads every origin block of the `.kdf`. The spec
  (`specs/core/features/kdf-constellation-query.md`, "Implementation notes")
  calls it "the one expensive operation here". It takes no `Progress`, so it
  reports nothing and a cancel waits for the whole scan; the query that follows
  it now checks its `Progress`, so a cancel set during the scan is honoured only
  once the scan ends. A pass that reads a whole table of a `.kdf` and runs inside
  a function that takes a `Progress` is above the threshold in
  [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
  How long the scan takes on a large corpus was not measured.
- **Proposed fix:** give `image_feature_ids` a `&Progress`, checked before each
  chunk and counting the features scanned, and have
  `constellation_from_keypoints` split its `Progress` between the scan and the
  query; update the trait's line in the spec's interface block.
- **Effort:** small. **Risk:** low; the method is called only from
  `constellation_from_keypoints`, and no type overrides it.
