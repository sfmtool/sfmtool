# Findings: fix-1214-08-thumbnail-fill-key

Findings made while making the thumbnail fill hold a `Weak` to the base whose
image names it looked for, rather than the base's address, on the branch
`fix-1214-08-thumbnail-fill-key`. The finding below is outside that change.

## Hygiene

**The thumbnail fill keeps its entries for a closed node**

- **Location:** `crates/sfm-explorer/src/state/thumbnail_fills.rs`,
  `ThumbnailFills::names_checked`, written by `AppState::drive_added_rows`.
- **Problem:** an entry is added for each node the drive sees and nothing
  removes it when the node closes. A `ReconId` is never reused
  (`ReconId::next`), so the entry is never read again. Each one now holds a
  `Weak<SfmrReconstruction>`, which keeps the base's allocation (the `Arc`'s
  counts and the `SfmrReconstruction` struct itself, not its arrays) for the
  rest of the session. The cost per closed node is small; it grows with the
  number of files opened and closed in one session.
- **Proposed fix:** drop the entries of nodes no longer in the scene, either
  in `AppState::close_node` or with a `retain` over the scene's ids at the
  start of `drive_added_rows`.
- **Effort:** small. **Risk:** low.
