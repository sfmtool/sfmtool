# Findings: fix-1214-08-thumbnail-fill-key

Findings made while making the thumbnail fill hold a `Weak` to the base whose
image names it looked for, rather than the base's address, on the branch
`fix-1214-08-thumbnail-fill-key`. The finding below is outside that change.

## Hygiene

**The thumbnail fill keeps a closed node's names in flight**

- **Location:** `crates/sfm-explorer/src/state/thumbnail_fills.rs`,
  `ThumbnailFills::names_in_flight`, written and cleared by
  `AppState::drive_added_rows`.
- **Problem:** a `(ReconId, name)` entry is removed only when its row lands
  and the drive finds its node in the scene. A node closed while a read of
  one of its rows runs keeps that entry for the rest of the session, since a
  `ReconId` is never reused (`ReconId::next`). Each entry is one image name.
  Read from the code, not confirmed by running.
- **Proposed fix:** drop the entries of nodes no longer in the scene in the
  same `retain` over the scene's ids that `drive_added_rows` runs on
  `names_checked`.
- **Effort:** small. **Risk:** low.
