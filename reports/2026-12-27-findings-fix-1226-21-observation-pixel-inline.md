# Findings: fix-1226-21-observation-pixel-inline

Findings made while making the viewer read an observation's pixel from the
reconstruction's inline keypoint before its `.sift` file, on branch
`fix-1226-21-observation-pixel-inline`, outside that change.

## GUI

**Track View reads `.sift` files that nothing in it uses**

- **Location:** `cache_track_view_sift` and `cache_selected_point_sift` in
  [`dock.rs`](../crates/sfm-explorer/src/dock.rs), and the sentence of
  [track-view.md](../specs/gui/track-view.md) that starts "In Viewed mode the
  dock fills the SIFT cache".
- **Problem:** On every frame that draws Track View in Viewed mode, the dock
  calls `ensure_sift_cached` for each image of the selected point's track on a
  `sift_files` reconstruction. No code of Track View or of the viewed track
  reads `AppState::sift_cache`: the viewed track takes its pixels from the
  inline keypoints (`track_of_point`). The other readers of the cache (the
  track rays, Image Detail, `get_point`, the bench's feature steps) fill it
  themselves. So the reads give nothing, and where a `.sift` file is missing
  each frame looks for it again and logs a warning. Read in the code, not run.
- **Proposed fix:** Remove both functions and their call, and the sentence in
  the spec.
- **Effort:** Small.
- **Risk:** Low.
