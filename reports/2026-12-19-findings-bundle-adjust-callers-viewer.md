# Findings: bundle-adjust-callers-viewer

Findings found while making the change on the branch
`bundle-adjust-callers-viewer` (step 3b of
`specs/drafts/bundle-adjustment-inclusion.md`: the viewer's Bundle Adjust
dialog and the MCP tool `bundle_adjust` on the adjustment in passes, with the
passes' lists in the Action Log and the tool's reply).

## GUI

**The passes' list rows can be cut from a long adjustment's breakdown**

- **Location:** `ActionLog::capped` in
  [`crates/sfm-explorer/src/action_log/mod.rs`](../crates/sfm-explorer/src/action_log/mod.rs),
  and the rows `AdjustedPasses::rows` adds at the end of the bundle
  adjustment's job in
  [`crates/sfm-explorer/src/state/edits.rs`](../crates/sfm-explorer/src/state/edits.rs).
- **Problem:** An entry's breakdown keeps its first `DETAIL_EVENTS` (128)
  rows and drops the rest. The bundle adjustment writes the lists of what the
  passes set aside as its last messages, so on a run whose breakdown is longer
  than 128 rows they are the rows dropped, and the entry then counts items it
  no longer lists. Phases fold, but each pass adds about three message rows
  and a scanlines race more, so eight passes with a race on several cameras
  come closer to the cap than the demo's three passes. Not confirmed by
  running: no run that reaches the cap was made.
- **Proposed fix:** Keep the operation's closing messages when the cap cuts
  (for example, keep the first rows and the last few messages at depth 0), or
  have the job write its list rows before the core function's messages, which
  would read out of order.
- **Effort:** Small.
- **Risk:** Low; the cap is shared by every operation's entry, so a change
  to it needs the Action Log's own tests of the cap.

## Spec

**"The end of its schedule" for a race's winner under the passes**

- **Location:** `ScanlinesStop::winner_cost` in
  [`crates/sfmtool-core/src/reconstruction/bundle_adjust.rs`](../crates/sfmtool-core/src/reconstruction/bundle_adjust.rs);
  [`specs/core/reconstruction/bundle-adjust.md`](../specs/core/reconstruction/bundle-adjust.md)
  § "Stopping the trailing solve early" ("each to the end of its schedule",
  "the winner's cost at the end of its schedule");
  [`specs/gui/edits/bundle-adjust.md`](../specs/gui/edits/bundle-adjust.md)
  § "The Action Log" and
  [`specs/gui/mcp-server.md`](../specs/gui/mcp-server.md)
  § "`resect_camera_image` / `bundle_adjust`", which repeat it; the doc of
  `scanlines_clause` in `crates/sfm-explorer/src/state/edits.rs`.
- **Problem:** Under the passes, which every caller of the reconstruction-level
  adjustment but the Python binding now runs, each solve of a race is one plain
  solve, not a run of a schedule, so "the end of its schedule" describes only
  the path under an explicit `schedule`. The standard that a spec describes
  what the code is ([`specs/STANDARDS.md`](../specs/STANDARDS.md)) is not
  broken outright, since the schedule path still exists, but the words name the
  path no viewer run takes.
- **Proposed fix:** Say "at the end of its solve" (or "of its final round")
  in those places, which holds on both paths; drop the schedule wording with
  the schedule in step 4.
- **Effort:** Small.
- **Risk:** None; wording only.
