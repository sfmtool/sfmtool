# Findings: bugbash-fix-09-flaky-grazing-test

Findings made while fixing the intermittent failure of
`track_view::body::tests::the_judgement_marks_the_row_whose_ray_grazes_the_patch`
on the branch `bugbash-fix-09-flaky-grazing-test`. That failure came from
Track View's body keying its caches on the address of a track's `Arc`; the
branch makes those keys hold the `Arc`. The findings below are outside that
change.

## Hygiene

**The thumbnail fill remembers a node's base by its address**

- **Location:** `crates/sfm-explorer/src/state/thumbnail_fills.rs`,
  `ThumbnailFills::names_checked` and `AppState::drive_added_rows`
  (`Arc::as_ptr(base) as usize`).
- **Problem:** the same hazard the branch fixed in Track View's body, a cache
  that can read as current for a value it was never computed from. The
  map keeps the address of the `Arc<SfmrReconstruction>` base whose image
  names were last looked for, not the `Arc`. Once that base is dropped (an
  edit that rebuilds the base, then an undo history that lets the old one go),
  the allocator can put a new base at the same address, and the drive then
  skips the new base's names, so an image added there keeps the grey
  placeholder. Not confirmed by running: a base is a large allocation, so
  reuse at the same address is less likely than it was for a track, but
  nothing rules it out. `track_view/recent.rs` already holds its `Arc` for
  this reason.
- **Proposed fix:** keep the `Arc` (or a `Weak` and compare with
  `Weak::ptr_eq` while it upgrades) in `names_checked` and compare with
  `Arc::ptr_eq`.
- **Effort:** small. **Risk:** low; holding the `Arc` keeps one old base
  alive until the next drive sees the new one, or a `Weak` keeps none.

> _Status (2026-12-14): **Done** — `names_checked` holds a `Weak` to the base
> and compares it with the node's base by pointer; the `Weak` keeps the
> allocation, so no new base can take its address, and keeps none of the
> base's arrays, which an `Arc` would keep for a closed node since nothing
> removes its entry (recorded in that branch's findings file). A test checks
> that the entry holds a `Weak` and no `Arc`, branch
> `fix-1214-08-thumbnail-fill-key`._

**An MCP transport test times out on a loaded machine**

- **Location:** `crates/sfm-explorer/src/mcp/tests/server.rs`,
  `running_server` and `a_tool_call_reaches_the_gui_thread_and_comes_back`.
- **Problem:** the stand-in GUI thread builds `two_reconstructions()` before
  it reads the first request, and the server answers a tool call that waits
  more than 10 seconds with "The viewer did not answer within 10 seconds". On
  this branch's reproduction runs, three copies of `cargo test -p sfm-explorer
  --lib -- --test-threads 64` at once on a 32-thread machine, the test failed
  that way once in 20 suite runs. Its failure then reports a transport fault that is not there. The cause
  (fixture build time against the 10-second answer limit) is read from the
  code, not confirmed by instrumentation.
- **Proposed fix:** build the state before starting the server, or have the
  test wait for the stand-in GUI thread to report it is ready before the
  first POST, so the 10 seconds measure only the round trip.
- **Effort:** small. **Risk:** low.
