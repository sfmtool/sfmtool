# Findings: fix-1212-06-cancel-tests-known-point

Findings found while making the change on the branch
`fix-1212-06-cancel-tests-known-point` (the patch-kernel, cluster-patch,
cloud-build and `rotation_init` binding tests cancel through
`cancel_as_called`).

## Hygiene

**The `on_event` cancel test of `_replay` rests on the calling thread waking within 0.2 s**

- **Location:** `tests/rust_bindings/progress/test_progress_rust_bindings.py`,
  `test_cancel_stops_a_call_and_the_progress_stays_cancelled` (the script
  from `_counting(100)`, 100 counts with a 2 ms sleep after each).
- **Problem:** The test cancels from `on_event` at the count `3` and asserts
  that the call raises `InterruptedError` with fewer than 100 counts done. A
  `Progress` with a handler runs the call on a thread of its own, and the
  calling thread calls the handler only when it wakes for queued events
  (`crates/sfmtool-py/src/progress/run.rs`), so the cancel reaches the
  replay only after the event has been delivered. The whole script takes
  about 0.2 s, so when a loaded machine runs the calling thread that late,
  the replay ends first and the call returns normally. That is the timing the
  four binding tests of the finding "Cancel the patch-kernel and
  cluster-patch binding tests at a known point" in
  `2026-11-13-hygiene-audit.md` rested on. The test exists to check the
  cancel from `on_event` itself, so it cannot move to `cancel_as_called`.
  Not seen to fail; not confirmed by running under load.
  [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail)
  (a test made to pass by the order work happens in).
- **Proposed fix:** Give the replay a script step that waits, with a time
  limit, until the call's `Progress` is cancelled, and put it after the count
  `3`, so the replay cannot run past the cancel however late the handler
  runs; or make the script long enough that no load reaches it (a stopped
  run costs the same whatever the script's length).
- **Effort:** Low.
- **Risk:** Low.
