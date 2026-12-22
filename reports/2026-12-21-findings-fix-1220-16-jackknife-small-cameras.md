# Findings from branch `fix-1220-16-jackknife-small-cameras`

Findings made while giving each photograph of a small camera its own group
in the colour calibration's jackknife, on branch
`fix-1220-16-jackknife-small-cameras`, outside that change.

## Hygiene

**A test of a cancelled wait fails where the machine is busy, because it gives three workers 100 ms to start**
- Location: `crates/sfmtool-core/src/analysis/pick_images/source/tests.rs`, `a_cancelled_wait_stops_the_workers_promptly`.
- Problem: the test sleeps 100 ms, cancels the wait, and asserts that three jobs ran, one per worker of the pool. Nothing makes the three workers start within the 100 ms. In a run of `cargo test --workspace` on 2026-12-21, on a Windows machine that was also running other builds, it failed with one job run where three were expected. The assertion can fail with no fault in the code it tests, so a failure of it does not say that the pool is wrong.
- Proposed fix: before the flag is set, wait until three jobs have started, reading `ran` in a loop with a limit of several seconds, as `a_wait_goes_ahead_of_prefetched_frames_and_a_prefetch_replaces_the_last` does. The assertions stay as they are.
- Effort: low.
- Risk: low: only the test changes.
