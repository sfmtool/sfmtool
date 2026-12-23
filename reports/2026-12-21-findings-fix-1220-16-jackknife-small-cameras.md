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
> _Status (2026-12-22): **Done** — the test sets the cancel flag once the wait has asked for its frame and three jobs have started, instead of after 100 ms, and measures the time the cancelled wait takes from that moment, with a limit of 20 s in place of 5 s. `a_wait_goes_ahead_of_prefetched_frames_and_a_prefetch_replaces_the_last` had the same kind of sleep, 50 ms for a wait to ask for its frame, and now waits for that too, branch `fix-1220-33-pick-images-test-waits`._

**The colour calibration's jackknife gives standard errors too small for consecutive photographs**
- Location: `crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs`, the delete-a-group jackknife behind the vignetting and response keep rules; `specs/core/reconstruction/colour-model.md`, "Consecutive photographs share errors".
- Problem: the jackknife takes the photographs' errors as independent. Consecutive photographs of one part of a scene share errors, which no refit shows. On subsets of the four checked-in ground truths, a test of each subset's curve against the whole file's, with the subset's own covariance, should reject 5%. It rejects about 17% of 510 consecutive runs of 5, 6 and 8 photographs and about 26% of 170 runs of 12, against about 10% and 14% for photographs drawn at random. So a curve that the views do not determine is kept more often than the bar of 5% says. This holds for hashed groups as well, and was so before that branch's change.
- Proposed fix: try groups that are blocks of consecutive photographs for a camera with enough of them, and measure the false-keep rate and the power against the present groups on the same subsets. Change the grouping only if the rate comes down without losing most of the power.
- Effort: medium.
- Risk: medium: it changes which terms are kept on real captures.
