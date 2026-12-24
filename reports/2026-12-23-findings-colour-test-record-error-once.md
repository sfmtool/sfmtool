# Findings: colour-test-record-error-once

Findings made while taking the half fits' record errors out of the colour
test's leftover, on branch `colour-test-record-error-once`, outside that
change.

## Hygiene

**Count the noise of the other views once in the colour test's leftover**
- Location: `crates/sfmtool-core/src/reconstruction/inconsistent_colour/statistic.rs` (`model_variance_at`); `crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs` (`residuals_through`, `leftover`); `specs/core/reconstruction/clear-inconsistent-colour.md` § "The statistic", step 4.
- Problem: the expected error multiplies `κ_c²` and `κ_x²` by `f(m)`, the variance of a view less the median of `m` others over one view's, which takes `κ²` as the variance of one view's own error. A held-out residual is itself a view's gain against the median of the point's other views, less the median of those gains over the point, so `κ²` already holds the noise of the other views. On simulated points of `n` views with normal errors and exactly known records, `κ²` is 2.00, 0.49, 1.45, 1.00, 1.21 and 1.12 times the variance of a view's own error at `n` = 2, 3, 4, 5, 8 and 14, where `f(n − 1)` is 2, 1.5, 1.45, 1.30, 1.21 and 1.12. For an even `n` the test therefore applies `f` twice, and a two-view point's leftover term is twice what it should be; for a small odd `n` the residual of the view that is the median is zero, which lowers the figure. A calibration pools points of every view count, so its `κ` is a mixture.
- Proposed fix: have the calibration scale each residual by the factor its point's view count gives, or measure the pooled factor and store it beside `held_out_record_variance_ratio`, so that `κ²` in the test is one view's variance. Compare the flags of the four ground truths before and after.
- Effort: medium.
- Risk: medium: the colour test, its stored form and the masked-plane normal's colour rule read it, and the bar moves with it.

> _Status (2026-12-23): **Done** — the calibration measures the spread of one view's own error, each held-out gain less its point's own term over `√f(n − 1)` for its point's `n` views, and stores it beside the leftover as `held_out_view_spread_common_stops` and `held_out_view_spread_chromatic_stops`; the colour test takes it for `κ_c` and `κ_x`, branch `colour-test-consensus-noise-once`._

**Take the half fits' record errors out of the standard errors of a record**
- Location: `crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs` (`record_standard_errors`); `specs/core/reconstruction/colour-model.md` § "What is kept".
- Problem: an image's standard errors are the larger of its held-out residuals' spread and the pooled leftover, over the square root of its view count. Both hold the errors of the half fits' records, so the squared standard error, and with it `S_p` in the colour test, is about `1 + ρ` times what the views' own errors give, `ρ` being `held_out_record_variance_ratio`. On synthetic calibrations of twelve images, a record's squared error was 0.6 to 0.7 times the squared standard error with 12 views of each image, and 0.8 to 0.9 times with 40; the noise of the other views in the leftover (the finding above) and the pooled floor of the spread are parts of that too. It is a small part of a small term: `S_p` is itself about `1/n_i` of the leftover term. The errors are also stated too small for another reason, that nearby patches share part of the leftover, which the spec says and which has not been measured.
- Proposed fix: divide the spread the errors are read from by `√(1 + ρ)` after the images are decided, for a joint calibration; an image calibrated on its own reads its spread through the settled records, so only its floor needs it.
- Effort: small.
- Risk: low.

> _Status (2026-12-23): **Done** — a joint calibration reads an image's standard errors from the errors of its views alone (without the other views' noise and without the half fits' records' part), over the square root of the views' weight, a view of a point of `n` views counting `1 − 1/n`, not over their number: a record holds some of the noise of its points' other views, up to twice its variance on two-view points, so dividing by the factors the finding names alone would have made the errors too small. The record variance ratio counts views by the same weight. An image calibrated on its own has the ratio taken out of its floor. The images are still judged on the whole leftover, and no decision and no fitted model of the ground truths changed; a view that is the only one of its point with a gain in every channel, which the fit reads nothing from, no longer counts towards calibrating its image, branch `colour-model-record-standard-errors`._

**Keep a phase's end inside its parent's in the grown-plane normal's timing test**
- Location: `tests/rust_bindings/bench/test_bench_normal_rust_bindings.py` (`TestGrownPlaneNormal::test_a_detailed_progress_records_the_phases_and_changes_nothing`); `crates/sfmtool-progress/src/phase_log.rs` (`PhaseLog::record`).
- Problem: the test asserts that each phase's start plus its duration is at most the step's end plus 1 ms, and it failed in one of two full runs of the Python suite on 2026-12-23, with other builds running, by 0.4 ms past that allowance. A phase's start is read from the log's clock when the enter event is recorded, and its duration is timed by the phase's own guard, so the two are read at different moments, and a thread that is descheduled between them puts the sum past the end of the phase around it.
- Proposed fix: assert the nesting from the order and depth of the phases and each duration being at most the step's, which one clock gives, or have the log record the time of each leave and compare those.
- Effort: small.
- Risk: low.
