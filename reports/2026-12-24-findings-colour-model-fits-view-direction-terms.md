# Findings from colour-model-fits-view-direction-terms

Found while making the change on the branch
`colour-model-fits-view-direction-terms`, which fits the view-direction terms in
the joint colour calibration.

## Hygiene

### A `pick_images` source test once waited over 60 seconds for its frames

- Location: `an_image_that_cannot_be_read_is_an_error_naming_the_frame` in
  `crates/sfmtool-core/src/analysis/pick_images/source/tests.rs`.
- Problem: in one `pixi run cargo test --workspace` on Windows, on 2026-12-24
  and with other builds running on the machine, the test failed because its
  `wait` did not return within 60 seconds. A second run of the workspace passed, and the
  test alone passed 25 times of 25 in 0.13 to 0.48 seconds each. The comment on
  `HANG` says that only a fault takes 60 seconds, however busy the machine is,
  so either a wait on the `WorkerPool` can hang, or an extraction can wait that
  long for threads that other tests of the same process hold. Which of the two
  it was is not confirmed.
- Proposed fix: run the test in a loop beside the rest of the `sfmtool-core`
  library tests, and on a failure write out the pool's state and what each
  worker is doing. Correct the pool if a wait hangs, and the comment and the
  limit if the extraction is only slow.
- Effort: medium, since the failure is rare.
- Risk: low.
