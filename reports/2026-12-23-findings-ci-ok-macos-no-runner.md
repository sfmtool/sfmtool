# Findings: ci-ok-macos-no-runner

Finding made while letting `ci-ok` accept macOS jobs that never got a runner,
on the branch `ci-ok-macos-no-runner`, outside that change.

## Hygiene

**`ci-ok` does not notice a job list that leaves out jobs**

- **Location:** `read_run_jobs` in
  [`scripts/ci_no_runner.sh`](../scripts/ci_no_runner.sh), which
  [`scripts/ci_ok.sh`](../scripts/ci_ok.sh) reads.
- **Problem:** If GitHub's API answered successfully but left out some of the
  run's jobs, `ci_ok.sh` would judge the run on the jobs it was given. With a
  stub `gh` whose list held only `ci-ok` and a `total_count` of 20, it passed.
  An empty list fails. The step that `ci_ok.sh` replaced passed on such a list
  too. No real run has been seen to do this, and the step before it still
  fails on a job that `needs` reports as failed.
- **Proposed fix:** Compare the number of jobs listed with the `total_count`
  the API gives, and treat a shorter list as one to read again.
- **Effort:** Small.
- **Risk:** Low.
