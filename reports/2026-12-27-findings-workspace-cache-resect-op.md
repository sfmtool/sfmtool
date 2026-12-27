# Findings from the branch workspace-cache-resect-op

Found while the branch `workspace-cache-resect-op` made *Resect Image* an op that
builds the cluster patches it reads. The finding is outside that change, and the
branch does not fix it.

## Hygiene

**A test of Ctrl+C during another thread's mipmap build passes or fails by the speed
of the machine**

- **Location:** `tests/rust_bindings/photographs/test_photograph_cache_rust_bindings.py`,
  `test_a_read_waiting_on_another_thread_s_build_answers_ctrl_c_before_it_ends`, with
  its helper `_answer_while_another_builds`.
- **Problem:** the test repeats a trial until the other thread's build is cancelled, up
  to ten times, and asserts that the last trial ended `("cancelled", "interrupted")`. A
  build looks at its cancel flag only between its stages, so one that is in its last
  stage when the waiting read answers ends as `built`. The docstring says so and gives it
  as the reason for the ten trials. On a CI macOS Python job (pull request #1933, run
  52165709337, attempt 1), whose change touches nothing the test reads, all ten trials
  ended `("built", "interrupted")`: each build finished 0.02 to 0.19 s after the signal,
  before the cancel reached it. The reads had answered the signal, and the test failed.
- **Proposed fix:** make one trial decide, by a build that is long enough, or by holding
  the build at a stage until its cancel flag is set. The repeats and the timing notes in
  the docstring can then go.
- **Effort:** small to medium; holding a build at a stage may need a hook, such as the
  `on_event` callback of the building thread's `Progress`.
- **Risk:** low, tests only. The test must still fail for a read that answers the signal
  only once the build has ended.
