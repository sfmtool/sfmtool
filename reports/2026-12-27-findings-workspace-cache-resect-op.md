# Findings from the branch workspace-cache-resect-op

Found while the branch `workspace-cache-resect-op` made *Resect Image* an op that
builds the cluster patches it reads. The findings are outside that change, and the
branch does not fix them.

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

**The held-out resection takes no `Progress`**

- **Location:** `resect_images` and `resect_image_in_place` in
  `crates/sfmtool-core/src/geometry/resect_images.rs`; the binding `resect_images` in
  `crates/sfmtool-py/src/geometry/resect_images.rs` and
  `EditedReconstruction.resect_image_in_place` in
  `crates/sfmtool-py/src/reconstruction/edited.rs`; the caller `ResectImage::run` in
  `crates/sfmtool-ops/src/resect.rs`.
- **Problem:** `resect_images` runs one RANSAC per target over a set of any size, walks
  every observation of the targets and every cluster of the file, and takes no `&Progress`
  ([`specs/STANDARDS.md` § "Long-running functions take a Progress"](../specs/STANDARDS.md#long-running-functions-take-a-progress)).
  It carries the patch surfaces with `&Progress::none()`, and neither binding has a `progress`
  argument. The op therefore reads a cancel only before and after it, and its phase
  `resect` shows no fraction. `specs/gui/background-tasks.md` gives 838 ms for one image; a
  call over many images takes longer.
- **Proposed fix:** give both functions a `&Progress`, check it per target and per block of
  clusters, pass it to `carry_patch_surface_in_place`, give the bindings `progress=None`, and pass
  the op's. The sentences in `specs/gui/edits/resect-image.md` § "The op" and in the
  op's doc comment that say it reports nothing then change.
- **Effort:** small.
- **Risk:** low; the answer must stay bit-identical for the same seed.
