# Findings: fix-1220-60-colmap-model-errors

Findings made while naming the COLMAP camera models that sfmtool does not read,
on branch `fix-1220-60-colmap-model-errors`, and outside that change.

## Tests

**Two tests that wait a fixed time for a SIFT extraction can fail in a full test run on a busy machine**

- **Location:** `a_prefetched_frame_is_written_without_a_wait` in
  [`crates/sfmtool-core/src/analysis/pick_images/source/tests.rs`](../crates/sfmtool-core/src/analysis/pick_images/source/tests.rs),
  which waits 60 s (`HANG`); and
  `sift_files::tests::a_build_writes_every_file_where_the_node_looks_and_pushes_no_version`
  in `crates/sfm-explorer`, whose wait in
  [`background/mod.rs`](../crates/sfm-explorer/src/background/mod.rs) gives up
  after 120 s without a message.
- **Problem:** Both failed in one `cargo test --workspace` on Windows, while
  pytest and other builds ran beside it. Alone, each takes about a second:
  311 runs of the first and 157 of the second all passed. The extraction runs on
  the global rayon pool, which every test of the program shares, so its work can
  wait behind other tests' long parallel jobs. That is the likely cause, read
  from the code and not proved.
- **Proposed fix:** Have these tests wait for something that does not depend on
  how busy the pool is: run the extraction on a pool of the test's own, or
  replace it with a source that does no work. First check whether an extraction
  in the viewer or in `sfm pick-images` can be held back in the same way by
  other work of the same process.
- **Effort:** Small.
- **Risk:** Low.
