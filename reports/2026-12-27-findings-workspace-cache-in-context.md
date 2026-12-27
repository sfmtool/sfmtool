# Findings: workspace-cache-in-context

Findings made while giving every op run the workspace cache in its context, on branch
`workspace-cache-in-context`, and outside that change.

## Hygiene

**No test fails when the viewer gives a node the cache of another workspace**
- Location: `AppState::workspace_cache` in `crates/sfm-explorer/src/sift_index.rs`; the test `a_run_receives_the_one_cache_of_the_node_s_workspace` in `crates/sfm-explorer/src/state/edits/run_op/tests/context.rs`.
- Problem: `workspace_cache` returns the kept cache whose directory is the one asked for, and makes one when none is kept. With its lookup changed to ignore the directory and return any kept cache, that test and the 29 lib tests whose names contain `sift_index` still pass, because the state of each holds one cache only. The rest of the suite was not run against that change. A run would then look for, and build, a SIFT index in the wrong workspace. The lookup came with the change that built the index on demand. This is a gap under [the standard that tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail): the rule that one cache is kept per workspace has no assertion that fails when two workspaces share one.
- Proposed fix: a lib test that asks `workspace_cache` for two different temporary directories and asserts that the two caches differ and that each is of its own directory, and that a second request for either returns the kept one.
- Effort: small.
- Risk: low: a test only.
