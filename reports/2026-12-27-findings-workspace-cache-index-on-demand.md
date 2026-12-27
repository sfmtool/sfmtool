# Findings: workspace-cache-index-on-demand

Findings made while having a run of an op build the SIFT index it needs, on branch
`workspace-cache-index-on-demand`, and outside that change.

## Hygiene

**No test or CI step notices files that a test writes in the checked-in datasets**
- Location: `.gitignore` (`.sfm-mipmaps/`, `.sfm-sift-indexes/` and `/test-data/**/features/`); the test jobs of `.github/workflows/ci.yml`; the four dataset directories under `test-data/images/`, each a workspace by its `.sfm-workspace.json`.
- Problem: a run of an op that reads the SIFT index extracts missing `.sift` files and builds a missing index in the reconstruction's workspace. For a ground truth opened in place, that workspace is its directory under `test-data/images/`. `.gitignore` lists what such a run writes, so plain `git status` does not show it, and no test, script or workflow step looks for it. A test that neither works on a copy nor turns `build_missing` off, as `state_of` in `crates/sfm-explorer/src/state/edits/run_op/tests/expand_all_track_views.rs` does, can pass and leave files that later runs then read, so their results depend on which tests ran before. Such a test breaks [the standard on where tests write](../specs/STANDARDS.md#a-test-writes-only-under-a-temporary-directory-of-its-own), whose check, `crates/sfmtool-core/tests/temp_dirs.rs`, looks for uses of the system temporary directory and not for writes in `test-data`. No test is known to write features or an index there now.
- Proposed fix: after the tests in each CI test job, run `git status --porcelain --ignored test-data`, and fail with its output when it prints anything. A CI checkout starts without ignored files, so any line names something the job wrote. A check in a developer's checkout has to compare the output before and after the tests instead, since the checkout may already hold mipmaps.
- Effort: small.
- Risk: low: the step only reads. It may fail at first on mipmaps that a test already writes there (not checked), which would be a breach to fix.
