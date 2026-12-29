# Findings: workspace-cache-ws-clean

Findings made while adding `sfm ws clean`, on branch
`workspace-cache-ws-clean`, outside that change.

## Hygiene

**`sfm ws upgrade` names a file of an older version twice, and does not group such files**

- **Location:** `read_failure` in
  [`crates/sfmtool-core/src/workspace/upgrade/plan.rs`](../crates/sfmtool-core/src/workspace/upgrade/plan.rs).
- **Problem:** The upgrade report gives each file's path beside its reason and
  groups the files that share a reason, so `read_failure` takes the path out of a
  reader's error by giving the error's source. A `VersionNoLongerRead` error has
  no source and its message holds the path. So the command prints
  `rigs/old.camrig: the current reader refuses it, so it is left as it is:
  rigs/old.camrig is a version 1 .camrig file, …`, and each file of an older
  version has a reason of its own and is not grouped with the others.
  `test_ws_upgrade.py` asserts the repeated path, and
  [ws-upgrade-command.md](../specs/cli/workspace/ws-upgrade-command.md#what-is-not-converted)
  says that the reader's message names the file. Found by reading the code and
  that test.
- **Proposed fix:** Take the reason from the method `reason` that `SfmrError` and
  `SiftError` have, and give `MatchesError`, `CamRigError` and `KdfError` the same
  method. Change the test and the spec with it.
- **Effort:** Small.
- **Risk:** Low.
