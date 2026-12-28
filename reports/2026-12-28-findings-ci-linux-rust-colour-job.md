# Findings: ci-linux-rust-colour-job

Found while giving the colour tests a `test-linux-rust` job of their own, on
branch `ci-linux-rust-colour-job`, outside that change.

## Hygiene

**`coverage_gaps.py` counts carried-forward coverage as an upload**

- **Location:** `sessions` and `load` in
  [`skills/audit-hygiene/coverage_gaps.py`](../skills/audit-hygiene/coverage_gaps.py).
- **Problem:** The script takes the newest commit whose Codecov `sessions`
  total is at least the number of uploads that `codecov.yml`'s
  `after_n_builds` gives, plus one on `main`. `sessions` also counts the
  `viewer` coverage that Codecov carries forward from an earlier commit. A
  finished pull request commit had 6 sessions when CI made 5 uploads, so a
  commit with one upload missing passes the check. A commit on `main` reaches
  the count before its own `viewer` upload arrives.
- **Suggestion:** Count only the uploads whose type is `uploaded` in Codecov's
  list of a commit's uploads.
