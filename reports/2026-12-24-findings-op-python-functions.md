# Findings: op-python-functions

Findings made on branch `op-python-functions` while giving each op a function
in `sfmtool.ops`, outside that change.

## Hygiene

**`test_checkout_describe_reads_a_real_checkout` can fail on a loaded machine**
- Location: `tests/test_version_command.py`, `test_checkout_describe_reads_a_real_checkout`; `src/sfmtool/_version.py`, `_git` and `GIT_TIMEOUT_S`.
- Problem: the test failed once in two full runs of the Python suite, with the workspace's Rust tests running beside it: its second `checkout_describe` returned `None` where `v0.3-0-g3a0655c-dirty` was expected. `checkout_describe` returns `None` when git runs longer than `GIT_TIMEOUT_S`, which is the likely cause. The cause is not confirmed, since `_git` returns `None` for a git that fails or cannot start too, and does not say which happened.
- Proposed fix: have the test set a `GIT_TIMEOUT_S` as long as the 30 s it allows its own git calls.
- Effort: small.
- Risk: low.
