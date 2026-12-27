# Findings: fix-1226-09-outputs-not-replaced

Findings made while making `sfm align`, `sfm to-colmap-bin` and the further
models of `sfm solve -o` replace no existing file, on branch
`fix-1226-09-outputs-not-replaced`, outside that change.

## Hygiene

**`sfm solve -o` naming a directory, or a path below a file, fails only after the solve**

- **Location:** the `--output` option in
  [`src/sfmtool/_commands/solve.py`](../src/sfmtool/_commands/solve.py), and
  `recon.save(output_path)` in `_save_reconstructions` of
  [`src/sfmtool/_incremental_sfm.py`](../src/sfmtool/_incremental_sfm.py).
- **Problem:** The path is first used when the first model is saved. With `-o`
  naming an existing directory `d.sfmr`, or `f/x.sfmr` where `f` is a file, the
  save raises an error, so the result of the solve is lost, unless
  `--colmap-dir` kept the mapper's models. That the save fails on both paths was
  confirmed by calling it; that nothing checks the path earlier was read from
  the code, not confirmed by a solve.
- **Proposed fix:** Refuse both before any work, with `is_below_a_file` from
  [`_output_directory.py`](../src/sfmtool/_output_directory.py) and `is_dir`, as
  `require_writable_database_path` in
  [`db_output.py`](../src/sfmtool/colmap/db_output.py) does.
- **Effort:** Small.
- **Risk:** Low. Only a solve that cannot save its result is refused.

**On Linux, a `..` after a missing directory hides a full output directory from the checks**

- **Location:** `_held_names` and `require_no_rig_output` in
  [`src/sfmtool/_output_directory.py`](../src/sfmtool/_output_directory.py).
- **Problem:** On Linux, `new/../out` does not exist while `new` is missing, so
  `output_directory_problem` and `require_no_rig_output` accept it when `out`
  holds files. Making the directory with its parents then makes `new`, and the
  path names `out`. Confirmed on Linux by calling both functions and then
  `Path.mkdir(parents=True, exist_ok=True)`; no command was run. Windows removes
  the `..` before it looks, so it is not affected. `require_files_absent`, in the
  same file, resolves the path first and refuses it.
- **Proposed fix:** Resolve the directory at the start of both, as
  `require_files_absent` does.
- **Effort:** Small.
- **Risk:** Low.
