# Findings: fix-1226-08-colmap-database-kept

A finding made while making `sfm to-colmap-db` and `sfm solve --colmap-dir` keep
the files that are already there, on branch `fix-1226-08-colmap-database-kept`,
outside that change.

## Hygiene

**`sfm solve -o` replaces files the command line does not name**

- **Location:** `_resolve_output_path` in
  [`src/sfmtool/_incremental_sfm.py`](../src/sfmtool/_incremental_sfm.py), for
  both `-i` and `-g`.
- **Problem:** When the mapper returns several models, `-o out.sfmr` puts the
  second in `out-1.sfmr`, the third in `out-2.sfmr` and so on, whatever is
  there. An existing `out-1.sfmr` was replaced, with no message that it had
  existed, in a run whose mapper was made to return its model twice. Whether a
  solve splits into several models is not known before it runs, so a person
  cannot tell that the file is at risk.
- **Proposed fix:** Give each further model the first `out-N.sfmr` that does not
  exist, and print the name as now. A refusal would come only after the solve,
  and would lose its result. Update
  [solve-command.md § Outputs and Multiple Models](../specs/cli/reconstruction/solve-command.md#outputs-and-multiple-models),
  which fixes `N` as the model's rank.
- **Effort:** Small.
- **Risk:** Low. After a repeated solve with one `-o`, `out-1.sfmr` is the
  second model of the earlier solve, so a script that reads it must use the
  printed name.
