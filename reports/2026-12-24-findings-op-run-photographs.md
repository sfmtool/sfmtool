# Findings: op-run-photographs

Findings made on branch `op-run-photographs` while running Refine All Normals
and Expand All Track Views through `sfmtool.ops.run`, outside that change.

## Hygiene

**`--fill-surface-gaps` on a reconstruction with no patch surface exits 1, not 2**
- Location: `src/sfmtool/xform/_fill_surface_gaps.py`, `FillSurfaceGapsTransform.apply`, the `ValueError` "the reconstruction holds no patch surface".
- Problem: the end of `src/sfmtool/_commands/xform.py` says that a step which finds the chain misapplied to this reconstruction says so as a usage error, which exits with status 2. This refusal names the step that is missing from the chain and is raised as a `ValueError`, so the command exits 1. Reproduced on a copy of the seoul_bull ground truth. The same step exits 2 for a `sift_files` input.
- Proposed fix: raise `click.UsageError`, assert the status in the step's test, and say "usage error" in its command spec.
- Effort: small.
- Risk: low.
