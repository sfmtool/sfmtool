# Findings from `operations-evaluation` (2026-12-23)

Found while evaluating the first op family for
[`specs/drafts/operations.md`](../specs/drafts/operations.md#evaluation-of-the-first-op-family).
Not fixed there, since that change edits specs only.

## Hygiene

### `EditedReconstruction.prune_covered_observations` takes no `progress`

- **Location:** `crates/sfmtool-py/src/reconstruction/edited.rs`,
  `prune_covered_observations`, which passes `&Progress::none()` to core.
- **Problem:** core's `prune_covered_observations` takes a `&Progress`, reports
  through it and can be cancelled. The binding drops all of that, so a Python
  caller sees no progress and cannot stop a run, and
  `sfm xform --prune-covered-observations` has nothing to pass on.
  [`specs/STANDARDS.md`](../specs/STANDARDS.md) § "Long-running functions take a
  `Progress`" asks a binding to take `progress=None`. The checked-in files are
  too small to show the cost: `dino_dog_toy_ground_truth_v01.sfmr`, with 23,432
  observations, takes 0.06 s. The time grows with the observations, and a run
  over about a second needs a reconstruction many times that size.
- **Proposed fix:** take `progress` as the other bindings do and pass it to core,
  with a test that a cancelled run raises. Step 4 of the draft's migration plan
  replaces this binding with one that runs any op, and would fix it there.
- **Effort:** S. **Risk:** low.
