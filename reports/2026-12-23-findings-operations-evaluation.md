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
  proposes one binding that runs any op in place of this one, which would fix it
  too. The binding is also one of the sites listed under "Give whole-file I/O
  and the solver entry points a `&Progress`" in
  [`2026-12-21-hygiene-audit.md`](2026-12-21-hygiene-audit.md).
- **Effort:** S. **Risk:** low.

> _Status (2026-12-23): **Done** — `sfmtool.ops.run` runs the op in place of the
> removed `EditedReconstruction.prune_covered_observations`. It takes
> `progress=None`, reports the op's phases through it and raises
> `InterruptedError` when it is cancelled, and Ctrl+C stops it with or without one,
> so it stops `sfm xform --prune-covered-observations` too, branch
> `op-run-python`._
