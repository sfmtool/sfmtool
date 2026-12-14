# Findings: colour-model-viewer-edit

Findings made while adding the viewer's colour model edits (*Calibrate Colour
Model*, *Calibrate Images Not Calibrated* and *Drop Colour Model*, with their
MCP tools) on branch `colour-model-viewer-edit`, outside that change.

## Spec

**background-tasks.md's list of operations is several operations short**
- Location: `specs/gui/background-tasks.md`, the paragraph above § "Two
  queues" that begins "An **operation** is the kind of work".
- Problem: it says "The twenty-three operations are `Open` …; the eight
  whole-value edits, …" and names them, but `background::Operation::ALL` in
  `crates/sfm-explorer/src/background/mod.rs` holds 36 operations, 5 of them
  quiet, so 31 that are not. Before this branch it held 33, 28 not quiet: the
  paragraph already left out `Load demo data`, `Refine all normals`, `Fill
  surface gaps`, `Add images` and `Masked plane normal`, among others, and this
  branch adds three more (`Calibrate colour model`, `Calibrate images not
  calibrated`, `Drop colour model`) to the table below it but not to the
  paragraph. A count written in words beside a list that the code owns goes
  stale, as `mcp/tests/catalog.rs` says of the tool count, and here no test
  reads it back. The table under § "Two queues" is right: a test holds it to
  `Operation::ALL`.
- Proposed fix: replace the count and the list with a sentence that points
  at the table, or list the operations by family without a count; or add a
  test that reads the count back, as the tool count's is read.
- Effort: small.
- Risk: low; prose only.

> _Status (2026-12-14): **Done** — the paragraph now points at the table
> under § "Two queues", which a test holds to `Operation::ALL`, and names
> each kind of operation by example rather than listing them with a count;
> the glossary's **quiet task** entry, whose list of quiet operations left
> out `Build mipmaps`, points at the same table, branch
> `fix-1214-06-background-tasks-operation-list`._
