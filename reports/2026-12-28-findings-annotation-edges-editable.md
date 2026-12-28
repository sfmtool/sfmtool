# Findings: annotation-edges-editable

Findings made while building step 3 of the step plan in
`specs/drafts/geometric-annotations.md` on the branch
`annotation-edges-editable`: the editable edge in core's bench, its steps,
its offered tangent, its commit and its Python bindings.

## Spec

**Python cannot delete a stored measurement or a stored annotation through the bench's code, or delete an image under a bench**

- **Location:** `delete_measurement` in
  `crates/sfmtool-core/src/bench/measurement.rs`, `delete_annotation` in
  `crates/sfmtool-core/src/bench/annotation.rs`, and `Bench::delete_image`
  and `Bench::renumber_images` in `crates/sfmtool-core/src/bench/mod.rs`;
  the bindings are `crates/sfmtool-py/src/bench/measurement.rs`,
  `crates/sfmtool-py/src/bench/annotation.rs` and
  `crates/sfmtool-py/src/bench.rs`.
- **Problem:** `sfmtool.bench` binds `put_measurement` and
  `commit_measurement`, and with this branch `put_annotation`, the edge
  steps and `commit_annotation`, but none of the four functions above: no
  name in `crates/sfmtool-py/src` calls one of them. So Python code that
  works on an `EditedReconstruction` can add and replace a stored row and
  cannot remove one, and it has no row map to follow the items' origins
  with; it can remove a row only by materializing the value and passing
  rebuilt columns to `SfmrReconstruction.clone_with_changes`. This branch
  kept the annotation's bindings to what the measurement's have, as its
  step asked, so the gap now holds for both sections. It breaks no section
  of `specs/STANDARDS.md`; `specs/core/bench/editable-measurement.md`
  § "Python bindings" lists what is bound and does not say that the delete
  is left out, and `specs/core/bench/editable-annotation.md` § "Python
  bindings" does say so.
- **Proposed fix:** bind `delete_measurement(edited, kind, index)` and
  `delete_annotation(edited, kind, index)`, each returning
  `(EditedReconstruction, row_map)` with `None` for the deleted row, and
  `Bench.delete_image(image)` and `Bench.renumber_images(new_indexes)`
  returning the next bench (and, for the delete, the report as a dict), with
  tests beside the existing binding tests, and say in both specs what is
  bound.
- **Effort:** small (four thin bindings and their tests).
- **Risk:** low; nothing existing changes.

**`python-bindings.md` lists three of the nine names `bench/measurement.rs` binds**

- **Location:** the `bench/measurement.rs` row of the source table in
  `specs/python-bindings.md`, and `register` in
  `crates/sfmtool-py/src/bench/measurement.rs`.
- **Problem:** the row names `EditableMeasurement`, `put_measurement` and
  `commit_measurement`. `register` also adds `start_measurement`,
  `default_measurement_label`, `set_measurement_label`,
  `set_stated_distance`, `set_measurement_endpoint` and
  `parse_stated_distance`, which
  `specs/core/bench/editable-measurement.md` § "Python bindings" describes.
  The `bench/annotation.rs` row beside it names every
  function its file binds. Spec drift; it breaks no section of
  `specs/STANDARDS.md`. Found by the auditor of this branch.
- **Proposed fix:** add the six names to the row.
- **Effort:** small (one table row).
- **Risk:** none; text only.
