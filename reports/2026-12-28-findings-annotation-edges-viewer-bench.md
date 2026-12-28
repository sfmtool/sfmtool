# Findings made on the branch `annotation-edges-viewer-bench`

Findings made outside the change while building the listing and reading
part of step 4 of `specs/drafts/geometric-annotations.md` on the branch
`annotation-edges-viewer-bench`: the Scene tree's Annotations group and the
MCP tools `list_annotations` and `get_annotation`.

## Spec

**The Action Log's table of entries lists no row for a selected measurement
or a selected endpoint**

- **Location:** `specs/gui/action-log.md`, the table of entries, the
  `Selection` rows (`reconstruction`, `image`, `camera intrinsics`, `point`);
  `crates/sfm-explorer/src/state.rs`, `AppState::select_measurement` and
  `AppState::select_endpoint`.
- **Problem:** `select_measurement` records `Selected distance #{n} in
  {label}` under the run `measurement`, and `select_endpoint` records
  `Selected endpoint {A|B} of distance #{n} in {label}` under the run
  `measurement endpoint`. The table lists the `Deselected measurement` and
  `Deselected endpoint` texts and neither of the two `Selected …` rows, nor
  their runs, so the table is not every entry the viewer writes. The spec is
  wrong and the code is right.
- **Proposed fix:** add two `Selection` rows to the table, with the runs
  `measurement` and `measurement endpoint`, their texts and their sources
  (User / MCP, since `select_measurement` reaches both).
- **Effort:** small, a spec edit.
- **Risk:** none.
