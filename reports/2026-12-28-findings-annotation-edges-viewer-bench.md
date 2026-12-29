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

## Hygiene

**No test reads the hover text of a Measurements row of the Scene tree**

- **Location:** `crates/sfm-explorer/src/scene_graph/measurements.rs`,
  `row_hover`; `crates/sfm-explorer/src/scene_graph/tests.rs`.
- **Problem:** `row_hover` builds a Measurements row's hover text: a line per
  endpoint with its image and pixel, or `Endpoint {A|B} is not placed`, a
  `No position: …` line where an endpoint resolves to none, the `su: the
  reconstruction's own scene units` line, and the gestures. No test in
  `scene_graph/tests.rs` or `ui_basic` reads that text, so a change to any
  of its lines fails nothing. Found by the audit of this branch, which added
  such a test for the Annotations rows
  (`hovering_an_annotation_row_lists_its_vertices`).
- **Proposed fix:** a test in `scene_graph/tests.rs` that hovers a
  Measurements row of the measured fixture with `hover_texts_at` and
  compares the text, with one row whose endpoint is not placed and one whose
  endpoint has no position.
- **Effort:** small.
- **Risk:** none.
