# Findings made on the branch `annotation-one-selection`

Findings made outside the change while building panel step P1 of
`specs/drafts/geometric-annotations.md`, the one selection of a stored
measurement or a stored annotation, on the branch `annotation-one-selection`.

## GUI

**A selected endpoint of a focused measurement item is cleared by a point
or image selection only where the item has no stored row**

- **Location:** `crates/sfm-explorer/src/state.rs`,
  `AppState::keep_measurement_or_annotation_in` (before this branch
  `keep_measurement_in`, with the same rule), called by `select_recon`,
  `select_image`, `select_camera` and `select_point`;
  `crates/sfm-explorer/src/bench/measurement.rs`,
  `AppState::select_item_endpoint`.
- **Problem:** `select_item_endpoint` sets `selected_endpoint` for an
  endpoint of the focused measurement item, whether or not the item has an
  origin. The recon-scoped half of every selection setter clears
  `selected_endpoint` whenever no stored measurement is selected. So with a
  focused item that has no stored row (a new measurement with Auto-Commit
  clear, or one whose row was deleted), selecting a point or a camera of the
  same node clears the selected endpoint, and with an item that has a row it
  stays selected. The same gesture gives two results for the same kind of
  target, and neither `specs/gui/measurement-view.md` § "The selection" nor
  `specs/gui/bench.md` § "The focused item" states the difference. Read from
  the code; not confirmed by running.
- **Proposed fix:** decide one rule for the selected endpoint of a focused
  item (kept while the item stays focused and the image is the endpoint's,
  as it is for an item with a row), make `keep_measurement_or_annotation_in`
  clear the endpoint only where neither a stored measurement is selected nor
  a measurement item is focused, state the rule in
  `specs/gui/measurement-view.md`, and test both kinds of item.
- **Effort:** small.
- **Risk:** low; it changes which endpoint block is drawn selected in one
  case.

## Hygiene

**No `ui_basic` test selects a measurement and an edge in one
reconstruction**

- **Location:** `crates/sfm-explorer/tests/ui_basic.rs`, `edged_copy` and
  `measured_copy`; `specs/gui/scene-graph.md` § "Testing".
- **Problem:** the windowed tests open a file that stores edges and no
  measurement (`edged_copy`) or measurements and no edge (`measured_copy`),
  so none clicks a Measurements row and then an Annotations row of one
  reconstruction. That the first row is then drawn unselected and that the
  views stop drawing the measurement is covered by the headless lib tests,
  which run egui frames with no window: `scene_graph/tests.rs`
  (`one_measurements_or_annotations_row_is_drawn_selected`) reads which rows
  one frame paints selected, and `measurement_marks/tests.rs`
  (`selecting_an_edge_stops_drawing_the_measurement_that_was_selected`) reads
  the layer the views draw. No test does it in the real window with real
  clicks.
- **Proposed fix:** a `ui_basic` test on a copy that stores both: click a
  Measurements row, click an Annotations row, and read `get_scene`'s
  `selection` and the rows' `selected` state from `get_widgets`.
- **Effort:** small.
- **Risk:** none.
