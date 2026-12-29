# Findings made on the branch `annotation-view-edge`

Findings made outside the change while auditing panel step P3 of
`specs/drafts/geometric-annotations.md`, the edge in SfM Explorer's Annotation
View, on the branch `annotation-view-edge`.

## Spec

**One tool description still calls the panel Measurement View**

- **Location:** `crates/sfm-explorer/src/mcp/tools/catalog/bench.rs`, the
  description of `put_measurement_on_bench`.
- **Problem:** the text says "without raising Measurement View or framing the
  measurement". The panel is Annotation View. The old name is split over two
  source lines ("Measurement \" and then "View"), so a search for it on one
  line does not find it. No other source string or standing spec has the old
  name as the panel's present one.
- **Proposed fix:** write Annotation View there, and rebuild the extension so
  that `sfm explorer-call` has the same catalog.
- **Effort:** small.
- **Risk:** none.

**The two focus tools are described as Track View's alone**

- **Location:** `crates/sfm-explorer/src/mcp/tools/catalog/bench.rs`, the
  description of `focus_bench_item`; `specs/gui/mcp-server.md`, the rows of
  `focus_bench_item` and `unfocus_bench_item` in the tool table, and the
  paragraph that opens "There is one focused item for the viewer".
- **Problem:** `focus_bench_item` is described as focusing "the item Track View
  edits", with a measurement item's selection described and an annotation
  item's not, and the spec calls `unfocus_bench_item` Track View's *Edit* box
  cleared. The focused item can also be a measurement or an annotation, which
  Annotation View shows with its own *Edit* box ticked, and focusing an
  annotation item selects its stored annotation, or clears the one selection
  where it has none (`AppState::select_focused_item`). The description of
  `unfocus_bench_item` in the catalog already names both panels.
- **Proposed fix:** name both panels and all three kinds of item in the
  description and in the spec.
- **Effort:** small.
- **Risk:** none.
