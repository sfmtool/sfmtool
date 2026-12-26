# Findings: op-run-viewer-photographs-b

Findings made on branch `op-run-viewer-photographs-b` while running Refine All
Normals and Expand All Track Views in the viewer and over MCP through
`AppState::start_op`, outside that change.

## GUI

**The gate of Refine All Normals and Expand All Track Views walks every observation in each frame that their menu or dialog is drawn**
- Location: `op_refusal` in `crates/sfm-explorer/src/state/edits/run_op.rs`, asked by `show_refine_normals_entry` and `show_op_entry` in `crates/sfm-explorer/src/scene_graph/menus.rs` and by the two settings dialogs. It calls `DynOp::check`, which for these two ops is `check_edited_value` in `crates/sfmtool-core/src/bench/refit_points.rs`, and for Refine All Normals a second pass over the points in `refine_normals_preconditions`.
- Problem: the gates that the op path replaced read four facts of the reconstruction and walked nothing. Measured in a release build on a synthetic reconstruction of 200,000 points and 1.5 million observations, the check takes 4.3 ms for Expand All Track Views and 6.1 ms for Refine All Normals, so the reconstruction row's menu, which asks both, spends about 10 ms of each frame on them, and more in proportion on a larger reconstruction. `Op::check` allows a pass over the observations; the doc comment of `refit_refusal` gives the menu's asking every frame as the reason that gate makes no such pass.
- Proposed fix: keep the refusal by the version's document serial and the op's settings, and ask `DynOp::check` again only when one of them changes.
- Effort: small.
- Risk: low.

> _Status (2026-12-25): **Done** — each node keeps the answers of `DynOp::check` for the document serial it shows, for the last two settings of each op, and `op_refusal` checks again only when the serial or the settings change, branch `op-refusal-cache`._

## Hygiene

**Two doc comments of the MCP module give an old count of the tools**
- Location: `crates/sfm-explorer/src/mcp/mod.rs`, the doc comments of `ToolOutput` ("the other fifty-five answer with JSON") and of `JsonReply` ("The answer of the fifty-five tools that speak only JSON").
- Problem: the catalog has 136 tools, of which every one but `screenshot` answers with JSON. The test `the_spec_s_counts_are_the_catalog_s_and_the_panels` checks the counts in the spec and not these.
- Proposed fix: say "every other tool" in both, so there is no count to keep.
- Effort: trivial.
- Risk: none.

> _Status (2026-12-25): **Done** — both comments say what `screenshot` and every other tool answer with, and give no count, branch `op-refusal-cache`._
