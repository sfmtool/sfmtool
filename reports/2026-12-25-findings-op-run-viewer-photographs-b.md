# Findings: op-run-viewer-photographs-b

Findings made on branch `op-run-viewer-photographs-b` while running Refine All
Normals and Expand All Track Views in the viewer and over MCP through
`AppState::start_op`, outside that change.

## Hygiene

**Two doc comments of the MCP module give an old count of the tools**
- Location: `crates/sfm-explorer/src/mcp/mod.rs`, the doc comments of `ToolOutput` ("the other fifty-five answer with JSON") and of `JsonReply` ("The answer of the fifty-five tools that speak only JSON").
- Problem: the catalog has 136 tools, of which every one but `screenshot` answers with JSON. The test `the_spec_s_counts_are_the_catalog_s_and_the_panels` checks the counts in the spec and not these.
- Proposed fix: say "every other tool" in both, so there is no count to keep.
- Effort: trivial.
- Risk: none.
