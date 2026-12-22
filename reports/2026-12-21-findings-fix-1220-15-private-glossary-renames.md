# Findings from branch `fix-1220-15-private-glossary-renames`

Findings made while renaming the private identifiers that carried the retired
words "world unit" and "bitmap scores", on branch
`fix-1220-15-private-glossary-renames`, outside that change.

## Hygiene

**Private identifiers in the viewer's MCP code are named "view unit"**

- **Location:** the struct `NoViewUnit` in
  `crates/sfm-explorer/src/mcp/render.rs`, which
  `crates/sfm-explorer/src/mcp/view.rs` also matches on; the local `view_unit`
  in `move_unit` in `crates/sfm-explorer/src/mcp/view.rs`; and the closure
  `view_unit` in the test `the_view_takes_the_selected_reconstructions_unit` in
  `crates/sfm-explorer/src/mcp/tests/view.rs`.
- **Problem:** `specs/GLOSSARY.md` (row "view's world-space unit") retires
  `view unit` for this quantity and names the function that computes it
  `render::view_world_space_unit`. These identifiers hold, read or report the
  absence of the same value.
- **Proposed fix:** rename the local and the closure to
  `view_world_space_unit`, and the struct to `NoViewWorldSpaceUnit`.
- **Effort:** low.
- **Risk:** low: private names only, checked by the compiler.
