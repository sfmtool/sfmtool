# Findings: bugbash-fix-03-resect-refusal-remedy

Findings found while making the change on branch
`bugbash-fix-03-resect-refusal-remedy` (refusals that want the index files
name the first missing step, finding 6 of
[2026-12-12-gui-bugbash.md](2026-12-12-gui-bugbash.md)), outside that change.

## GUI

### The MCP tool descriptions name only `build_index_files` as the remedy

**Location:** the `resect_camera_image` description in
[`mcp/tools/catalog/edit.rs`](../crates/sfm-explorer/src/mcp/tools/catalog/edit.rs)
(*"a missing or stale one is refused with the reason, and build_index_files
makes it"*), and the `create_track_at_pixel` description in
[`mcp/tools/catalog/bench.rs`](../crates/sfm-explorer/src/mcp/tools/catalog/bench.rs)
(*"build_index_files makes both"*).

**Problem:** on a node none of whose images has a `.sift` file,
`build_index_files` is refused, and `build_sift_files` has to come first. The
refusals themselves now say so (`AppState::index_files_remedy`,
[specs/gui/index-files.md](../specs/gui/index-files.md) § "Naming the first
missing step"), but an agent reading the tool catalog before it calls is told
only of `build_index_files`.

**Proposed fix:** add *"(after build_sift_files when the node has no .sift
file)"* to both descriptions, rebuild the extension with `pixi run maturin
develop --release`, and run the full `pixi run test`, since the catalog is
compiled into it.

**Effort:** small. **Risk:** low; the catalog text only.
