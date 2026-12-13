# Findings: bugbash-fix-05-index-path-separators

Findings made while resolving finding 8 of
[2026-12-12-gui-bugbash.md](2026-12-12-gui-bugbash.md) (one index path field
spelled with two separators) on the branch
`bugbash-fix-05-index-path-separators`, outside that change.

## GUI

### A reconstruction's path is kept as it was given

- **Location:** `SceneNode`'s constructor from a path in
  [`scene.rs`](../crates/sfm-explorer/src/scene.rs) (`Some(path.to_path_buf())`),
  and the save that sets a node's path in
  [`state/save.rs`](../crates/sfm-explorer/src/state/save.rs)
  (`node.path = Some(path.to_path_buf())`); read on the wire as `path` in
  [`mcp/render.rs`](../crates/sfm-explorer/src/mcp/render.rs) and
  [`mcp/edit.rs`](../crates/sfm-explorer/src/mcp/edit.rs).
- **Problem:** the node keeps the `.sfmr` path spelled as the caller gave it.
  On Windows, `open_reconstruction {"path": "C:/work/global.sfmr"}` (the
  example in `specs/gui/mcp-server.md` § "`open_reconstruction` /
  `close_reconstruction`") puts forward slashes in `get_scene`'s `path`, while
  File ▸ Open's native dialog gives backslashes, so one file has two spellings
  depending on how it was opened, and the node's `path` and its index files'
  paths, which are now always the platform's spelling, use different
  separators in one `get_scene` node. The bug bash saw exactly this: `path`
  with forward slashes beside index paths with backslashes. No spec settles
  the spelling of a node's path. Read from the code; the wire behaviour is
  the bug bash's observation, not confirmed again by running.
- **Proposed fix:** normalise the path where a node takes it (the
  constructor and the save), with `crate::sift_index::normalized` or the same
  `components().collect()`, and say in `specs/gui/mcp-server.md` that `path`
  is spelled with the platform's separator. Add a test that opens a node by a
  path spelled with `/` and a `.` component and compares the stored path's
  `as_os_str()` with the plain spelling.
- **Effort:** small.
- **Risk:** low; `Path` equality already compares components, so the
  `already_open` check and other comparisons do not change.
