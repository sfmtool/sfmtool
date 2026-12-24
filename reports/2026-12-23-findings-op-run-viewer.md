# Findings: op-run-viewer

Finding made on branch `op-run-viewer` while putting Prune Covered Observations
on the viewer's one run path, outside that change.

## GUI

**The MCP tool `prune_covered_observations` does not end a camera held in hand**
- Location: `Command::edits` in `crates/sfm-explorer/src/mcp/logged.rs`, which lists the commands before which the drain ends a Move Camera lock.
- Problem: `specs/gui/mcp-server.md` ("The drain ends a camera held in hand before an editing command lands") says the drain does so before each editing command, and it does before `refine_all_normals`, `expand_all_track_views` and the other edits of a whole reconstruction. The prune is in `ends_proposal` and not in `edits`, so a camera moved under the lock and not yet committed stays held while the prune runs on the pose stored before the move, and the footprints the prune reads are those of that pose. The tool was so before the change, and `Command::RunOp` keeps it. Found by reading the code, not reproduced in a running viewer.
- Proposed fix: move the `RunOp` arm from `ends_proposal` to `edits`, which `ends_proposal` falls back to, with a test that a moved lock is committed before the prune. Refine All Normals and Expand All Track Views, which are in `edits`, will use the same variant once step 5 of `specs/drafts/operations.md` moves them, so the arm has to be decided then at the latest.
- Effort: small.
- Risk: low.
