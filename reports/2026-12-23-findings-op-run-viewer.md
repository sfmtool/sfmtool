# Findings: op-run-viewer

Findings made on branch `op-run-viewer` while putting Prune Covered Observations
on the viewer's one run path, outside that change.

## GUI

**The MCP tool `prune_covered_observations` does not end a camera held in hand**
- Location: `Command::edits` in `crates/sfm-explorer/src/mcp/logged.rs`, which lists the commands before which the drain ends a Move Camera lock.
- Problem: `specs/gui/mcp-server.md` ("The drain ends a camera held in hand before an editing command lands") says the drain does so before each editing command, and it does before `refine_all_normals`, `expand_all_track_views` and the other edits of a whole reconstruction. The prune is in `ends_proposal` and not in `edits`, so a camera moved under the lock and not yet committed stays held while the prune runs on the pose stored before the move, and the footprints the prune reads are those of that pose. The tool was so before the change, and `Command::RunOp` keeps it. Seen in a running viewer: with a camera locked by `M` and turned 5 degrees, `prune_covered_observations` ran and left the lock held with the move not committed, and `refit_all_points` in the same state first committed the move as a version.
- Proposed fix: move the `RunOp` arm from `ends_proposal` to `edits`, which `ends_proposal` falls back to, with a test that a moved lock is committed before the prune. Refine All Normals and Expand All Track Views, which are in `edits`, will use the same variant once step 5 of `specs/drafts/operations.md` moves them, so the arm has to be decided then at the latest.
- Effort: small.
- Risk: low.

**The refusal of a point id names the version that dropped the point as the one that last held it**
- Location: `resolve` in `crates/sfm-explorer/src/point_ids.rs`, with the error of `walk` in `crates/sfm-explorer/src/document.rs`.
- Problem: when an edit has dropped the point an id names, `resolve` answers "the point pt3d_... names is not in <version>; it was last there at vN". Going forward, `walk` gives as its error the version whose step dropped the point, so vN is the first version without it. Seen in a running viewer: with v7 an edit that kept the point and v8 a prune that dropped it, `get_point` on its id said "it was last there at v8". On the way back from an undone version, the version `walk` gives does hold the point, so there the sentence is right. This holds for every edit that drops a point, not only the prune.
- Proposed fix: have `walk` say which of the two cases it met, and word the forward one as "it was dropped at vN", with a test of each.
- Effort: small.
- Risk: low.
