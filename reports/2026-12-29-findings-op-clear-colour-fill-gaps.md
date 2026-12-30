# Findings: op-clear-colour-fill-gaps

Findings made while making an op of Fill Surface Gaps, on branch
`op-clear-colour-fill-gaps`, outside that change.

## Hygiene

**`sfm xform --fill-surface-gaps` runs through a transform of its own**
- Location: `src/sfmtool/xform/_fill_surface_gaps.py` (`FillSurfaceGapsTransform`) and `_FILL_SURFACE_GAPS_KEYS` in `src/sfmtool/xform/_arg_parser.py`.
- Problem: Fill Surface Gaps is an op, and this option does its edit without it, as the three options in [2026-12-28-findings-op-drop-edits.md](2026-12-28-findings-op-drop-edits.md) do theirs. So the names of the eleven settings and the summary's sentences are written once in Rust and once in Python. `OpTransform` cannot run it as it is: the option takes `report=PATH` and the masked-plane normal's `colour_reading`, which are no settings of the op, prints the run's stages and three summary lines, and exits with status 1 for a reconstruction with no patch surface, where an op's refusal exits with 2.
- Proposed fix: a needs-decision item. Decide whether `colour_reading` becomes a setting of the op, which puts it in the viewer's dialog and tool and in `sfmtool.ops` too, and where a step writes the values of its run to a file ([operations.md](../specs/drafts/operations.md) proposes an output file for `report`). Then run the option through `OpTransform` and note what it prints in the release notes, or keep the transform.
- Effort: medium.
- Risk: medium: scripts may read the printed lines, the exit status or the JSON report.

**The viewer's test build without `mcp` has two warnings**
- Location: the `render_surface` re-export in `crates/sfm-explorer/src/track_view/body/mod.rs`, and `state_with_photographs` in `crates/sfm-explorer/src/sift_files/tests.rs`.
- Problem: `cargo check -p sfm-explorer --no-default-features --all-targets` warns that the import and the function are unused, since only the MCP code and its tests use them. The `msrv` job checks the viewer without `mcp` but not its test targets, so no check reports it.
- Proposed fix: put `#[cfg(feature = "mcp")]` on the function and on the re-export of `render_surface`, apart from the one of `patch_jacobian`.
- Effort: small.
- Risk: low.

## Spec

**The MCP spec says an open camera model proposal refuses `expand_all_track_views`**
- Location: `specs/gui/mcp-server.md` § "`expand_all_track_views`", "While a camera model proposal is open on the node, the refusal is the proposal's sentence alone, … as for every other edit of the node".
- Problem: a call that edits a node applies a camera model proposal open on it first, as § "The editing family" of the same spec says and `Command::ends_proposal` in `crates/sfm-explorer/src/mcp/logged.rs` does for each command that `Command::edits` names, `RunOp` among them. So the call is not refused for the proposal; where the proposal's task is started by that, it is refused with the sentence of a busy node.
- Proposed fix: replace the sentence with a link to § "The editing family".
- Effort: small.
- Risk: low.
