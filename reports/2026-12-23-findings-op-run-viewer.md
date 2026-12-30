# Findings: op-run-viewer

Findings made on branch `op-run-viewer` while putting Prune Covered Observations
on the viewer's one run path, outside that change.

## GUI

**Most edits chosen from the reconstruction row's menu do not end a camera held in hand**
- Location: `apply_scene_graph_response` in `crates/sfm-explorer/src/dock.rs`, and the dialogs in `crates/sfm-explorer/src/app/modals.rs`.
- Problem: `specs/gui/edit-history.md` says that an edit of the node ends a camera held in hand on it first. MCP does so before each editing command, and in the window `Sort Images by Name`, `Scale to Median Measurement...`, `Close` and the `Run` of an op's dialog (`Prune Covered Observations...`) do so through `camera_lock::exit_implicitly_for`. The other entries of that menu that edit the node do not: `Bake Transform`, `Bundle Adjust...`, `Retriangulate All Points`, `Refit All Points`, `Refine All Normals`, `Fill Surface Gaps`, `Expand All Track Views...`, `Add Images...`, the conversions and the colour model entries. A camera moved under the lock and not yet committed stays held while the operation runs on the pose stored before the move. `specs/gui/edits/move-camera.md` lists what ends a lock and leaves these out, so the two specs differ too. Reproduced in a running viewer for `Refit All Points` and the `Run` of `Bundle Adjust...`: with a camera held by `M` and turned 5 degrees, each pushed its version with no version of the move before it, and after the refit the banner still said the camera was being moved. `Run` of `Prune Covered Observations...` in the same state first pushed the move. The other entries were found by reading the code. So were the image menu's `Resect Image` entries and `Add Image to Tracks`, which `apply_image_menu_action` starts without ending the lock, though MCP ends it before the same edits.
- Proposed fix: call `exit_implicitly_for` once for the node of any of these entries and dialogs, drop the panel caches of the node it gives, and correct the list in `move-camera.md`, with a test per path. Step 5 of `specs/drafts/operations.md` moves Refine All Normals and Expand All Track Views onto the op's path, whose dialog already does it.
- Effort: small.
- Risk: low.

> _Status (2026-12-25): **Partially done** — `Run` of the Expand All Track Views dialog and of the normal steps' dialog on a reconstruction ends the held camera first, branch `op-run-viewer-photographs-b`. The entries of the `Refine All Normals` submenu that run a step at its defaults, and the other entries named here, still do not._
>
> _Status (2026-12-29): **Partially done** — `Fill Surface Gaps...` opens the dialog of its op, whose `Run` ends the held camera first, branch `op-clear-colour-fill-gaps`. The other entries named here still do not._

**The refusal of a point id names the version that dropped the point as the one that last held it**
- Location: `resolve` in `crates/sfm-explorer/src/point_ids.rs`, with the error of `walk` in `crates/sfm-explorer/src/document.rs`.
- Problem: when an edit has dropped the point an id names, `resolve` answers "the point pt3d_... names is not in <version>; it was last there at vN". Going forward, `walk` gives as its error the version whose step dropped the point, so vN is the first version without it. Seen in a running viewer: with v7 an edit that kept the point and v8 a prune that dropped it, `get_point` on its id said "it was last there at v8". On the way back from an undone version, the version `walk` gives does hold the point, so there the sentence is right. This holds for every edit that drops a point, not only the prune.
- Proposed fix: have `walk` say which of the two cases it met, and word the forward one as "it was dropped at vN", with a test of each.
- Effort: small.
- Risk: low.
