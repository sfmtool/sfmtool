# Findings: sort-images-by-name

Findings found while making the change on the branch `sort-images-by-name`
(the core edit `sort_images_by_name`, the viewer's *Sort Images by Name*
entry and the MCP tool `sort_camera_images_by_name`).

## GUI

**Delete Image leaves camera view on an index that names another photograph**

- **Location:** `ImageMenuAction::Delete` in `TabContext::apply_image_menu_action`
  ([`crates/sfm-explorer/src/dock.rs`](../crates/sfm-explorer/src/dock.rs)) and
  `delete_camera_image` in
  [`crates/sfm-explorer/src/mcp/mod.rs`](../crates/sfm-explorer/src/mcp/mod.rs),
  around `AppState::delete_image`.
- **Problem:** Camera view names the image it looks through by an `ImageRef`
  index. Deleting an image before it moves the photograph down by one, and
  neither caller moves camera view, so the view's background and the frustum
  it hides belong to the photograph after it, and a later resnap snaps to that
  photograph's pose. Deleting the viewed image itself leaves camera view on
  whatever image takes its index. Read from the code, not confirmed by running.
  The change on this branch gives `CameraViewMode` the image's name and adds
  `camera_lock::follow_camera_view_image`, which undo, redo and the sort now
  call; the delete itself does not.
- **Proposed fix:** Call `camera_lock::follow_camera_view_image` after a
  successful delete in both callers, and end camera view (as the cross-node
  step does for an image with no counterpart) where the deleted image was the
  one looked through.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-14): **Done** — the image menu's `Delete Image` and MCP
> `delete_camera_image` call `camera_lock::follow_camera_view_image` after a
> successful delete, the menu entry ending a camera held in hand on the node
> first as the sort does, and `follow_camera_view_image` now ends camera view
> where the version holds no image of its name, so a delete of the photograph
> looked through, or a redo of one, ends it; specs `edit-history.md`,
> `edits/move-camera.md` and `mcp-server.md` updated, branch
> `fix-1214-04-delete-image-camera-view`._

**A jump in the Edit History panel does not resnap camera view, where Undo and Redo do**

- **Location:** `TabContext::show_edit_history` in
  [`crates/sfm-explorer/src/dock.rs`](../crates/sfm-explorer/src/dock.rs),
  beside the Edit menu's Undo and Redo in
  [`crates/sfm-explorer/src/app/menu.rs`](../crates/sfm-explorer/src/app/menu.rs)
  and MCP's `moved_cursor`.
- **Problem:** Undo, Redo and the wire's `jump_to_version` call
  `camera_lock::resnap_camera_view` after the cursor moves, so camera view
  follows a pose the move changed. The panel's jump, the same
  `AppState::jump_to_version`, does not, so after a jump across a Move Camera
  or a bundle adjustment the viewport keeps looking from the pose the version
  left. It now follows its photograph's index (this branch), but not its pose.
  Read from the code, not confirmed by running.
- **Proposed fix:** Have the panel's jump hand the viewport to
  `resnap_camera_view` as the other cursor moves do; the dock holds the
  `Viewer3D` it needs.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-14): **Done** — the panel's jump, now
> `TabContext::apply_edit_history_jump`, calls
> `camera_lock::resnap_camera_view` as Undo, Redo and the wire's cursor moves
> do, so the viewport goes to the pose the version gives the photograph; spec
> `edit-history.md` and `edits/move-camera.md` updated, a dock test added,
> branch `fix-1214-11-edit-history-jump-resnap`._

## Spec

**The edits index says every edit family is bound through `sfmtool-py`, and two are not**

- **Location:** [`specs/gui/edits/README.md`](../specs/gui/edits/README.md),
  "Every family's mechanism is a pure function in `sfmtool-core`, bound
  through `sfmtool-py` so the same edit is available offline".
- **Problem:** `reconstruction::add_images` (Add Images) and
  `reconstruction::sort_images::sort_images_by_name` (Sort Images by Name,
  this branch) have no binding: `crates/sfmtool-py/src` names neither. The
  sentence describes a rule the two families do not follow, and no standard in
  [STANDARDS.md](../specs/STANDARDS.md) asks for a binding per edit, so either
  the sentence or the two families is wrong.
- **Proposed fix:** Decide whether every edit is to be available offline. If
  so, bind the two (`EditedReconstruction.add_images` and
  `sort_images_by_name`, or methods on `SfmrReconstruction`) with tests; if
  not, say in the README which families are bound.
- **Effort:** Small either way.
- **Risk:** Low.
