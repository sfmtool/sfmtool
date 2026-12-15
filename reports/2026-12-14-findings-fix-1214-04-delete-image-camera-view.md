# Findings: fix-1214-04-delete-image-camera-view

Findings made while making camera view follow its photograph across Delete
Image, on branch `fix-1214-04-delete-image-camera-view`, outside that change.

## GUI

**A delete or sort during an eased entry into camera view is not followed**

- **Location:** `CameraTransition::pending_camera_view` and
  `Viewer3D::land_transition` in
  [`crates/sfm-explorer/src/viewer_3d/mod.rs`](../crates/sfm-explorer/src/viewer_3d/mod.rs),
  and `camera_lock::follow_camera_view_image` in
  [`crates/sfm-explorer/src/camera_lock.rs`](../crates/sfm-explorer/src/camera_lock.rs).
- **Problem:** While a transition eases into camera view, the image it enters
  through is held by index in the transition's `pending_camera_view`, and
  `Viewer3D::camera_view` is `None`. `follow_camera_view_image` reads only
  `camera_view`, so a Delete Image or Sort Images by Name applied during the
  ease (about 200 ms, long enough for an MCP command or a menu click) leaves
  the pending index as it was, and the transition lands camera view on the
  image that now holds that index, or on an index past the end. Read from the
  code, not confirmed by running.
- **Proposed fix:** Have `follow_camera_view_image` follow the transition's
  pending camera view by name too, landing the transition with no camera view
  where the photograph is gone, or end the transition's camera view entry on an
  edit that renumbers its node.
- **Effort:** Small.
- **Risk:** Low.

**A cursor move under a held camera across a renumbering leaves the lock on the old index**

- **Location:** `camera_lock::resnap_camera_view` in
  [`crates/sfm-explorer/src/camera_lock.rs`](../crates/sfm-explorer/src/camera_lock.rs),
  which returns at once while a lock is held, and `TabContext::show_edit_history`
  in [`crates/sfm-explorer/src/dock.rs`](../crates/sfm-explorer/src/dock.rs),
  which calls `follow_camera_view_image` without regard to a lock.
- **Problem:** An undo, a redo or a jump does not end a camera held in hand for
  Move Camera ([`specs/gui/edits/move-camera.md`](../specs/gui/edits/move-camera.md)
  § "Undo"). Where the cursor move crosses a Delete Image or a Sort Images by
  Name, `CameraLock::image` keeps the index the photograph had, which now names
  another photograph or none, so a commit would move another camera or be
  refused. The Edit menu's Undo and Redo and the wire's cursor moves leave
  camera view on that index too; the panel's jump moves camera view to the new
  index but not the lock, so the two disagree. Read from the code, not
  confirmed by running.
- **Proposed fix:** End a lock held on the node before a cursor move that
  renumbers its images, as an edit of the node does, or have the follow move
  the lock's image with camera view and end both where the photograph is gone.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-14): **Partially done** — the Edit History panel's jump now
> goes through `camera_lock::resnap_camera_view`, as Undo, Redo and the wire's
> cursor moves do, which does nothing while a camera is held, so the panel no
> longer moves camera view away from the lock and the two no longer disagree.
> Still open: across a renumbering, all four cursor moves leave the held lock
> and camera view on the old index, branch
> `fix-1214-11-edit-history-jump-resnap`._
