# Findings: fix-1216-02-held-camera-highlights

Findings made while making a held camera's highlighted points follow a move
of the history cursor, on branch `fix-1216-02-held-camera-highlights`,
outside that change.

## GUI

**A held camera's stored pose, intrinsics and residual samples keep the version the lock was taken in**

- **Location:** `CameraLock::stored`, `CameraLock::camera`,
  `CameraLock::samples` and `CameraLock::stored_residual` in
  [`crates/sfm-explorer/src/camera_lock.rs`](../crates/sfm-explorer/src/camera_lock.rs),
  filled once by `camera_lock::enter`.
- **Problem:** The Edit menu's Undo and Redo, their shortcuts, a jump in the
  Edit History panel and the wire's cursor moves all run under a held lock,
  which only `resnap_camera_view` sees, and it does not snap the viewport
  while a lock is held. The `samples` doc comment says they are fixed
  "because nothing in the value moves while the lock is held", but a cursor
  move does change the value. After an undo of an earlier Move Camera of the
  same image, `stored` is the pose the undo took away: `Escape` snaps the
  viewport to a pose the value no longer holds, the dead band measures
  against it, so a commit with the hand unmoved pushes nothing and logs
  "was not moved" while the value's pose differs from the one on screen, and
  the banner's stored residual describes that pose. An undo across a point
  edit leaves the residual samples at the old point positions, and one across
  a Switch Camera Model leaves the readout projecting through the old
  intrinsics. Read from the code, not confirmed by running.
- **Proposed fix:** End a held lock on a node before a cursor move of that
  node, as an edit of the node does (`exit_implicitly_for`), or retake
  `stored`, `camera`, `samples` and `stored_residual` from the version at the
  cursor where `follow_camera_view_image` retakes the highlighted points.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-19): **Done** — a cursor move under a held lock now
> retakes the whole lock (stored pose, intrinsics, observations, stored
> residual, highlighted points and extent) from the version at the cursor,
> through `CameraLock::of`, which entering the lock uses too; the viewport stays
> at the pending pose. Specs `edits/move-camera.md` § "Undo",
> `edit-history.md` and `mcp-server.md` say so, and a test covers an undo of an
> earlier Move Camera under a held lock, branch
> `fix-1219-01-held-camera-version`._
