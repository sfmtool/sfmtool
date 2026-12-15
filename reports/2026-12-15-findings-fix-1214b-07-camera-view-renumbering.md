# Findings: fix-1214b-07-camera-view-renumbering

Findings made while making camera view, an eased entry into it and a held
camera follow their photograph across a renumbering, on branch
`fix-1214b-07-camera-view-renumbering`, outside that change.

## GUI

**A held camera's highlighted points keep the point indexes of the version it was taken in**

- **Location:** `CameraLock::highlighted` in
  [`crates/sfm-explorer/src/camera_lock.rs`](../crates/sfm-explorer/src/camera_lock.rs),
  filled once by `camera_lock::enter` and drawn by `app.rs` as the hover tint.
- **Problem:** The set holds the indexes of the points the held image observes
  in the version at the cursor when the lock was taken. A cursor move does not
  end a lock, and an undo or redo across a Delete Image renumbers the points
  (the edit is a subset of the value), so after such a move the tint falls on
  other points than the ones the commit will move. This holds whether or not
  the held image's own index changes, since deleting any image renumbers the
  points. Read from the code, not confirmed by running.
- **Proposed fix:** Recompute the set from the version at the cursor when
  `camera_lock::resnap_camera_view` runs under a held lock, or map it through
  the version's point map as the selection is mapped.
- **Effort:** Small.
- **Risk:** Low.
