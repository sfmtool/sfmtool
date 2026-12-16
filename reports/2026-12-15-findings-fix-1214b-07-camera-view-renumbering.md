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
  end a lock, and an undo or redo across a Delete Image can renumber the
  points (the edit is a subset of the value, which drops the points left with
  no observation and folds in the point edits made before it), so after such
  a move the tint falls on other points than the ones the commit will move.
  This holds whether or not the held image's own index changes. Read from the
  code, not confirmed by running.
- **Proposed fix:** Recompute the set from the version at the cursor when
  `camera_lock::resnap_camera_view` runs under a held lock, or map it through
  the version's point map as the selection is mapped.
- **Effort:** Small.
- **Risk:** Low.

**Following a photograph by name picks the first image of that name where two share it**

- **Location:** `camera_lock::followed_image` in
  [`crates/sfm-explorer/src/camera_lock.rs`](../crates/sfm-explorer/src/camera_lock.rs).
- **Problem:** Camera view, an eased entry into it and a held camera find
  their photograph's new index as the first image with its name. The `.sfmr`
  image name rule ([`specs/formats/sfmr-file-format.md`](../specs/formats/sfmr-file-format.md)
  § `images/names.json.zst`) does not forbid two images with one name, and the
  reader accepts such a file, so after a renumbering that moves one of them
  the follow can land on the other, and a commit of a held camera would move
  the other one. Read from the code, not confirmed by running.
- **Proposed fix:** Refuse a repeated image name in the `.sfmr` writer and
  reader, as the `.kdf` format does, or follow through the version's image
  map instead of the name.
- **Effort:** Small to medium (the first is a format rule change).
- **Risk:** Low.
