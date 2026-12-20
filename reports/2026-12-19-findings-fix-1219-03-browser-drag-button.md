# Findings: fix-1219-03-browser-drag-button

Findings found while making the change on the branch
`fix-1219-03-browser-drag-button` (the Image Browser's minibar scrub and strip
pan take the left button only, and the 3D viewport and Image Detail read the
middle and right buttons from egui on Linux and macOS).

## Hygiene

**`other_mouse_button_down` and the eraser brush say Windows reports every button as Primary**

- **Location:** the doc comment of `other_mouse_button_down` in
  [`platform/mod.rs`](../crates/sfm-explorer/src/platform/mod.rs), and the
  comment above the eraser brush's `plain` test in
  [`viewer_3d/brush.rs`](../crates/sfm-explorer/src/viewer_3d/brush.rs).
- **Problem:** both say that on Windows every mouse button reaches egui as the
  primary one, so egui alone cannot tell which button a press was.
  `platform::windows::restore_mouse_button` rewrites a right or middle press
  and release back into egui's `Secondary` and `Middle` (the change on this
  branch relies on that for `dragged_by(Primary)`), so the comments describe
  the input path as it was before that rewrite. Whether the guard is still
  needed is not settled: it may still matter for a button pressed while
  another is held, which Windows sends as `WM_POINTERUPDATE` rather than
  `WM_POINTERDOWN`, so `restore_mouse_button` does not rewrite it. Not
  confirmed by running.
- **Proposed fix:** find out on a real window what egui sees for a chorded
  press, then either reword both comments to say what the guard still
  catches, or remove the guard from its four callers (Image Detail's and the
  3D viewport's bench handles, the eraser brush, the measurement marks) if it
  catches nothing egui's own buttons do not.
- **Effort:** Small.
- **Risk:** Low; a wrong removal lets a right or middle drag grab a bench
  handle or paint with the eraser.
