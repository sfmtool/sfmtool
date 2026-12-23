# Findings: params-property-sheet-gui

Findings made on branch `params-property-sheet-gui` while giving the viewer its
property sheet and the Refine All Normals settings dialog.

## GUI

**The Bundle Adjust dialog is wider than a 1280-pixel window**
- Location: `crates/sfm-explorer/src/bundle_adjust_prompt.rs` (the window in `show` and its `bundle_adjust_cameras` grid).
- Problem: on `seoul_bull_sculpture_ground_truth_v02.sfmr`, whose camera has per-image adjustments and a rolling shutter, the dialog is wider than the viewer's default window of 1280 by 720. The left edge is cut off: the box of *Store each point as a position or a direction by its rays* cannot be seen, and `Run`, *Camera 0* and the first line lose their first letters. The dialog cannot be moved or resized. The row of per-image boxes with *Scanlines* and its drop-down sets the width.
- Proposed fix: put the per-image boxes on two rows, or scroll the grid sideways, within the window's width, with a headless test at 1280 by 720 that every control's rectangle is inside the window.
- Effort: small.
- Risk: low.
