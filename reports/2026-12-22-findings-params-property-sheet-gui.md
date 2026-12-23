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

**Turning on *Working resolution* starts it at 0, which runs on a grid of 7 samples**
- Location: `new_value` in `crates/sfmtool-params/src/sheet/edit.rs` (what `Edit::SetPresent(true)` gives), and `working_resolution` in `crates/sfmtool-core/src/bench/normal/grown_plane.rs`, whose range is `..=512`.
- Problem: an optional number that is turned on starts at 0, or at the nearest value its range allows. For `working_resolution` 0 is allowed: `GrownPlaneNormalOptions::check` takes it and the step raises it to `spot_window`, 7 samples by default, where an unset value gives 24 to 48 at the default fit resolution. In the Refine All Normals dialog a person who ticks the box and types no number can press `Run` and gets normals from a grid that coarse, with no message. The schema holds nothing better to start from: the default is unset and the range has no lower limit.
- Proposed fix: a `param` attribute that gives the value an optional field starts at when it is turned on, checked against the range at compile time, used by `new_value`, and set to 48 for `working_resolution`.
- Effort: small.
- Risk: low.

> _Status (2026-12-23): **Partially done** — `working_resolution` is no longer a setting, and no normal op has an optional number, so no form in the viewer draws one. `new_value` still starts an optional number at 0 or at the nearest value its range allows, which would matter for the optional numbers of the bench's `FitOptions` (`sigma_px`) and the optical flow's `DisFlowParams` (`finest_scale`, `coarsest_scale`) once a form shows them, branch `fewer-normal-settings`._

**An optional setting that is a choice between alternatives shows no drop-down**
- Location: `Form::row` in `crates/sfm-explorer/src/property_sheet.rs` (its `RowContent::Optional` arm), and `sections_of` in the same file.
- Problem: for a set optional whose value has rows inside it, the form draws the checkbox and then those rows. For an optional tagged variant or op choice that leaves out the drop-down, so the form shows the settings of the alternative the value starts at and gives no way to choose another. `sections_of` likewise names the *Advanced* section of an optional op choice without the `params` key the form stores it under. No current setting is of this kind: the optional settings are numbers, one list and one settings struct.
- Proposed fix: draw the inner row's control on the optional's line where the inner row is a tagged variant or an op choice, take the path of the *Advanced* section from the inner row, and add an `Option` of a tagged variant to the test's settings.
- Effort: small.
- Risk: low.
