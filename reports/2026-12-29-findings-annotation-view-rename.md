# Findings made on the branch `annotation-view-rename`

Findings made outside the change while renaming SfM Explorer's Measurement
View panel to Annotation View on the branch `annotation-view-rename`.

## Spec

**Two more specs give the default layout without the Colour Model panel, and
one of them without the Track Table**

- **Location:** `specs/gui/track-view.md` § "Placement";
  `specs/gui/multi-panel-image-browser.md`, the `Tab` enum and its table under
  § "Tab Model", and § "DockState Initialization";
  `crates/sfm-explorer/src/layout.rs`, `GROUPS` and `Layout::default`.
- **Problem:** `track-view.md` gives Track View's home group as `[TrackView,
  AnnotationView, IntrinsicsDetail]`, and its sentence on the tabs behind Track
  View names two. `multi-panel-image-browser.md` writes the default grid with
  that same leaf and with `[Viewer3D, ImageDetail]` in the middle, and its
  `Tab` enum and table have neither `TrackTable` nor `ColourModel`. In the code
  the first leaf also holds `Tab::ColourModel`, the middle leaf also holds
  `Tab::TrackTable`, and `Tab` has both variants. The placement list at the top
  of `multi-panel-image-browser.md` names both panels. The specs are wrong and
  the code is right
  ([STANDARDS.md § "Direction of a fix"](../specs/STANDARDS.md#direction-of-a-fix)).
  The same omission in the Annotation View spec, `specs/gui/annotation-view.md`
  § "Placement", is already held by
  [2026-12-28-findings-annotation-view-draft.md](2026-12-28-findings-annotation-view-draft.md),
  which names that spec by its former file name.
- **Proposed fix:** add the missing tabs in both specs, together with the
  finding above.
- **Effort:** small, a spec edit.
- **Risk:** none.
