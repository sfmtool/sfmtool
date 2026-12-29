# Findings made on the branch `annotation-view-draft`

Findings made outside the change while amending
`specs/drafts/geometric-annotations.md` on the branch
`annotation-view-draft` with the decision that Measurement View becomes
Annotation View and that one selection holds a stored annotation or a stored
measurement.

## Spec

**Measurement View's spec gives its default group without the Colour Model
panel**

- **Location:** `specs/gui/measurement-view.md` § "Placement";
  `crates/sfm-explorer/src/layout.rs`, `GROUPS` and `Layout::default`.
- **Problem:** the section says the panel's home is the top-right group
  "`[TrackView, MeasurementView, IntrinsicsDetail]`, which is also the
  default layout's leaf". In the code the group is `[Tab::TrackView,
  Tab::MeasurementView, Tab::IntrinsicsDetail, Tab::ColourModel]`, and the
  default layout's leaf holds the same four tabs.
  `specs/gui/panel-layout.md` lists the four in its home table and in its
  example file. The spec is wrong and the code is right
  ([STANDARDS.md § "Direction of a fix"](../specs/STANDARDS.md#direction-of-a-fix)).
- **Proposed fix:** name the four tabs in § "Placement". The rename of the
  panel that `specs/drafts/geometric-annotations.md` proposes (panel step
  P2) rewrites the section and can carry the correction.
- **Effort:** small, a spec edit.
- **Risk:** none.
