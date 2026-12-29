# Findings made on the branch `annotation-view-edge-auto-commit`

Findings made outside the change while building panel step P4 of
`specs/drafts/geometric-annotations.md`, Auto-Commit and the **Label** field for
an edge in Annotation View, on the branch `annotation-view-edge-auto-commit`.

## GUI

**Text being typed in a measurement item's header field is written into the
item of the same label on another reconstruction's bench**

- **Location:** `crates/sfm-explorer/src/annotation_view.rs`, `draft_field`
  and `FieldDraft`, as `AnnotationView::drafts` and
  `EndpointFields::drafts` use them.
- **Problem:** the typing in progress in a measurement item's **Label**,
  **Stated distance** and endpoint pixel fields is kept with the item's label
  on the bench and not with its reconstruction. Two reconstructions often hold
  items of one label, since a put labels the item `distance #0` by its row. So
  with text typed in the label field of `distance #0` of one reconstruction,
  focusing `distance #0` of another over MCP, which takes no focus from the
  field, shows the typed text in the other item's field, and Enter sets the
  other item's label to it. With Auto-Commit ticked that also changes its
  stored row. Confirmed for the label field with a temporary headless test:
  typing `paw` on one node, focusing the other node's item and pressing Enter
  asked for the label step on the other node. The other fields are read from
  the code. An annotation item's label field, which this change added, drops
  the text (`AnnotationView::annotation_label_draft`).
- **Proposed fix:** keep the `ReconId` in `FieldDraft` beside the item's label
  and drop the draft where either differs, which makes the separate check for
  an annotation item's field unnecessary; test the label, the distance and a
  pixel field across two reconstructions.
- **Effort:** small.
- **Risk:** low; a draft is dropped in one more case.

## Hygiene

**Annotation View copies the version's added points on each frame that shows
an item its row holds**

- **Location:** `crates/sfm-explorer/src/bench/measurement.rs`,
  `AppState::measurement_uncommitted`, and
  `crates/sfm-explorer/src/bench/annotation.rs`,
  `AppState::annotation_uncommitted`; core's `commit_measurement` and
  `commit_annotation`.
- **Problem:** with Auto-Commit ticked the panel asks on every frame whether
  the row holds the focused item, by making the commit and reading `wrote`.
  Where the row holds the item, the commit gives back `base.clone()`, which the
  panel drops. The clone shares the base, the patch bitmaps and the patch
  surfaces, and copies the other columns of the points added since the base,
  the per-image hashes and the set of deleted points. The cost grows with the
  edits since the last operation that made a new base, not with the
  reconstruction's points. The measurement's question was there before this
  branch, which adds the same one for an annotation. Read from the code; the
  time was not measured.
- **Proposed fix:** have core answer the question without making the value, as
  `commit_annotation_preconditions` answers the refusals from the same plan,
  and call that from both functions.
- **Effort:** small.
- **Risk:** low.
