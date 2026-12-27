# Findings: name-place-by-another-view

Findings made while making a translation name the place its cell positions
are read at by another view of the masked-plane fit where the fit's reference
cannot, on branch `name-place-by-another-view`, outside that change.

## Spec

**A place the chosen naming view's row does not hold is not tried through another view**

- **Location:** [`crates/sfmtool-core/src/bench/steps.rs`](../crates/sfmtool-core/src/bench/steps.rs),
  `naming_of` and `keypoints_from_cells`;
  [editable-track.md](../specs/core/bench/editable-track.md#placing-sizing-and-turning-by-hand),
  the point "Where the naming observation's row has no place for the pixel".
- **Problem:** Confirmed by the test
  `a_place_the_naming_views_row_does_not_hold_has_no_answer` in
  `bench/tests/keypoints_from_cells.rs`. Where the fit's reference cannot
  name the place, `translate_patch` chooses one other view of the fit by the
  fit's rule for its reference, before it reads the positions. That view's
  row has a cell only where the view matched it, so
  `MaskedPlaneCellPositions::at_pixel` can find no place for the pixel
  through it while another view that can name the place has the cells about
  it. The move then places no keypoint (`cell_positions` is `Used`,
  `from_cells` is `0`) and carries every one, though the positions hold the
  place through that other view. In the test the two other rows hold the
  place and place two keypoints when the chosen row has no gap. The spec
  states this as the behaviour, so code and spec agree; the gap is in what
  the step does, and flood filling a surface
  ([flood-fill-surface.md](../specs/drafts/flood-fill-surface.md)) is the
  caller that would meet it, on a copy that dropped the reference's
  observation at a place where the chosen view matched few cells.
- **Proposed fix:** Needs a decision: either keep one choice, or, where the
  chosen view's row has no place for its pixel, try the remaining views that
  can name the place in the order the fit's rule gives them (each time the
  one nearest the mean direction of those left), and report the one whose
  row held the place. The second changes which observation is carried and
  which are placed, so it needs its own tests on a row with gaps.
- **Effort:** Small.
- **Risk:** Low.
