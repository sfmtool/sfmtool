# Findings: masked-plane-colour-fit

Findings found while making the masked-plane normal's fit read a point by
colour where the colour model calibrates its views, on the branch
`masked-plane-colour-fit`.

## Spec

**The clipped-pixel rule leaves large parts of some views unread by the colour test**

- **Location:** `clipped_pixel` and `source_clipped_samples` in
  [crates/sfmtool-core/src/patch/reference_view/tile.rs](../crates/sfmtool-core/src/patch/reference_view/tile.rs);
  `read_view` in
  [crates/sfmtool-core/src/reconstruction/inconsistent_colour.rs](../crates/sfmtool-core/src/reconstruction/inconsistent_colour.rs),
  which reads no texel under a clipped pixel;
  [specs/core/reconstruction/clear-inconsistent-colour.md](../specs/core/reconstruction/clear-inconsistent-colour.md)
  § "What is judged".
- **Problem:** A pixel counts as clipped where any of its first three
  channels is `0` or `255`, and a texel is not read where any photograph
  pixel under it is clipped. On the calibrated copy of
  `seattle_backyard_ground_truth_v01.sfmr`, with that rule applied to the
  masked-plane normal's crops (one sample a photograph pixel), a view of
  point 20 had no window readable at half its samples in 400 to 1,100 of
  1,225 cells, and the step measured 220 surfaces of 281; with clipped
  samples compared as they are it measures 261. The calibration's own
  report counts 167,950 clipped texels beside 705,831 common ones on the
  `dino_dog_toy` ground truth. So the colour test, which keeps the rule,
  judges no texel over those parts of a view: it flags nothing there, the
  masked-plane normal clears no bit there by colour, and clearing
  inconsistent colour counts none of them in a view's flagged share. Which
  limit the pixels are at was not measured. A stored `0` in one channel of
  a dark pixel is a likely case; it is not confirmed by counting.
- **Proposed fix:** Count, on the four checked-in datasets, the clipped
  pixels by limit (`0` or `255`) and by how many channels are at it, and
  the share of each view's texels the rule leaves unread. If most are a
  single channel at `0`, decide whether such a pixel is clipped for the
  colour test: its true value is below one stored level, which the
  expected error's noise floor already covers, where a channel at `255`
  has no upper bound. The rule is the calibration's too
  ([specs/core/reconstruction/colour-model.md](../specs/core/reconstruction/colour-model.md)),
  so a change is measured there as well.
- **Effort:** Small to count; medium to change, with the calibration's and
  the step's measurements run again.
- **Risk:** Reading texels the rule leaves out today changes the colour
  test's bar and the calibration's fit on every capture with dark areas.
