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

  **Measured on 2026-12-22**, on copies of `seoul_bull_sculpture` ground
  truth v02, `seattle_backyard` v01, `kerry_park` v02 and `dino_dog_toy`
  v01, calibrated and cleared at the default settings, from the commit
  `62ba56c19` with temporary edits that are not committed. The edits wrote
  out every judged view's texels (footprint, read or not, `q`, flag) and
  switched the pixel rule for the colour test and the calibration
  separately. With the switches at today's rule the reports equal the
  unedited build's. A texel's cause was counted again from the pixels under
  its footprint, and agrees with the code's flag at every texel.

  *Clipped pixels.* "Under texels" are the distinct pixels under the
  footprint of a texel some judged view could read. No pixel is at both
  limits. In the rows of shares, the three figures are one / two / three
  channels at the limit.

  | | bull | seattle | kerry | dino |
  |---|---|---|---|---|
  | All pixels: clipped | 0.14% | 3.59% | 17.52% | 0.68% |
  | of them at 0 / at 255 | 82 / 18% | 94 / 6% | 78 / 22% | 63 / 37% |
  | Under texels: clipped | 0.20% | 6.04% | 0.95% | 0.48% |
  | of them at 0, by channels | 62 / 8 / 1% | 97 / 3 / 0% | 24 / 1 / 0% | 22 / 3 / 0% |
  | of them at 255, by channels | 29 / 0 / 0% | 0 / 0 / 0% | 73 / 2 / 0% | 74 / 1 / 0% |
  | One channel at 0, under texels: it is blue | 88% | 99% | 86% | 93% |
  | the brightest other channel, 10th / 50th / 90th percentile | 7 / 33 / 90 | 36 / 73 / 94 | 11 / 36 / 70 | 9 / 30 / 85 |
  | the brightest other channel at most 32 | 50% | 9% | 42% | 53% |

  Of kerry's pixels at 0, 99% lie outside the fisheye image circle, which
  no texel reads. Dino's photographs are read out of core, from the
  re-encoded `-mip0` files
  ([mipmaps.md](../specs/core/camera/mipmaps.md#readers-that-decode-the-original-whole)),
  so its column counts those pixels; the original decodes hold 0.79%
  clipped, 0.56% under texels.

  *Texels the rule leaves unread*, as shares of each judged view's texels:

  | | bull | seattle | kerry | dino |
  |---|---|---|---|---|
  | Judged views | 1,220 | 2,377 | 3,602 | 23,432 |
  | Unread, of all texels | 1.3% | 14.9% | 3.0% | 3.8% |
  | by a 0 alone / a 255 alone / both | 1.0 / 0.3 / 0.0% | 14.9 / 0.0 / 0.0% | 1.0 / 2.0 / 0.0% | 0.6 / 3.3 / 0.0% |
  | Per view: median / 90th percentile / worst | 0 / 3.1 / 37.3% | 9.9 / 34.4 / 99.0% | 0 / 10.8 / 58.3% | 0 / 12.3 / 88.4% |
  | the worst by a 0 alone / a 255 alone | 37.3 / 32.3% | 99.0 / 6.9% | 47.0 / 58.3% | 62.5 / 88.4% |
  | Views that lose over a quarter | 9 | 454 | 124 | 1,049 |
  | by a 0 alone / a 255 alone | 6 / 2 | 454 / 0 | 17 / 107 | 81 / 947 |

  So the loss is a single blue channel at `0` on seattle and mostly so on
  bull, and mostly a `255` on kerry and dino, which reading a `0` does not
  change. The pixel is often not dark: on seattle it is mostly a saturated
  green or yellow of the grass and leaves. For such a colour the true blue
  may lie outside the range a photograph stores, by an amount the
  photograph does not say, so "below one stored level" does not hold for
  it.

  *What if a `0` is read* (a `255` still clipped), for the colour test only,
  with the calibration as it is, and for both. The judged views are the same
  in every run.

  | | bull | seattle | kerry | dino |
  |---|---|---|---|---|
  | Bar: today / test only / both | 60.9 / 60.3 / 60.3 | 11.27 / 10.82 / 10.86 | 94.4 / 94.1 / 92.9 | 6.25 / 6.49 / 6.47 |
  | Minimum region | 14 / 14 / 14 | 8 / 9 / 9 | 38 / 38 / 39 | 17 / 18 / 18 |
  | Views flagged | 47 / 48 / 48 | 341 / 378 / 374 | 91 / 95 / 97 | 1,931 / 1,837 / 1,832 |
  | Views retired | 0 / 0 / 0 | 1 / 0 / 0 | 5 / 5 / 6 | 421 / 405 / 403 |
  | Texels flagged | 1,783 / 1,796 / 1,796 | 10,234 / 13,139 / 13,039 | 8,967 / 9,313 / 9,344 | 290,142 / 283,308 / 282,241 |
  | Test only: texels newly read | 6,762 | 203,533 | 20,941 | 77,173 |
  | of them flagged, beside today's share of read texels | 0.07 / 0.26% | 0.93 / 0.88% | 0.87 / 0.45% | 5.74 / 2.24% |
  | flags lost / gained on texels read today | 3 / 11 | 960 / 1,969 | 277 / 440 | 16,133 / 4,872 |
  | near-identical pairs, share of texels over today's bar: read today / newly read | 0.26 / 0.52% | 0.22 / 0.41% | 0.27 / 0.38% | 0.26 / 4.30% |
  | Calibration: clipped texels, today / both | 5,730 / 1,413 | 70,244 / 250 | 17,392 / 7,579 | 170,867 / 145,031 |
  | of the common texels | 145,697 | 158,367 | 216,576 | 709,625 |
  | points used | 253 / 253 | 263 / 275 | 376 / 376 | 1,231 / 1,231 |
  | held-out leftover, common, stops | 0.079 / 0.080 | 0.065 / 0.064 | 0.181 / 0.185 | 0.180 / 0.181 |
  | records moved, rms / largest, stops | 0.002 / 0.004 | 0.024 / 0.066 | 0.007 / 0.028 | 0.005 / 0.032 |
  | view spread on the texels read today, R / G / B, stops: today | 0.094 / 0.077 / 0.126 | 0.074 / 0.061 / 0.107 | 0.180 / 0.174 / 0.195 | 0.145 / 0.175 / 0.270 |
  | the same, both | 0.094 / 0.077 / 0.125 | 0.069 / 0.059 / 0.105 | 0.179 / 0.176 / 0.194 | 0.145 / 0.176 / 0.271 |

  The last two rows judge the two calibrations on the same texels: the
  robust spread of each view's median log ratio to its point's other views.
  They are not held out. The same responses are kept or refused either way;
  the kept `q2` values move from −4.43 and −5.59 to −4.49 and −5.69 on kerry
  and from −1.76 to −1.79 on dino.

  *Better or worse.* At the newly flagged texels the difference is mostly in
  the channels that are not at `0`: red or green differs from the median of
  the other views by over 10 levels at 92% of them on seattle, 89% on kerry
  and 71% on dino, and blue alone does at 7%, 10% and 8%. At the newly read
  texels that are not flagged the same holds at 25%, 41% and 27%. So most of
  these flags are not made by the channel at `0`; that does not show that
  they are occluders or changes in the scene. The flags gained on texels
  read today, over half of all those gained on seattle and dino, were not
  tested this way. In 64 random draws of flagged views on seattle and dino
  that were looked at, they are mostly dark edges displaced by relief,
  shading that turns with the view and uneven grass, much like the flags
  beside them; few are plainly an occluder. Most extend a view already
  flagged (66% on seattle, 76% on dino). Not judged: whether dropping 16,133
  flags on dino is right, since no dataset has labelled occluders.

  *Why dino's near-identical pairs disagree at 4.3% of the newly read
  texels.* They do so mostly at nearly black texels: 189 of the 1,047 pairs
  with newly read texels have one over today's bar, and ten points hold most
  of them. The two views differ there by a median of 4 / 3 / 6 levels, and
  red or green by over 10 levels at only 18%. Dark texels read today are
  over the bar too often as well: 5 to 6% of those with no channel over 32,
  where 0.26% of all are. So the expected error is too small for dark
  colours on dino, and reading a `0` adds more of them. Those texels alone
  raise the bar: without them it would be 6.22, not 6.49. Of the newly read
  texels that are flagged on dino, 84% have no channel over 48, against 3%
  of the other flagged texels.

  Reading a `0` only where no channel of the pixel is over 32 was measured
  too, for the colour test only: it reads 51,187 of seattle's 203,533 texels
  and moves dino's bar as far (6.44), so it gives less for the same cost.

  The opposite rule, a `0` read only where another channel of the pixel is
  over 32, reads 150,721 of seattle's 203,533 texels (bar 10.98, 356 views
  flagged, none retired). On dino it moves the bar to 6.31, keeps the
  minimum region at 17, flags 1,929 views, retires 417 and drops 4,024
  flags rather than 16,133. Bull's bar rises to 61.6 with 46 views flagged;
  kerry's is 94.1 with 99 flagged and 6 retired. The 32 is a trial value; 48
  gives similar results on seattle and dino.

  *The masked-plane normal.* With the setting off, reading a `0` for the
  colour test leaves the measured points as they are (278 on seattle, 245 on
  bull) and clears 2,629 visibility bits more on seattle, of 1.3 million,
  and one more on bull. With `colour_reading` on it measures 268 points of
  seattle for 265, and 213 of bull either way. The bits cleared fall,
  though: on the points measured both ways, from 137,055 to 74,357 on
  seattle and from 18,447 to 12,208 on bull. With `colour_reading` off they
  are 63,005 and 23,551 on the same points. Which is right was not judged.

  *The figures above, measured again.* The step with `colour_reading` on
  measures 265 surfaces of seattle's 281, not 261, and 224, not 220, with no
  clipped sample read. The dino calibration counts 170,867 clipped texels
  beside 709,625, not 167,950 beside 705,831. The conclusions drawn from
  them hold. Point 20's cells were not counted again.

  > _Status (2026-12-22): **Needs decision** — measured, no behaviour
  > changed, branch `fix-1220-17-clipped-pixel-count`. The choices: (a) leave
  > the rule as it is; (b) read a pixel at `0` for the colour test only, with
  > `255` still clipped; (c) read it for the colour test and the calibration;
  > (d) as (b), but only where another channel is over 32. Recommended: (d),
  > once its effect on the bits the masked-plane normal clears is judged;
  > until then (a). Only seattle gains much: 14.9% of its texels are unread
  > for a `0`, and (d) reads three quarters of them. Under (b), newly read
  > texels of near-identical pairs are over today's bar at 0.4% to 0.5% on
  > three datasets and 4.3% on dino, where 0.2% to 0.3% of the texels read
  > today are; dino's dark texels raise its bar 4%, which drops 16,133 flags
  > and retires 16 fewer views. (c) improves the calibration on seattle alone
  > (12 points more, a spread 2 to 6% lower) and leaves the other three as
  > good or slightly worse, so it is not worth moving every record for. (b)
  > and (d) make the clipped-pixel rule of the colour test differ from the
  > calibration's and from the glossary's clipped share, which the specs
  > would have to say. No choice changes the `255` texels, most of the loss
  > on dino and kerry._
  >
  > _Status (2026-12-22): **Partially done** — choice (c), by the maintainer's
  > decision: a pixel is clipped only at `255`, for the colour test, the
  > calibration, the masked-plane normal's crops and the reference view's
  > clipped share alike, branch `fix-1220-42-zero-is-not-clipped`. The
  > figures before and after are in
  > [clear-inconsistent-colour-measurements.md](../specs/core/reconstruction/clear-inconsistent-colour-measurements.md#a-pixel-at-0-read),
  > [masked-plane-colour-rule-measurements.md](../specs/core/bench/masked-plane-colour-rule-measurements.md#a-pixel-at-0-read)
  > and [reference-view.md](../specs/core/patch/reference-view.md#a-pixel-at-0-not-clipped).
  > The fall in the bits the masked-plane normal clears on seattle is mostly
  > texels that its surfaces no longer exclude. Still open: on dino the
  > colour test's expected error is too small for dark colours (5 to 6% of
  > the texels read before this change with no channel over 32 are over the
  > bar, against 0.26% of all)._
  >
  > _Status (2026-12-22): **Needs decision** — whether the colour test's
  > expected error should change for dark colours. The cause is found: the
  > calibration's chromatic leftover, one figure in stops, is more than dino's
  > bright texels show, which leaves one chroma plane no noise floor. Three
  > other treatments were built and compared with the step as it is, and none
  > is clearly better: each lowers dino's dark shares and is less even on the
  > other three datasets. The choices are to (A) keep the step as it is, which
  > the measurements favour, or (C) take the fitted share of the leftover in
  > both the fit and the statistic, the consistent form, which stores three
  > shares in the `.sfmr`. The figures are in
  > [clear-inconsistent-colour-measurements.md](../specs/core/reconstruction/clear-inconsistent-colour-measurements.md#dark-colours),
  > branch `fix-1220-43-dark-colour-measurements`._
