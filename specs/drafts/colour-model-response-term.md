# The Colour Model's Response Term: What Is Still Open

**Status:** Draft. The colour model's response term is built: per camera,
one coefficient of a curve that corrects the sRGB decode above stored value
128 by the pixel's brightest channel, held above a covered level, fitted
with the image records and kept for a camera only where its fits met their
tolerance and are increasing, its standard error from a jackknife over
groups of photographs is below the held-out leftover, and it lowers the
held-out leftover in stored levels, stored as `.sfmr` format version 20.
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)
specifies the model ([The response](../core/reconstruction/colour-model.md#the-response)),
its gauge, the calibration and what it reports, and
[formats/sfmr-file-format.md](../formats/sfmr-file-format.md#11-colour-model-version-19)
the file's section at version 20. This draft holds what is still open after
the build: the choices the maintainer may still overrule, the results to be
judged by eye, how the jackknife's verdict depends on the grouping near the
bar, and what was not measured.

Amends: [core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md),
which links this draft for these open items.

Related: [image-photometric-model.md](image-photometric-model.md), whose
open question 11 the term answers.

## Choices that can still be overruled

Each was taken in the build as the standing spec describes it; the
alternative set aside is named, with what would change the choice.

1. **The shape: one coefficient on `q²` from stored value 128.** Set aside:
   one coefficient on `q³`, which `dino_dog_toy` did not tell from `q²` held
   out and which put the exposure offsets nearer EXIF; two coefficients
   (`q²`, `q³`), whose half fits disagreed more on the small datasets; a
   curve on knots; a start level fitted per camera. What would change it: a
   camera whose held-out shortfall by brightness is not flat under the
   one-coefficient curve.
2. **The fit: the coefficient in the records' system, one row per view and
   channel, with the regressor from the median of all the point's views**
   ([The response regressor](../core/reconstruction/colour-model.md#the-response-regressor)).
   Set aside: a solve from one row per texel alternating with the records'
   fit, with a regressor from the other views, which is biased toward a
   shoulder on points of few views.
3. **The rule: converged, increasing, determined and better**, with the
   standard error from a delete-a-group jackknife over eight groups of
   photographs
   ([What is kept](../core/reconstruction/colour-model.md#what-is-kept)).
   Set aside: the vignetting rule alone, in stops, which a curve of the
   wrong sign can pass by making a stop smaller; rule 4 alone; a standard
   error from the fit's normal equations, which takes a camera's views as
   independent; half the difference of the two half fits, which is one
   difference and gave `kerry_park`'s two ground truths standard errors of
   0.028 and 0.255 for one camera; a jackknife over groups of points, which keeps every
   photograph in every refit and so hides the errors a photograph's views
   share.
4. **The gauge: the sRGB curve at and below stored value 128, per camera**
   ([The gauge](../core/reconstruction/colour-model.md#the-gauge)). Set
   aside: a slope constraint per connected set, which lets two cameras'
   mid-range slopes differ where points seen through both determine their
   ratio, but makes a camera's stored curve depend on the cameras it was
   calibrated with; an EXIF prior.
5. **Above the covered level the value is held.** Set aside: holding the
   last slope, nearer a shoulder that goes on flattening; running the curve
   on to 255.
6. **The file states each camera's response status.** Set aside: reading
   "calibrated" from a coefficient other than zero, as vignetting is read;
   storing a standard error or the reason per camera.
7. **Track View draws a row through the reference photograph's camera's
   response**
   ([gui/track-view.md § "Colour Correction"](../gui/track-view.md#colour-correction)),
   so that the row is drawn as the reference photograph would have stored
   the surface. Set aside: through the row's own camera's response, which
   leaves a row with zero gains as rendered whatever its camera but draws
   rows of two cameras with different responses differently for the same
   light. The two agree in a reconstruction of one camera. Stage 2's
   comparison across cameras needs one encoding and is
   [image-photometric-model.md](image-photometric-model.md)'s question.
8. **The vignetting is decided once, before the response.** Set aside:
   deciding it again from a pair with the responses and no vignetting, at
   two fits more. What would change it: a dataset whose vignetting decision
   flips under the responses' decode.
9. **The trimmed texels are held after six rounds, and `max_rounds` is
   20** ([The fit](../core/reconstruction/colour-model.md#the-fit)). Set
   aside: a looser tolerance; the untrimmed gain for every round, which
   ends `kerry_park`'s second ground truth's slow half fit in 7 rounds but
   changes every fit without a response; reading a fit's response rows on
   the untrimmed gain and its other rows on the trimmed one.
10. **The version label stays in stops**, with the leftover in stored
    levels in the summary and the Action Log entry. Set aside: stored
    levels in the label, the figure that compares across files.

## Results to judge by eye

`kerry_park`'s first ground truth keeps a response on both of its fisheye
cameras, with coefficients of −4.528 and −5.646 and values of −2.751 and
−2.412 stops at their covered levels of 227 and 211: larger curves than
`dino_dog_toy`'s −1.277 at 236. The rule keeps them with standard errors of
0.183 and 0.156 against a smallest leftover of 0.184, and each camera's
leftover in stored levels falls from 4.93 to 3.74 and from 5.38 to 4.70.
The second ground truth, of the same photographs, fits the same curves
(−4.427 and −5.583, −2.745 and −2.385 stops at 228 and 211) and keeps
neither, its standard errors being 0.232 and 0.198 against 0.175 (below).
Whether the curves describe the cameras, or absorb something else the
photographs share, is to be judged by looking at the rows of bright tracks
in Track View's *Colour Correction* box against the track's patch.

Two readings made on the calibration's tiles of the second ground truth by
a throwaway program, not in the repository, support the curves; neither
replaces the look.

- **Without the model.** For each pair of photographs of one camera, the
  median of `log2(decode(S_a) / decode(S_b))` over the texels both store at
  or below 128 gives the pair's exposure difference, and the same median
  over the texels whose mean stored value is in a bright range gives what
  the sRGB decode makes of that difference there; the points are split in
  two halves so that the two medians share no point. The slope of the
  second against the first, over the pairs, is 1 for a camera whose curve is
  sRGB. On `kerry_park` it is 0.45, 0.24 and 0.25 for camera 0 and 0.42,
  0.19 and 0.20 for camera 1 at stored 140 to 170, 170 to 195 and 195 to
  215, where the fitted curves give 0.58, 0.37 and 0.27, and 0.52, 0.32 and
  0.23, at the middle of each range: the photographs' exposures differ by a median of 0.4 stops
  and up to 2.7 in the dark half, and their bright texels show a quarter of
  it. On `dino_dog_toy` the slopes are 0.73, 0.56, 0.45 and 0.37 (the last
  at 215 to 250), where its curve gives 0.78, 0.60, 0.48 and 0.38.
  `seattle_backyard` shows no such relation (slopes of 0.13 and −0.13 in
  the first two ranges).
- **With the coefficient held.** With each camera's coefficient held at a
  multiple of the fitted one and the records fitted, the camera's held-out
  leftover in stored levels, pooled as rule 3 reads it, is lowest near the
  fitted coefficient and rises on both sides, so rule 3 is not passed by
  any curve that compresses the highlights:

  | Multiple of the fitted coefficient | 0 | 0.25 | 0.5 | 0.75 | 1 | 1.25 | 1.5 | 2 | 3 | 5 | −0.2 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | `kerry_park` camera 0 | 4.86 | 4.24 | 3.84 | 3.62 | 3.59 | 3.55 | 3.70 | 4.03 | 4.93 | 7.31 | 5.57 |
  | `kerry_park` camera 1 | 5.25 | 4.92 | 4.74 | 4.53 | 4.50 | 4.57 | 4.60 | 4.75 | 4.95 | 6.50 | 6.05 |
  | `dino_dog_toy` | 5.70 | 5.42 | 5.25 | 5.16 | 5.18 | 5.24 | 5.35 | 5.57 | 5.99 | 6.93 | 6.05 |

**The verdict under the jackknife.** Every checked-in file, calibrated on a
copy with the default options:

| File | Response | `b`, `M`, `log2 w` at `M` of the fit on every point | `e_k` against the smallest leftover |
|---|---|---|---|
| `dino_dog_toy`, ground truth | calibrated | −1.765, 236, −1.277 | 0.133 against 0.138 |
| `dino_dog_toy`, solve file | not calibrated: `not_determined` | −1.699, 238, −1.274 | 0.215 against 0.092 |
| `seoul_bull_sculpture`, first ground truth | not calibrated: `not_determined` | −0.450, 208, −0.179 | 0.217 against 0.076 |
| `seoul_bull_sculpture`, solve file | not calibrated: `not_determined` | −0.724, 217, −0.355 | 0.140 against 0.058 |
| `seattle_backyard`, ground truth | not calibrated: `not_determined` | −1.420, 215, −0.666 | 0.488 against 0.063 |
| `seattle_backyard`, solve file | not calibrated: `not_determined` | −4.133, 221, −2.216 | 0.390 against 0.056 |
| `kerry_park`, first ground truth | calibrated, both cameras | −4.528, 227, −2.751; −5.646, 211, −2.412 | 0.183 and 0.156 against 0.184 |
| `kerry_park`, second ground truth | not calibrated: `not_determined`, both cameras | −4.427, 228, −2.745; −5.583, 211, −2.385 | 0.232 and 0.198 against 0.175 |

Every fit of these eight calibrations meets its tolerance. Two files of the
same photographs still get different verdicts in two places, for different
reasons:

- `kerry_park`'s two ground truths fit the same curves, and both sit at the
  bar; their standard errors differ by less than the grouping alone moves
  them (below).
- `dino_dog_toy`'s solve file fits the curve its ground truth does, with a
  standard error of the same size, and is refused for its bar: its
  held-out leftover is 0.092 where the ground truth's is 0.138.

## The jackknife's dependence on the grouping near the bar

The standard error is read over eight groups of photographs, and on these
datasets a few photographs carry most of the spread, so the figure moves by
a factor of two to three with which photographs share a group. Under the
default grouping and three other hashes of the image index:

| File | Standard error under four groupings | Bar |
|---|---|---|
| `dino_dog_toy`, ground truth | 0.133, 0.090, 0.100, 0.043 | 0.138 |
| `kerry_park`, first ground truth, camera 0 and camera 1 | 0.183, 0.479, 0.328, 0.271; 0.156, 0.422, 0.271, 0.176 | 0.184 |
| `kerry_park`, second ground truth, camera 0 and camera 1 | 0.232, 0.416, 0.324, 0.217; 0.198, 0.396, 0.277, 0.149 | 0.175 |
| `seoul_bull_sculpture`, solve file | 0.140, 0.215, 0.097, 0.454 | 0.058 |

`dino_dog_toy`'s ground truth is kept under all four, and the files not in
the table are not determined under all four. A camera at the bar, as both of
`kerry_park`'s ground truths are, gets the verdict of the grouping, and the
two files' verdicts differ for that reason. Two remedies, neither measured:

- **A delete-one-photograph jackknife**: a refit per photograph rather than
  per group, which takes the grouping out of the figure. It costs one warm
  refit per photograph, 48 on `kerry_park` and 85 on `dino_dog_toy`. The
  fit on every point and the eight refits it starts now take the whole
  calibration of `dino_dog_toy`'s ground truth from 7.8 s to 14.0 s, and
  that of `kerry_park`'s second from 2.1 s to 5.0 s.
- **The estimate averaged over several groupings**, which keeps the cost a
  multiple of eight refits; how far it narrows the spread is not measured.

Separately, the bar is a per-view leftover: it shrinks as the points get
better, while the standard error is a per-photograph quantity, which better
points do not shrink. That is why `dino_dog_toy`'s solve file is refused
where its ground truth is kept, with coefficients of −1.699 and −1.765 and
standard errors of 0.215 and 0.133, against bars of 0.092 and 0.138. Whether
the bar should be a per-photograph figure too is open.

## Not measured

- Whether one curve serves every photograph of a camera: a coefficient
  fitted per image, for the images with enough bright tiles, spreading by
  more than its standard error allows would show it does not.
- A reconstruction whose cameras differ in make, where the encode Track View
  draws with (choice 7) matters.
- A per-texel version of the leftover in stored levels.
- The term on a solve that was not cleaned by hand, where glare views are
  present.
- With the response, the figures the standing spec gives from calibrations
  that fit none: the records of images withheld from a joint calibration
  and added, the nested-split leftover on `dino_dog_toy` and `kerry_park`,
  their largest standard errors per image, and Track View's mapping time.
