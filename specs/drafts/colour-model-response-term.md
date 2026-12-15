# The Colour Model's Response Term: What Is Still Open

**Status:** Draft. The colour model's response term is built: per camera,
one coefficient of a curve that corrects the sRGB decode above stored value
128 by the pixel's brightest channel, held above a covered level, fitted
with the image records and kept for a camera only where its two half fits
are increasing, agree to within the held-out leftover and lower the
held-out leftover in stored levels, stored as `.sfmr` format version 20.
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)
specifies the model ([The response](../core/reconstruction/colour-model.md#the-response)),
its gauge, the calibration and what it reports, and
[formats/sfmr-file-format.md](../formats/sfmr-file-format.md#11-colour-model-version-19)
the file's section at version 20. This draft holds what is still open after
the build: the choices the maintainer may still overrule, the results to be
judged by eye, the slow rounds of a fit with a response, and what was not
measured.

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
3. **The rule: increasing, determined and better**
   ([What is kept](../core/reconstruction/colour-model.md#what-is-kept)).
   Set aside: the vignetting rule alone, in stops, which a curve of the
   wrong sign can pass by making a stop smaller; rule 3 alone; a standard
   error from the fit's normal equations, which takes a camera's views as
   independent.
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
9. **`max_rounds` stays 10** (below).
10. **The version label stays in stops**, with the leftover in stored
    levels in the summary and the Action Log entry. Set aside: stored
    levels in the label, the figure that compares across files.

## Results to judge by eye

`kerry_park`'s second ground truth keeps a response on both of its fisheye
cameras, with coefficients of −4.427 and −5.582 and values of −2.745 and
−2.384 stops at their covered levels of 228 and 211: larger curves than
`dino_dog_toy`'s −1.277 at 236. The rule keeps them (standard errors of
0.026 against a smallest leftover of 0.176), and the leftover in stored
levels falls from 4.76 / 4.97 / 5.38 to 3.66 / 3.92 / 4.46. Whether the
curves describe the cameras, or absorb something else the photographs
share, is to be judged by looking at the rows of bright tracks in Track
View's *Colour Correction* box against the track's patch.

Two readings made on the calibration's tiles by a throwaway program, not in
the repository, support the curves; neither replaces the look.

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

**The verdict moves with the points.** The other checked-in files of the
same photographs, calibrated by `sfm xform --calibrate-colour-model` on
copies:

| File | Response | Half fits' `b`, or `log2 w` at the covered level | `e_k` against the smallest leftover |
|---|---|---|---|
| `kerry_park`, first ground truth (380 points) | not calibrated: `not_determined`, both cameras | −4.03 and −4.87; −5.01 and −6.10 | 0.255 and 0.233 against 0.184 |
| `seattle_backyard`, solve file (928 points) | calibrated: −4.186 to 221, −2.24 stops there | −4.148, −4.041 | 0.029 against 0.057 |
| `seoul_bull_sculpture`, second ground truth (253 points) | not calibrated: `not_determined` | −0.749, −0.171 | 0.112 against 0.067 |
| `seoul_bull_sculpture`, solve file (404 points) | calibrated: −0.724 to 217, −0.36 stops there | −0.674, −0.676 | 0.0005 against 0.058 |
| `dino_dog_toy`, solve file (5950 points) | calibrated: −1.699 to 238, −1.27 stops there | −1.712, −1.674 | 0.015 against 0.092 |

`kerry_park`'s two ground truths hold the same 48 photographs and nearly the
same points, and rule 2 reads a standard error of 0.026 stops on one and
0.255 on the other: the rule's figure is half of one difference of two half
fits, which for a curve whose standard error is `σ` is below a bar `L` with
the probability that a standard normal value is within `L / σ` of zero,
about a half where `σ` is one and a half times `L`. So a response whose
standard error is somewhat above the leftover is kept on about every second
split. `seattle_backyard`'s solve file keeps a curve of −2.24 stops where
its ground truth, with fewer points, reads the same photographs as not
determined. What would settle it: the half-fit difference over several
splits, or a standard error from leaving out groups of points.

## Slow rounds under the trimmed gain

A fit that holds a response takes more rounds, and two pairs of half fits on
the checked-in datasets end on the cap of 10: one of `seattle_backyard`'s
(its response is not kept) and one of `kerry_park`'s (its responses are
kept). `seattle_backyard`'s fit on every point with a response fitted ends
on its tolerance in 8 rounds, and its half fit that ends on the cap would
end on it in 11. `kerry_park`'s half fit that ends on the cap does not
settle at all: given 200 rounds it runs all of them, each changing some
value by about 0.0035 stops against the tolerance of 0.003, with its two
coefficients fixed to the fourth decimal; the fit on every point, which the
kept responses are taken from, ends on its tolerance in 7. With
`trim_share` 1 the three fits of `seattle_backyard` take 7, 4 and 7 rounds
and that half fit of `kerry_park` ends in 7, so the slow rounds and the fit
that does not settle come from the trimmed gain. Nothing checks that a fit
whose response is kept ended on its tolerance: a fit that ends on the cap
returns its last round's model, and `rounds` equal to `max_rounds` is the
only sign of it. Taking the
regressor over the texels the trim kept made it worse (a first step of the
wrong sign and rounds that do not settle). Proposals, none measured:

- raise `max_rounds`, at the cost of time on every dataset;
- read a fit's response rows on the untrimmed gain and its other rows on
  the trimmed one;
- stop on the response separately from the records.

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
