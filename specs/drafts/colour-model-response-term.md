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

## Slow rounds under the trimmed gain

A fit that holds a response takes more rounds, and two pairs of half fits on
the checked-in datasets end on the cap of 10: one of `seattle_backyard`'s
(its response is not kept) and one of `kerry_park`'s (its responses are
kept). `seattle_backyard`'s fit on every point with a response fitted ends
on its tolerance in 8 rounds, and its half fit that ends on the cap would
end on it in 11. With `trim_share` 1 the same three fits take 7, 4 and 7
rounds, so the slow rounds come from the trimmed gain. Taking the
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
