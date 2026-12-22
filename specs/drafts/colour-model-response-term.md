# The Colour Model's Response Term: What Is Still Open

**Status:** Draft. The colour model's response term is built: per camera,
one coefficient of a curve that corrects the sRGB decode above stored value
128 by the pixel's brightest channel, held above a covered level, fitted
with the image records and kept for a camera only where, in this order,
its two half fits met their tolerance and are increasing, it lowers the
camera's held-out leftover in stored levels, its three channels' residuals
taken together, and its coefficient is at least three standard errors from
zero (`z ≥ 3`), the standard error from a jackknife over groups of
photographs whose fits must also meet their tolerance and stay increasing,
and where the model's own fit with it meets its tolerance too, stored as
`.sfmr` format version 20.
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)
specifies the model ([The response](../core/reconstruction/colour-model.md#the-response)),
its gauge, the calibration and what it reports, and
[formats/sfmr-file-format.md](../formats/sfmr-file-format.md#11-colour-model-version-19)
the file's section at version 20. This draft holds what is still open after
the build: the choices the maintainer may still overrule, the results to be
judged by eye, the limits of the term that the measurement found, and what
was not measured.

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
3. **The rule: converged and increasing, better held out in stored levels
   pooled over the channels, then `z ≥ 3`**, with the standard error from a
   delete-a-group jackknife over eight groups of photographs (a group per
   photograph for a camera of eight or fewer), run only for
   a camera that passed the first two, and the model's own fit converged
   ([What is kept](../core/reconstruction/colour-model.md#what-is-kept)).
   Set aside: the vignetting rule alone, in stops, which a curve of the
   wrong sign can pass by making a stop smaller; "better" alone; "better"
   in at least two channels of three, which on the four smaller files let
   a channel's split-to-split variation decide (`seattle_backyard`'s solve
   file was kept in six of seven splits of the points and `NotBetter` in
   the seventh, where the pooled figure is lower in all seven); a margin on
   the pooled figure, since `z` already decides whether the data determine
   a curve and condition 2 only checks that held-out prediction is no
   worse; a standard error from the fit's normal equations, which takes a
   camera's views as independent; half the difference of the two half
   fits, which is one difference and gave `kerry_park`'s two ground truths
   standard errors of 0.028 and 0.255 for one camera; a jackknife over
   groups of points, which keeps every photograph in every refit and so
   hides the errors a photograph's views share; and the standard error of
   the curve at the covered level compared with the smallest channel's
   held-out leftover, which set a per-photograph figure against a per-view
   one, so that the verdict moved with the points' quality (it refused
   `dino_dog_toy`'s solve file and kept its ground truth, whose curves and
   standard errors are alike) and with the grouping (`kerry_park`'s two
   ground truths, which sat at that bar, got different verdicts). What would
   change it: a camera whose `z` crosses 3 between groupings, as
   `seoul_bull_sculpture`'s solve file's does (1.5 to 3.3), on a dataset
   where its verdict matters; then a delete-one-photograph jackknife, which
   puts every camera of the checked-in files at or below 1.81 or at or above
   5.48, at one refit per photograph.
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
11. **A texel clipped in one view is read in no view of its point**
    ([What is used](../core/reconstruction/colour-model.md#what-is-used)),
    though a texel that one view does not see is read in the others. Set
    aside: taking a clipped texel out of the clipping view alone, which the
    same argument supports. Measured on 2026-12-16, when a pixel at `0`
    was clipped as well as one at `255`, with a texel counted
    once for each view that sees it: `dino_dog_toy`'s ground truth has
    13.48 million, of which 3.99 million are at a texel some view clips and
    0.53 million are clipped in their own view; `seattle_backyard`'s ground
    truth has 1.36 million, 0.60 million and 0.22 million, and under the
    rule set aside it uses 275 points and 2,359 observations for 263 and
    2,265. The texels it adds are stored near the top of the range by the
    views that keep them, and the rule set aside changes what the
    responses are fitted on. On `kerry_park`'s first ground truth the
    covered levels go from 227 and 211 to 246 and 245 and the curves'
    values there from −2.76 and −2.46 stops to −3.93 and −4.15; `z` goes
    from 15.6 and 15.8 to 10.0 and 11.1 there, from 11.8 and 12.1 to 8.2
    and 8.7 on its second, from 6.2 to 6.0 on `seattle_backyard`'s solve
    file and from 9.60 to 10.05 on `dino_dog_toy`'s ground truth, each
    response still kept. The held-out leftover in stops rises by 3% to 4%
    in every channel on `kerry_park`'s first ground truth and by 2% to 4%
    on its second, and its records move by 0.06 stops rms; it rises by
    2.6% in red on `dino_dog_toy`'s ground truth; and it falls by 2% to 7%
    on `seattle_backyard`'s ground truth, whose leftover in stored levels
    falls by 12% in red. What would decide it: the corrected tiles of
    those texels judged by eye, with the leftover read on one fixed set of
    views under both rules.

## Results to judge by eye

`kerry_park`'s two ground truths keep a response on both of their fisheye
cameras, with coefficients of −4.528 and −5.646 (first) and −4.427 and
−5.583 (second), and values of −2.75 and −2.41 stops at covered levels of
227 and 211: larger curves than `dino_dog_toy`'s −1.277 at 236. Their `z`
are 15.0 and 15.5, and 11.8 and 12.1, and each camera's leftover in stored
levels is lower with the response in every channel, by 0.7 to 1.4 levels.
`seattle_backyard`'s solve file keeps a curve of −2.22 stops at 221, at a
`z` of 5.7, where its ground truth keeps none. Whether the curves describe
the cameras, or absorb something else the photographs share, is to be
judged by looking at the rows of bright tracks in Track View's *Colour
Correction* box against the track's patch.

Two readings made on the calibration's tiles of `kerry_park`'s second
ground truth by a throwaway program, not in the repository, support the
curves; neither replaces the look.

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
  `seattle_backyard` shows no such relation by this slope (0.13 and −0.13
  in the first two ranges). The model-free reading of the standing spec
  ([The limits of the response, as measured](../core/reconstruction/colour-model.md#the-limits-of-the-response-as-measured)),
  a median over pairs of the ratio of the bright texels' difference to the
  dark texels', does show a large shoulder there (0.66, 0.46 and 0.30 of
  the exposure difference kept at 128 to 159, 160 to 191 and 192 to 223 on
  its ground truth). Why the two readings disagree on `seattle_backyard`
  is not established.
- **With the coefficient held.** With each camera's coefficient held at a
  multiple of the fitted one and the records fitted, the camera's held-out
  leftover in stored levels, pooled over its three channels, is lowest
  near the fitted coefficient and rises on both sides, so no curve that
  compresses the highlights more or less than the fitted one does better
  held out:

  | Multiple of the fitted coefficient | 0 | 0.25 | 0.5 | 0.75 | 1 | 1.25 | 1.5 | 2 | 3 | 5 | −0.2 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | `kerry_park` camera 0 | 4.86 | 4.24 | 3.84 | 3.62 | 3.59 | 3.55 | 3.70 | 4.03 | 4.93 | 7.31 | 5.57 |
  | `kerry_park` camera 1 | 5.25 | 4.92 | 4.74 | 4.53 | 4.50 | 4.57 | 4.60 | 4.75 | 4.95 | 6.50 | 6.05 |
  | `dino_dog_toy` | 5.70 | 5.42 | 5.25 | 5.16 | 5.18 | 5.24 | 5.35 | 5.57 | 5.99 | 6.93 | 6.05 |

**The verdicts.** The standing spec gives each of the eight checked-in
files' verdict, `b`, `z` under seven groupings and with a refit per
photograph, and its leftover in stored levels pooled over the channels
([The held-out leftover](../core/reconstruction/colour-model.md#the-held-out-leftover)).
Under `z ≥ 3` both of `dino_dog_toy`'s files and both of `kerry_park`'s
keep their responses, `seattle_backyard`'s solve file keeps one and its
ground truth does not, and `seoul_bull_sculpture`'s two keep none. Seven of
the eight get the same verdict under each of seven groupings;
`seoul_bull_sculpture`'s solve file, at a `z` of 1.5 to 3.3, does not.

## The remaining limits

Measured on 2026-12-15 and recorded in the standing spec
([The limits of the response, as measured](../core/reconstruction/colour-model.md#the-limits-of-the-response-as-measured)),
with the figures; this change addresses none of them.

- **Every checked-in dataset shows a shoulder** by the model-free reading:
  `seattle_backyard`'s is large, and the curve fitted on its solve file
  predicts its ground truth's reading above stored 160 better than the
  curve its ground truth fits; `seoul_bull_sculpture`'s is mild, about 0.8
  between stored 160 and 224; `kerry_park`'s two ground truths read alike.
- **The form `b · q²` from 128 is too stiff at the onset.**
  `seattle_backyard` and `kerry_park` compress more at stored 128 to 159
  than any curve of the form that fits them further up allows.
- **`dino_dog_toy`'s photographs differ from the sRGB curve between stored
  64 and 128.** The gauge takes the sRGB decode there as exact, so the fit
  reads the difference as a smaller stop, which shrinks the exposure
  offsets: their slope against EXIF exposure is 0.79 without the term and
  1.09 with it, and neither is 1.
- **A ground truth and a solve file of the same photographs can get
  different verdicts** (`seattle_backyard`; `seoul_bull_sculpture`'s are
  refused by different conditions). Their points differ, and their half
  fits with them; which difference between the points causes it is not
  established, and the pairs of photographs the reading uses span as much
  exposure in the ground truths as in the solve files.
- **Condition 2 is read on one split of the points.** Over seven splits
  the pooled leftover is lower with the response in every split on every
  file that keeps one, by 0.1% to 3.1% on `seattle_backyard`'s solve file,
  the smallest margin; on the three files that keep none its sign changes
  with the split, and `z` refuses each of them wherever condition 2
  passes.
- **Grouping photographs by image index splits a rig's simultaneous
  frames** between groups, which makes `z` optimistic where the two frames
  of one moment share an error.
- **Eight groups give a standard error that moves about twofold with the
  grouping, and one photograph can dominate it**: on `seattle_backyard`'s
  ground truth, leaving out `seattle_backyard_26.jpg` alone moves the
  coefficient by +0.97, where no other photograph moves it by more than
  0.25.

## Not measured

- Whether one curve serves every photograph of a camera: a coefficient
  fitted per image, for the images with enough bright tiles, spreading by
  more than its standard error allows would show it does not.
- A reconstruction whose cameras differ in make, where the encode Track View
  draws with (choice 7) matters.
- A per-texel version of the leftover in stored levels.
- The term on a solve that was not cleaned by hand, where glare views are
  present.
