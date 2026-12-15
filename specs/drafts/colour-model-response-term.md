# The Colour Model's Response Term

**Status:** Draft. A proposal to add one term to the colour model of
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md):
the camera's **response**, which describes how the camera's tone curve
differs from the sRGB curve the model assumes today. Nothing here is built.

Decided by the maintainer (2026-12-14):

- the colour model gains a response term, the camera's tone curve;
- the change is a new `.sfmr` format version, 20, the next after 19.

Not decided: everything else. This draft proposes it from the measurements
of the 2026-12-14 colour-model quality study, from a prototype of the
proposed fit run for this draft on the study's saved tiles
([Measured](#measured)), and from the conventions of the model as built.
Each choice is listed under [Open questions](#open-questions) with the
alternative set aside, for the maintainer to confirm or overrule before
the code is written.

Amends, once built:

- [core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md):
  the model, the function that applies it, the calibration and what it
  reports;
- [formats/sfmr-file-format.md](../formats/sfmr-file-format.md#11-colour-model-version-19):
  the `colour_model/` section, as version 20, under
  [formats/format-versions.md](../formats/format-versions.md);
- [python-bindings.md](../python-bindings.md#the-colour-model),
  [calibrate-colour-model-command.md](../cli/reconstruction/xform/calibrate-colour-model-command.md),
  [gui/edits/calibrate-colour-model.md](../gui/edits/calibrate-colour-model.md)
  and [gui/track-view.md](../gui/track-view.md): what each reports and
  draws.

Related: [image-photometric-model.md](image-photometric-model.md), the
draft the colour model comes from. It lists the response curve as deferred
([Stage 1 in detail, The model](image-photometric-model.md#the-model)) and
holds it as its open question 11
([Open questions](image-photometric-model.md#open-questions)); this draft
answers that question.

## Purpose

A camera does not store the light it records. It passes the light through
a **tone curve** and stores the result as 8-bit values. The colour model
undoes that curve before it compares photographs, and today it assumes
the curve is the sRGB curve for every camera. A phone camera's curve is
not: it compresses the highlights, so that a bright pixel holds more light
than the sRGB decode of its stored value says. The response term is a
correction of the decode, one curve per camera, fitted from the
reconstruction's own tracks with the rest of the model. A model whose
response terms are all zero is the model as it is today.

**What goes wrong without it.** The colour model maps a photograph into
the common colour space by one gain per channel. A gain is right in linear
light only. Where the decode understates bright values, a photograph that
is exposed brighter than the others has its bright pixels read too dark
and its dark pixels too bright after its gain is taken out, and a darker
photograph the reverse. Measured on `dino_dog_toy` with the model as
built, on points held out of the fit, for the views exposed more than 0.2
stops over the other views of their point (median over texels of
`log2(value / value predicted from the other views)`, in stops):

| Stored value the other views predict for the pixel's brightest channel | 0–60 | 60–100 | 100–140 | 140–170 | 170–195 | 195–215 | 215–230 | 230–240 | 240–248 | 248–255 |
|---|---|---|---|---|---|---|---|---|---|---|
| as built | +0.22 | +0.20 | +0.18 | +0.10 | +0.03 | −0.04 | −0.09 | −0.13 | −0.20 | −0.32 |
| with a response term (the study's) | +0.03 | +0.04 | +0.05 | +0.01 | −0.01 | −0.03 | −0.05 | −0.10 | −0.20 | −0.35 |

A view at the exposure of the others shows nothing at any level (within
0.06 stops as built), so this is not an error of the records: each record
is right for its photograph as a whole and wrong for its bright and dark
tiles. One row of one track shows the size: point 580 in image index 52,
the photograph with the highest exposure of the 85, whose tile has a
median stored red of 235. Through the model as built the row reads 0.40,
0.43 and 0.24 stops darker than the point's other views in R, G and B,
with green at 191 and blue at 142, far from any clipping. With a response
term it reads within about 0.1 stops (−0.09, −0.12 and +0.08 held out).

The same error is in the exposure offsets. Fitted with the sRGB decode
they follow the photographs' EXIF exposure (`log2(time × ISO)`) with a
slope of 0.79: the model reads a photograph exposed one stop over as 0.79
stops brighter, because the highlights that carry most of the fit are
compressed.

**What it does not address.** Glare, sheen and every other colour that
changes with the viewpoint. The study's other bright row of the same
point, image index 64, is a reflection of the light: 0.33, 0.87 and 1.66
stops brighter than the others in R, G and B at mid-range stored values,
and the response term leaves it as it is (+0.27, +0.83, +1.61). Such
views are removed or masked
([image-photometric-model.md § "The diffuse-surface principle"](image-photometric-model.md#the-diffuse-surface-principle)),
not modelled, and this draft proposes nothing for them. It also proposes
no curve per photograph and no curve per channel
([Non-goals](#non-goals)).

## The model

### The formula

A photograph's stored 8-bit colour `(S_R, S_G, S_B)` at position `x`, in
image `i` of camera `k`, is mapped to the common colour space in linear
light, per channel `ch`:

```
L_ch     = decode(S_ch / 255)                          the sRGB decode, as today
m        = max(S_R, S_G, S_B)                          the pixel's brightest stored value
q        = max(min(m, M_k) − 128, 0) / 127
log2 w_k(m) = β_k · q²                                 the response term, in stops
log2 g_ch   = Δt_i + c_i,ch + log2 v_k,ch(r(x)) + log2 w_k(m)
L_common,ch = L_ch / g_ch
```

| Term | Scope | Parameters | Meaning |
|---|---|---|---|
| Response | per camera | `β_k` (`coefficient`) | `log2 w_k(m)`: how many stops brighter the sRGB decode of a pixel is than the light the camera recorded, as a function of the pixel's brightest stored value `m`, the same for the pixel's three channels. Negative where the camera compresses: a camera with a highlight shoulder has `β_k < 0` |
| Covered level | per camera | `M_k` (`covered_level`) | The largest brightest-channel value the curve was fitted on data for. Above it the curve keeps its value at `M_k` |

- **Where it sits.** The response term follows the sRGB decode and joins
  the other terms in `log2 g`. It does not replace the decode: the decode
  stays the per-channel sRGB function, and the response is a gain on its
  result that depends on the pixel. Every term of `log2 g` then has one
  sign and one unit: stops by which the decoded photograph is brighter
  than the common colour space.
- **It reads the pixel's brightest channel and scales the three channels
  together.** `m` is taken over the three stored values of the pixel, and
  the three channels are divided by the same `w_k(m)`. So the term changes
  a pixel's brightness and not the ratios between its channels: it is a
  hue-preserving curve.
- **The identity.** `β_k = 0` gives `w_k = 1` at every `m`, and the formula
  is today's. So does `M_k ≤ 128`, whatever `β_k` is. Every camera of an
  identity model holds `β_k = 0` and `M_k = 0`, and every camera of a
  file older than version 20 reads as that.
- **A sample of a rendered tile** is three blended stored values. `m` is
  the largest of them, a real number where a caller holds one, and the
  formula applies as written.
- **A photograph with fewer than three channels** is read as grey, as
  today, so `m` is its one value.

The inverse, from a common-space value to what photograph `i` would store
for it:

```
E_ch  = L_common,ch · 2^(Δt_i + c_i,ch + log2 v_k,ch(r(x)))    the light as the camera recorded it
E_max = max(E_R, E_G, E_B)
m     = the stored value at which  Λ_k(m) = E_max,   Λ_k(m) = decode(m / 255) / w_k(m)
S_ch  = 255 · encode(E_ch · w_k(m))                    encode the inverse of decode, not clamped
```

`Λ_k(m)` is the light camera `k` stores as `m` in a pixel's brightest
channel. The inverse exists because `Λ_k` is strictly increasing
([below](#monotone-and-smooth)). For the brightest channel `S = m`.

### The parametrisation

One coefficient per camera, on a fixed shape: `log2 w_k(m) = β_k q²` with
`q` running from 0 at stored value 128 to 1 at 255, and zero at and below
128.

**Why a fixed shape with one coefficient, and not knots.** The study
fitted the curve as a piecewise-linear function on 20 knots of the stored
value, of which about 12 had data. Three things speak against storing
that form:

1. *The data do not support its freedom.* On `dino_dog_toy`, the one
   dataset that constrains a curve at all, the curves fitted on the two
   halves of the points differ by up to 0.10 stops between stored 128 and
   234 (the study's summary says 0.08, which is the difference at 234;
   the largest is at 216). The study's 20-knot curve, between stored 64
   and 241, is reproduced by `a + b · log2 decode(m) + β q²` to within
   0.032 stops (0.014 rms), where `a` and `b` are the two numbers the data
   do not determine ([The gauge](#the-gauge)). The departure of the
   proposed shape from the fitted knots is a third of what the knots
   themselves are uncertain by. A second coefficient (`q³`) lowers the
   largest departure from 0.032 to 0.031. Held out, the prototype of
   this draft's fit reaches with the one coefficient what the study's
   knots reach: 4.64 / 4.94 / 6.00 stored levels against 4.58 / 4.97 /
   5.98, from 5.51 / 5.44 / 6.15 with no response.
2. *Knots need rules the shape has built in.* A knot curve needs a rule
   for knots without data (the study's reached 3 stops at stored 0 and 16,
   which had under a thousand rows, and it held them at the nearest
   supported value by a fixed count), a smoothness penalty, an inequality
   per interval to stay increasing, and a constraint to fix the gauge.
   The shape needs none: it is smooth, it is zero where the shadows give
   no data, a shoulder is increasing for any size, and its gauge is fixed
   by its form.
3. *The second coefficient is not determined on small data.* In the
   prototype of this draft's fit, the form `β_1 q² + β_2 q³` gave half-fit
   curves 0.80 stops apart on `seoul_bull_sculpture` and 1.05 on
   `seattle_backyard`, where one coefficient gave 0.15 and 0.99.

**Why this shape.** The study describes the camera's curve as sRGB's up to
the mid-range with "a shoulder across the upper half": its slope relative
to sRGB's is 1.06, 1.08 and 1.02 at stored 40, 80 and 128, then 0.69 at
180, 0.52 at 210, 0.44 at 230 and 0.38 at 240. A term that is zero up to
the middle of the stored range and grows as the square of the distance
above it has that behaviour with one number. The start, 128, is a
constant of the model and not a parameter: with it free the fit is
nonlinear, and on the study's curve a start of 112 or 144 fits worse
(0.038 and 0.049 stops against 0.032).

**What the shape cannot hold.** A toe in the shadows; a shoulder that
starts well above 128 and then bends sharply; any departure from sRGB
below 128 other than a gain. The study's knots suggest a toe (the pixel
holds 0.13 stops more light than sRGB says at stored 64, and 0.41 at 48),
but it reports the fit as unsupported below 48, where a knot's value moved
by 0.2 to 0.4 stops per iteration. If a camera shows one of these, the
term fits what it can and the rest stays in the leftover.

#### Monotone and smooth

`Λ_k(m) = decode(m / 255) / w_k(m)` must be strictly increasing in `m`,
or two stored values would decode to one light and the inverse would not
exist. With `β_k ≤ 0` it is, for any size of `β_k`: both factors increase.
With `β_k > 0` it is while `β_k · 2q / 127` stays below the slope of
`log2 decode`, which at stored 255 is 0.0129 stops per level, so for
`β_k < 0.82` when `M_k = 255`. `ColourModel::new` refuses a response whose
`Λ_k` is not strictly increasing over the stored values `0 ..= 255`, a
format reader refuses a file that holds one, and the calibration does not
keep one. The curve is smooth by its form: it and its first derivative are
continuous at 128.

### The ends of the curve

- **Near black, and up to stored 128,** the model is today's: the sRGB
  decode and nothing else. The shadows are where 8-bit values say least
  about a curve (one stored level is a twentieth of a stop at 48, a
  tenth at 20 and a whole stop at 1), so the term claims nothing there.
- **Above the covered level** the curve keeps its value at `M_k`, as a
  vignetting curve keeps its value past its covered radius, and for the
  same reason: a curve fitted to observations says nothing beyond them.
  Held, the decode above `M_k` has the sRGB curve's slope again, at the
  gain `1 / w_k(M_k)`. Two alternatives were set aside. Running the
  quadratic on to 255 extrapolates the steepest part of the curve into
  the range with the least data. Continuing the last fitted slope would
  be nearer the truth for a shoulder, which goes on flattening, but one
  curve on the brightest channel is the wrong model near 255 in any case:
  the study finds that above about stored 240 the brightest channel also
  clips by itself, which shifts hue, and that a shortfall of 0.20 stops at
  240 to 248 remains after its response term. Holding the value
  understates the light of the brightest pixels by a bounded amount and
  never invents a large gain.
- **The covered level** is the 0.99 quantile of the brightest stored
  values of the camera's used texels, over its used views, read on the
  tiles before any fit, as the covered radius is the 0.99 quantile of its
  views' radii. On the study's tiles it is 236 on `dino_dog_toy`, 208 on
  `seoul_bull_sculpture` and 215 on `seattle_backyard`. A camera with no
  used view has a covered level of `0`.
- **Values no stored value reaches.** A common-space value can ask a
  photograph for more light than it stores as 255. The inverse above
  continues past 255 by the held curve, `m = 255 · encode(E_max ·
  w_k(M_k))`, and is not clamped, as `srgb_encode` is not clamped today.

### The encode

Two things encode a common-space value back to the stored scale: a
prediction of what a photograph stores (the calibration's leftover in
stored levels, [below](#the-leftover-in-stored-levels)) and a picture
(Track View's colour-corrected tiles).

- **The prediction** uses the inverse above with the photograph's own
  record and its camera's response.
- **The picture** uses the same inverse with the record left out: each
  row's tile, mapped into the common colour space, is encoded through the
  response of that row's camera. A tile of a photograph whose record is
  zero is then drawn byte for byte as rendered, whatever its camera's
  response, since the decode and the encode cancel: the box changes a row
  only by its photograph's record. Encoding the common-space value with
  the sRGB encode instead would draw every compressed highlight expanded:
  under the curve the prototype fits on `dino_dog_toy`, a pixel stored at
  234 holds 1.9 times the light of sRGB white, so most of that scene's
  table would be drawn white.
- **A value brighter than white** is one whose brightest channel holds
  more light than the camera stores as 255, `Λ_k(255) = 1 / w_k(M_k)`.
  With the sRGB decode that light is 1. With a shoulder it is more
  (2.4 times that on `dino_dog_toy`, by the prototype's curve), so a
  tile lifted by its record reaches white later than it does today, as
  it would have in the camera. The
  core function returns the value past 255 and the viewer clamps it when
  it draws, as today.
- **Rows of two cameras** are encoded through two curves. Where the
  curves differ, the same common-space value is drawn a little
  differently in the two rows
  ([open question 7](#open-questions)).

### One curve per camera

The term is one curve for every photograph of a camera. That is an
assumption. A phone can choose its tone curve per photograph, and vary it
across one photograph. The study did not test it. What would show it
false: a coefficient fitted per image, for the images with enough bright
tiles, spreading by more than its standard error allows; or, without a
fit, the shortfall-by-brightness table above computed per image with
slopes that differ between images at one exposure. The study has one
hint: with its term, four later bright views of point 580 (images 77 to
81) move from about 0 to +0.17 to +0.30 stops, which is either view
dependence the compression was hiding or a curve too strong for those
photographs. If the assumption fails for a camera, the calibration's own
rule catches the gross case: a curve that does not describe held-out
points better than sRGB is not kept
([Which cameras' responses are calibrated](#which-cameras-responses-are-calibrated)).

## The gauge

The data determine the curve's shape and not two numbers.

1. **A constant.** Adding `a` to `log2 w_k(m)` at every `m`, and
   subtracting it from the exposure offset of every image of camera `k`,
   changes nothing.
2. **The size of a stop.** For any `γ > 0`, replace
   `log2 w_k(m)` by `γ · log2 w_k(m) − (γ − 1) · log2 decode(m / 255)`
   for every camera of a connected set. Every pixel's brightest channel
   is then `Λ(m)^γ` where it was `Λ(m)`, and the other two channels keep
   their ratios to it. A change of exposure by a factor `E`, which
   multiplied the three channels by `E`, multiplies them by `E^γ`. So
   with every exposure offset multiplied by `γ`, and every surface value
   `s_ch` replaced by `s_ch · s_max^(γ − 1)`, every comparison between
   views is as it was. A pure power law is the case
   [image-photometric-model.md](image-photometric-model.md#the-model)
   measured: no exponent is preferred.

   The study states this freedom as exact. It is exact for the exposure
   offsets, and for vignetting that is equal in the three channels. A
   channel offset changes which light the brightest channel holds:
   under the change, the offset `c_b` of the pixel's brightest channel
   `b` adds `(γ − 1) · c_b` to the gain of all three channels, which an
   exposure offset absorbs only while one channel is the brightest in
   every pixel. So the data hold a little information on `γ` where
   colour balance moves between photographs and the brightest channel
   differs between pixels. It is too little to fix `γ`, and nothing in
   this draft uses it.

**The constraint.** The form fixes both numbers: `log2 w_k(m) = 0` at and
below stored 128. A constant other than zero moves the curve below 128,
and so does any `γ` other than 1. In words: *the camera's curve is the
sRGB curve at and below stored 128, and a stop has the size the sRGB
decode gives it there*.

- **It is the study's gauge made exact.** The study fixed the gauge by
  `log2 w(128) = 0` and a zero slope of the least-squares line through
  `log2 w` against `log2 decode` over the knots from 40 to 180, the knots
  weighted by their row counts: "sRGB's slope in the mid-range". That
  statistic depends on the data's histogram, so two calibrations of one
  camera fix two gauges, and a reader of a stored curve cannot check it.
  A numeric check on the study's `dino_dog_toy` curve shows how much the
  choice of range and weights moves the size of a stop: against the
  study's gauge, the same line with every stored value from 40 to 180
  weighted alike gives stops 6.8% larger; from 64 to 160, 2.5% larger;
  from 64 to 192, 2.7% smaller; from 32 to 128, 16% larger. The proposed
  form, fitted to the study's curve, gives 4.9% larger (the `b` of the
  fit under [The parametrisation](#the-parametrisation)), and fitted to
  the data by the prototype, 10% larger (the ratio of the two slopes
  against EXIF below).
- **EXIF supports any of these and cannot choose among them.** With the
  study's term in the study's gauge the exposure offsets follow EXIF
  `log2(time × ISO)` with a slope of 0.99 (0.79 as built), which EXIF was
  not used to produce. The scatter about that line is 0.28 stops over 85
  photographs, so the slope's own standard error is about 0.06
  (`0.28 / (0.49 · √85)`, 0.49 the spread of the EXIF exposures).
  Scaled from that, the ranges above put the slope between 0.96 and
  1.15. In the prototype of this draft's fit the slope is 1.09 with a
  standard error of 0.07, and 0.79 ± 0.05 with no response. So the
  proposed form is within one and a half standard errors of a slope of
  1, and the model as built is four away.
- **It is a constraint per camera, and that restricts the model.** The
  constant is free per camera, and the form fixes it per camera. The size
  of a stop is free once per connected set: the data do determine the
  ratio of two cameras' mid-range slopes where points are seen through
  both. Fixing each camera's curve to sRGB below 128 says that ratio is
  1. The alternative, one constraint per connected set, makes a camera's
  stored curve depend on which other cameras it was calibrated with and
  cannot be checked on the curve alone
  ([open question 4](#open-questions)).
- **With recentring.** Nothing changes: recentring fixes the constants of
  the exposure and channel offsets over each connected set, and the
  response's form fixes its own two numbers. Like `v(0) = 1`, it needs no
  step of the fit.

**What it means for comparisons between files.** A stop is defined by
the decode. Where a camera's response is calibrated, the fit no longer
reads compressed highlights as small differences, so:

- **exposure offsets are larger** than the same photographs' offsets
  under the sRGB decode: by about a quarter on `dino_dog_toy` (0.99 /
  0.79 in the study's gauge; its range goes from −0.58 … +1.18 to −0.87 …
  +1.25). An offset of a file with a calibrated response is not
  comparable with one of a file without;
- **the held-out leftover in stops is not comparable either.** With the
  study's term it rises from 0.107 / 0.136 / 0.223 to 0.122 / 0.152 /
  0.241 on `dino_dog_toy` while the model predicts the photographs
  better, because a stored level in the highlights is two to four times
  as many stops as it was. Within one file every figure in stops is in
  that file's decode, so the rule that judges a record by the leftover
  is unaffected;
- **the leftover in stored levels is comparable**
  ([below](#the-leftover-in-stored-levels)), which is why the calibration
  reports it and decides the response by it.

## Calibration

The joint calibration fits each camera's response coefficient with the
image records and the vignetting, in the same rounds, from the same
points, tiles, texels and clipping rule
([colour-model.md § "What is used"](../core/reconstruction/colour-model.md#what-is-used)).
Nothing else about what is used changes.

### The fit

The measurement stays the gain of a view against the per-texel median of
the point's other views, `y`, read through the model so far, which now
includes the response
([colour-model.md § "The gain of a view"](../core/reconstruction/colour-model.md#the-gain-of-a-view)).
The fitted form gains one term:

```
(n − 1) / n · y = s_p,ch + Δt_i + c_i,ch + α_k,ch · (mean r², mean r⁴, mean r⁶) + δβ_k · φ
```

with `δβ_k` the increment of camera `k`'s coefficient and `φ` the view's
**response regressor**, one number per view and channel:

```
c_t,ch  = the median, over all n views of the point, of their common-space values at texel t
ĉ_t,ch  = c_t,ch · g_view,ch                    what this view holds for it, by the model so far
m̂_t     = the brightest stored value the view's camera stores for ĉ_t   (the inverse, under The formula)
φ_ch    = Σ_t ĉ_t,ch² · q(m̂_t)²  /  Σ_t ĉ_t,ch²
```

- **Why a mean of `q²` weighted by the squared value.** The gain of a
  view is the least-squares `a = Σ x·t / Σ x²`. Multiplying each texel's
  `x` by `2^(−δ_t)` changes `−log2 a` by the mean of `δ_t` weighted by
  `x²`, to first order. With `δ_t = δβ · q(m_t)²` that mean is `δβ · φ`.
  The rounds make the first order enough, as they do for the factor
  `(n − 1) / n`.
- **Why the regressor is computed from the consensus of all the point's
  views, the view itself among them, and not from the view's own stored
  values or from the other views.** This is where the proposal departs
  from the study's prototype, and the choice decides the sign of the
  result on small datasets. A view's tile deviates from its point's
  other views by the leftover, 0.07 to 0.15 stops, for reasons no term
  holds. Write `d_j` for view `j`'s deviation, of variance `σ²`. The
  fitted quantity is `d_j` less the point's mean deviation.
  - A regressor from the view's **own** stored values rises with `d_j`:
    its covariance with the fitted quantity is `+σ² (1 − 1/n)` times
    the regressor's sensitivity to brightness. The fit then reads "this
    view is brighter than predicted, and bright" as a curve of positive
    coefficient.
  - A regressor from the **other** views (the study's choice, made after
    it met the first effect) rises with the others' mean deviation,
    which the fitted quantity holds with the opposite sign: covariance
    `−σ² / n`. Smaller by `n − 1`, and of the shoulder's own sign.
  - A regressor from **all** the views has covariance
    `σ²/n − σ²/n = 0`.

  The prototype shows all three on the study's tiles. On
  `seoul_bull_sculpture`, where a point has 4.8 views on average, the
  fitted `log2 w` at the covered level is +1.07 stops with the view's own
  values, −0.95 with the other views', and −0.18 with all. With the
  other views' one half fit of `seattle_backyard` did not converge (its
  coefficient ran to −280 in 30 rounds), nor did one half fit of
  `seoul_bull_sculpture` with a second coefficient. On `dino_dog_toy`,
  with 19 views a point and exposure differences about twice as large,
  the bias of the study's choice is smaller, of a size this draft has
  not measured, and toward a stronger shoulder.
- **The three channels share `β_k`,** so the three per-channel systems of
  today's fit become one system with one more unknown per camera. It is
  still solved by conjugate gradients on the rows, with the point terms
  eliminated per point and channel. The Huber weights keep a scale per
  channel.
- **A view of a camera past its covered level** enters as the curve is
  applied: `q` is taken at `min(m̂, M_k)`.

**Tile level or texel level.** The study solved its curve from one row
per texel, view and channel, alternating with the records' fit. This
draft fits the coefficient in the records' own system, from one row per
view and channel. The reasons: one robust loss, one set of rounds and
one held-out read serve every term; the texel-level rows are noisiest in
the shadows, which the shape does not fit; and the alternation was not
run to convergence (after three alternations the study's values at
stored 234 and above were still moving by 0.035 to 0.07 stops an
alternation). What the tile level gives up is the contrast between
bright and dark texels inside one tile. On `dino_dog_toy` that costs
nothing measurable: the prototype's one coefficient, fitted from tiles,
brings the held-out leftover in stored levels to 4.64 / 4.94 / 6.00,
where the study's 20 knots, fitted from texels, bring it to 4.58 / 4.97
/ 5.98, from 5.51 / 5.44 / 6.15.

### Rounds

The rounds are today's: read every gain through the model so far, fit an
increment, add it, recentre. A fit stops after the round that changes no
exposure offset, channel offset, vignetting value or response value
(`log2 w_k` at the covered level) by `tolerance_stops` or more.

The curve slows the rounds. In the prototype the fit on every point took
6 rounds on `dino_dog_toy` (3 without the term), 6 on
`seoul_bull_sculpture` (3) and did not reach the tolerance in 30 on
`seattle_backyard` (4), whose half fits took 14 and 7. Whether the
default `max_rounds` of 10 stays is to be measured with the product's
solve
([open question 9](#open-questions)).

### The leftover in stored levels

A calibration reports, beside the held-out leftover in stops, the
**held-out leftover in stored levels**,
`held_out_leftover_levels_rgb`. For each held-out view, on its point's
used texels:

```
ĉ_t,ch = (the median of the point's other views' common-space values at t) · g_view,ch
Ŝ_t,ch = what the view's photograph stores for ĉ_t        (the inverse, under The formula)
e_ch   = mean over t of (S_t,ch − Ŝ_t,ch)
```

The view's residual is `e_ch` less the median of `e_ch` over the point's
views, and the figure is the robust standard deviation of the residuals
per channel, over the views of the pair of half fits that hold the terms
kept. Its unit is one step of the stored 8-bit value.

- **Why it is needed.** A leftover in stops depends on the decode, so it
  cannot compare a model with a response against one without. Stored
  levels are the photographs' own scale and do not move with the model.
  They are also where a photograph's noise is closest to the same at
  every level, which is why stage 2 of the photometric model takes its
  differences there.
- **It is a tile-mean figure:** the mean difference over a tile, not a
  per-texel spread, so it measures what the model leaves in a tile's
  level and colour and not noise or misregistration. The study did not
  compare it with a per-texel version.
- **It also shows the channels alike.** On `dino_dog_toy` as built the
  leftover in stops is 0.107 / 0.136 / 0.223 in R / G / B, and in stored
  levels 5.51 / 5.44 / 6.15: blue's stops are twice red's because the
  scene's blue values are low, where a level is more stops.

### Which cameras' responses are calibrated

A camera's response is in one of two states, as an image is:
**calibrated**, with the fitted coefficient, or **not calibrated**, with
the identity curve. The rule follows the two existing rules. Like an
image's record, a response is calibrated where the data determine it,
whether or not it differs from the identity. Like a camera's vignetting,
it is kept where it describes held-out points better.

The decision is read on two pairs of half fits: the pair that holds the
vignetting kept and no response, and the same pair with a response
fitted for every camera that has data. Each half fits its own records,
vignetting and responses, and the other half is read through all of
them. A camera's response is calibrated where all three hold:

1. **Increasing.** The curves of both half fits are strictly increasing
   ([Monotone and smooth](#monotone-and-smooth)).
2. **Determined.** The curve's standard error is below the held-out
   leftover in every channel:

   ```
   e_k = max over 128 ≤ m ≤ M_k of |log2 w_k,A(m) − log2 w_k,B(m)| / 2  <  L_ch   for R, G and B
   ```

   with `A` and `B` the two half fits and `L_ch` the held-out leftover in
   stops of the pair with the responses. For the one-coefficient form the
   largest difference is at the covered level. Half the difference of two
   independent half fits estimates the standard error of the fit on
   every point; it is an estimate from one difference, so it is rough.
   It is the per-image rule's comparison
   ([colour-model.md § "What is kept"](../core/reconstruction/colour-model.md#what-is-kept)):
   a term is kept where it is known more closely than the model leaves
   unexplained. No count of bright texels and no floor on the exposure
   range enters: too few bright texels, or too small a range of exposure
   within points, show as two half fits that disagree.
3. **Better.** The robust standard deviation of the camera's held-out
   residuals in stored levels, over its views and the three channels, is
   lower with the responses than without. This is the vignetting rule
   with the unit changed, and the unit matters: in the prototype a curve
   of the wrong sign on `seoul_bull_sculpture` (the view's own values as
   regressor) lowered the leftover in stops from 0.086 / 0.075 / 0.114 to
   0.082 / 0.075 / 0.106 and raised it in stored levels from 3.05 / 2.52
   / 3.15 to 4.02 / 3.51 / 3.54. A fit in stops can lower its residuals
   by making a stop smaller where the data are.

A camera that fails holds `β_k = 0`, and the report gives the reason:
`no_data`, `not_increasing`, `not_determined` with `e_k` and the leftover
it was compared with, or `not_better` with the two figures in stored
levels. The covered level is set whether or not the response is
calibrated, as the covered radius is.

Both of rules 2 and 3 are needed. Rule 3 alone keeps a curve that lowers
the held-out figure by chance, which a camera with little data does half
the time. Rule 2 alone keeps a curve that is stable and wrong, which a
bias shared by both halves gives: the study's own curve on
`seoul_bull_sculpture` agrees between its halves to 0.04 stops up to
stored 204 and has the opposite sign to the shortfall read directly.

**The order of the decisions.** Vignetting is decided first, as today,
from the two pairs without a response; then the responses, from the pair
that adds them. The pair with the terms kept and the fit on every point
follow. A fit with no response to fit is today's fit, solved as today,
three channels apart. So a calibration in which no camera's response is
calibrated runs today's fits and one pair more, makes today's decisions,
and returns today's model and today's figures in stops bit for bit, with
the leftover in stored levels added. The fits are counted, eleven in all: today's seven, a pair with
the responses, and a pair with the terms kept where no pair already run
holds them. The vignetting decision is not made again under the decode
the responses give ([open question 8](#open-questions)).

**The per-image rule** is unchanged and reads the pair of half fits that
holds the terms kept.

### What the four datasets get

By the rule above. "Prototype" is this draft's fit on the study's tiles
([Measured](#measured)); nothing is measured with the product.

| Dataset | Exposure of a view less its point's other views, 10% to 90% | `log2 w` at the covered level, every point; the two halves | Standard error `e_k` against the smallest channel leftover | Leftover in stored levels R / G / B, without → with | Response |
|---|---|---|---|---|---|
| `dino_dog_toy` | −0.33 to +0.53 | −1.28 at 236; −1.23, −1.32 | 0.045 against 0.137 | 5.52 / 5.44 / 6.15 → 4.64 / 4.94 / 6.00 | calibrated (prototype) |
| `seoul_bull_sculpture` | −0.22 to +0.25 | −0.18 at 208; −0.16, −0.00 | 0.076 against 0.076 | 3.05 / 2.52 / 3.15 → 3.10 / 2.56 / 3.20 | not calibrated: `not_better`, and at the edge of `not_determined` (prototype) |
| `seattle_backyard` | −0.14 to +0.14 | −0.67 at 215; −1.37, −0.39 | 0.49 against 0.064 | 2.05 / 1.99 / 1.48 → 1.98 / 1.98 / 1.51 | not calibrated: `not_determined` (prototype) |
| `kerry_park` | not measured | not measured | not measured | not measured | to be measured: two cameras, 48 fisheye images of 480 × 480; not in the study |

- `seoul_bull_sculpture` is close to both bars: its standard error
  equals its smallest leftover to two digits, and its figure in stored
  levels is 1% to 2% higher with the term. The product reads other
  tiles than the prototype by a level in places, so its verdict there is
  not settled by the prototype. The curve at stake is small, 0.18 stops
  at the covered level, and has the sign of the shortfall the study read
  directly on that dataset (−0.04 to −0.17 stops for brighter views at
  stored 190 to 225).
- `seattle_backyard` shows a shoulder of `dino_dog_toy`'s sign whose size
  the halves put between 0.39 and 1.37 stops at the covered level. The
  study's own fit put it between 0.60 and 1.15 at stored 216.

### Calibrating the images that are not calibrated

`calibrate_uncalibrated_images` holds every camera's response and
covered level bit for bit, as it holds the vignetting, and reads every
view, added and settled, through them. A camera all of whose images are
new has no response, as it has no vignetting. The leftover an added
record is judged against is the stored one, in the stops of the file's
decode, which is the decode the added record is fitted in.

## The file format, version 20

Proposed for
[formats/sfmr-file-format.md § "Colour model"](../formats/sfmr-file-format.md#11-colour-model-version-19).
Every file of version 20 holds the section with ten entries: the seven of
version 19 and three per-camera entries.

| Entry | Shape, type | Meaning |
|---|---|---|
| `colour_model/camera_response_q2.{C}.float32.zst` | `(C,)` `float32` | Per camera, its response coefficient `b`, in stops |
| `colour_model/camera_response_covered_levels.{C}.float32.zst` | `(C,)` `float32` | Per camera, its covered level `M`, on the stored scale `0` to `255` |
| `colour_model/camera_response_status.{C}.uint8.zst` | `(C,)` `uint8` | Per camera, a code into the metadata's `camera_response_status_names` legend: `not_calibrated` or `calibrated` |

**The `model` text** is the checked object of version 19 with two
changes, and a version 20 file holds exactly it:

- `apply` reads `L_common = L / 2^(exposure_offset + channel_offset +
  log2_vignetting + log2_response), per channel, with the exposure_offset
  and channel_offset of the pixel's image, the log2_vignetting of that
  image's camera at the pixel and the log2_response of that camera at the
  pixel's three stored values`;
- `stages` gains a fourth entry, after `vignetting`:
  `{ "name": "response", "scope": "camera", "definition": "log2_response
  = b*q^2, the same for R, G and B, q = max(min(m, covered_level) - 128,
  0) / 127, m the largest of the pixel's three stored 8-bit values,
  covered_level per camera" }`.

`decode`, `recentring` and `clipped` are unchanged. The format spec's own
section states the formula, the meaning of each value, the hold above the
covered level and the increasing rule in full, as it does for the other
terms; this draft's [The model](#the-model) is the text it is written
from.

**The metadata** gains one key, seven in all:
`camera_response_status_names`, a legend read as `image_status_names`
is: a writer states `["not_calibrated",
"calibrated"]`, and a reader resolves each stored code through the legend
the file states. A camera whose response is `not_calibrated` stores a
coefficient of `0`; its covered level is whatever the calibration read,
or `0`.

**The `calibration` object** gains one key in the state `calibrated`,
nine in all: `held_out_leftover_levels_rgb`, the
[held-out leftover in stored levels](#the-leftover-in-stored-levels) per
channel, each finite and not negative, or `null` in place of the list
where the calibration that fitted the records did not measure it, which
is what a version 19 file's calibration converts to.
`held_out_leftover_stops_rgb` and its two parts keep their names, and the
spec says that they are in the stops of the file's own decode.

**What a version 19 file reads as.** Every camera with a response
coefficient of `0`, a covered level of `0` and the status
`not_calibrated`; a calibration, where it holds one, with
`held_out_leftover_levels_rgb` of `null`; everything else as stored. A
version 16, 17 or 18 file reads as the identity model, as today. A read
followed by a write rewrites either at version 20. No value of a version
19 file changes meaning: its records were fitted with the sRGB decode,
and the identity response is the sRGB decode.

**One spelling per value.** The rules of version 19 extend to the new
entries: zero is `+0` in both `float32` columns, and neither holds a
`NaN`. A camera with no response has one spelling for its coefficient,
`+0`, and its status says whether that zero was fitted. The identity
model of a version 20 file is the version 19 identity model with zero
coefficients, covered levels of `0` and every camera's response
`not_calibrated`.

**Validity,** added to the rules of version 19: a file of version 20 or
later holds all ten entries, and a file of version 19 holds the seven and
none of the three; every coefficient is finite; every covered level is
finite and in `0 ..= 255`; `Λ(m)` of every camera is strictly increasing
over the stored values `0 ..= 255`; `camera_response_status_names` is a
non-empty list of unique names from the two, with every code below its
length; a camera whose response is `not_calibrated` has a coefficient of
`0`; `model` is exactly the version 20 object in a version 20 file and
exactly the version 19 object in a version 19 file.

**The content hash.** `colour_model_xxh128` is over the section's
entries in lexicographic path order, ten in a version 20 file, so the
three new entries come first, before `camera_vignetting_covered_radii`,
and through it they are in `content_xxh128`. The hash of a version 19
file is over its seven. No hash key is added. A version 19 file saved
again at version 20 gets a new `content_xxh128`, as any file brought to
a newer version does.

**Keeping the model true.** A camera's response moves with its vignetting
under every rule of the format's "Keeping the model true" and of
[colour-model.md § "The operations"](../core/reconstruction/colour-model.md#the-operations):
a calibrated image's correction is its record, its camera's vignetting
and its camera's response together. An added camera gets a coefficient of
`0`, a covered level of `0` and `not_calibrated`. A response does not
depend on the camera's width and height, but it is carried or reset with
the vignetting, which does, so that a camera has all of its curves or
none.

**Why a new version, when version 19 is unreleased.**
[format-versions.md § "When a format's version changes"](../formats/format-versions.md#when-a-formats-version-changes)
lets a version no release wrote change in place where no file under
`test-data/` holds what the change affects. No checked-in file is at
version 19 (the nine `.sfmr` files under `test-data/` are at versions 16,
17 and 18, read from their metadata for this draft), so that rule would
allow version 19 to change in place. The maintainer decided on a new
version, and three things support it:

- the rule permits an in-place change and does not require one;
- development builds have written version 19 files with fitted colour
  models, and an in-place change would make a reader refuse each of them
  for its `model` text and its missing entries, with nothing in the file
  to say it is the older layout;
- a version 19 reader built before the change, given a file written after
  it, would fail on the `model` text at best. A reader that did not check
  the text would apply records fitted through a response as if they were
  fitted through sRGB, which is a silent error of up to a stop in the
  highlights, and the version 19 spec already says "a model with another
  term or another formula is therefore a change of format version".

**What `format-versions.md` requires**
([What a version change consists of](../formats/format-versions.md#what-a-version-change-consists-of)),
listed and not done here:

1. `SFMR_FORMAT_VERSION` goes to 20, with a constant of its own for the
   version the response entries start at, since the reader gates on it;
2. the writer writes version 20 only, with all ten entries;
3. the reader accepts versions 16 to 20 and converts at the I/O boundary:
   a version 19 section to the identity response and a `null` leftover in
   stored levels, and no caller branches on the version;
4. `sfm ws upgrade` converts by load and save, which follows from 2 and
   3;
5. tests read a version 19 file with a fitted model and check what it
   converts to, read a version 16, 17 and 18 file as before, and check
   that version 21 is refused, that a version 19 file with one of the
   three entries is refused and that a version 20 file without one is;
6. the checked-in files are not rewritten;
7. the format spec: the current version in "Format versions", a "Version
   19 → Version 20" subsection, the three entries tagged `(version
   20+)`, the model and metadata sections, the validity list and the
   Version History; and `format-versions.md`'s table of current versions
   and its list of cases;
8. the release notes of the release that ships it.

## Interface changes

Names follow [GLOSSARY.md § "The colour model"](../GLOSSARY.md#the-colour-model),
which gains **response** (a camera's response, the response term; not
`tone curve`, `gamma` or `CRF` as a name, though prose may explain it as
the camera's tone curve), **covered level** (beside *covered radius*) and
**leftover in stored levels**.

**`sfmtool-core`, `reconstruction::colour_model`:**

- `CameraResponse { coefficient: f32, covered_level: f32, calibrated:
  bool }`, beside `CameraVignetting`, with `log2_gain(brightest: f32) ->
  f32`, `is_zero()`, and `decode(stored_rgb) -> [f32; 3]` and
  `encode(linear_rgb) -> [f32; 3]`, the curve alone with no record;
  `RESPONSE_START_LEVEL = 128.0` and `COVERED_LEVEL_QUANTILE = 0.99`;
- `ColourModel::new(images, vignetting, response)` and
  `ColourModel::response() -> &[CameraResponse]`; `identity`,
  `is_identity`, `rearranged` and `photograph_record` cover the response;
  `ColourModelError` gains `ResponseNotIncreasing { camera }`,
  `CoveredLevel { camera, level }` and `UncalibratedResponse { camera }`
  (a coefficient other than zero on a response that is not calibrated);
- `PhotographColourRecord::log2_gains` and `correction_factors` take the
  pixel's brightest stored value beside its position;
  `to_common_linear(stored_rgb, position)` keeps its signature and
  applies the response; `from_common_linear(common_rgb, position) ->
  [f32; 3]` is new, the inverse on the stored scale, not clamped;
- `CommonColourTile::encoded_rgb(&self, response: &CameraResponse)`
  encodes through a camera's response; `srgb_decode` and `srgb_encode`
  stay;
- `ColourCalibration` gains `held_out_leftover_levels_rgb: [f32; 3]`,
  `camera_response_standard_errors_stops: Vec<f32>` and
  `camera_response_reasons: Vec<Option<UncalibratedResponseReason>>`
  (`NoData`, `NotIncreasing`, `NotDetermined { standard_error_stops,
  held_out_leftover_stops }`, `NotBetter { levels_without, levels_with
  }`, with `name()`); the model it returns holds the responses;
- `SettledColourCalibration` and `UncalibratedImageCalibration` need no
  new field: the responses are in the model;
- `ColourCalibrationRecord` gains `held_out_leftover_levels_rgb:
  Option<[f32; 3]>`, and `ColourModelColumns` the three columns;
- `DroppedColourModel` gains `cameras_with_response`;
- `ColourCalibrationOptions` gains nothing. The start level, the quantile
  and the shape are constants of the model.

**The Python binding:** the `colour_model` dict gains the three columns
under their entry names and `calibration.held_out_leftover_levels_rgb`
(`None` where not measured); a dict without the three columns is refused
with `KeyError`, as a missing column is today; the joint report gains
`held_out_leftover_levels_rgb`, `camera_response_coefficients`,
`camera_response_covered_levels`, `camera_response_calibrated`,
`camera_response_standard_errors_stops` and `camera_response_reasons`
(dicts shaped as `not_calibrated_reasons` are); `drop_colour_model`'s
dict gains `cameras_with_response`; `clone_with_changes` carries a
camera's response with its vignetting.

**`sfm xform --calibrate-colour-model`'s summary** gains two lines after
`Vignetting kept`:

```
  Held-out leftover: R 0.107, G 0.136, B 0.223 stops (common 0.150, chromatic 0.059); R 5.5, G 5.4, B 6.2 stored levels
  Vignetting kept: camera 0 to radius 0.81
  Response calibrated: camera 0 to stored level 236, -1.28 stops there
  Response not calibrated: camera 1 (not determined: standard error 0.49 stops, not below the leftover 0.064)
```

(the figures are illustrations). The leftover line gains its figure in
stored levels. `Response calibrated` names each camera, its covered level
and `log2 w` there, or says `by no camera`; `Response not calibrated` is
printed only where a camera with data is left so, with the report's
reason in words. `images=uncalibrated` prints nothing new.
`--drop-colour-model` counts the cameras with a response.

**The viewer:**

- *Calibrate Colour Model*'s version label is unchanged (the images and
  the leftover in stops). Its entry gains the leftover in stored levels
  and, per camera, the response line of the summary above. The tooltip
  and `get_scene`'s `colour_model` gain the count of cameras with a
  calibrated response.
- *Drop Colour Model*'s entry counts the cameras with a response.
- **Track View's *Colour Correction* box** (*Common colour* before its
  rename) draws each row's tile through `tile_in_common_colour`, which
  now applies the response, and encodes it with
  `encoded_rgb(response of the row's camera)` in place of the sRGB
  encode ([The encode](#the-encode)). Its hover text keeps the sentence
  that a value brighter than white is drawn white. Nothing else of the
  box changes: its readings stay on tiles as rendered.

## What it costs and what could go wrong

- **Parameters:** one coefficient, one covered level and one status per
  camera, against seven numbers per image and ten per camera today.
- **Per sample, applying the model:** the largest of three bytes, one
  read of a 256-entry table per camera and one multiplication, beside
  the three decodes and three multiplications of today. The inverse
  needs `m` from `E_max`: a search of the same table. A tile is 576
  texels, so the viewer's cost is not measurable.
- **In the calibration:** the decode per texel as above in every round;
  the regressor, one median over the point's views and one inverse per
  texel and view in every round, where today has the leave-one-out
  medians; one pair of half fits more, and more rounds per fit
  ([Rounds](#rounds)). The prototype is not a measure of the product's
  time; a rough expectation from the counts is two to four times today's
  fit (2.8 s on `dino_dog_toy`), to be measured.
- **A wrong curve where the data do not constrain it.** This is the main
  risk, and the prototype shows it is real: on `seoul_bull_sculpture`
  three regressors gave curves of +1.07, −0.95 and −0.18 stops. The
  defence is the regressor that is not biased, the rule that a response
  is calibrated only where it is determined and better held out, and the
  one-coefficient shape. `seoul_bull_sculpture` sits at the edge of the
  rule ([What the four datasets get](#what-the-four-datasets-get)).
- **A camera that tone-maps per photograph.** One curve then fits an
  average, and each photograph's departure from it stays in the leftover
  in a form that depends on brightness. The held-out rule refuses the
  curve only where the average does not help
  ([One curve per camera](#one-curve-per-camera)).
- **Clipped samples.** The rule is unchanged: a sample with a photograph
  pixel of `0` or `255` under its footprint is left out. Values up to
  254 stay in every fit. Those above the covered level are read with the
  curve held, so a brighter view reads dark there by what the hold
  leaves (0.20 stops at 240 to 248 in the study, with its curve), and
  the trim and the Huber loss bound it, as they do for views past the
  covered radius. A lower clip level on top of the term gains nothing:
  in the study, the leftover in stored levels on the views both variants
  read is 4.53 / 4.78 / 5.80 with the term and 4.51 / 4.75 / 5.80 with
  the term and samples at 250 or above left out, at the cost of 7% more
  of the texels.
- **The brightest tiles' other channels.** One curve on the brightest
  channel expands green and blue of a pixel whose red is near the top by
  as much as red. In the study the tiles predicted above stored 225 read
  better in red in stored levels (8.0 → 5.3) and worse in green and blue
  (8.2 → 10.4, 9.6 → 13.1; different tiles qualify under each decode, so
  the comparison is loose). The hold above the covered level limits how
  far this goes.
- **Vignetting.** A camera's vignetting coefficients are in stops, so
  they grow with the exposure offsets where a response is calibrated.
  The two regressors are partly collinear on a camera with strong
  falloff, where a tile's brightness falls with its radius; the
  half-fit rule sees that as instability. The covered radius does not
  change: it is read from the views before any fit, as the covered level
  is. The vignetting decision is made before the response
  ([open question 8](#open-questions)).
- **Files compared across the change.** Exposure offsets, standard
  errors and the leftover in stops of a file with a calibrated response
  are in larger stops ([The gauge](#the-gauge)). Anything that compares
  them between files, or against a bar in stops set on files without a
  response, has to use stored levels or the same decode.
- **Existing test expectations.** No test pins a fitted figure of
  `dino_dog_toy`. The `seoul_bull_sculpture` calibration test checks a
  range (the leftover between 0.05 and 0.13 stops, under 0.75 of the
  spread with no model), and the texts `R 0.086, G 0.075, B 0.113` in
  the viewer's and the format crate's tests are made from constructed
  reports, not fitted. If `seoul_bull_sculpture`'s response is not
  calibrated, its model and its figures in stops are today's bit for
  bit. If the product's read puts it on the other side of the rule, its
  leftover in stops rises by a few thousandths (0.089 / 0.076 / 0.114 in
  the prototype), inside the range, and the spec's quoted figures for it
  change. The tests that read a summary or a report gain the new lines
  and keys, and the format crate's tests of the `model` text and the
  entry list change with the version.

## Measured

**From the study** (`2026-12-14-colour-model-quality`, on copies of the
ground truths; the calibration prototype there reproduces the product's
records to 0.005 stops). Each figure was read again from the study's
saved results for this draft.

| Choice | Dataset | Evidence |
|---|---|---|
| A response term at all | `dino_dog_toy` | The shortfall by brightness under [Purpose](#purpose); held-out leftover in stored levels 5.51 / 5.44 / 6.15 → 4.58 / 4.97 / 5.98 (−17% / −9% / −3%); a clip level instead lowers it by 2% at most (5.41 / 5.32 / 6.12 at 240) and removes 20% more texels |
| By the brightest channel, three channels together | `dino_dog_toy` | Binned by the predicted brightest channel the three channels' shortfalls agree to 0.03 stops up to 255; binned by each channel's own value or by luma they separate (−0.40 / −0.22 / −0.19 at luma 235 to 245). A table per channel is not identified in green above 234 and blue above 204, where its half fits differ by more than a stop |
| A shoulder from the mid-range, sRGB below | `dino_dog_toy` | Slope relative to sRGB 1.06, 1.08, 1.02 at stored 40, 80, 128; 0.69, 0.52, 0.44, 0.38 at 180, 210, 230, 240 |
| One coefficient | `dino_dog_toy` | The 20-knot curve is `a + b · log2 decode + β q²` to 0.032 stops on stored 64 to 241 (this draft's check on the saved curve); the halves of the knot fit differ by up to 0.10 there |
| The covered level and the hold | `dino_dog_toy` | Halves differ by 0.11, 0.16 and 0.22 stops at stored 241, 247 and 252; a shortfall of 0.20 stops at 240 to 248 stays after the term |
| The size of a stop is not determined; sRGB in the mid-range is a sound choice | `dino_dog_toy` | Exposure offsets against EXIF: slope 0.79 (r = 0.85) as built, 0.99 (r = 0.87) with the term in the study's gauge |
| Stored levels beside stops | `dino_dog_toy` | Leftover in stops rises 0.107 / 0.136 / 0.223 → 0.122 / 0.152 / 0.241 with the term while the levels fall |
| Small data do not fix a curve | `seoul_bull_sculpture`, `seattle_backyard` | The study's fit has the opposite sign to the direct reading on the first, and halves a factor of two apart on the second |

**From this draft's prototype.** A throwaway script, not in the
repository: the study's calibration prototype with the response
coefficient added to its joint fit as [The fit](#the-fit) describes, run
on the study's saved tiles for the three datasets, each with the fit on
every point and the two half fits, read in stops and in stored levels.
Without a response it gives the study's and the product's figures
(`seoul_bull_sculpture` 0.086 / 0.075 / 0.114 stops, `seattle_backyard`
0.068 / 0.061 / 0.090, `dino_dog_toy` 0.106 / 0.136 / 0.223 stops and
5.52 / 5.44 / 6.15 stored levels, where the study has 5.51 / 5.44 /
6.15).

`log2 w` at the covered level, in stops, from the fit on every point and
(in brackets) from the two half fits, with one coefficient, by the
regressor's source:

| Regressor from | `dino_dog_toy` (covered level 236) | `seoul_bull_sculpture` (208) | `seattle_backyard` (215) |
|---|---|---|---|
| the view's own values | not run | +1.07 (+1.28, +0.87) | +0.59 (+0.12, +0.80) |
| the point's other views | not run | −0.95 (−0.81, −0.66) | −2.20 (no convergence, −0.73) |
| all the point's views (proposed) | −1.28 (−1.23, −1.32) | −0.18 (−0.16, −0.00) | −0.67 (−1.37, −0.39) |

With the proposed regressor, held out:

| | `dino_dog_toy` | `seoul_bull_sculpture` | `seattle_backyard` |
|---|---|---|---|
| Leftover in stored levels R / G / B, no response | 5.52 / 5.44 / 6.15 | 3.05 / 2.52 / 3.15 | 2.05 / 1.99 / 1.48 |
| one coefficient (`q²`) | 4.64 / 4.94 / 6.00 | 3.10 / 2.56 / 3.20 | 1.98 / 1.98 / 1.51 |
| two coefficients (`q²`, `q³`) | 4.60 / 4.98 / 6.00 | 3.11 / 2.71 / 3.35 | 2.00 / 2.00 / 1.53 |
| one coefficient on `q³` | 4.61 / 4.99 / 6.00 | 3.10 / 2.56 / 3.15 | 2.01 / 2.00 / 1.55 |
| Leftover in stops R / G / B, no response | 0.106 / 0.136 / 0.223 | 0.086 / 0.075 / 0.114 | 0.068 / 0.061 / 0.090 |
| one coefficient | 0.137 / 0.165 / 0.254 | 0.089 / 0.076 / 0.114 | 0.073 / 0.064 / 0.098 |
| Largest difference of the half fits' curves, one coefficient; two; one on `q³` | 0.09; 0.13; 0.08 | 0.15; 0.80; 0.49 | 0.99; 1.05; 0.98 |
| Rounds of the fit on every point, no response; one coefficient | 3; 6 | 3; 6 | 4; over 30 |
| Exposure offsets against EXIF, slope: no response; one coefficient; two; one on `q³` | 0.79 ± 0.05; 1.09 ± 0.07; 1.04 ± 0.06; 1.02 ± 0.06 | no EXIF read | no EXIF read |

- On `dino_dog_toy` the one coefficient is `β = −1.77` (halves −1.70 and
  −1.82): `log2 w` is −0.11, −0.45, −0.85 and −1.23 stops at stored 160,
  192, 216 and 234. Put in this draft's gauge with the ratio of the two
  EXIF slopes (1.10), the study's knot curve is −0.14, −0.43, −0.81 and
  −1.14 there, so the two agree to 0.04 stops up to 216 and the
  prototype's is 0.09 stronger at 234.
- The second coefficient moves the held-out leftover in stored levels
  by 0.04 or less on `dino_dog_toy` (down in red, up in green), raises
  it on the other two, and makes the half fits disagree more on each.
- One coefficient on `q³` in place of `q²` gives the same held-out
  leftover on `dino_dog_toy` to 0.05 levels and half fits as close, and
  half fits three times as far apart on `seoul_bull_sculpture`. Its
  curve starts later (−0.03, −0.22, −0.58 and −1.02 stops at stored 160,
  192, 216 and 234). The slope against EXIF differs between the two
  shapes by 0.07, one standard error: the constraint "sRGB at and below
  128" fixes the gauge, and the shape just above 128 still moves the
  fitted size of a stop by that much.

**Not measured:**

- anything with the product: the fit in Rust, its time, its rounds, and
  the verdict on `seoul_bull_sculpture`;
- `kerry_park`, and any reconstruction with two cameras or with a camera
  that is not a phone;
- whether one curve serves every photograph of a camera;
- the size of the bias of the study's regressor on `dino_dog_toy`, and
  so how much of the difference between its curve and this draft's is
  the regressor and how much the shape;
- a per-texel version of the leftover in stored levels;
- the term on a solve that was not cleaned by hand, where glare views
  are present (the study's tiles are the ground truth's).

## Open questions

Each is a choice with a recommendation, most consequential first.

1. **The shape: one coefficient on `q²` from stored 128.** Alternatives:
   one coefficient on `q³`, which `dino_dog_toy` does not tell from `q²`
   held out and which puts the exposure offsets nearer EXIF (slope 1.02
   against 1.09, a difference of one standard error); two coefficients
   (`q²`, `q³`); the study's knots; a start level fitted per camera.
   Recommended: one coefficient on `q²`, whose half fits agree best on
   the small datasets. Evidence under
   [The parametrisation](#the-parametrisation) and
   [Measured](#measured). What would change it: a
   second camera whose held-out shortfall by brightness is not flat with
   the one-coefficient curve.
2. **The fit: the coefficient in the records' system, from one row per
   view, with the regressor from the consensus of all the point's
   views.** Alternative: the study's solve from one row per texel,
   alternating with the records, with its regressor from the other
   views. Recommended: as proposed, with the product's result on
   `dino_dog_toy` compared against the study's curve before it is
   accepted. Evidence under [The fit](#the-fit).
3. **The rule: increasing, determined (half the half-fit difference
   below the leftover in every channel) and better (lower held-out
   leftover in stored levels).** Alternatives: the vignetting rule alone,
   in stops (keeps a wrong curve on `seoul_bull_sculpture` in the
   prototype); rule 3 alone; a standard error from the fit's normal
   equations in place of the half-fit difference, which takes a camera's
   views as independent, as the records' standard error does and is
   optimistic for. Recommended: as proposed.
4. **The gauge: sRGB at and below stored 128, per camera.** Alternatives:
   the study's count-weighted slope over 40 to 180; a slope constraint
   per connected set, which lets two cameras' mid-range slopes differ; an
   EXIF prior. Recommended: as proposed; EXIF stays unused, as
   [colour-model.md](../core/reconstruction/colour-model.md#non-goals)
   has it, and is a check where a dataset has it.
5. **Above the covered level: hold the value.** Alternatives: hold the
   last slope; run the curve on. Recommended: hold the value, and take
   the covered level as the 0.99 quantile of the used texels' brightest
   values.
6. **What the file says of a camera's response: a status column with the
   two-name legend.** Alternatives: nothing, with "calibrated" read from
   a coefficient other than zero, as vignetting is read today; a stored
   standard error per camera; the reason stored. Recommended: the status
   column. A response fitted at zero and one never fitted are different
   statements, as they are for an image.
7. **The picture's encode: each row through its own camera's response.**
   Alternative: one curve for all rows of a track, so that rows of two
   cameras with different curves are drawn alike for the same
   common-space value. Recommended: the row's own camera now, which
   leaves a tile with a zero record as rendered; revisit when a
   reconstruction with two different cameras is to hand. Stage 2's
   comparison across cameras needs one encoding and is that draft's
   question.
8. **Vignetting decided once, before the response.** Alternative: decide
   it again from a pair with the responses and no vignetting, at two
   more fits. Recommended: once, until a dataset shows a decision that
   flips.
9. **`max_rounds` stays 10.** Alternative: raise it, or stop on the
   response separately. Recommended: measure with the product first; the
   prototype's dense solve and the product's conjugate gradients need
   not take the same rounds.
10. **The summary and the version label.** Recommended: the label stays
    in stops, and stored levels go in the summary line and the entry.
    Alternative: stored levels in the label, as the figure that compares
    across files.

## Non-goals

- **A tone curve per photograph,** or one that varies across a
  photograph. The term is one curve per camera. A smooth gain field per
  photograph is open question 4 of
  [image-photometric-model.md](image-photometric-model.md#open-questions).
- **A curve per channel.** The measured roll-off acts on the three
  channels together by the brightest one, and a per-channel table is not
  identified in two of the three channels on the one dataset that could
  constrain it. The brightest channel's own clipping above about stored
  240 is left to the hold.
- **Modelling glare, sheen or any view-dependent colour.** They are
  removed or masked.
- **A toe, or any departure from sRGB below stored 128.**
- **Using EXIF** in the fit, as a start or as a prior.
- **Changing any reading.** As today, no score, mask or search reads the
  colour model; `applied_to` stays all `false` in version 20.
- **Fitting or refitting a camera's response from added images.** A
  joint calibration does it.
- **Rewriting the checked-in files,** or changing the clip rule.
