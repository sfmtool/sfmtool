# Image Photometric Model

**Status:** Draft. A proposal for a per-photograph colour model stored in the
`.sfmr` file, introduced in four stages. One part of stage 1 is built and has
a standing spec,
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md):
the model, the function that applies it to a sample and to a rendered tile,
the calibration, the calibration of the images a model holds as not
calibrated against its other records, and the function that carries a model
to a reconstruction whose images were added, removed or reordered, in
`sfmtool-core`. That spec describes them, and this draft stays the proposal
for everything else: the `.sfmr` section and its format version, the
binding, the `sfm xform` options and the viewer edit of stage 1, and stages
2 to 4.

Decided by the maintainer (2026-10-10, 2026-12-12 and 2026-12-13):

- every photograph of a reconstruction carries a **colour record**: a
  per-image part that changes from shot to shot and a per-camera part that a
  camera's photographs share. Applying the record maps the photograph's
  stored pixel values into one colour space common to the reconstruction's
  photographs;
- a **good pixel** is good evidence for relating positions in 3D space
  between views, and it meets two conditions: it is a diffuse surface, one
  that has the same colour from every viewpoint, and its neighbourhood has
  contrast that fixes its position. After the colour record, a texel of a
  diffuse surface has the same colour in every view that sees it;
- once the colour model is applied to a tile, no tile-specific adjustment
  (a mean, gain or offset, free or penalised) is made before the tile is
  compared: two tiles are compared as they are. The rule places no limit on
  how the colour model is fitted. ZNCC's free mean exists only to compensate
  for a colour space that is not consistent between photographs;
- an occluder and view-dependent lighting (a highlight, glare, a reflection,
  sheen) are one case, a colour that is not consistent between views, and
  both are masked per view through the patch surface's visibility bits;
- the global ambiguities are fixed by recentring, not by pinning one image;
- clipped samples are left out of every fit and counted;
- the model arrives in the [four stages](#the-four-stages) below, and
  keypoint localization is the last thing to leave ZNCC;
- the first version of the colour model holds exposure per image, three
  channel offsets per image summing to zero, and per-channel radial
  vignetting per camera. The response curve, the chromaticity homography,
  desaturation, a free vignetting centre and a smooth gain field per
  photograph are deferred ([The model](#the-model));
- the colour model's metadata object, with its `model`, `calibration` and
  `applied_to` parts, is as [proposed](#the-metadata-object) for the first
  version, and is adjusted when a need for a change shows;
- the [calibration](#calibration-from-the-reconstructions-own-tracks) is as
  specified, apart from the numeric choices its open questions hold. It is
  run more than once over a reconstruction's life, with better masks each
  time, and each run replaces the stored record;
- the colour model's entries and their metadata object are a section of
  the `.sfmr` file of their own, `colour_model/`
  ([What the `.sfmr` file stores](#what-the-sfmr-file-stores)). The colour
  model is primary data of the reconstruction, not derived data: its
  section hash is part of `content_xxh128`, because the fitting method will
  change and the format does not rule out values adjusted by hand, so the
  rest of the file does not determine it. Adding the section is a new
  format version, the next after 18
  ([What `format-versions.md` requires](#what-format-versionsmd-requires));
- the new names this draft proposes spell `colour`, in identifiers as in
  prose ([Proposed interface](#proposed-interface));
- the leftover is one set of figures per reconstruction
  ([open question 10](#open-questions)), the calibration's clipping rule is
  the photograph rule ([open question 16](#open-questions)), and its floors
  are derived from the held-out leftover and not from a fixed count
  ([open question 17](#open-questions));
- an image is in one of two states, not calibrated or calibrated, with no
  state for how its record was obtained
  ([Images that are not calibrated](#images-that-are-not-calibrated));
- a Track View row has one ZNCC, taken through that row's own visibility
  bits, and no second ZNCC computed alike for every row
  ([Track View](#track-view-and-what-readings-compare)).

Not decided: the questions under [Open questions](#open-questions), each
stated as a choice with a recommendation. Some of them are not wholly open:
questions 1, 10, 16 and 17 record decisions; questions 4, 11, 12 and 18
record what the first version holds and stay open for a later version; and
question 3 asks the maintainer to confirm the decision against a per-tile
term in the light of its measured cost, and that decision stands until he
answers.

Amends, once built (stage by stage in [The four stages](#the-four-stages)):

- [formats/sfmr-file-format.md](../formats/sfmr-file-format.md): the colour
  model's entries and metadata (stage 1); what the visibility bits and the
  observation readings mean (stage 2)
- [core/patch/texel-agreement-reading.md](../core/patch/texel-agreement-reading.md)
  and [core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md):
  the per-view test that clears visibility bits (stage 2)
- [core/patch/blur-matched-zncc.md](../core/patch/blur-matched-zncc.md) and
  [core/patch/reference-view.md](../core/patch/reference-view.md): the scores
  against the stored bitmap and the reference view's exemption (stage 2)
- [core/patch/patch-keypoint-localization.md](../core/patch/patch-keypoint-localization.md)
  and [core/patch/keypoint-subpixel-refinement.md](../core/patch/keypoint-subpixel-refinement.md):
  the localizer's objective (stage 4)

Related: [sharper-patch-bitmap.md](sharper-patch-bitmap.md) (the stored
bitmap and the blur-matched tiles),
[sfmr-v18-patch-surface.md](sfmr-v18-patch-surface.md) (the patch surface
whose visibility bits stage 2 writes).

## Purpose

The photographs of a reconstruction are taken at different exposures and
white balances, and through lenses that darken toward the corners. The same
piece of surface therefore has different pixel values in different
photographs, even where the surface itself looks the same from every
direction. Today every comparison of two views of a patch is a ZNCC
(zero-normalised cross-correlation): each colour channel of each tile is
centred by its own mean and divided by its own contrast before the two are
correlated, so an exposure or white-balance change costs nothing. That
normalisation also discards information. A wrong surface of another colour,
a plain occluder with little texture, and a highlight that brightens part of
a tile all read as an exposure change, in whole or in part, and the content
of each tile sets its own normalisation, so an occluder of another
brightness changes the reading of the texels around it.

This draft proposes a **colour model**: a small set of parameters per
photograph and per camera that describes what the camera did to the colours
(exposure, colour balance, lens falloff), fitted from the reconstruction's
own tracks and stored in the `.sfmr` file. With every photograph mapped into
one colour space, tiles can be compared as they are, and a texel whose
colour differs between views is evidence of something: an occluder, a
highlight, or a wrong match.

### The diffuse-surface principle

A good pixel is good evidence for relating positions in 3D space between
views: for matching one point of a surface across photographs, and so for
placing keypoints, points and poses. It meets two separate conditions:

- **Colour consistency.** It is a diffuse surface: it has the same colour
  from every viewpoint. The colour model is what makes that testable. After
  it is applied, a texel of a diffuse surface has one colour in every view
  that sees it, to within the photographs' noise and what the model leaves
  unexplained. The as-is reading of
  [stage 2](#stage-2-masking-and-judging-through-the-colour-model) tests
  this per texel and per view.
- **Contrast.** Its neighbourhood has contrast, which fixes the relative
  position of the views. Colour consistency alone does not: a flat diffuse
  surface has the same colour from every viewpoint and locates nothing. The
  localization margin measures this per patch
  ([Measured](#position-significance)), and at stage 4 it would replace the
  bar of the ZNCC self-similarity radius.

A texel that changes with the viewpoint is not a good pixel in the views
where it differs, whatever the cause: another object in front of the
surface, a specular highlight, glare, a reflection, the sheen of a fuzzy
surface seen at a low angle. The draft does not classify causes. It has one
test of colour consistency, colour agreement between views, and one
response, clearing that view's visibility bit at that texel. A consistent
texel in a neighbourhood without contrast is not evidence for position
either, but it is not wrong and needs no masking.

Two consequences follow from the principle and are stated here because the
earlier form of this draft decided otherwise:

- **No per-tile adjustment after the colour model.** Once the colour model
  is applied to a tile, no tile-specific adjustment (a mean, gain or offset,
  free or penalised) is made before the tile is compared. The rule places no
  limit on how the colour model is fitted. The earlier draft fitted, for
  each pair of tiles, the smallest exposure and chromaticity difference that
  maps one onto the other, and read the fitted parameters as a "local
  photometric deviation". That fit is a per-tile term, and it is withdrawn.
  A mean difference that remains between two tiles after the colour record
  is a shortfall of the colour model. It is fixed in the model, and until
  then it is carried in the reading's expected error for every texel. It is
  not absorbed per tile.
- **View dependence is measured as disagreement, not tolerated.** A surface
  that is not diffuse anywhere (a mirror-like table top) is photometric
  evidence only as far as its views agree, and diffuse patches with
  contrast are the preferred evidence for poses.

## The four stages

The model is introduced in four stages. Each stage is in use, and its
measurements are read, before the next begins.

| Stage | What changes | What stays |
|---|---|---|
| 1 | The colour model is in the `.sfmr` file, with metadata that states the model, its calibration and how the file's readings treat it. It is calibrated from the reconstruction's own tracks | Every reading, mask and search is ZNCC, as today. No stored number changes meaning |
| 2 | Masking and the judging readings (a view's score against the bitmap, the bars on it, the texel agreement behind the visibility bits) are computed through the colour model, as is | Keypoint localization is ZNCC. The colour model is calibrated as in stage 1 |
| 3 | The colour model and the masks are solved together: the model is fitted on the texels the masks keep, and the masks are read through the refitted model, repeated | Keypoint localization is ZNCC |
| 4 | Keypoint localization's objective is computed through the colour model | Nothing is ZNCC by necessity; ZNCC remains available as a reading |

### Stage 1: the model in the file

Stage 1 adds the colour model to the format and a calibration that fills it
in, and changes nothing else. A file with a calibrated colour model gives
every consumer the same result as the same file without one, because no
consumer reads it yet except to show it and to measure with it.
[Stage 1 in detail](#stage-1-in-detail) holds the model, the calibration,
the [file layout](#what-the-sfmr-file-stores) and the
[interface](#proposed-interface).

- **Amends:** [formats/sfmr-file-format.md](../formats/sfmr-file-format.md)
  and the version table of
  [formats/format-versions.md](../formats/format-versions.md);
  [core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md),
  the calibration's spec; [python-bindings.md](../python-bindings.md);
  the `xform` command's spec; a new edit spec under `gui/edits/`.
- **Measured before stage 2 begins:**
  - the held-out leftover per channel on the four checked-in datasets and on
    a reconstruction whose poses are not converged, since tolerances set on
    ground truths alone come out too tight;
  - the same leftover with the fit and the bars taken on separate halves of
    the points. The bars quoted under [Measured](#measured) are in-sample;
  - the photograph's noise read on the photograph's own pixels, carried
    through the sampler's taps, against the estimate taken on the resampled
    tile, which includes texture;
  - whether a smooth per-photograph gain field lowers the held-out leftover
    ([open question 4](#open-questions));
  - on `dino_dog_toy`, the record fitted with and without its grazing views,
    comparing the per-image exposures, which sizes the
    [limit](#calibration-from-the-reconstructions-own-tracks) of a view
    dependence most of a photograph's tiles share;
  - a human review of tiles before and after the record, since no number
    here has been checked by a person looking at the pictures.

### Stage 2: masking and judging through the colour model

At stage 2 the readings that judge a view, and the test that clears
visibility bits, are computed on tiles in the common colour space, compared
as they are, with no tile-specific adjustment made after the colour model is
applied. The proposal, in the present tense:

- **The reading.** A view's tile is compared with the consensus of the
  point's other views, or with the stored bitmap, texel by texel. The
  difference at a texel is a 3-vector in a level-and-chroma basis
  (`Y = (R+G+B)/√3`, `C1 = (R−B)/√2`, `C2 = (R−2G+B)/√6`), taken on
  record-corrected values re-encoded to the stored encoding. It is divided
  by its expected error, a 3 × 3 covariance with four terms: the
  photograph's noise; the colour model's held-out leftover, which is
  proportional to brightness and mostly common to the three channels; a
  registration term proportional to the local gradient; and a blur-mismatch
  term proportional to the local Laplacian. The standard error of the
  record of the view's image adds to the leftover's term, so a view of an
  image whose record is less well known is expected to differ by more. The
  result per texel is `q`, a squared distance in units of expected error. The tile's reading is the
  mean of `min(q, c) / 3` over the samples that carry data, so `1` means
  agreement as good as the expected error allows, and the share of texels
  at the cap `c` is the part of the view that fails the diffuse test.
- **The bars** are quantiles of the same statistic over clean views of the
  reconstruction, not χ² quantiles and not fixed constants. The expected
  error explains the bulk of clean differences to within a factor of two
  and leaves a tail about ten times too heavy for a χ² bar
  ([Measured](#the-as-is-reading-on-clean-views)).
- **The bits.** A view's visibility bit is cleared at a texel where a 3 × 3
  window mean of `min(q, c)` exceeds its clean-view quantile. The geometric
  reasons a bit is `0` today stay.
- **The consensus** is the estimate of the texel's diffuse colour: a median
  over the views that see it, two-sided, because an occluder or a shadow is
  as often darker than the surface as brighter.
- **Comparing gradients as is** is a candidate reading the maintainer is
  deciding on. It is not a replacement for the colour test in masking; see
  [Comparing gradients as is](#comparing-gradients-as-is).
- **An image that is not calibrated** has no colour information, and its
  observations are treated by the rules that need no colour model
  ([Images that are not calibrated](#images-that-are-not-calibrated)):
  - its views are left out of the consensus, which is a median over the
    calibrated views that see the texel;
  - its observations' visibility bits are set by the rules that exist
    today and are listed below: the texel projects off the photograph, the
    stored surface hides it, or the view's cell shift is strongly against
    the surface;
  - the colour reading has no value for its observations;
  - a patch takes a calibrated view as the reference view of its stored
    bitmap where it has one. It takes a view of an image that is not
    calibrated only where it has no calibrated view, and its bitmap is
    then in that photograph's own colours, with no record that maps it
    into the common colour space, so a view is scored against it by ZNCC.

What the producer writes to the bits today, which stage 2 changes: an
included texel's bit is cleared for a view where the texel projects off the
photograph, where the stored surface hides it from the camera, or, for
every view but the reference view of the stored bitmap, where the view's
measured cell shift is "strongly against" the surface
([surface.rs](../../crates/sfmtool-core/src/bench/normal/masked_plane/surface.rs)).
The third test is the only photometric one. It works on cells rather than
texels, it is a ZNCC search, and clipping and the per-texel colour residual
play no part in it. Which texels are included at all is decided before the
bits, from the views' pooled agreement
([membership.rs](../../crates/sfmtool-core/src/bench/normal/masked_plane/surface/membership.rs)),
and nothing per view feeds into that.

- **Amends:** [core/patch/texel-agreement-reading.md](../core/patch/texel-agreement-reading.md),
  [core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md),
  [core/patch/blur-matched-zncc.md](../core/patch/blur-matched-zncc.md)
  § "Scores against the stored bitmap",
  [core/patch/reference-view.md](../core/patch/reference-view.md),
  [core/reconstruction/patch-surface.md](../core/reconstruction/patch-surface.md),
  [gui/track-view.md](../gui/track-view.md) (the mark on a row of an image
  that is not calibrated, the colour reading and its hover),
  and [formats/sfmr-file-format.md](../formats/sfmr-file-format.md)
  ([The visibility bits](../formats/sfmr-file-format.md#the-visibility-bits),
  [Observation readings](../formats/sfmr-file-format.md#observation-readings-optional),
  [The score window](../formats/sfmr-file-format.md#the-score-window)). The
  stored ZNCC columns keep their meaning; stage 2 adds its own readings
  beside them and the colour model's metadata says which the file holds.
- **Open at this stage:** open questions 2, 3, 5 to 10 and 13 to 15.
- **Measured before stage 3 begins:**
  - the bits against occluders outlined by a person, on the same cases the
    ZNCC-normalised reading was judged on and on a like set from the
    checked-in datasets. No hand label exists today;
  - wrong pairs of flat patches at a similar level: how many pass, beside
    ZNCC's rate;
  - on `dino_dog_toy`, whose table is shiny and whose toy is slightly fuzzy,
    whether the share of passing texels separates the two and covers the
    observations a person would exclude;
  - the median weighted by viewing direction against the plain median, on
    tracks with a burst of adjacent views.

#### Track View and what readings compare

Track View shows the observations of one point as rows, each with its
readings and the bars that judge them
([gui/track-view.md](../gui/track-view.md)). With some images calibrated
and some not, its rows are not all read the same way. The proposal:

- **ZNCC is not computed through the colour model.** At every stage it is
  read on the tiles as rendered, with no record applied, so over the same
  texels a row's ZNCC is the same number whether or not its image is
  calibrated, and calibrating an image changes no ZNCC except through the
  visibility bits, as the next item says. ZNCC itself removes most of what
  a record corrects, and not all of it: it takes out each channel's mean
  and contrast over the window, on stored values. A gain in linear light is
  close to a gain of the stored values and is not one exactly, since the
  sRGB encoding is not a pure power, and vignetting changes a little across
  a tile. Shift, projection error and self-similarity are not read through
  the colour model either.
- **A row has a single ZNCC, taken through that row's own visibility
  bits.** *Decided (2026-12-13):* there is no second ZNCC computed alike
  for every row for the sake of comparing them. The consequence: from stage
  2 a calibrated row's ZNCC is taken over the texels left after the colour
  test cleared the texels where the view is occluded or lit differently,
  and the ZNCC of a row of an image that is not calibrated is not. A partly
  occluded view of an image that is not calibrated therefore reads lower,
  and can fail the ZNCC bar where the same view of a calibrated image
  passes with a mask. That is how every row of every image is read today,
  and it ends for an image when the image is calibrated.
- **A row of an image that is not calibrated** is marked as such, has no
  colour reading, and is not judged by a bar on the colour reading, as a
  row with no shift is not judged by the shift bar today.
- **The colour reading is in units of expected error,** and the expected
  error includes the reconstruction's held-out leftover and the image's
  own standard error. So a row's value changes when the model is
  calibrated again, an image whose record has a larger standard error is
  judged more leniently, and two values compare as "how far from expected",
  not as differences in colour and not between files. Track View shows the
  expected error behind a reading on hover.

### Stage 3: the colour model and the masks solved together

At stage 1 the calibration cannot know which texels have a consistent
colour, so it relies on a robust fit. At stage 3 it uses the masks: the
colour model is fitted on the texels whose bits are set, the bits are then
read again through the refitted model, and the two steps repeat until the
bits and the held-out leftover stop changing. The expected-error terms and
every bar are estimated again each round, so they tighten as the model
improves with no constant changed by hand. This alternation, the
calibration run again through the masks of the last round
([Run more than once](#calibration-from-the-reconstructions-own-tracks)), is
the first form of solving the two together.

- **Amends:** the calibration's spec from stage 1 and
  [core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md).
- **Open at this stage:**
  - whether the alternation converges, and what stops a highlight shared by
    most of a photograph's patches from being taken into that photograph's
    exposure;
  - whether the consensus weights views by the range of viewing directions
    each stands for, so that a burst of adjacent frames under one highlight
    does not outvote the rest;
  - whether the heights of the patch surface join the solve or stay as
    measured.
- **Measured before stage 4 begins:** the held-out leftover after the joint
  solve against stage 1's; how many bits change between the last two
  rounds; whether the localization margin
  ([Measured](#position-significance)) predicts which observations ZNCC
  itself localizes poorly.

### Stage 4: localization through the colour model

At stage 4 the keypoint localizer and the sub-pixel refiner, which place
each view of a patch by the peak of a ZNCC surface, use an objective
computed through the colour model. This is last because an as-is objective
is biased by exactly the error the colour model leaves: a tile-wide level
or gain error carries no position information, yet it moves an as-is match
on any patch whose texture is not balanced about its centre. On the one
case measured, the as-is objective chose the right one of two candidate
keypoints on 9 of 14 observations where ZNCC chose it on 14
([Measured](#localization-as-is-against-zncc)).

The observations of an image that is not calibrated are localized by ZNCC
at stage 4 as before it: an objective through the colour model has no
record to read such a view through
([Images that are not calibrated](#images-that-are-not-calibrated)).

- **Amends:** [core/patch/patch-keypoint-localization.md](../core/patch/patch-keypoint-localization.md),
  [core/patch/keypoint-subpixel-refinement.md](../core/patch/keypoint-subpixel-refinement.md),
  and the bar of
  [core/patch/zncc-self-similarity-radius.md](../core/patch/zncc-self-similarity-radius.md),
  which a localization margin in units of expected error would replace.
- **Open at this stage:** which objective (the level comparison, or
  [gradients compared as is](#comparing-gradients-as-is)); whether the
  switch is made for every patch at once or per patch where its margin
  passes a bar; whether the registration term is left out of a search's
  expected error, since dividing by it discounts the gradients that locate
  the patch.
- **Measured before the switch:** every measured point of the checked-in
  datasets refitted with each objective, reading the leave-one-out keypoint
  spread and the moves over 2 px. The switch is made when the new objective
  gives no larger spread than ZNCC (0.112 px on `dino_dog_toy` and 0.148 px
  on `seoul_bull_sculpture` at the median) and no more jumps.

#### Comparing gradients as is

This section is for the maintainer's decision on whether comparing gradients
is an acceptable intermediate between ZNCC and the as-is level comparison.
It describes the comparison and what was measured; it does not recommend.

**What it is.** The spatial differences of each tile, compared between the
view and the consensus in calibrated units, with nothing fitted and nothing
normalised. With `E_p` a tile's plane `p` of the level-and-chroma basis
after the colour record, on the `R×R` grid:

```
G_x,p(i, j) = (E_p(i, j+1) − E_p(i, j−1)) / 2
G_y,p(i, j) = (E_p(i+1, j) − E_p(i−1, j)) / 2

q_g(i, j) = Σ_p Σ_a∈{x,y}  (G_a,p^view − G_a,p^consensus)² / σ_a,p²
T_g       = mean over the samples with data of  min(q_g, c_g) / (2 · planes)
```

`σ_a,p²` is the expected error of the difference: the noise of a central
difference (half the texel noise variance where texel noise is
independent), plus the gain term below. A texel at the tile's border or
beside a texel without data has no gradient and is left out.

**What it is invariant to.**

- A tile-wide additive offset vanishes exactly.
- A field that varies smoothly across the tile contributes only its slope.
  The colour model's leftover is of this kind: patches near each other in
  one photograph share it ([Measured](#the-leftover)).
- A gain error is not removed in the stored encoding. There a gain of `δ`
  stops multiplies values by about `2^(δ/2.4)`, so it scales every gradient
  by that factor, 2.9% at 0.1 stop. In a logarithmic encoding a gain is an
  additive offset and vanishes exactly.
- **Encoding proposed: the stored encoding,** with the gain's effect carried
  in the expected error as `(δ·ln 2 / 2.4 · G^consensus)²`. That is the form
  of the localization measurement below; the occluder measurement divided
  by the noise alone. The photographs' noise is closest to level-independent in
  the stored encoding, and the remaining gain sensitivity is a few percent
  of the gradient where the level comparison carries the whole gain. A
  logarithmic encoding makes the gain invariance exact but multiplies noise
  by the reciprocal of the level, so dark texels carry large gradient noise
  and a value of zero needs a floor; dividing by the expected error
  down-weights those texels but does not recover them. Which encoding
  localizes better is not measured.

**How it relates to ZNCC and to the level comparison.** ZNCC removes the
window's mean and contrast by normalising each side. Gradients remove the
offset and the low spatial frequencies by differencing, and keep contrast.
Levels keep everything. Discarding the tile-wide level discards the same
information that ZNCC's free mean discards, obtained without a fit. The
maintainer has ruled that the free mean exists only to compensate for a
colour space that is not consistent, so whether a comparison that is blind
to a tile-wide offset by construction is allowed is a ruling for him
([open question 2](#open-questions)).

**Why it could help localization.** The position of a patch is carried by
its gradients. A level or gain error carries no position information, but
it biases an as-is level match: for one leftover standard deviation of
shared gain error the predicted shift is 0.09 grid px at the median on
`seoul_bull_sculpture`, 0.13 to 0.15 on `dino_dog_toy` and 0.05 on the
private capture, and 0.27, 0.39 to 0.50 and 0.12 at the 0.9 quantile. On
the 14 observations of two `dino_dog_toy` points that moved more than 2 px
between two builds, choosing between the two candidate keypoints picked the
one nearer its leave-one-out reprojection on 9 of 14 with the as-is level
statistic, 13 of 14 with the level plane's gradients compared as is, and 14
of 14 with plain ZNCC. The sample is 14 observations of 2 points of one
dataset, the gradient arm used the level plane only, and no refit was run.

**What it costs.**

- Differencing raises noise relative to signal at low contrast and
  correlates neighbouring samples, so the count of independent samples is
  lower than the texel count.
- It is more sensitive to misregistration, and to a blur mismatch between
  views, which enters through second derivatives. It therefore depends on
  blur matching, which the measured tiles did not have.
- A plain occluder shows only at its outline, not over its interior. On
  three cases with an occluder about as bright as the surface behind it,
  the gradient comparison flagged 56%, 82% and 21% of the occluder's
  stand-in region, where the level-and-chroma test flagged 42%, 76% and
  81%. It is not a replacement for the colour test in masking.

**Where it would sit, if accepted.** As the localizer's objective at stage
4, either as that stage's final form or as a step before the level
comparison, while the colour model's leftover is too large for levels. At
stage 2 it could be read beside the colour test, not in its place. Two
measurements decide it: the refit of every measured point described under
stage 4, with a third arm for the gradient objective beside ZNCC and the
as-is level; and the bits against hand-outlined occluders described under
stage 2, with the gradient comparison read on the same labels.

## Stage 1 in detail

### The model

A photograph's stored 8-bit value `S` in channel `ch` at pixel `x`, in image
`i` of camera `k`, is mapped to the common colour space in linear light:

```
L        = decode(S / 255)                       the sRGB decode, IEC 61966-2-1
log2 g   = Δt_i + c_i,ch + log2 v_k,ch(r(x))
L_common = L / g
```

The parameters are in stops (base-2 logarithms of a gain) and say how much
brighter the photograph is than the common space.

| Stage of the model | Scope | Parameters | Meaning |
|---|---|---|---|
| Exposure | per image | `Δt_i`, 1 value | The photograph's overall brightness: exposure time, aperture, gain and the camera's own tone processing together |
| Channel offsets | per image | `c_i,R`, `c_i,G`, `c_i,B`, summing to 0 | The photograph's colour balance, as a gain per channel. A white-point shift in diagonal form |
| Vignetting | per camera, per channel | `α_1`, `α_2`, `α_3` per channel, 9 values, and the covered radius `R`, 1 value per camera | `log2 v(r) = α_1 ρ² + α_2 ρ⁴ + α_3 ρ⁶` with `ρ = min(r, R)`, and `r` the distance from the image centre divided by the centre-to-corner distance. Lens falloff that the camera's processing leaves in the photograph. `R` is the largest radius the calibration had data for, and past it the curve keeps its value at `R` |

*Decided (2026-12-12):* the first version holds these three stages, and the
parts listed under "Deferred" below are left out of it. *Decided
(2026-12-13):* the model records each camera's covered radius and holds the
vignetting curve constant past it, since a curve left to run on reached
more than a stop of gain at a corner no observation was near
([The model](../core/reconstruction/colour-model.md#the-model) gives the
rule as built).

**Why these three are the first version.** Each was fitted on three datasets
and judged on points held out of the fit
([Measured](#what-each-model-stage-explains)):

- Exposure is the large stage everywhere: it alone explains 65% to 84% of
  the variance of the gains between views.
- Channel offsets matter where the white balance moves between shots: they
  add 9.5 points on `dino_dog_toy`, and 1.1 and 2.4 points on the other two.
- Vignetting matters where the lens has falloff the camera did not remove:
  it adds 8.0 points on the private phone capture, with the same curve in
  all three channels to within 0.05 stops, and 0.6 to 1.5 points on the
  other two.

**Deferred, with the evidence.** The earlier draft followed the four stages
of PPISP, a published model of a camera's image processing made for
radiance-field reconstruction, and added a desaturation term. The parts not
in the first version:

- **The response curve.** A pure-power curve is not constrained by the
  photographs: across exponents from 1.0 to 3.0 the variance explained
  changes by at most 0.7 points, because under a power law an exposure
  change is a gain at any exponent. A term for highlight compression (the
  brightness dependence of an exposure change) is constrained where
  exposure varies by 1 to 3 stops: it adds 1.6 and 4.5 points on two
  datasets and makes the third worse held out. The first version fixes the
  decode to sRGB's. A response stage is the first candidate for a second
  version, and [open question 11](#open-questions) holds it.
- **The chromaticity homography** (eight parameters per image in place of
  the two free channel offsets). The gains of a patch cannot constrain it.
  In the 2026-10-10 measurement a per-pair homography left a larger
  residual than three per-channel gains on most pairs, and gave the same
  verdict as the gains on 36 of 40 reviewed cases
  ([Measured](#pairwise-colour-reading-2026-10-10)). It is deferred until a
  dataset with two different cameras shows a gamut difference the diagonal
  form leaves.
- **Desaturation** (a blend toward luminance per image). Fitted per pair in
  the 2026-10-10 measurement, where it did not separate right members from
  wrong ones, and not fitted per image in any measurement. One case of the
  2026-12-12 measurement showed a view less saturated than the others.
  Deferred.
- **The vignetting centre.** Fixed at the image centre, as it was in the
  measurement. [Open question 12](#open-questions).
- **A smooth gain field per photograph.** Not in the earlier draft, whose
  non-goals excluded tone mapping. The measurements show the leftover is
  shared by nearby patches of one photograph, which such a field would
  describe. [Open question 4](#open-questions).

**The encoding.** The record is applied in linear light, after the sRGB
decode. A gain model fits a little better there than on stored values: the
model explains 1 to 2 points more, and a fitted gain and offset trade
against each other less. No offset term is in the model: the offsets a
per-patch fit returns are mostly an artefact of comparing one view with a
median of several, which has less contrast than any one view. Stage 2's
differences are taken after re-encoding the corrected values to the stored
encoding, where the photographs' noise is closest to level-independent.

**Recentring.** The model has a gauge: adding a constant to every `Δt_i`,
or to every image's offset in one channel, changes no comparison between
photographs. It is fixed by recentring. Over the images of each connected
set (images joined by tracks used in the fit), the mean `Δt_i` is zero and
the mean `c_i,ch` is zero for each channel; within each image the `c_i,ch`
sum to zero, so they hold no exposure. No image is treated as the truth.
Pinning one image to the identity was tried in an earlier colour-correction
experiment and was worse: when the pinned image is a poor representative,
every other image drifts to match it. `v(0) = 1` by the curve's form, so
vignetting shares no gauge with exposure. A joint calibration recentres
its result. Calibrating added images afterwards, and removing images, do
not recentre, so that no other record moves
([Images that are not calibrated](#images-that-are-not-calibrated)).

**Clipped samples.** A sample is clipped where a photograph pixel under its
taps is `0` or `255` in any channel, read on the photograph's own pixels as
core's `clipped_share` reads them, since the sampler's blending moves a
clipped value off the limit. A texel that is clipped in any view is left
out of the fit for the whole point, and the count is reported. The
2026-12-12 measurement read clipping on tile values (at or above 250, at or
below 3) instead, and reports the photograph-level share beside it.
*Decided (2026-12-12):* the calibration uses the photograph rule
([open question 16](#open-questions)).

### Calibration from the reconstruction's own tracks

The calibration reads the photographs and the reconstruction, and fits the
record so that each view of a point agrees with the point's other views.
*Decided (2026-12-12):* the calibration is as specified here, its clipping
rule is the photograph rule ([open question 16](#open-questions)) and its
floors are derived from the held-out leftover
([open question 17](#open-questions)). It is built, and
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)
specifies it as built, with the settings of the fit (the trim share, the
tolerance on an increment, the number of rounds) and their defaults. The
code differs from the steps below in two places, and that spec states both:
in step 4 each `y` is multiplied by `(n − 1) / n`, with `n` the number of
the point's views, before it is fitted
([The fit](../core/reconstruction/colour-model.md#the-fit)), and in step 6
each half of the points is read through a model fitted on the other half.

**Run more than once.** Calibration is an operation run more than once over
a reconstruction's life. The first run has only the masks the file already
holds. Later runs use better masks, which exclude occluders and
view-dependent lighting, so the texels and views that feed the fit improve;
the record and the masks improve by alternating: calibrate, mask through the
model, calibrate again. Each run replaces the stored record and its
calibration metadata, which is consistent with the
[metadata object](#the-metadata-object), whose `calibration` part describes
the run that wrote it, and with the colour model being primary data, whose
change changes the content hash as any edit does.

1. **Observations.** Every observation of every point that has a patch and
   at least three observations. Each is rendered at its stored keypoint, at
   the patch resolution, through the point's measured surface with its
   stored visibility bits where it has one, and through the flat square
   otherwise.
2. **Texels.** For each point, the texels that every one of its views sees
   and none clips.
3. **The gain of a view.** Per channel, the gain that maps the view's
   linear tile onto the per-texel median of the point's other views, by a
   trimmed least-squares fit that keeps the 80% of texels with the smallest
   residuals. This gain is a measurement the calibration takes from a tile.
   It is not stored and no reading uses it. It is within the rule against
   tile-specific adjustment: it is input to the per-photograph fit, not an
   adjustment of any tile before a comparison. The model can also be
   fitted with no per-tile number, by fitting the model's terms and each
   texel's colour directly to the logarithms of the texel values. Under
   least squares a tile then enters that fit only through the mean, over
   its texels, of the log ratio of its value to the texel's fitted colour
   with the model's vignetting at the texel taken out. That mean takes the
   place of the trimmed gain above, and the two forms do not give the same
   numbers. The direct form is one that stage 3's fit on the texels the
   masks keep could take, with the masks deciding which texels count.
4. **The fit.** `y = −log2(gain)` for every observation and channel is
   fitted as the sum of the model's terms and one term per point and
   channel, the surface's own colour, by iteratively reweighted least
   squares with a Huber loss, under the recentring constraints.
5. **Rounds.** The tiles are divided by the fitted record, the gains are
   read again against the median of the corrected views, and the increment
   is fitted and added, until every increment is below a tolerance.
6. **Held-out validation.** The points are split in two. The record is
   fitted on one half and the other half's gains are read through it. The
   **held-out leftover** is the robust standard deviation of those gains
   about their per-point median, in stops, per channel, with its part
   common to the three channels and its chromatic part. It is what stage 2
   carries as the model's term of the expected error, and it is stored
   ([Calibration state](#the-metadata-object)).

**Consistent texels before masks exist.** The calibration relies on the
colour-consistency condition of a good pixel and not on contrast: a view's
gain is read from a flat tile as well as from a textured one. At stage 1 it
has no colour-based mask. It uses what the file already states (the included
texels and the stored visibility bits of a measured point) and otherwise
relies on robustness at three levels: the median over the other views, the
trimmed fit within a tile, and the Huber loss over observations. On
measured cases a trimmed fit ignored an occluder over a third of the tile:
the fitted gain of every partially occluded view was within 0.16 stops of
the record. The five measured views whose whole tile was another surface had gains
0.25 to 1.9 stops from the record, outliers whose weight the Huber loss
bounds. Stage 3
replaces this with the masks.

**A limit: view dependence shared across a photograph.** Expected and not
measured: the calibration counts view dependence that most of a
photograph's tiles share as that photograph's exposure or channel offsets.
A photograph that sees most of its patches at grazing angles on a surface
that brightens toward grazing, or that looks at a glossy surface near the
mirror direction of a light, has most of its tiles shifted the same way.
The robustness above (the median over the other views, the trimmed fit, the
Huber loss) handles a minority of bad tiles, not a shift that most of a
photograph's tiles share. Two things limit it. A point's colour term is
shared by its views, so only the differences between a point's views enter
the fit. And the alternation of calibration and masking reduces it, as
views the masks clear stop feeding the fit. On `dino_dog_toy` the toy reads
brighter toward grazing views, a median of +0.18 stops at viewing angles of
60° to 75° and +0.37 at 75° to 90°, and the table reads brighter and paler
near the mirror direction of one light. How far that moves the per-image
exposures is listed to be
[measured before stage 2](#stage-1-the-model-in-the-file).

**Too little data.** The calibration fits what the data constrain and
states the rest as not calibrated, rather than refusing:

- A reconstruction with one image, or with no point that has a patch and
  three observations, gets the identity record, and its calibration state
  is `not_calibrated`.
- An image with fewer usable observations than a floor keeps `Δt = 0` and
  zero channel offsets and is marked not calibrated in the per-image status
  ([file layout](#what-the-sfmr-file-stores)). The floor is derived from
  the held-out leftover ([open question 17](#open-questions)): an image is
  calibrated where the data determine its record, that is, where the
  record's standard error is below the held-out leftover, whether or not
  the record differs from the identity
  ([What is kept](../core/reconstruction/colour-model.md#what-is-kept)).
- A camera's vignetting is fitted only where its observations cover the
  radius: on `seoul_bull_sculpture` 12 observations lie beyond `r = 0.8`.
  The model records the radius covered, the 0.99 quantile of the radii of
  the camera's used views, and past it the curve keeps its value there, so
  no corner value is an extrapolation. A camera whose
  vignetting does not lower the held-out leftover keeps zero coefficients.
- Images that share no track with the rest form their own connected set and
  are recentred on their own. Their exposure relative to the other sets is
  unknown, and the metadata gives the set of each image.

**Rigs and several cameras.** In a `.sfmr` file each sensor of a rig is a
camera, so per-camera vignetting is per sensor with no further rule.
Exposure and channel offsets are per image in the first version, including
for the images of one rig frame. Whether the sensors of a rig share
exposure per frame is not measured (no rig data was used) and is
[open question 18](#open-questions). Two different cameras in one
reconstruction are recentred together: their difference in brightness and
colour balance is in their images' `Δt` and channel offsets. A difference
in gamut between two sensors is what the deferred homography would hold.

**EXIF as a seed.** EXIF exposure (`log2` of exposure time × ISO / f-number²)
correlates with the fitted `Δt` at 0.84 and 0.88 on the two datasets that
have it, with slopes of 0.78 and 0.43, and leaves 0.25 and 0.29 stops of
`Δt` unexplained. It is a usable starting value and not a substitute for
the fit. The core has no EXIF reader for these fields today, and the first
version starts every `Δt` at zero.

### Images that are not calibrated

The images of a reconstruction are not all calibrated at once. A
calibration leaves an image the data do not determine at the identity, and
an image added to a reconstruction after a calibration has no record yet.
This section says what state such an image is in, how each stage treats
it, how it is calibrated without moving the records of the others, and
what is computed again when a record changes. The two states are decided.
The rest is this draft's proposal, of which the calibration of new images
and the function that carries a model are built.

**Two states.** *Decided (2026-12-13):* an image is either **not
calibrated**, with the identity record, or **calibrated**. There is no
state for how a record was obtained: by a joint calibration, on its own
against settled records as below, or by hand. How well a record is known
is said by its standard error, not by a state. An image added to a
reconstruction after a calibration is not calibrated.

**The operations that change the images carry the model.** Proposed: an
operation
that adds, removes or reorders a reconstruction's images or cameras gives
its result the colour model of its input, with each kept image's record in
the image's new place. An added image starts at the identity, not
calibrated, and an added camera with no curve. Nothing is recentred, so
every kept record is the one it was. `ColourModel::rearranged` does this
for a model
([Carrying a model to another set of images](../core/reconstruction/colour-model.md#carrying-a-model-to-another-set-of-images));
the operations call it once a reconstruction holds a colour model.

**An image that is not calibrated has no colour information.** Proposed:
everything about it falls back to ZNCC and to the rules that need no
colour model:

- At stage 1 nothing differs, since no reading uses the model.
- At [stage 2](#stage-2-masking-and-judging-through-the-colour-model) its
  views are left out of a patch's consensus colour, its observations'
  visibility bits are set by the rules that exist today, the colour
  reading has no value for them, and a patch prefers a calibrated view as
  its reference view.
  [Track View](#track-view-and-what-readings-compare) marks its rows.
- At [stage 4](#stage-4-localization-through-the-colour-model) its
  observations are localized by ZNCC.

This order has no circular dependency. A new image's first observations
are placed by ZNCC localization, which needs no colour model. Those
observations are what calibrate it. Once it is calibrated, the readings
and the localization through the colour model apply to it.

**Calibrating new images against a settled model.** Built:
`calibrate_uncalibrated_images` fits the record of each image that is not
calibrated from its views of points that calibrated images also see,
comparing each view with the point's calibrated views after their records
are applied, and holds every calibrated record and every camera's
vignetting as it is
([Calibrating the images that are not calibrated](../core/reconstruction/colour-model.md#calibrating-the-images-that-are-not-calibrated)).
It keeps a record by the rule of the joint calibration, the record's
standard error below the held-out leftover, with the leftover of the
calibration that settled the model. Poses are handled the same way: an
image is added without a pose, resected against points that are held
fixed, and later joins a bundle adjustment; an image is added not
calibrated, calibrated against records that are held fixed, and later
joins a joint calibration.

- **Nothing is recentred,** since recentring would move every record and
  make stale everything computed through them. The recentring constraint
  then holds over the images the last joint calibration calibrated, not
  over every calibrated image, and the next joint calibration restores it
  over all of them.
- **Only a joint calibration fits vignetting.** A camera all of whose
  images are new has no curve until one runs.
- **It needs the held-out leftover,** so the file has to store it with the
  model, as the [metadata object](#the-metadata-object) does, and a
  reconstruction with no calibrated image is calibrated jointly first.

**When an image's record changes** (its first calibration, a joint
calibration that replaces it, an edit by hand), proposed: everything
computed through the record is computed again in the same edit:

- the visibility bits and colour readings of the image's observations;
- what was read through the record against the bitmaps of the patches
  whose reference view the image is, with those bitmaps themselves where
  the file stores bitmaps through the model;
- the colour readings and bits of the other views of the points the image
  observes, since a point's consensus colour is a median over its
  calibrated views and this image's view enters it, or changes in it.

The file then never holds a bit or a reading computed through a record it
no longer holds, and it does not need to record, per observation, which
record produced a value. The [metadata object](#the-metadata-object)'s
`applied_to` flags rest on this. A joint calibration changes every
calibrated record, so it computes all of them again. Calibrating one added
image computes again only what is at the points that image observes, which
is the reason the other records are held fixed.

### What the `.sfmr` file stores

This is a proposal, not a format. Where the entries go, that they are
primary data, and the metadata object are decided, as below; the rest of
this section is for the maintainer to decide on.

**The entries.** `N` is the image count and `C` the camera count:

| Entry | Shape, type | Meaning |
|---|---|---|
| `colour_model/metadata.json.zst` | JSON | The model, its calibration state and how the file's readings treat it ([below](#the-metadata-object)) |
| `colour_model/image_exposure_offsets.{N}.float32.zst` | `(N,)` `float32` | `Δt_i`, stops |
| `colour_model/image_channel_offsets_rgb.{N}.3.float32.zst` | `(N, 3)` `float32` | `c_i,R`, `c_i,G`, `c_i,B`, stops, each row summing to 0 |
| `colour_model/image_status.{N}.uint8.zst` | `(N,)` `uint8` | A code into the metadata's `image_status_names` legend: `not_calibrated` or `calibrated` |
| `colour_model/image_record_standard_errors_rgb.{N}.3.float32.zst` | `(N, 3)` `float32` | Per image and channel, the standard error of the record, in stops, as the calibration that fitted it reported. Proposed with the [two states](#images-that-are-not-calibrated): it is what says how well a record is known, and stage 2's expected error includes it. Its value for an image that is not calibrated, and for a record set by hand, is not decided |
| `colour_model/camera_vignetting_rgb_r2_r4_r6.{C}.3.3.float32.zst` | `(C, 3, 3)` `float32` | Per camera and channel, `α_1`, `α_2`, `α_3` |
| `colour_model/camera_vignetting_covered_radius.{C}.float32.zst` | `(C,)` `float32` | Per camera, the covered radius `R`, finite and not negative, in units of the centre-to-corner distance. The curve is evaluated at `min(r, R)`. `0` for a camera with no data, which has no vignetting |

The covered radius is proposed as an entry of its own and not as a tenth
value in each camera's row of the coefficients, because it is one value per
camera where the coefficients are three per channel, and an array of mixed
meaning would need its layout stated in words.

`float32` is the precision the fit works in. The leftover the values are
judged against is 0.07 stops or more, and the arrays hold seven values per
image and ten per camera, so a narrower type would save nothing that
matters and would need a rounding rule.

**Where the entries go.** *Decided (2026-12-12):* in a section of their
own, `colour_model/`, as the table shows, with its own
`colour_model_xxh128` section hash. The model's arrays, its metadata and
its state are present together or absent together, as the `measurements/`
section is; the camera JSON objects and the `images/` section are
unchanged; and a later version of the model changes one section.

The layout not taken put the entries beside the data they describe: the
per-image arrays in `images/`, the vignetting coefficients as a key of each
camera's object in `cameras/metadata.json`, as `per_image_adjustments` is,
and the metadata object as a key of `images/metadata.json`, as
`image_to_gray` is. It follows how the per-image intrinsic adjustments are
laid out, but it spreads one model over two sections and two hashes, and
puts a per-camera parameter that needs the photographs to fit into the
camera object that other formats and tools also read.

**Primary data, not derived.** *Decided (2026-12-12):* the colour model is
primary data of the reconstruction. Its section is not part of `derived/`:
its `colour_model_xxh128` hash is folded into `content_xxh128`, as the
hashes of the sections that carry the reconstruction itself are. The
`derived/` section holds values computed from the poses, the positions and
the tracks, which the file's other sections hold. The colour model cannot be
computed again from the rest of the file: the fit needs the photographs,
which the file does not hold, the method that fits it will change over
time, and the format does not rule out values adjusted by hand. Two files
with the same images, points and tracks can therefore hold different colour
models, and from stage 2 the bits and readings depend on which one. The
cost is that calibrating a reconstruction changes its content hash, as any
edit does.

**Present or absent.** A file without the section means what a file with
the identity record and state `not_calibrated` means. A writer stores the
section when it is handed one, and does not leave it out because the
record is the identity.

#### The metadata object

`colour_model/metadata.json` states the model in the file, so that a reader
with the file alone can apply the record, in the way `image_to_gray` states
its formula and `patch_visibility_coding` states its packing.
*Decided (2026-12-12):* the object's three parts, `model`, `calibration`
and `applied_to`, are as proposed here for the first version, including
`applied_to`'s four flags and the two calibration states, and they are
adjusted when a need for a change shows. Three adjustments are proposed
since and are not decided, each for
[images that are not calibrated](#images-that-are-not-calibrated) and each
described in the list below: the wording of `model`'s `recentring`, what
the `calibration` part describes once images were calibrated after the
last joint calibration, and what a `true` flag of `applied_to` covers. A
sketch, with the proposed wording of `recentring`:

```json
{
  "image_count": 85,
  "camera_count": 1,
  "model": {
    "decode": "L = S/255/12.92 where S/255 <= 0.04045, else ((S/255 + 0.055)/1.055)^2.4, per channel",
    "apply": "L_common = L / 2^(exposure_offset + channel_offset + log2_vignetting)",
    "stages": [
      { "name": "exposure", "scope": "image",
        "definition": "exposure_offset: stops by which the image is brighter than the common space" },
      { "name": "channel_offsets", "scope": "image",
        "definition": "channel_offset per R, G, B, stops, summing to 0 over the channels" },
      { "name": "vignetting", "scope": "camera",
        "definition": "log2_vignetting = a1*p^2 + a2*p^4 + a3*p^6 per channel, p = min(r, covered_radius), r the distance of the pixel centre from the image centre divided by the centre-to-corner distance, covered_radius per camera" }
    ],
    "recentring": "a joint calibration leaves the mean exposure_offset 0 and the mean channel_offset 0 per channel over the calibrated images of each connected set; an image calibrated afterwards is fitted into that frame and an image removed afterwards moves no other record, so the means are not kept at 0",
    "clipped": "a sample with a photograph pixel of 0 or 255 in any channel under its taps is left out of the fit"
  },
  "image_status_names": ["not_calibrated", "calibrated"],
  "calibration": {
    "state": "calibrated",
    "point_count": 1237,
    "observation_count": 23405,
    "image_connected_sets": [0, 0, 0],
    "held_out_leftover_stops_rgb": [0.136, 0.131, 0.142],
    "held_out_leftover_common_stops": 0.141,
    "held_out_leftover_chromatic_stops": 0.055,
    "options": { "min_observations": 3, "trim_share": 0.8, "max_rounds": 6 }
  },
  "applied_to": {
    "patch_bitmaps": false,
    "observation_readings": false,
    "visibility_bits": false,
    "keypoints": false
  }
}
```

(`image_connected_sets` has one entry per image; three are shown. The
numbers are placeholders of the right size.)

- **`model`** states each stage with its definition, in words and formulas
  that need no other document. A reader refuses a stage name it does not
  define, so a second version of the model is a format version change.
- **`model`'s `recentring`** is worded for a model in which images were
  calibrated or removed after the last joint calibration
  ([Images that are not calibrated](#images-that-are-not-calibrated)). The
  file does not say which images those are, since an image has two states,
  so a reader cannot check the means on such a file; what it can check for
  every image is that the channel offsets sum to zero. Removing images
  from a reconstruction leaves the means over those that remain away from
  zero too, since no kept record is changed; the next joint calibration
  recentres.
- **`calibration`** states whether the record was fitted (`not_calibrated`
  or `calibrated`), from how many points and observations of this
  reconstruction, the held-out leftover per channel with its common and
  chromatic parts, and the settings of the fit. A record set by hand or
  carried from another file is neither; no state or other mark for it is
  proposed.
  The part describes the last joint calibration. Calibrating an added
  image afterwards changes that image's entry of `image_connected_sets`,
  to the set of the images it was fitted against, and nothing else in it:
  the counts and the leftover stay those of the joint calibration, and the
  leftover is what the added record was judged against.
  A need noted for later: since the format does not rule out values
  adjusted by hand, the calibration metadata will have to be able to say
  that a value did not come from the automatic fit. The first version adds
  nothing for it, and the form it takes is not decided.
- **`applied_to`** says how the file's other contents treat the model: for
  each kind of content computed from the photographs, whether it was
  computed through the model. At stage 1 every value is `false`, and a
  stage 1 writer writes nothing else. Stage 2 writes `true` for
  `visibility_bits` and for the readings it adds, and stage 4 for
  `keypoints`. A reader then knows whether a stored bit means "sees the
  surface" or "sees the surface and agrees in colour" without knowing which
  tool wrote it.
  A flag that is `true` means: computed through the colour model the file
  holds, for the observations of calibrated images. For the observations
  of an image that is not calibrated the content is computed by the rules
  that need no colour model, whatever the flag, and the per-image status
  says which images those are. A later calibration does not clear a flag
  or leave it describing an earlier record: when a record changes, what
  was computed through it is computed again in the same edit
  ([Images that are not calibrated](#images-that-are-not-calibrated)), so a
  `true` flag is always about the records in the file. The four flags and
  their names are as decided; this fixes what `true` covers.

**Keeping it true.** A writer that removes images or cameras removes their
rows, and one that reorders them reorders the rows. A writer that adds an
image adds a row at the identity, not calibrated, and one that adds a
camera adds a row with no curve
([Images that are not calibrated](#images-that-are-not-calibrated)). A
writer that replaces a photograph, or changes an image's camera, marks the
image not calibrated and resets its row. A writer that adds
tracks or moves poses keeps the record: it is a property of the photographs
and stays valid, while the leftover in the metadata is a record of the
calibration that wrote it.

#### What `format-versions.md` requires

A new optional entry changes the format's version
([format-versions.md § When a format's version changes](../formats/format-versions.md#when-a-formats-version-changes)):
a reader that does not know the section would drop it on a re-save. The
change consists of
([§ What a version change consists of](../formats/format-versions.md#what-a-version-change-consists-of)):

- the version constant raised by one (19, if nothing else changes the
  version first), with the writer writing only that version;
- the reader accepting the older versions still read and converting a file
  of one to the in-memory form with no colour model, and refusing an older
  file that carries the section, as it refuses a version 16 or 17 file that
  carries a patch surface;
- `sfm ws upgrade`, which rewrites a `.sfmr` by loading and saving, so it
  follows from the reader and the writer;
- tests that read a file of each older version and check what it converts
  to, and that the reader refuses a newer version;
- the format spec's "Version 18 → Version 19" subsection, the tags on the
  new entries and a Version History line;
- the release notes.

The checked-in files under `test-data/` are not rewritten for it.
*Decided (2026-12-12):* the colour model is a new format version. The
alternative not taken was to change version 18 in place, which the rule
that lets an unreleased version change in place could be read to allow for
a new section that no checked-in file holds. This draft's reason for a new
version: development builds have written version 18 files with measured
surfaces, and a version 18 reader built before the change would drop the
section from a file that claims a version it reads.

### Proposed interface

The new names this draft proposes spell `colour`, in identifiers as in
prose, by the maintainer's decision (2026-12-12), so the feature is spelled
one way; names that exist today, such as `colors_rgb`, keep their spelling.
A settings struct is `*Options`
([GLOSSARY.md](../GLOSSARY.md) § "Rust type names"). The glossary holds
entries for **colour model**, **colour record** and **held-out leftover**
([GLOSSARY.md](../GLOSSARY.md) § "The colour model").

```rust
/// The colour model of a reconstruction: one record per image and the
/// vignetting of each camera.
pub struct ColourModel { /* … */ }

/// One image's part: its exposure offset and channel offsets, in stops,
/// and whether it was calibrated.
pub struct ImageColourRecord { /* … */ }

pub struct ColourCalibrationOptions { /* … */ }

/// The fitted model with what the fit measured: the held-out leftover and
/// the per-image counts.
pub struct ColourCalibration { /* … */ }

pub fn calibrate_colour_model(
    reconstruction: &SfmrReconstruction,
    photographs: &PhotographCache,
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    progress: &Progress,
) -> Result<ColourCalibration, ColourCalibrationError>;
```

- **Core.** Built:
  [core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)
  gives the interface as it is, with the options and their defaults. The
  calibration takes a `&Progress`, since it renders every observation, and
  the region pool its caller made for the call, as every render of a whole
  reconstruction does. It returns the model with its report in one value,
  so a caller cannot keep the model and lose the leftover that stage 2
  needs. It returns an error for input it cannot read; too little data is a
  `not_calibrated` result, not an error. The model type holds the
  parameters only, and the calibration that wrote them is in the report.
  Built with it: `calibrate_uncalibrated_images`, which calibrates the
  images a model holds as not calibrated and holds the rest, and
  `ColourModel::rearranged`, which carries a model to a reconstruction
  whose images or cameras were added, removed or reordered
  ([Images that are not calibrated](#images-that-are-not-calibrated)).
- **Format crate.** `sfmtool-sfmr-format` reads, writes and validates the
  section and its metadata.
- **Binding.** `SfmrReconstruction.calibrate_colour_model(...)` returns a new
  reconstruction with the model set and the report as a dict; a read-only
  `colour_model` getter; `clone_with_changes(colour_model=...)`, with `None`
  to drop it. No Python wrapper repeats what the binding does.
- **Applying the record.** Built, in the same spec: a function that maps a
  rendered tile and its sample positions into the common colour space, for
  the viewer and for measurements at stage 1 and for the readings from
  stage 2. Whether the
  sampler applies the record itself is
  [open question 13](#open-questions).
- **CLI.** `sfm xform --calibrate-colour-model` and
  `sfm xform --drop-colour-model`, steps like `--refine-normals` and
  `--drop-patch-surfaces`.
- **Viewer.** An edit, *Calibrate Colour Model*, in the Edit menu, run on
  the background worker and committed as one version of the node, with the
  held-out leftover in the version's label; an MCP tool of the same name;
  and a Track View toggle that shows each row's tile through the record, so
  a person can judge the calibration.

## Measured

Each number is as measured on the named dataset. The 2026-12-12 datasets
are copies of the checked-in `dino_dog_toy` and `seoul_bull_sculpture`
ground truths with measured patch surfaces, and a private 34-photograph
phone capture at 200 MP ("the private capture" below). Every visual
judgement in those studies was made by an agent, not by a person.

### Pairwise colour reading (2026-10-10)

The earlier draft's first two steps fitted its pairwise model on cluster
members of two datasets, `KerryPark480` and `DnDTabletop`. The full tables
are with the earlier draft on the `bootstrap-core-migration` branch. In
summary:

- **Step 1.** The colour residual after the per-pair fit, as an ordering of
  right and wrong members (0.5 is no separation, 1.0 full):
  - on 48 members a person had reviewed, 0.88 against the reviewer, where
    blur-matched ZNCC gave 0.71;
  - on members rescued by a looser gate, 0.82 and 0.67 against the epipolar
    verdict on the two datasets, where blur-matched ZNCC gave 0.50 and
    0.57;
  - on accepted members, 0.52 and 0.66, where ZNCC gave 0.70 and 0.61.
  - Three per-channel gains with no priors ordered within 0.05 of the full
    homography model on each population, and left a smaller residual than
    it on most pairs.
  - The fitted desaturation, the white-point disagreement and the
    coincidence of clipped samples did not separate right from wrong
    (0.34 to 0.53 on each of these populations).
  - The priors at the published weight outweighed the data on a pair, and
    with no priors the homography's offsets were unconstrained.
- **Step 2.** A second blind review of 40 members on which the colour
  residual and ZNCC disagreed. The reviewer sided with the colour reading
  on 22 and with ZNCC on 18. The gain-only residual gave the same verdict
  as the homography model on 36 of the 40. Two of the twelve "wrong"
  answers named colour in the reviewer's note; the others named texture,
  surface boundaries or different objects, and none named glare.

What this draft takes from them: colour carries information ZNCC discards,
most clearly where ZNCC is least sure; per-channel gains do as well as the
homography on this evidence; and a per-pair fit with priors is fragile,
which the 2026-12-12 ruling removes.

### What each model stage explains

(2026-12-12.) The gain that maps a view onto the median of its point's
other views, per channel, over 1,125 observations of 245 points
(`seoul_bull_sculpture`), 5,850 of 300 (`dino_dog_toy`) and 4,631 of 500
(the private capture). Before any model its base-2 logarithm has a trimmed
standard deviation of 0.21, 0.40 and 0.38 stops. Share of that variance
explained, on points held out of the fit, as the stages are added in order:

| Stage | Private capture | `dino_dog_toy` | `seoul_bull_sculpture` |
|---|---|---|---|
| Exposure | 83.6% | 65.1% | 68.5% |
| + channel offsets | 84.7% | 74.6% | 70.9% |
| + vignetting per channel | 92.7% | 75.2% | 72.4% |
| + a highlight-compression term | 94.3% | 79.7% | 71.2% |

- Fitted exposure spans −1.28 to +1.49 stops on the private capture, −0.55
  to +1.17 on `dino_dog_toy` and −0.42 to +0.67 on `seoul_bull_sculpture`.
- The private capture's vignetting is −0.30 stops at half the corner radius
  and about −0.6 at the corner, in each channel.
- Linear light against stored values: the three-stage model explains 92.7 /
  75.2 / 72.4% in linear light and 91.5 / 73.0 / 70.0% on stored values.

### The leftover

(2026-12-12.) After the three stages, read on the fit over all the sampled
points. On points held out of the fit the per-channel robust standard
deviation is 0.076, 0.140 and 0.082 stops; the other rows were not read
held out.

| | Private capture | `dino_dog_toy` | `seoul_bull_sculpture` |
|---|---|---|---|
| Per channel, robust s.d., stops | 0.074 | 0.136 | 0.077 |
| Common to the channels | 0.073 | 0.141 | 0.073 |
| Chromatic part | 0.014 | 0.055 | 0.048 |
| Correlation between same-image patches under 5% of the diagonal apart | 0.40 | 0.46 | 0.42 |
| The same, over 30% apart | −0.15 | −0.09 | −0.06 |
| Robust s.d. at viewing angles of 60° to 75° | 0.118 | 0.229 | 0.079 |

- The leftover does not depend on position once vignetting is fitted, nor
  on the patch's brightness.
- It is shared by nearby patches of one photograph and not by distant ones:
  a smooth term within the photograph, which local tone mapping or shading
  would give.
- It grows at large viewing angles, most on `dino_dog_toy`, where views far
  from the normal read 0.09 stops brighter.

**What photographs alone constrain.** Exposure and channel offsets
everywhere; vignetting where the lens has it and the observations cover the
radius; a highlight-compression term where exposure varies by 1 to 3 stops;
not a power-law exponent. EXIF predicts `Δt` at a correlation of 0.88 (the
private capture, slope 0.43) and 0.84 (`dino_dog_toy`, slope 0.78), and
leaves 0.29 and 0.25 stops.

### The record against per-tile normalisation

(2026-12-12.) On 39 reviewed views of the private capture, each read three
ways: with per-tile normalisation, with the record only, and with the
record and then a bounded per-tile gain.

- The record-only reading changes the class of 16 of the 39. The bounded
  per-tile gain changes 2 more.
- The record shows plain occluders that normalisation hides: a post over a
  view already in its track reads 0.01 of the tile occluded under
  normalisation and 0.21 under the record, and five wholly hidden views
  read 0.18 to 0.40 and then 0.62 to 0.97.
- The record removes residual that normalisation spreads over unoccluded
  texels when an occluder shifts the tile's mean: on one case 0.31 of the
  tile.
- The record-only reading misses occluders about as bright as the surface
  behind them (an ivy leaf on a grey wall: 0.15 to 0.02). The three-plane
  test below recovers much of that.
- The per-tile gain fitted against the record does not separate partial
  occlusions from clean views (all within 0.16 stops, against a clean
  robust s.d. of 0.072). It separates four of five wholly hidden views.

### The as-is reading on clean views

(2026-12-12; every fit and bar in-sample.) The reading of
[stage 2](#stage-2-masking-and-judging-through-the-colour-model), on views
flagged clean.

- With photograph noise as the only expected error, the median whitened
  difference is 9 to 90 times its χ² value. With the four terms it is 1.4
  to 2.9 times at the median and about 10 times at the 0.9973 quantile. The
  model's leftover does most of that.
- A χ² bar would clear 15% to 26% of clean texels, so bars are clean-view
  quantiles. The clean-view 0.9973 quantile of the tile reading is 4.33
  (`seoul_bull_sculpture`), 4.72 (`dino_dog_toy`) and 4.56 (the private
  capture).
- The registration term is not the keypoint uncertainty. On
  `seoul_bull_sculpture` the gradient-proportional residual corresponds to
  0.32 to 0.69 grid px, against 0.10 grid px of leave-one-out keypoint
  noise. It is estimated from clean-view residuals.
- The leftover is a shift shared by the whole tile: on `dino_dog_toy` it is
  69% of the expected level variance. The tile reading therefore does not
  average down over the window: its spread is about 1, where independent
  texels would give 0.04. The statistically efficient treatment of a shared
  shift is a per-tile gain fitted with a prior, which the rulings exclude;
  the reading keeps the per-texel form and has less power for it.
- Chroma is 3 to 6 times tighter than level on clean views (clean 0.9973
  quantiles: level 1.28 / 0.82 / 0.93 stops, chroma 0.54 / 0.35 / 0.24). On
  three occluders about as bright as the surface, the three-plane test
  flags 42%, 76% and 81% of a stand-in region, where the record-only level
  reading flagged about 13%, 40% and 50%. The region is where the
  normalised reading exceeds its bar, not a hand label.
- Of clean texels past the cap, 47% to 51% are brighter than the consensus,
  so the consensus is two-sided.

### Localization: as is against ZNCC

(2026-12-12.) Fourteen observations of two `dino_dog_toy` points moved more
than 2 px between two builds. Each was rendered at both keypoints and
compared with the median of its point's other views; "right" is the
keypoint nearer its leave-one-out reprojection.

| Chooses the right keypoint | of 14 |
|---|---|
| As-is level statistic | 9 |
| The same with the tile's median difference subtracted (a diagnostic; it is the excluded per-tile term) | 14 |
| Plain ZNCC of the level plane | 14 |
| Gradients of the level plane compared as is | 13 |

The tile-wide level shifts involved are at most 0.11 stops, inside
`dino_dog_toy`'s leftover of 0.141.

### Position significance

(2026-12-12.) On 150 `dino_dog_toy` points, the number of standard
deviations by which a patch's true position beats its nearest confusable
position 3 grid px or more away (the **localization margin**):

| | 0.01 quantile | 0.1 | 0.5 | 0.9 |
|---|---|---|---|---|
| Against photograph noise alone | 23.6 | 32.5 | 40.9 | 62.0 |
| With the shared leftover counted | 1.55 | 2.79 | 5.65 | 9.85 |

With the leftover counted, 14% of patches have a margin under 3, and the
two points of the table above are at 2.0 and 2.8.

### What the visibility bits hold today

(2026-12-12.) On the two ground-truth copies and the private capture, 36%
to 57% of observations have some included texel with bit `0`; the cleared
share per such observation is 1.2% to 1.7% at the median. On `dino_dog_toy`
and the private capture most cleared texels come from the cell-shift test.
That test and per-view colour disagreement barely overlap: 97% of the
cleared texels show no per-view disagreement in the renders, and 93% to
97% of the texels where a view disagrees keep bit `1`. On the private
capture the reference view is the occluded one at 52 of 218 points that
have a disagreeing minority view.

## Open questions

Questions 1 to 10 are the decisions the 2026-12-12 derivation left to the
maintainer. Questions 11 to 18 are the earlier draft's that still stand and
those this revision raises. The earlier draft's question on the form of the
local deviation is closed by the ruling against a per-tile adjustment
after the colour model.

1. **When the localizer's objective leaves ZNCC.** *Decided (2026-12-12):*
   localization stays ZNCC until stage 4.
2. **Whether a comparison that is blind to a tile-wide offset by
   construction counts as a per-tile mean term.** Choices: it does, and
   gradients compared as is are excluded with the free mean; or it does
   not, and they are allowed as a reading or an objective.
   [Comparing gradients as is](#comparing-gradients-as-is) lays out both
   sides. Recommended: rule after the three-arm refit is run, since the
   evidence is 14 observations.
3. **Whether the penalised per-tile gain stays excluded,** given that it is
   the statistically efficient treatment of a shared shift and that without
   it the tile reading's spread is about 1. Recommended: it stays excluded,
   as ruled; the shared shift is reduced in the model (question 4), and the
   wide spread is accepted until then. The exclusion is of an adjustment
   made to a tile after the colour model is applied, and it stands.
4. **Whether a smooth gain field per photograph joins the colour model.**
   *Decided (2026-12-12):* not in the first version. Open for a later
   version. Nearby patches share 40% to 46% of the leftover's variance, so a
   field could lower the leftover by about a quarter at best. Choices: not
   in the model (the earlier draft's non-goal); or a stage of the second
   version.
   Recommended: measure it during stage 1 on held-out points, and add it
   as a stage if the leftover falls by 15% or more.
5. **The quantile for the cap and the bars, and the bar on the localization
   margin.** Recommended: 0.9973 for the cap and the bars, which is the
   masked-plane producer's `AGREEMENT_QUANTILE`; for the margin, a quantile
   of the margins of observations ZNCC localizes consistently, in place of
   a fixed 3.
6. **Whether the reference view loses its exemption from cleared bits, and
   whether the reference-view rule prefers a view with a high share of
   passing texels.** Recommended: it loses the exemption at stage 2, since
   the reference is the affected view at about a quarter of affected
   points; the preference is measured before it enters the rule. Apart
   from this question, the rule prefers a view of a calibrated image to a
   view of one that is not
   ([stage 2](#stage-2-masking-and-judging-through-the-colour-model)).
7. **Whether the pass share (per observation, the share of the texels it
   sees that pass) and the diffuse share (per point) are stored.**
   Recommended: yes, from stage 2, so a view with a low pass share is found
   without the photographs.
8. **What a view with a low pass share is.** Choices: still an observation,
   whose keypoint this reading does not support; or removed from the track.
   Recommended: it stays, since longer tracks are better evidence for
   poses.
9. **Whether the stored bitmap stays the reference view's tile or becomes
   the consensus colour,** and whether it is stored in the photograph's own
   colours or in the common space. Recommended: it stays the reference
   view's tile, in the photograph's own colours, through stage 2 (so
   `applied_to.patch_bitmaps` stays `false`), because
   [reference-view.md](../core/patch/reference-view.md) stores the view
   with the most detail rather than a mean. Revisit with stage 3's results.
10. **Whether the leftover is one number per reconstruction, or per
    photograph and per viewing-angle bin.** *Decided (2026-12-12):* one
    figure per reconstruction (per channel, with its common and chromatic
    parts). Angle bins are added at stage 2 if the bars measured there need
    them.
11. **The response curve.** *Decided (2026-12-12) for the first version:*
    sRGB's decode, fixed. Open for a second version. Choices: a
    highlight-compression term per camera; PPISP's four-parameter curve per
    camera and channel. Recommended: the one-parameter term measured on the
    datasets of stage 1's validation before a second version.
12. **The vignetting centre and channels.** *Decided (2026-12-12) for the
    first version:* the image centre and one curve per channel, as
    measured. Open for a later version. Choices for the centre: the image
    centre; the camera's principal point. Choices for the channels: one
    curve per channel; one curve for all three. Recommended: one curve is
    the simplification to test, since the one camera with clear falloff
    showed the same curve in all three channels. The covered radius is
    measured from the same centre as the curve, so a change of centre
    changes both.
13. **Whether the sampler applies the record when it renders a tile,** so
    that every consumer of a tile receives the common colour space, or
    whether each reading applies it. Recommended: each reading applies it
    through one shared function through stage 3, so ZNCC readings and the
    stored bitmap are unaffected; revisit at stage 4.
14. **Where stage 2's per-observation readings are stored.** Choices: new
    columns beside the observation readings; or read fresh wherever tiles
    are rendered. Recommended: stored, as question 7 says.
15. **Whether a second comparison is needed for occluders as bright as the
    surface.** Recommended: none until hand labels show the three-plane
    test leaves them under half flagged.
16. **Which clipping rule the calibration uses:** photograph pixels at `0`
    or `255` under a sample's taps (what the glossary's clipped share
    counts), or tile
    values near the limits (as measured). *Decided (2026-12-12):* the
    photograph rule.
17. **The floors of the calibration:** the fewest observations for an image
    to be calibrated, and the radius coverage for a camera's vignetting.
    *Decided (2026-12-12):* each is derived from the held-out leftover and
    not from a fixed count. An image is calibrated where its record's
    standard error is below the held-out leftover: taking the measurement
    determines the calibration, not whether the image had to be adjusted,
    so a well-measured record near the identity is kept. A model stage such
    as a camera's vignetting is kept where it lowers the held-out leftover.
18. **Rig cameras.** Whether the sensors of a rig share exposure per frame,
    which would halve the per-image parameters on `kerry_park`. Not
    measured. *Decided (2026-12-12) for the first version:* per image. Open
    for a later version. Recommended: measure on `kerry_park` whether the
    two sensors' fitted `Δt` agree per frame.

## Non-goals

- Predicting colour parameters for a view that has no photograph. Every
  image here is a photograph, and its record is fitted.
- A model of causes. The draft does not classify a disagreeing texel as an
  occluder, a highlight or a shadow, and stores no such label.
- A colour record in `.matches` files. The earlier draft placed one in the
  cluster-patches block; this proposal stores the model in the `.sfmr` file
  only.
- Changing any ZNCC reading at stage 1, or removing the stored ZNCC columns
  at any stage.
- Solving poses, points or lens parameters together with the colour model.
- Rendering a reconstruction's photographs in corrected colours as an
  output image.
