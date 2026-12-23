# The View-Direction Term, Stored and Fitted in a Loop

**Status:** Draft. Nothing here is built. The view-direction term itself is
built, as an option of clearing inconsistent colour that is off by default
and stores nothing.

Amends:
[core/reconstruction/clear-inconsistent-colour.md § The view-direction term](../core/reconstruction/clear-inconsistent-colour.md#the-view-direction-term),
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)
and
[formats/sfmr-file-format.md § 11. Colour model](../formats/sfmr-file-format.md#11-colour-model-version-19).
Related: [operations.md](operations.md), whose terms *op*, *port*, *value* and
*param* are used below, and
[image-photometric-model.md § Stage 3](image-photometric-model.md#stage-3-the-colour-model-and-the-masks-solved-together),
which proposes solving the colour model and the masks by turns.

## Purpose

A patch of a surface does not look equally bright from every side. Clearing
inconsistent colour can fit, for each point, three numbers that say how the
patch's brightness varies with the viewing direction, and compare each view
with what the other views predict from its own direction. The numbers are
fitted inside one run of that step and then lost, and the fit still contains
the views, such as glare, that the step goes on to flag.

This draft proposes two things the maintainer asked for:

- **A. Storing the term** in the reconstruction, so that the colour
  calibration, the masked-plane normal and the 3D view can read it.
- **B. An outer loop** that calibrates the colour model, fits the terms,
  finds the views whose brightness depends too much on the direction, and
  solves again without them. In the maintainer's words: "we'll have bias
  towards the glare, but we'll have an outer loop that co-evolves the colour
  calibration we solved for, identifies and removes outliers with excessive
  view-dependence like the glare, and resolves without those."

How each is done below is a proposal, and the choices that most need a decision
are under [Open questions](#open-questions).

## The term today

For a view with unit direction `d` from the patch centre to its camera, in
the patch's frame (along `u`, along `v` and along the outward normal), the
view's brightness in stops is modelled as `level + β · d`. The three numbers
of `β` are the point's **view-direction coefficients**. They are the
first-order spherical-harmonic coefficients up to a constant factor. What the
code does with them, in
[direction_term.rs](../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/direction_term.rs):

- **The readings.** A view's gain is the median over its texels of `log2` of
  its light over the per-texel median light of its point's views, itself
  among them (`read_gains`). The gain's noise is `k s²/n`, with `s` the
  spread over its `n` texels and `k` one factor for the reconstruction.
- **The figures of the reconstruction** (`DirectionTermModel`): the leftover
  variance `η²` of a view about its point's level and term; the variance `τ²`
  of each coefficient between points, about zero, which sets how far the
  coefficients are drawn toward zero; and `φ = η²/η₀²`, with `η₀²` the
  leftover read with no term.
- **Which points.** At least six views with a gain, not all from one
  direction (`MIN_TERM_VIEWS`, `has_term`). No point has a term where fewer
  than twenty points could have one, where `τ²` is zero or where `η²` is not
  below `η₀²`.
- **One fit per view.** View `j` is compared through a fit to the point's
  *other* views, with an error covariance that also holds the largest change
  leaving out one more of them makes. The fit to all the views
  (`DirectionTermModel::coefficients`) serves only the report's spread and
  count.
- **Nothing is stored,** and the stored colour test is not used: with
  `view_direction_term` on, `ColourTest::from_stored` declines it, since a
  calibration reads its test with no term. The step then needs the photograph
  of every image to read `η²` and `τ²`.

## Measurements so far

Measured on 2026-12-22 and 2026-12-23 on ground truths of the four
`test-data` captures.

**Predicting a held-out view.** The median error of a view's `log2`
brightness, in stops, predicted from its point's other views:

| Points | Level only | Level and three coefficients |
|---|---|---|
| `dino_dog_toy`, 20 or more views | 0.136 | 0.066 |
| `dino_dog_toy`, 6 to 9 views | 0.128 | 0.088 |
| `seattle_backyard`, 10 to 19 views | 0.075 | 0.048 |
| `seoul_bull_sculpture`, 6 to 9 views | 0.069 | 0.046 |
| `kerry_park`, 10 to 19 views | 0.153 | 0.104 |

One coefficient more, the second-order one that depends only on the angle
from the normal, helped on `seattle_backyard` only. Nine coefficients added
little.

**The step with the term off and on.** The common leftover the views are
judged with went from 0.180 to 0.100 stops on `dino_dog_toy`, 0.085 to 0.068
on `seoul_bull_sculpture`, 0.064 to 0.037 on `seattle_backyard` and 0.191 to
0.137 on `kerry_park`. On `dino_dog_toy` the views flagged went from 1841 to
1611 and the views retired from 400 to 348.

**Against 32 cases labelled by hand** over the four captures, the exact
decision agreed with the label in 14 cases with the term off and 16 with it
on, and flagged-or-not in 18 and 21. Five cases changed, four of them towards
the label. These counts are small.

**The coefficients are not centred on zero.** On `dino_dog_toy` the
coefficient along the normal has a median of about −0.25 stops: a patch is
darker seen from the front.

## Part A: the stored term

### What is stored

Two entries per point, one object of figures and one setting, in the
`colour_model/` section. `P` is the point count.

| Entry | Shape, type | Meaning |
|---|---|---|
| `colour_model/point_view_direction_coefficients.{P}.3.float16.zst` | `(P, 3)` `float16` | Per point, its coefficients along `u`, along `v` and along the outward normal, in stops |
| `colour_model/point_view_direction_status.{P}.uint8.zst` | `(P,)` `uint8` | Per point, a code into the legend `point_view_direction_status_names`: `not_fitted` or `fitted` |
| `view_direction_term`, a key of `calibration` in `colour_model/metadata.json.zst` | object or `null` | The figures the terms were fitted under; `null` where no point has a term |
| `view_direction_term`, a key of the `options` of the calibration's stored `colour_test` | boolean | Whether the test was read with the views compared through their terms |

- **`float16` is enough.** A `float16` rounds a coefficient below 0.5 stops
  by at most 0.00012 stops and one below 2 stops by at most 0.0005. The three
  roundings change a predicted brightness by at most 0.0009 stops (`√3` times
  the largest one, since `d` has unit length). The smallest held-out error
  above is 0.046 stops, fifty times that. A reader converts to `f32` or `f64`
  to compute.
- **The status is a column of its own**, as an image's and a camera's are: a
  term fitted at zero and a point with no term are different statements. The
  coefficients of a point that is `not_fitted` are `0`, and a reader refuses
  others.
- **No covariance is stored.** The consumers that need the error of a
  prediction (the colour test and the masked-plane normal) hold the
  photographs of the point's views and can compute it from the figures below.
  The error they need is that of a fit without the judged view, which one
  stored covariance per point would not give.
- **No level is stored.** It is relative to the views that were fitted, and
  every consumer has its own consensus to take it from.

The object holds measured outputs of the fit, in the sense of
[operations.md § Values versus object state](operations.md#values-versus-object-state):
later operations read them, so they are object state as well as values of the
run.

| Key | Meaning |
|---|---|
| `leftover_stops` | `η`: the standard deviation of a view's brightness about its point's level and term, beyond the noise of its reading |
| `leftover_without_term_stops` | `η₀`: the same with no term. `φ` is the square of the ratio of the two and is not stored beside them |
| `coefficient_spread_stops` | `τ`: the standard deviation of a coefficient between points, about zero |
| `gain_noise_factor` | `k`: the variance of a view's gain over `s²/n` |
| `min_views` | The fewest views a point needed |
| `point_count` | The points that had a term when the figures were read |

The two leftovers, `τ` and `k` take the photographs of the whole
reconstruction to read, for the same reason as the stored colour test.
Storing them lets a caller that holds one track's photographs fit that
track's terms.

### What it means, for a reader of the file alone

The format spec has to define the term without reference to sfmtool's code
([TEMPLATE.md](../TEMPLATE.md#file-format-specs-stand-alone)). Proposed text:

> A point's patch is seen from the unit direction `d = (d_u, d_v, d_n)`, from
> the patch centre to the camera centre, along the unit vectors of the
> point's stored half-extents `u` and `v` and along its outward normal
> `normalize(u × v)`. The light of the patch in a calibrated photograph,
> taken into the common colour space, is modelled as
> `2^(b_u d_u + b_v d_v + b_n d_n)` times a light that is the same from every
> direction, equally in the three channels. The coefficients `b` are in
> stops. To compare what two cameras at directions `d_1` and `d_2` see, a
> reader multiplies the light seen from `d_1` by `2^(b · (d_2 − d_1))`. The
> model is a fit to the directions the point was photographed from; it says
> nothing of others, and it names no cause.

The term does not enter `L_common`, the formula that applies the colour model
to a pixel: that formula depends on the photograph and the term on the point.

### Why it is in the colour model

The coefficients are fitted to brightness read through the image records, and
part of them can move between the records and the coefficients without
changing any comparison
([The part the data do not determine](#the-part-the-data-do-not-determine)).
So a set of coefficients belongs to the records it was fitted with: dropping
the colour model drops the terms, and a joint calibration replaces them. The
file's `colour_model_xxh128` covers both.

In memory the choice is different. `StoredColourModel` is held by the image
set and holds one entry per image and per camera, and every operation on
points carries it as it is. A per-point column there would fall out of step
with the points. Proposed: the coefficients and the status are held with the
other per-point columns, such as `normal_confidence`, so that a removal, a
subset or a reordering of points carries them by its row map; the figures are
held in the calibration record; and the writer puts both in the section.

### When the patch or its observations change

**A turn of the frame does not invalidate the term, if the coefficients are
turned with it.** `β · d` is linear in `d`, so it is the dot product of two
vectors, whatever frame both are written in. With `R` the matrix whose
columns are the unit `u`, the unit `v` and the normal, the same function of
direction in a new frame `R′` has the coefficients `β′ = R′ᵀ R β`. The turn is
exact, needs no photograph, and agrees with the fit, whose shrinkage is the
same for the three axes. Coefficients left as they were under a turned frame
are wrong.

A reader cannot detect that mistake from the columns, so the file format
states a duty of the writer, and the in-memory reconstruction does it in one
place: the function that replaces a point's patch frame. The format spec's
present rule, that a writer that moves points or adds or removes tracks keeps
the colour model's section as it is
([§ Keeping the model true](../formats/sfmr-file-format.md#keeping-the-model-true)),
would no longer hold for the terms. Proposed rules:

| Change | The term |
|---|---|
| The normal or the in-plane axes turn, the centre and size stay | Turned with the frame |
| A rotation, translation or scale of the whole scene | Kept: the directions and the frame turn together |
| The patch's size changes, or its centre moves along the surface | Dropped: the patch covers another piece of surface |
| The centre moves for another reason (triangulation, bundle adjustment) | Kept. The directions change by the move over the camera distance |
| A patch surface is measured, or its texels change | Kept, until the next fit reads the new texels |
| An observation is added or removed | Kept: the term describes the patch, not the views |
| The point becomes a point at infinity or loses its frame | Dropped |
| Two points are merged, or a point is new | `not_fitted` |

What separates "for another reason" from "along the surface" is not settled.
One candidate is a move of more than a texel in the patch's plane.

An observation removed as glare did bend the kept term. That is a reason to
fit again, which the loop of [Part B](#part-b-the-outer-loop) does before it
ends, and not for a third status.

**Points that have no term.** All views of a point at infinity share one
direction, and a point without a patch frame has no axes to write the
coefficients in, so both are `not_fitted`. So is a point held or ranged by a
constraint, which the step does not judge, and a point with fewer than the
minimum of usable views.

**Images that change.** Removing an image, or calibrating one that was not
calibrated, changes no other record and keeps the terms. When no calibrated
image is left, the calibration record is dropped, as today, and the terms
with it.

### The format version

[format-versions.md](../formats/format-versions.md#when-a-formats-version-changes)
counts a new required entry, a new optional entry and a new metadata key as
changes of version. It allows a version that no release has written to change
in place, where no file under `test-data/` holds what the change affects.

- The current version is 21. The last release, 0.4.1, writes version 16. The
  `colour_model/` section starts at version 19, so no release has written
  it, and no file under `test-data/` holds one.
- Built before the next release, this change may therefore be made in
  version 21, with no conversion. Every version 21 file a development build
  wrote before the change would then be refused, calibrated or not, since
  each holds the section and none has the new entries, and `sfm ws upgrade`
  would not convert it. Version 19, which no release has written either,
  became version 20 partly for that reason
  ([§ Version 19 → Version 20](../formats/sfmr-file-format.md#version-19--version-20)),
  so a new version is open before the release too.
- Built after a release that writes version 21 or later, it is a new version,
  with a reader conversion (every point `not_fitted`, the object `null`),
  `sfm ws upgrade` support, tests and a "Version N → N+1" section.

Which case applies depends on when it is built, and is checked then. In both,
the entries are required in every file, as the rest of the section is, so
that a reconstruction with no terms has one spelling and one hash.

### Who reads it

**1. The colour calibration.** Today it fits a view's gain as a level of the
point, the record of the image and the camera's curves, so a patch that is
darker from the front is explained by the records as far as they can.

- *Changes:* the light of a view at direction `d` is divided by `2^(β · d)`
  before its gain is read, for every view of a point that has a term. The
  records are then fitted to what the direction does not explain.
- *Reads:* the coefficients, the status, and the poses and frames that give
  the directions.
- *Must not assume* that every point has a term. The other points still
  carry the dependence, and they pull the records toward it. Nor that the
  terms are independent of the records they were fitted with.
- *The leftover:* `κ_c`, the held-out leftover common to the channels, holds
  what the term explains, and the colour test multiplies its variance by `φ`
  for that reason. A `κ_c` measured with the terms divided out no longer
  holds it, and `φ` would then count it twice. Proposed: the calibration goes
  on measuring `κ_c` with no term divided out, so that its definition stays,
  and `φ` is applied where a term is used. A held-out measurement with terms
  would also have to use, for each view, a term fitted without that view.

**2. The colour test of clearing inconsistent colour.**

- *Changes:* the step reads `η`, `η₀`, `τ` and `k` instead of deriving them
  from every photograph. The stored colour test is read by the calibration
  with the terms on, its settings record that, and the step judges by it.
- *Must not assume* that the stored coefficients leave out the view being
  judged. They were fitted with it, unless the loop left it out, so a glare
  view compared through them is partly compared with itself, and its
  difference comes out too small. The effect is largest at the points with
  few views.
- *Proposed:* for a view that took part in the fit, the step solves that
  point's term again without the view, under the stored figures. This costs
  little beside the rendering of the view's tile. For a view the
  fit left out, the stored coefficients are already a prediction without it,
  up to their `float16` rounding. The file does not say which views took
  part, so in practice the step solves again for every view, and what it
  gains from the file is the figures. Reading the stored coefficients
  directly would need either a stored column per observation or acceptance of
  the smaller difference ([open question 1](#open-questions)).

**3. The masked-plane normal's colour reading.** It compares crops of a view
and of the reference in the common colour space, with an expected error that
holds `κ_c`.

- *Changes:* the view's light is multiplied by `2^(β · (d_ref − d))` before
  the two are compared, and the common leftover's variance by `φ`. The
  visibility bits it writes by the colour test follow reader 2.
- *Must not assume* that the coefficients are in the frame it is trying. The
  fit turns the plane every round, while the stored coefficients are in the
  stored frame. It has to hold `R β`, the same vector in world axes, fixed
  through the fit, and write `R′ᵀ R β` with the frame it ends on.
- *Must not assume* that the term is evidence about the normal. The
  coefficients say how brightness varies, and a large one along an axis does
  not say the plane is tilted. Whether the change makes the fit better is not
  measured; the reading is off by default.

**4. The 3D view's Colour Correction.** A stored bitmap is the render of one
photograph, so it has the brightness of the patch from that camera's
direction, and neighbouring patches with different reference photographs
differ by their terms.

- *Changes, proposed:* a patch with a term is multiplied by
  `2^(β · (d̄ − d_ref))`, with `d̄` the mean direction of the point's
  calibrated views, which is inside the directions the fit saw and needs no
  photograph.
- *Must not assume* that the term holds for the direction of the viewer's own
  camera, which can be far from every photograph's, nor that neighbouring
  patches have one: a patch with a term beside one without can differ more
  than before. Whether the result looks better is for a person to judge from
  renders, before the box changes.

The term is not the per-tile adjustment that
[image-photometric-model.md § The diffuse-surface principle](image-photometric-model.md#the-diffuse-surface-principle)
rules out after the colour model is applied. That adjustment is fitted to the
tile being compared; the term is fitted per point, from the other views. It
does, however, relax that section's second consequence, that view dependence
is measured as disagreement and not tolerated: a smooth first-order part is
now expected. If the term becomes the default, that section has to say so.

### The part the data do not determine

Take one vector `b`, in the patches' frames, away from every point's
coefficients, and add to each image's exposure offset what `b · d` amounts to
in that image. Where all patches in an image are seen from about the same
direction in their own frames, as on one flat wall far from the camera, every
view is predicted as before. The records and the terms cannot be told apart
there. In a scene with many orientations in each image, most of that freedom
goes.

So what decides the split is the prior. Drawing the coefficients toward zero
puts the shared part in the records; drawing them toward the capture's own
mean puts it in the terms and leaves the size of that mean undetermined by
these images. The exposure times in EXIF, where present, are a check that
uses neither.

## Part B: the outer loop

### The passes

The loop's state is one set, the **left-out views**: observations that take no
part in the fits. It starts empty. A pass is:

1. **Calibrate.** Fit the colour model from the views that are not left out.
2. **Fit the terms.** Read each view's gain, the figures `η`, `τ` and `k`,
   and each point's coefficients, from the views that are not left out. The
   per-texel median the gains are read against is taken over those views too.
3. **Calibrate and fit again** with the terms divided out, as reader 1
   does. How many times these two alternate inside a pass, or whether they
   are one joint fit, is [open](#open-questions).
4. **Judge** every view of every judged point, the left-out ones included,
   and make the new left-out set.

Two choices make a pass a function of the left-out set alone. It starts from
the identity colour model and no terms, not from the last pass's, and the
near-identical pairs that give its bar are chosen once, before the first
pass. Both fits are deterministic, so the same set always gives the same
result. Starting from the last pass's model would take fewer rounds, but the
result would then depend on the sets before it.

### Excessive view dependence

The judgement is per view and uses quantities the term's code already
computes (`left_out_errors`, `Fits::predict` and
`Fits::change_without_one_view`). For view `j`, with the
level and `β` fitted to the point's other views that are not left out:

```
e_j = x_j − (level + β · d_j)                             stops
V_j = η² + k s_j²/n_j + (variance of the prediction)      stops²
z_j = e_j² / V_j
```

`e_j` is the view's difference in level from its point's consensus, less the
difference the term predicts between its direction and theirs. The variance
of the prediction includes, as the step's comparison does, the largest change
that leaving out one more view makes. **A view has excessive view dependence
where `z_j` is over the bar**, in either direction: brighter or darker.

So what is excessive is not a large coefficient. A patch that is a stop
brighter from one side, smoothly, over many views, is predicted, and none of
its views is over the bar. A highlight that a first-order function of the
direction cannot follow leaves its views far from the prediction.

- **The bar** is read from the capture, as the step's bar is. Proposed: the
  `view_quantile` quantile (0.99) of the same ratio over near-identical
  pairs, each pair's first view compared with the second alone, and over all
  views where there are fewer than `min_null_pairs` pairs. Near-identical
  views share their highlights and also share whatever smooth variation the
  first-order term misses, so this bar may be too strict for views that are
  far apart. The alternative is a quantile over all views, which always
  leaves out about that share of them. To be measured.
- **The pairs stay the same in every pass**, with left-out views still among
  them. If the pairs were chosen again from what is left, each pass would
  remove the largest values, lower the bar and leave out more. The standing
  spec records that a second run of the step has this effect where it reads
  its own bars.
- **Points without a term** are judged against the level alone (`β = 0`, `η₀`
  in place of `η`) where they have at least three views. With two, nothing
  says which one differs, and the loop leaves both in.
- **Local differences.** `x_j` is a median over the tile, so glare or an
  occluder on less than half of a tile hardly moves it. The step's texel rule
  finds those. Proposed: a view that rule would retire (over its flagged-share
  limit) is left out as well, which also catches an occluder that differs in
  hue and not in brightness. Whether the loop needs this is open.

### What carries between passes

The left-out set, how often each view has changed state, and the choice of
pairs made before the first pass. The colour model and the terms do not
carry; the last pass's are the result.

**Proposed: views are left out of the fits only, and the reconstruction's
observations change once, when the loop has ended.** A view removed in the
first pass, when glare still bends the terms, could not be judged again by the
better terms of the second. Removing at the end also gives one edit, one
version in the viewer and one list of what was removed.

When the loop ends, the left-out views have their observations removed as
clearing inconsistent colour removes a retired view: a point left with fewer
than two observations is dropped, and a point whose reference view went gets
another. The colour model, the terms, the figures and the colour test stored
are those of the last pass. Whether a view the loop left out but the texel
rule would keep should be removed at all, or only be ignored by the
calibration, is [open question 6](#open-questions).

### Stopping, and why it ends

The loop stops when a pass makes the same left-out set as the one it was
given. No tolerance is needed: another pass would repeat it exactly.

It could otherwise alternate between two sets. View A out makes view B look
wrong, and B out makes A look wrong; or a point crosses the six-view minimum
and back. What prevents that is a limit on changes of mind: **a view that has
been left out, taken back and left out again stays out.** Each view then
changes state at most three times, so with `n` views at most `3n` passes
change anything, and the loop ends. A plain "once out, always out" rule ends
sooner but keeps the first pass's mistakes, which are the ones expected at
points of six to nine views.

`3n` is a proof that it ends and not a useful limit, so there is also a bound
on passes, `max_passes`. Its default has to come from the passes the four
captures and an uncleaned solve need. A run that reaches it reports that the
set had not settled and how many views changed in the last pass, as the
calibration reports `converged`. It is not an error.

The views removed at the end are those the last pass's fits left out, also on
a run that reached the bound, so the stored model is fitted without exactly
the views that are removed.

### As an operation

[operations.md](operations.md#pipelines) gives a pipeline as a fixed list of
steps, with no repetition, so the loop cannot be written as a pipeline there.
A fixed number of rounds of Calibrate Colour Model and Clear Inconsistent
Colour can, and is the comparison to make first; it removes observations each
round, and so cannot take a view back.

Proposed: the loop is an op of its own that calls the existing functions, as
Refine All Normals calls a normal step for each point.

- **Port:** one reconstruction in, and one out that `Replaces` it. It needs
  every photograph the calibration needs.
- **Params:** `calibration`, the settings of Calibrate Colour Model;
  `colour_test`, the settings of Clear Inconsistent Colour, with
  `view_direction_term` on; and `max_passes`. Both groups are the existing
  `*Options` structs, so no setting is stated twice.
- **Values:** per pass, the views left out, taken back and kept out, the bar,
  the two leftovers, `τ`, and the calibration's held-out leftovers; for the
  run, whether it settled; per observation of the input, whether it was left
  out at the end, its `z` and its direction (brighter or darker).
- **Source of its figures:** all are read in the run, none taken from the
  input's stored test, and its values say so.

What the existing functions lack: `calibrate_colour_model_at_views` and the
colour test each take every observation of the reconstruction, so both need
an argument that names the observations to leave out. Under
[operations.md § Not field types](operations.md#not-field-types), an array
sized by the data is not a param. It is an optional input port, or a value
keyed to the input's observations. The element references that draft lists
are images, cameras and points, so observations would be a fourth. With that
argument, "calibrate without these views" is also usable outside the loop.

The op's name is open. A setting of Calibrate Colour Model is the other
choice, but that op would then remove observations under one setting only.

### What is expected to change

These are claims to be measured, not results. The
[Limits](../core/reconstruction/clear-inconsistent-colour.md#limits) of the
standing spec give the one-pass figures, on synthetic points with outliers of
0.5 stops.

| One-pass limit | Claim under the loop |
|---|---|
| One view that differs moves the prediction of another by more than its expected error in 12% of the other views at six views, 9% at seven, 1% at fourteen | Falls at the points where the view is left out. That view is flagged in 37% of the points of six views and 85% of those of ten, by the texel rule and in one pass, so at six views most points may see no change unless the calibration's improvement or the view-level bar finds more |
| With two views that differ, the other views are flagged more often with the term than without: 3.4% against 2.3% at six views, 1.8% against 1.6% at nine | Falls where the first pass finds one of the two and the second pass then finds the other. Does not fall where the two agree and their point has few others: the fit can follow them, and leave out the views that are right |
| A view has a part in its own prediction, through the per-texel median its point's gains are read against: 0.05 expected errors at the median, 2.3 at worst | Goes to zero for a left-out view, since the median is taken without it. Unchanged for a view in the fits. A view that hides itself this way in every pass is never found |

A claim about the calibration follows from the maintainer's description: with
the glare views out of its fit, the records and the held-out leftover are
closer to those of the same capture cleaned by hand. And one limit is not
expected to change: a photograph most of whose views are under one highlight
takes it into its record, its views then agree, and no pass has a reason to
leave them out.

**How to measure.** On the synthetic points of the standing spec, the table's
figures per pass. On `test-data`, all four captures: the views left out per
pass, the passes needed, and the 32 labelled cases again. On a solve not
cleaned by hand, or a ground truth with its removed glare views put back: the
share of those views found, and what a person says of the views left out that
are not among them. A lower leftover alone is no evidence, since leaving
views out lowers it whichever views they are; the leftover has to be compared
on one fixed set of views.

## Open questions

Each is a choice, with what would decide it.

1. **How the colour test uses the stored coefficients** for a view that took
   part in their fit: solve again without the view under the stored figures
   (proposed); use them as they are and accept a difference that is too
   small; or store, per observation, whether it took part. Decided by whether
   the first two flag the same views of the labelled cases.
2. **Shrink toward zero or toward the capture's mean.** Zero, as today, or a
   mean read from the reconstruction, given the −0.25 stops above. Only the
   normal axis has a mean with a meaning, because the in-plane axes point
   another way on every patch. Decided by the held-out error at points of six
   to nine views, where shrinkage matters most, and by which records agree
   better with EXIF exposure.
3. **The minimum view count,** six today. A lower one gives more points a
   term, mostly shrunk to near zero; a higher one leaves fewer terms that a
   single outlier can bend. Decided by held-out error and false flags per
   view count.
4. **A fifth number,** the second-order coefficient about the normal, which
   helped on `seattle_backyard` only. Stored alone it cannot be turned with
   the frame: turned, it needs all five second-order coefficients. Proposed:
   not stored. Decided by its held-out gain on more captures.
5. **Level only, or chroma as well.** Glare is usually whiter than the
   surface, so hue varies with direction too. Three coefficients for each
   chroma plane triple the storage and let the fit follow glare that the test
   finds by its hue. Proposed: level only. Decided by the held-out gain in
   chroma and by the flags lost.
6. **Whether views are removed during the loop, at its end, or not by the
   loop at all,** which would then only calibrate without them and leave
   removal to Clear Inconsistent Colour. Proposed: at the end. Decided by the
   views among those removed that a person would have kept.
7. **Fitted jointly or by turns.** The calibration and the terms alternate
   inside a pass (proposed, since both exist), or one system holds the
   records and three more unknowns per point. Alternating can be slow where
   the two can stand in for each other. Decided by the rounds it needs on
   `test-data` and how far its records end from the joint fit's.
8. **What the bar is read from:** near-identical pairs (proposed) or all
   views. Decided by the views each leaves out of the labelled cases.
9. **The default of `view_direction_term`,** off today. Decided by more
   labelled views, not chosen for having changed, and by looking at the glare
   views that are no longer flagged. The calibration's stored test and the
   step have to change their defaults together, or the step declines the
   stored test on every run.
10. **What fits the terms outside the loop.** This draft says that a joint
    calibration replaces them, and not whether Calibrate Colour Model run
    alone fits new terms and stores them, or leaves every point `not_fitted`
    until the loop runs. Decided with question 7, by what one calibration
    without the loop costs and gains from fitting them.
