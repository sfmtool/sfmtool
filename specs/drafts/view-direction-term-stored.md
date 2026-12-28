# Reading the Stored View-Direction Terms, and the Outer Loop

**Status:** Draft. The storage of the terms and their fit are built, and their
specs are
[core/reconstruction/colour-model.md § The view-direction terms](../core/reconstruction/colour-model.md#the-view-direction-terms)
and
[§ The view-direction terms in the fit](../core/reconstruction/colour-model.md#the-view-direction-terms-in-the-fit),
and
[formats/sfmr-file-format.md § The view-direction term](../formats/sfmr-file-format.md#the-view-direction-term).
Calibrate Colour Model fits a term per point together with the image records
and stores it. Of the readers, the colour test of clearing inconsistent
colour is built
([core/reconstruction/clear-inconsistent-colour.md § The view-direction term](../core/reconstruction/clear-inconsistent-colour.md#the-view-direction-term)),
in an option that is on by default. The calibration and the colour test also
take the views to leave out, which the outer loop needs
([core/reconstruction/clear-inconsistent-colour.md § Left-out views](../core/reconstruction/clear-inconsistent-colour.md#left-out-views)).
The masked-plane normal's colour reading, the 3D view and the outer loop are
not built.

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

A patch of a surface does not look equally bright from every side. A
calibration fits, for each point, three numbers that say how the
patch's brightness varies with the viewing direction. Clearing inconsistent
colour can compare each view with what the other views predict from its own
direction, but the fits still contain
the views, such as glare, that the step goes on to flag.

This draft proposes two things the maintainer asked for:

- **A. Reading the stored terms** in the masked-plane normal
  and the 3D view, as the colour test does.
- **B. An outer loop** that calibrates the colour model with the terms,
  finds the views whose brightness depends too much on the direction, and
  solves again without them. In the maintainer's words: "we'll have bias
  towards the glare, but we'll have an outer loop that co-evolves the colour
  calibration we solved for, identifies and removes outliers with excessive
  view-dependence like the glare, and resolves without those."

How each is done below is a proposal, and the choices that most need a decision
are under [Open questions](#open-questions).

## The term of clearing inconsistent colour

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
- **The figures of the reconstruction** (`DirectionTermModel`), which the
  step takes from the calibration: the leftover
  variance `η²` of a view about its point's level and term; the variance `τ²`
  of each coefficient between points, about zero, which sets how far the
  coefficients are drawn toward zero; and `φ = η²/η₀²`, with `η₀²` the
  leftover read with no term.
- **Which points.** Those whose stored status is `fitted` and that still have
  at least `min_views` views (four) with a gain, not all from one
  direction.
- **One fit per view.** View `j` is compared through a fit to the point's
  *other* views, with an error covariance that also holds the largest change
  leaving out one more of them makes.
- **The step stores nothing.**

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
the label. These counts are small. That was before the calibration fitted
the terms, with figures the step read itself.

**The same cases after the calibration fits the terms** (2026-12-24):

| Views compared through | Exact decision | Flagged or not |
|---|---|---|
| No term | 15 | 19 |
| A term solved without the judged view, as built | 15 | 19 |
| The stored coefficients as they are | 15 | 20 |

Between no term and the term as built two labelled cases change, both on
`dino_dog_toy` and both labelled *keep*: one goes from retired to clean and one
from clean to flagged and kept. The cases of `dino_dog_toy` are judged in its
ground truth with 14,300 views added by a search on the geometry alone, where
the views flagged go from 5623 to 4344 of 37,732.

**The coefficients are not centred on zero.** On `dino_dog_toy` the
coefficient along the normal has a median of about −0.25 stops: a patch is
darker seen from the front.

## Part A: reading the stored terms

The entries, what they mean to a reader of the file, what a writer does
to them when a patch, its observations or the records change, and the fit are
in the standing specs named at the top. The `options` of the stored colour
test say whether it was read
with the views compared through their terms. What follows is what
the readers still have to do or decide.

Until they are built, a reader that compares views through the records alone
sees more disagreement at the points with a term than it did before the
calibration fitted them, since the records no longer hold part of the
dependence. The standing spec
[gives the size of it](../core/reconstruction/colour-model.md#the-view-direction-terms-in-the-fit):
with no term the colour test flags 463 views of `seattle_backyard`, where it
flagged 330, and 372 with the terms read.

- **No covariance is stored.** The consumers that need the error of a
  prediction (the colour test and the masked-plane normal) hold the
  photographs of the point's views and can compute it from the stored
  figures. The error they need is that of a fit without the judged view,
  which one stored covariance per point would not give.
- **A kept term can be out of date.** An observation removed as glare did
  bend the kept term, and a patch whose texels changed keeps the term of the
  old ones. That is a reason to fit again, which the loop of
  [Part B](#part-b-the-outer-loop) does before it ends, and not for a third
  status.

### When a centre moves along the surface

A patch whose centre moves along the surface covers another piece of it, and
its term should be dropped, as it is when the patch's size changes. A centre
that moves for another reason (triangulation, bundle adjustment) keeps its
term: the directions change by the move over the camera distance. What
separates the two is not settled. One candidate is a move of more than a
texel in the patch's plane. As built, every move of the centre alone keeps the
term.

A bench commit is a second case. It is compared by its patch frames alone, and
a fit that moved the point may have scaled its patch with the distance, which
looks the same as a resize. As built, such a commit drops the term.

### Who reads it

**1. The colour calibration** is built: it fits the terms and the records as one
system, and it goes on measuring the common leftover `κ_c` with no term divided
out, so a reader that compares a view through its term applies `φ`.

**2. The colour test of clearing inconsistent colour** is built, in an option
that is on by default ([open question 9](#open-questions)): the step reads
which points have a term and the figures, and solves each point's term again
without the view it judges. The file does not say which views the calibration
left out, so the loop gives the step the left-out views, and a run of the step
that is given none judges with all of them.

**3. The masked-plane normal's colour reading.** It compares crops of a view
and of the reference in the common colour space, with an expected error that
holds `κ_c`.

- *Changes:* the view's light is multiplied by `2^(β · (d_ref − d))` before
  the two are compared, and the common leftover's variance by `φ`. The
  visibility bits it writes by the colour test already follow reader 2: they
  are judged as clearing inconsistent colour judges at its default options.
  The crops are compared with no term, and against the bar of that same test,
  so they are held to a bar read from views compared through terms, which is
  higher on three of the four ground truths.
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
- *A separate box*, *View Direction*
  ([gui/patch-rendering.md § View Direction](../gui/patch-rendering.md#view-direction)),
  draws the term at the direction of the viewer's eye, held within the values
  the term takes over the point's views.
  [colour-model-view.md § The 3D view](colour-model-view.md#the-3d-view) says
  how the two combine.

The term is not the per-tile adjustment that
[image-photometric-model.md § The diffuse-surface principle](image-photometric-model.md#the-diffuse-surface-principle)
rules out after the colour model is applied. That adjustment is fitted to the
tile being compared; the term is fitted per point, from the other views. It
does, however, relax that section's second consequence, that view dependence
is measured as disagreement and not tolerated: a smooth first-order part is
now expected, and that section says so.

## Part B: the outer loop

### The passes

The loop's state is one set, the **left-out views**: observations that take no
part in the fits. It starts empty. A pass is:

1. **Calibrate** without the left-out views: the `left_out_views` argument of
   `calibrate_colour_model`, which is built
   ([colour-model.md § Rust API](../core/reconstruction/colour-model.md#rust-api)).
2. **Judge** every view of every judged point, the left-out ones included,
   and make the new left-out set. The colour test takes the same argument and
   judges a left-out view against the views that are not left out
   ([clear-inconsistent-colour.md § Left-out views](../core/reconstruction/clear-inconsistent-colour.md#left-out-views)).

Two choices make a pass a function of the left-out set alone. It starts from
the identity colour model and no terms, not from the last pass's, and the
near-identical pairs that give its bar do not depend on the sets of earlier
passes. As built, the colour test chooses its pairs in each run among all the
judged views, the left-out ones too. They are then the same in every pass that
calibrates the same images, and an image that loses its record with its views
left out takes its views out of the pairs. The loop's own bar can choose its
pairs once, before the first pass. The fit is deterministic, so the same set
always gives the same result. Starting from the last pass's model would take
fewer rounds, but the result would then depend on the sets before it.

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
  them, as the colour test's are. If the pairs were chosen again from what is
  left, each pass would remove the largest values, lower the bar and leave out
  more. The standing spec records that a second run of the step has this effect
  where it reads its own bars.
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
wrong, and B out makes A look wrong; or a point crosses the four-view minimum
and back. What prevents that is a limit on changes of mind: **a view that has
been left out, taken back and left out again stays out.** Each view then
changes state at most three times, so with `n` views at most `3n` passes
change anything, and the loop ends. A plain "once out, always out" rule ends
sooner but keeps the first pass's mistakes, which are the ones expected at
points of four to nine views.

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

The functions the op calls take the left-out set as an argument, one flag per
observation, so "calibrate without these views" is also usable outside the
loop. An op that offered it would need another form: under
[operations.md § Not field types](operations.md#not-field-types), an array
sized by the data is not a param. It is an optional input port, or a value
keyed to the input's observations. The element references that draft lists
are images, cameras and points, so observations would be a fourth.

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

Each is a choice, with what would decide it. A settled one says so and keeps
its number.

1. **How the colour test uses the stored coefficients** for a view that took
   part in their fit: solve again without the view under the stored figures
   (proposed); use them as they are and accept a difference that is too
   small; or store, per observation, whether it took part. Decided by whether
   the first two flag the same views of the labelled cases. The first is
   built. Measured on 2026-12-24, the two decide 30 of the 32 labelled cases
   alike. On `dino_dog_toy`, a view labelled *remove* is retired by the first and
   flagged but kept by the second, and one labelled *keep* is flagged and kept
   by the first and clean by the second, so the labels favour neither. The
   second flags fewer views, as expected of coefficients fitted with the
   judged view: 4080 against 4344 on that file with the added views, and 1518
   against 1640 on the ground truth itself
   ([clear-inconsistent-colour.md](../core/reconstruction/clear-inconsistent-colour.md#the-view-direction-term)
   has the other captures).
2. **Shrink toward zero or toward the capture's mean.** Settled by the
   maintainer (2026-12-23): toward zero, as proposed and as built.
3. **The minimum view count.** Settled by the maintainer (2026-12-25): four,
   as built. It was six before. The figures of the reconstruction are read
   from points of six views or more.
4. **A fifth number,** the second-order coefficient about the normal, which
   helped on `seattle_backyard` only. Stored alone it cannot be turned with
   the frame: turned, it needs all five second-order coefficients. Settled
   (2026-12-23): not fitted and not stored.
5. **Level only, or chroma as well.** Glare is usually whiter than the
   surface, so hue varies with direction too. Three coefficients for each
   chroma plane triple the storage and let the fit follow glare that the test
   finds by its hue. Settled (2026-12-23): level only.
6. **Whether views are removed during the loop, at its end, or not by the
   loop at all,** which would then only calibrate without them and leave
   removal to Clear Inconsistent Colour. Proposed: at the end. Decided by the
   views among those removed that a person would have kept.
7. **Fitted jointly or by turns.** Settled (2026-12-23): jointly. In the
   maintainer's words, "Calibrate colour model should fit these terms jointly
   too": one system holds the records and three more unknowns per point, as
   built.
8. **What the bar is read from:** near-identical pairs (proposed) or all
   views. Decided by the views each leaves out of the labelled cases.
9. **The default of `view_direction_term`.** Settled by the maintainer
   (2026-12-24): on, together with the calibration's fit of the terms, since
   records fitted beside the terms leave the dependence to them. The
   calibration reads the test it stores at the same defaults, so the step
   judges by it. The labels of
   [Measurements so far](#measurements-so-far) agree with the step as often
   with the term on as with it off, so they do not support the default by
   themselves; more labelled views, not chosen for having changed, would
   test it.
10. **What fits the terms outside the loop.** Settled (2026-12-23) with
    question 7: Calibrate Colour Model run alone fits the terms and stores
    them.
