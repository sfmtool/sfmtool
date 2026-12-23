# Grown Plane Normal Measurements

These are the measurements behind the grown-plane normal, a step that
estimates which way the small square patch at a reconstructed 3D point faces by
fitting one plane directly to the photographs; they justify that step's design
and default settings. The step is the bench step `grown_plane_normal`: it grows
a window from the point outward in each of a few picked views and combines the
views' planes; its design is in [grown-plane-normal.md](grown-plane-normal.md).
The measurements bear on these design choices and defaults: growing every view
from the shift its keypoint implies, with no search; judging an estimate by its
distance from the combined plane scaled by precision; combining the planes of a
selection of views rather than fitting the views together; the near-to-far
ladder; the weak-turn rule; the optimiser's Sobel gradient, its damping tries
and its relative stop; the early stop, the second growth on the second rung and
the shift-only fit; the information read through the Sobel gradient with the σ
target of 2.75°; reading each view through its own slid patch; writing no
keypoint; the arithmetic of the fits; the optimiser's tilt cap that grows;
the working grid laid again at each stage's plane; σ read in the plane's
own angular frame; and the three-way ladder.

A name in lower case, such as `weak_turn_deg`, is that of a setting the step had
when the measurement was made. The step now has one setting, `resolution`, and
keeps every other value as a constant
([grown-plane-normal.md](grown-plane-normal.md#constants)).

## How the step is scored

Except where a section says otherwise, the step was run on every finite point of
three ground truths, 1609 points in all: `dino_dog_toy` (the candidate ground
truth `dino_dog_toy_ground_truth_candidate_v006.sfmr`, 961 points), `kerry_park`
(382) and `seoul_bull_sculpture` (266), each started from the mean viewing
direction and fitted once, in an optimised build on a 32-core machine. The error
of a point is the angle between the step's normal and the file's stored normal.
The stored normals are themselves estimates, and some were set to fit the
point's position rather than the surface: most of the dino file's were set with
a step that fitted the patch in 3×3 square pieces, each placed along its
sightings' rays, and took the plane through the pieces' centres, and the dino
file is a candidate, not an approved ground truth. "Judged right" counts the
points, 62 or 63 depending on the round, whose normals the maintainer judged by
eye on the photographs, scored against the normal judged right; 49 of them are
points on which the judged run's own grown normal was right, so a form that
moves many points loses more of them than it gains whether or not it is better,
and the shares within 5° are read over every point. "Moved" counts the points
more than 1° better or worse than the form compared against. Where several forms
ran at once on the machine, only the ratios of their times within that run hold.

Each measurement compared the step as it then stood with one change. Later
changes moved the absolute numbers, so a figure in one section is compared only
with the other figures of that section; the decision each section records still
holds in the code.

## Growing from the keypoint-implied shift (2026-10-16 and 2026-10-17)

**Question.** Does starting stage 1 from the shift the view's keypoint implies,
rather than from a search for the first window's shift, keep the first window
from picking a wrong peak?

**On one point.** In a Python prototype, not in the repository, on dino point
810: image 27's centre 7×7 window at the stored normal picked a shift of
(6.5, 3.0) at ZNCC 0.958, with a second peak at (3.0, 6.5) also at 0.958, where
the whole grid's best shift is (−0.5, −0.5); a 13×13 window scores 0.51 at the
wrong shift and 0.91 at the right one. Image 45's centre window picked
(−6.5, −6.5) at 0.967 against the right (1.0, 0.5). The keypoint-implied shifts
were (−0.44, −0.41) and (0.82, 0.65). On dino point 933, seen by three views
within 10° of the reference, the search found no shift reaching 0.7 in any view
and in every view picked a wrong peak scoring about 0.6, at (−5.0, 11.0),
(−10.0, 10.5) and (−7.0, −1.5) px against keypoint-implied shifts of
(1.74, −1.39), (1.77, −0.99) and (0.18, −1.35) px, each within 0.7 px of the
true one; no view joined. Started from the implied shifts, point 810 joined 17
of 17 views on their first try.

**On sixteen points.** The maintainer's sixteen hand-picked points (dino 0, 1,
528, 672, 810 and 933; Seoul bull 120, 50, 236 and 32; Kerry Park 85, 200, 228,
342, 91 and 242), through the binding, the step growing first from the implied
shift and searching after a refusal against the step always searching: the
median error fell from 2.63° to 2.02°, and the step beat the plane through
2×2 fitted pieces of the patch (§
[Combining the planes](#combining-the-planes-and-the-selection-2026-10-17)) on
13 points where it had on 12. On dino 933 all three views joined where
none had; on dino 528 a fourth view joined and the error fell from 5.36° to
1.49°.

**Decision.** Every growth starts from the keypoint-implied shift, and stage 1
is centred on the anchor, where that shift does not depend on the plane. The
search that followed a refused growth was later removed
(§ [Trusting the keypoints](#trusting-the-keypoints-2026-10-23)).

## The agreement rule (2026-10-16)

**Question.** Does judging a view by its agreement with the shared plane, scaled
by the plane's precision, join the views fixed convergence bars left out without
letting in wrong ones?

**Setup.** The prototype, on four hand-picked points started from the mean
viewing direction: dino 810 (17 views, 7° to 104° from the reference, start
22.8° off), Kerry Park 91 (three fisheye views at 3°, 26° and 104°, start
32.4°), dino 933 (three views at 3°, 8° and 10°, start 8.5°) and Seoul bull 236
(two views at 2° and 4°, start 80.1°).

| Rule | dino 810 | Kerry Park 91 | dino 933 | bull 236 |
|---|---|---|---|---|
| Convergence bars (whole-grid ZNCC ≥ 0.7, window ZNCC never 0.1 under its best) | 0.61°, 12 of 17 joined | 1.39°, 2 of 3 | 8.53°, 0 of 3 | 16.8°, 2 of 2 |
| A fixed loss of at most 0.03 when held to the shared plane, floor 0.5 | 0.47°, 17 of 17 | 1.12°, 3 of 3 | 1.36°, 3 of 3 | 16.8°, 2 of 2 |
| Mahalanobis distance at most 3, τ = 0.01 | 0.54°, 16 of 17, σ 0.38° | 1.12°, σ 1.43° | 1.36°, σ 7.1° | 16.8°, σ 390° |

The convergence bars left out views that ended near the stored normal and, on
dino 933, let no view join. Under the fixed loss, image 27 of dino 810 ended 26°
from the shared plane yet cost exactly 0.030 when held to it, so it passed, and
pulled the shared plane from 0.89° to 2.89° before later views brought it back;
the Mahalanobis rule refused it at 3.2σ.

**A gate on σ.** A 2° gate on σ left dino 933 and bull 236 at their starts, 8.5°
and 80.1° from the stored normal, where the planes it rejected were 1.36° and
16.8°; on bull 236 the first view alone had reached 5.6°. The maintainer chose
to turn to any plane a view joined and report its σ.

**Decision.** The agreement test is the Mahalanobis distance with
`max_agreement_distance` 3, `zncc_tolerance` 0.01 and `min_held_zncc` 0.5, the
values set here, and low precision is reported rather than gated.

## Combining the planes, and the selection (2026-10-17)

**Question.** Over every ground-truth point, how does the step compare with and
without a fit of the shared tilt over every joined view after each join, and
which way of combining the views' planes without it does best for its cost?

**Setup.** Six forms of the step, each at its defaults: the joint fit, and five
ways of combining the views' planes by their information without one, in
sequence or independently, with and without the wide pairs, and with a selection
of views by predicted information (`selected_pairs`). For comparison, two other
estimators were run from the same fitted track. *2×2 pieces* cut the patch into
2×2 square pieces, fitted each one along its sightings' rays and took the plane
through their centres. *Nine cells* registered the nine cells of the patch in
every view by a shift search within 2 grid px on one render per view, took the
plane through the triangulated cells, turned the patch and repeated, and kept a
turn only when the loop converged. All 18 runs shared one machine, so only the
ratios of the times hold.

| Form | Median | Mean | < 2° | < 5° | < 10° | Beats 2×2 | Confident | Total time |
|---|---|---|---|---|---|---|---|---|
| start | 31.8° | 33.1° | 2% | 5% | 9% | – | – | – |
| 2×2 pieces | 24.7° | 27.0° | 6% | 13% | 22% | – | – | 353 s |
| nine cells | 30.9° | 31.3° | 7% | 12% | 16% | – | – | 93 s |
| joint fit | 2.77° | 11.6° | 41% | 61% | 74% | 79% | 60% | 4470 s |
| the four other combinations | 2.70° to 2.75° | 10.9° to 11.1° | 41% to 43% | 62% to 63% | 74% to 75% | 81% to 82% | 59% to 64% | 1140 s to 1806 s |
| `selected_pairs` | 2.74° | 11.2° | 42% | 62% | 74% | 81% | 62% | 745 s |

Paired against the joint fit, the median of each combination's error less the
joint fit's is −0.01° to −0.03°. On the sixteen hand-picked points,
`selected_pairs` grew 70 of the 114 candidate views and fitted the shift alone
of the other 44.

**Decision.** Without the joint fit the step is no worse, and the five
combinations lie within 0.05° of each other in median and 0.3° in mean.
`selected_pairs` takes about a sixth of the joint fit's time and two thirds of
the fastest other combination's, so the maintainer chose it, and the other
forms were removed.

## The weak-turn rule (2026-10-18)

**Question.** Where the step's normal and the starting or stored normal
disagree, which does a person judging the photographs find right, and does a
rule on the step's own readings pick the right one more often than turning
every time?

**Setup.** The maintainer was shown 70 points across four review rounds, each
with the grown normal beside the start or the stored normal, and decided 62 of
them. The quantities scored are the turn from the start and its ratio to σ (a),
the weakest-direction σ with no pair halved.

| Points | Grown normal right |
|---|---|
| All 62 decided | 49 |
| Turn under 65° | 30 of 32 |
| Turn of 65° or more | 19 of 30 |
| Turn of 65° or more, ratio under 3 | 4 of 13 |
| Turn of 65° or more, ratio of 3 or more | 15 of 17 |

**Rules tried.** A rule on the ratio alone never beat turning every time, at
any bar tried. Keeping the start when the turn is at least a bound and the ratio
under a bar, for bounds of 60°, 65° and 70° and bars from 2 to 3.5, beat turning
every time in every combination; at 70° and 3 it is right on 56 of 62, against
49: it fixes 8 wrong turns and loses 1 good one. The thresholds were chosen on
the points they are scored on, so 56 of 62 is optimistic for points not yet
judged; that every combination near 70° and 3 beats turning every time is the
stronger evidence. Enlarging small patches to 12 px before the step made it
worse (right on 12 of the 27 points it changed, against 19).

**On every ground-truth point.** With the rule at 70° and 3, the step keeps the
start on 8 of 266 Seoul bull points, 12 of 382 Kerry Park points and 1 of 961
dino points, and every other point ends where it ended without the rule.

**Decision.** `weak_turn_deg` 70 and `min_turn_sigma_ratio` 3, on σ (a).

## Fewer renders per fit (2026-10-18)

**Question.** The Levenberg–Marquardt fits make about 94% of the step's renders.
Can they make fewer without changing what the step finds?

**Changes.** Reusing the render that scores a kept step as the residual the next
iteration linearises at (bit for bit the same result on every point); at most
three damped tries an iteration, where it tried eight (more than half of all
fits end on an iteration whose tries all fail, which cost 11.5 renders on
average); and a stop once a kept step gains under 1% of the fit's first kept
step's gain.

| Form | Judged right | Bull median, < 5° | Kerry Park median, < 5° | Dino median, < 5° | Moved better / worse | Time alone |
|---|---|---|---|---|---|---|
| before | 55 of 63 | 19.04°, 16.2% | 6.87°, 40.8% | 1.46°, 85.1% | – | 460 s |
| residual reused, three tries | 55 of 63 | 19.06°, 16.2% | 6.88°, 40.8% | 1.45°, 85.1% | 24 / 18 | 387 s |
| and the 1% stop | 55 of 63 | 18.85°, 15.8% | 6.94°, 41.1% | 1.46°, 85.1% | 56 / 51 | 356 s |

The fits made 69.1 renders each before and 52.7 with the reuse and three tries;
the step's renders fell from 5.11 million to 3.92 million. Two tries gave the
same medians within 0.02°; a `min_improvement` of 10⁻⁵ or a 0.1% stop each lost
a judged point.

**Decision.** The reuse, three tries (`DAMPING_TRIES`) and the 1% stop
(`MIN_RELATIVE_GAIN`), together 23% less time than before.

## The near-to-far ladder (2026-10-18)

**Question.** The selection picked the widest view first and grew every pick
from the starting plane, and on slow points the wide picks failed one after
another (dino 100 refused 17 picks before 6 narrower views passed). Does picking
near to far, growing each later pick from the plane the narrower views reached,
keep the bar with fewer refused picks and less time?

**The angle evidence.** Over 9029 picks of the sweep above, every one grown from
the starting plane, by its angle from the reference:

| Angle from the reference | Passes the floor | Own-plane error, median | σ, median |
|---|---|---|---|
| 0–10° | 97–98% | 9–30° | 13–40° |
| 10–15° | 94% | 5.2° (dino 2.3°) | 6.7° |
| 15–20° | 88% | 3.6° | 3.9° |
| 20–60° | 74–82% | 2–3.6° | 1.6–3.2° |
| 60°+ | 65% | 1.3° | 1.2° |

A wide view fails mainly when the start is far off: with a start within 15° of
the stored normal, views at 20° to 60° pass 92% to 98% of the time, and with a
start 30° or more off, 61% to 76%.

**Forms.**

| Form | Judged right | Bull median, < 5° | Kerry Park median, < 5° | Dino median, < 5° | Moved better / worse | Time alone |
|---|---|---|---|---|---|---|
| widest first, from the start | 55 of 63 | 18.85°, 15.8% | 6.94°, 41.1% | 1.46°, 85.1% | – | 335 s |
| ladder, first rung 12°, ratio 1.6 | 54 of 63 | 18.73°, 16.5% | 6.64°, 42.7% | 1.38°, 85.7% | 98 / 85 | 321 s |
| ladder, first rung 15°, ratio 1.6 | 55 of 63 | 18.73°, 16.2% | 6.60°, 42.9% | 1.37°, 86.5% | 102 / 79 | 324 s |
| ladder, 12°, ratio 1.4 | 54 of 63 | 18.73°, 16.2% | 6.64°, 42.7% | 1.43°, 86.0% | 101 / 91 | – |
| ladder, 12°, ratio 2.0 | 54 of 63 | 18.75°, 16.2% | 6.49°, 44.5% | 1.38°, 86.3% | 98 / 78 | – |

The old selection refused 17.7% of 8473 picks; the ladder at 15° refused 11.1%
of 8249, and capped the worst points' picks at 17 or 18 rather than 29. At 12°
the ladder loses dino 10, whose first pick at 13.7° it grows from the plane of
an 11.8° view; at 15° that view is picked first from the starting plane, as
before.

**Decision.** The ladder at `first_rung_deg` 15 and `rung_ratio` 1.6. The ratio
changes little between 1.4 and 2.0.

## The Sobel gradient for the steps (2026-10-18)

**Question.** The fits' Jacobian was a forward difference, one render per
parameter per iteration. Can it be read from the render the residual is frozen
at, with no render of its own, and keep what the step finds?

**Forms.** The analytic Jacobian with the bilinear read's own derivative as the
image gradient is accurate (each column within 0.1% to 1.7% of a central
difference of renders on synthetic planes) and takes 26% less time, but it moved
127 points better and 138 worse, about twice as many as any of five small
changes of the forward difference (its steps 0.8 and 1.2 times as long, its tilt
step 1.5 times, the damping 10% higher and lower), and it lost two judged
points. The shift columns cause the difference: the bilinear read's slope jumps
at every pixel centre. The forms below read a gradient continuous across pixel
edges, with the analytic tilt columns in every one: a bilinear read of the
level's central-difference, Sobel or Scharr gradient images, a central
difference of the bilinear read over ±h px (the smoothed slope), or the value
read from a blurred level with its exact slope (the blurred render). In every
form the information is still read through the bilinear slope, because a
smoother gradient lowers the information and makes the selection pick more
views at the same σ target;
§ [Sobel information and the σ target](#sobel-information-and-the-σ-target-2026-10-21)
takes that up.

| Form | Judged right | Bull median, < 5° | Kerry Park median, < 5° | Dino median, < 5° | Moved better / worse |
|---|---|---|---|---|---|
| forward difference, before | 55 of 63 | 18.73°, 16.2% | 6.58°, 43.5% | 1.55°, 86.1% | – |
| the five changes of the forward difference | 55 of 63 in each | 18.42° to 18.66°, 16.2% to 16.9% | 6.44° to 6.63°, 42.4% to 44.0% | 1.54° to 1.57°, 85.5% to 86.1% | 42 to 78 / 35 to 81 |
| bilinear slope | 53 of 63 | 18.11°, 15.4% | 6.53°, 41.6% | 1.55°, 84.9% | 127 / 138 |
| **Sobel for steps, bilinear slope for information** | **52 of 63** | **18.77°, 16.5%** | **6.15°, 43.7%** | **1.54°, 86.0%** | **220 / 222** |
| central differences or Scharr for steps | 50, 51 of 63 | 17.40° to 18.71°, 15.8% to 16.2% | 6.33° to 6.39°, 42.1% to 42.7% | 1.55°, 85.7% to 86.4% | 216 to 223 / 188 to 221 |
| smoothed slope over ±0.25 px | 54 of 63 | 18.76°, 16.2% | 6.26°, 43.2% | 1.55°, 85.4% | 168 / 161 |
| blurred render | 44, 47 of 63 | 17.95° to 18.87°, 15.8% to 16.2% | 6.59° to 7.71°, 39.3% to 42.1% | 1.51° to 1.55°, 85.7% to 85.8% | 245 to 312 / 243 to 328 |

Under the Sobel gradient, changes of the optimiser's settings (the damping at
10⁻⁴, 10⁻² and 10% higher, two and five tries, the relative stop at 0.5% and 2%,
`min_improvement` at 10⁻⁵, step caps of 0.05 in the tilt and 1 px in the shift)
move a few to a few tens of points, except the tilt cap of 0.05, and none is
better than the defaults on every measure.

**Judged blind.** The Sobel form and the forward difference end more than 5°
apart on 246 points; 30 of them, 10 from each dataset, not judged before, were
shown to the maintainer blind, each point's two results labelled A and B at
random. The Sobel form was right on 8, the forward difference on 6, both fine on
14, the stored normal on 1, and 1 could not be told.

**Time.** Timed as a matched pair, each run alone in the order before, Sobel,
before, Sobel: 369 s and 360 s before, 226 s and 228 s with the Sobel form, 37%
less.

**Decision.** The fits step with the Sobel gradient. It keeps every share within
5° inside the range of the five changes of the forward difference, lowers Kerry
Park's median from 6.58° to 6.15°, is stable under small changes of the
optimiser's settings, is at least as good on the points judged blind, and takes
37% less time. Its 52 of 63 judged points, three fewer, come from a judged set
that counts against any form that moves many points.

## Cheaper growths (2026-10-20 and 2026-10-21)

**Question.** Three parts of the step cost time without adding to the plane:
growths that end refused (21% to 29% of the step's time), a second growth from
the starting plane after a pick is refused from the combined plane, and the
shift-only fits of the views not picked (27% of the time on the dino). Can each
be made cheaper while the judged points and the shares within 1°, 2° and 5°
stay where they are?

**Stopping a growth early.** The step made 7107 growths, 1562 of them refused
under the floor. Among the 5545 that passed, the lowest 0.5% of scores at the
four fitted windows are 0.22, 0.31, 0.39 and 0.42; the first fitted window is
too often low on a growth that passes. A rule that stops a growth at the first
window stage, from a given stage on, under a fixed score would have cut this
many growths that passed, and stopped this many refused ones:

| From the stage, score under | 0.10 | 0.20 | 0.25 | 0.30 |
|---|---|---|---|---|
| first fitted window | 15 / 127 | 38 / 374 | 52 / 531 | 72 / 683 |
| second fitted window | 4 / 102 | 14 / 342 | 24 / 496 | 37 / 638 |
| third fitted window | 1 / 82 | 6 / 291 | 9 / 443 | 19 / 572 |

**The second growth.** A later pick refused from the combined plane was grown
again from the starting plane 463 times, and 27% of those growths passed,
about equally on every rung. Dropped on every rung, it saves about 8% of the
time, but on Kerry Park point 308 the first pick joins with a plane 75.7° off
the truth, the next two picks are refused from it, and the patch turns to 83.5°
where it ended at 23.5°; point 52 goes from 5.3° to 70.4°. Kept on the second
rung only, those two points end at 31.3° and 5.3°, for about one percentage
point of the time saved.

**The shift-only fit.** The fit over the whole grid, up to 20 iterations, took
4.2 s on 150 dino points. A fit over one window to the optimiser's usual stop,
then a few iterations over the whole grid, keeps the score: with the second
fitted stage's window and two whole-grid iterations it took 2.5 s, and the
keypoints it would have written lay a median of 0.07 px and a 95th percentile of
0.91 px from those before on the dino. The first fitted stage's window, at 1.9
s, ended 20% to 30% of the views more than 0.01 under the full fit's score.

**Forms.** Against the step before, in one batch:

| Form | Judged right | Bull median, < 5° | Kerry Park median, < 5° | Dino median, < 5° | Moved better / worse | Time |
|---|---|---|---|---|---|---|
| before | 52 of 63 | 18.77°, 16.5% | 6.15°, 43.7% | 1.54°, 86.0% | – | – |
| stop early at 0.25 from the second fitted window | 52 of 63 | 18.77°, 16.5% | 6.15°, 43.7% | 1.54°, 86.0% | 2 / 1 | −5% |
| **the early stop, the second growth on the second rung only, the cheaper shift-only fit** | **52 of 63** | **18.77°, 16.5%** | **6.20°, 43.5%** | **1.55°, 86.0%** | **11 / 11** | **−19%** |
| the same with no second growth | 52 of 63 | 18.77°, 16.5% | 6.26°, 43.5% | 1.54°, 86.0% | 15 / 14 | −20% |

**Decision.** The early stop at 0.25 under `min_held_zncc` from the second
fitted window (`EARLY_REFUSAL_MARGIN`, `EARLY_REFUSAL_FROM_STAGE`), the second
growth on the second rung only (`STARTING_PLANE_RETRY_RUNGS`), and the
shift-only fit over the second fitted window and two whole-grid iterations
(`SHIFT_ONLY_WINDOW`, `SHIFT_ONLY_GRID_ITERATIONS`).

## Sobel information and the σ target (2026-10-21)

**Question.** The fits stepped with the Sobel gradient, but the information that
gives σ, the robust mean's weights and the selection's stop was read through the
bilinear read's own slope, which adds information from detail a pixel or two
across that the fits cannot use. Does that make σ too small, and what does
reading the information through the Sobel gradient change, with the σ target
set again?

**Calibration.** If σ were calibrated, the angle between the step's normal and a
correct normal, over the weakest-direction σ, would have a median of about 1.18,
39% of points within σ and 86% within 2σ (the figures for a two-dimensional
error with σ along both directions; with σ along the weakest direction only they
are a bound). It is read on the dino's 949 points with a finite σ, whose stored
normals are mostly right, and on the 28 points whose stored normal the
maintainer judged right by eye. Each cell is the median ratio, then the shares
within σ and 2σ:

| Information, target σ | Dino | Judged reliable, 28 points |
|---|---|---|
| a calibrated σ | 1.18, 39%, 86% | 1.18, 39%, 86% |
| bilinear slope, 1.5° (before) | 1.42, 34%, 66% | 2.08, 39%, 50% |
| Sobel, 1.5° | 0.96, 53%, 82% | 0.92, 54%, 79% |
| Sobel, 2.25° | 0.85, 59%, 85% | 0.85, 57%, 79% |
| Sobel, 2.75° | 0.78, 63%, 87% | 0.92, 54%, 75% |
| Sobel, 3.0° | 0.74, 65%, 88% | 0.92, 54%, 75% |

**Forms.** Each with `low_confidence_sigma_deg` at 4/3 of the target, against
the step before in the same batch:

| Form | Judged right | Bull median, < 5° | Kerry Park median, < 5° | Dino median, < 5° | Moved better / worse | Time | Dino picks per point |
|---|---|---|---|---|---|---|---|
| bilinear information, 1.5° (before) | 52 of 63 | 18.77°, 16.5% | 6.20°, 43.5% | 1.55°, 86.0% | – | – | 3.53 |
| Sobel, 1.5° | 52 of 63 | 18.50°, 16.5% | 6.42°, 42.4% | 1.44°, 86.4% | 162 / 122 | +18% | 5.06 |
| Sobel, 2.25° | 52 of 63 | 18.50°, 16.5% | 6.39°, 42.4% | 1.52°, 86.3% | 134 / 118 | +4% | 4.01 |
| **Sobel, 2.75°** | **52 of 63** | **18.50°, 16.5%** | **6.38°, 42.9%** | **1.56°, 86.1%** | **124 / 112** | **−2%** | **3.48** |
| Sobel, 3.0° | 52 of 63 | 18.54°, 16.2% | 6.35°, 42.9% | 1.60°, 85.6% | 123 / 122 | −3% | 3.30 |

A turn ratio of 1.75 in place of 3, at 2.25°, changed almost nothing.

**Decision.** The information is read through the Sobel gradient, with
`target_sigma_deg` 2.75° and `low_confidence_sigma_deg` 3.67°. σ is no longer too
small in the middle of the errors, and the selection picks about as many views
as before at about the same time. `min_turn_sigma_ratio` stays 3.

## Trusting the keypoints (2026-10-23)

**Question.** A growth refused at the keypoint-implied shift was followed by an
exhaustive search for the first window's shift, within ±3 px of that shift and
widened to ±12 px about it when that found nothing; a view the combination left
out was grown once more from the search, and a shift-only fit under the floor
searched too. Does the step lose anything by trusting the keypoints and making
no search at all?

| Form | Judged right | Bull median, < 5° | Kerry Park median, < 5° | Dino median, < 5° | Moved better / worse | Step time |
|---|---|---|---|---|---|---|
| with the search | 52 of 63 | 18.50°, 16.5% | 6.38°, 42.9% | 1.56°, 86.1% | – | 146.3 s |
| **no search** | **52 of 63** | **18.07°, 16.5%** | **6.41°, 42.4%** | **1.56°, 85.5%** | **16 / 19** | **132.4 s** |

Of the 23 points that moved by more than 5°, 12 ended closer to the stored
normal and 11 further. On seven points (bull 61, 81, 172 and 182, Kerry Park
57, 360 and 375) a view joined from a searched first window and pulled the
result away from the stored normal; without it they end 10.4° to 62.5° closer.
Seven points whose keypoints were off by more than the growth recovers now join
no view and keep their starting normal (Kerry Park 229, 242 and 246, dino 483,
485, 500 and 575). A review by eye of the read-back localizer's far peaks found
the far match was usually on repeating texture: on 10 of the 11 items decided,
the near match was right.

**Decision.** No search, and no setting to bring it back; fitting a view's
keypoint is a separate step the caller runs before this one where its keypoints
may be off.

## Each view read through its own slid patch (2026-10-24)

**Question.** Every view was read through the one plane through the reference's
slid centre, with the keypoint's gap from the anchor's projection as the view's
starting image shift. The bench's tiles are cut through the patch slid along its
plane onto each keypoint's ray. Does reading each view through its own slid
patch, as its tile is cut, give better normals?

**Tiles first.** Cutting every view's tile from the patch's projection moved by
the keypoint's gap, a 2D shift, was tried against tiles cut through the slid
patch. A blind review of the 20 Kerry Park points whose grown normal moved by
more than 1° preferred the slid-patch tiles on 6 points and the shifted ones on
2, both fine on 9; of the 6 points whose two normals were more than 10° apart,
the slid-patch tiles won 5. Tiles stay cut through the slid patch.

**The step.** Measured on every point of the three ground truths, started from
the mean viewing direction with no fit, against the step reading every view
through the reference's plane: with keypoints left at 25 px median gaps by
rotating every camera about its centre, the grown normal is more than 1° better
on 134, 198 and 122 points and worse on 97, 143 and 112 (Seoul bull, Kerry Park,
dino), the median error falling from 21.4° to 19.0°, 21.3° to 19.0° and 1.99°
to 1.94°; with the same gaps made by sliding every point within its stored plane
it is better on 78, 121 and 35 and worse on 73, 163 and 56. On the refined
ground truths it is better on 22, 43 and 19 points and worse on 13, 41 and 17.

**Decision.** Each view reads the patch slid onto its own keypoint, and its
keypoint-implied shift is zero up to rounding.

## Writing no keypoint (2026-10-27)

**Question.** A turn wrote the keypoint of each view that joined the plane, and
of each shift-only view whose score reached `min_held_zncc`, at the anchor's
projection plus the shift the fit solved for. Are those shifts better keypoints
than the ones the step was given?

**Setup.** The 85-image `dino_dog_toy` ground-truth candidate, 1,095 points with
22,892 observations, in SfM Explorer over MCP: Refine All Normals (the step on
every point), then Refit All Points (the localizer) on its result. Each keypoint
set was then re-triangulated and bundle adjusted with the distortion and each
image's focal length and principal point released.

**What the step wrote.** The normals turned by a median 0.15°, and the step
wrote 22,357 keypoints, moving them a median 0.10 px, 3,704 of them by more than
0.25 px and up to 3.8 px, on points it turned 0.0° as well. With the centres
fixed, the observations whose reprojection error is over 2 px rose from 59 to
101, and the stored ZNCC scores below 0.7 from 104 to 190. The refit moved the
1,240 keypoints the step had moved by more than 0.5 px straight back, a median
direction cosine of −1.00 between the two moves, ending a median 0.07 px from
where they started.

| Keypoints, after a bundle adjustment | Observation error, p99 | Observations over 2 px | Median error where the two sets differ by 1 to 9 px |
|---|---|---|---|
| the refit's | 1.51 px | 91 | 0.59 px |
| the grown plane's | 1.58 px | 107 | 0.82 px |

**Decision.** The shifts are good enough to measure the tilt, and worse
keypoints than the localizer's; written into the track they make the normal step
and the refit undo each other. The step writes no keypoint: it turns the patch
about its centre, keeping every keypoint, and reports the shifts.

## Faster arithmetic in the fits (2026-11-03)

**Question.** A profile of `sfm embed-patches` on the `seoul_bull_sculpture`
test workspace at the tests' resolution of 12, on one thread, put 93% of the
run in the normal step, spread over the Levenberg–Marquardt fits' renders and
Jacobians. Can that arithmetic be made cheaper without changing what the step
finds?

**Changes.** The fits form `JᵀJ` and `Jᵀr` with nalgebra's `tr_mul`, which does
not copy the transpose of `J` first (about 25 µs to 3.5 µs a call); it sums in
another order, so its results can differ in the last bits. The Sobel gradient of
every channel is read in one pass, finding the 4×4 pixels' edge-clamped
positions once, with the same arithmetic per channel. A block's derivative is
written straight into the Jacobian's columns, with its buffers reused across
channels and the same order of arithmetic.

**Method.** This measurement differs from § [How the step is scored](#how-the-step-is-scored)
in three ways: the dino ground truth is the checked-in
`dino_dog_toy_ground_truth_v01.sfmr` (1243 points seen in two or more images),
not the candidate; the points judged by eye are not scored, so there is no
judged column; and each run used one thread (`RAYON_NUM_THREADS=1`), with at
most two runs at once. Every finite point seen in two or more images was
started from the mean viewing direction and fitted, then the step ran at its
defaults. "Step time" is the sum
of the step's own time over the points, the two forms run side by side.

| Form | Bull median, < 5° | Kerry Park median, < 5° | Dino median, < 5° | Moved better / worse | Step time, bull | Step time, dino |
|---|---|---|---|---|---|---|
| before | 16.65°, 18.4% | 6.47°, 43.5% | 0.75°, 94.0% | – | 7.7 s | 179.7 s |
| **the three changes** | **16.65°, 18.4%** | **6.47°, 43.5%** | **0.75°, 94.0%** | **0 / 0** | **6.9 s** | **163.0 s** |

Every point's error is the same as before to within 10⁻¹⁰ degrees. On Kerry
Park the step took 9% less time, not timed side by side with the form before.
The `embed-patches` run took 26.9 s before and 24.3 s with the changes, the
best of four runs each, since the machine's speed drifted between runs.

**Decision.** All three changes: about 10% less time in the step, and the same
normals.

## A tilt cap that grows (2026-11-03)

**Question.** Each Levenberg–Marquardt step was scaled back so that no tilt
entry moved more than 0.1. On `sfm embed-patches` of the Seoul bull workspace
(780 points, two rounds), the cap shortened 70% to 79% of the kept steps, almost
all on the tilt; the Gauss–Newton tilt step it shortened had a median of 8 to 9
times the cap; 10% to 14% of the fits ran to `max_iterations`, most still
stepping at the cap, and those fits made 33% to 39% of all iterations. The cap
rescues every step, so the damping stays low. Does a cap that grows while it
binds make fewer iterations and renders without moving the normals?

**Changes.** In a fit whose tilt is free, a kept step that the tilt cap
shortened doubles the cap, up to 0.8 (`MAX_GROWN_TILT_STEP`), or up to 0.4 in the
alternative tried; every fit starts at 0.1. The shift-only fit is unchanged.

**Method.** As in § [How the step is scored](#how-the-step-is-scored), with
these differences: the dino is the approved ground truth
`dino_dog_toy_ground_truth_v01.sfmr`, 1243 points, every finite point seen in
two or more images (Kerry Park 382, Seoul bull 266); no judged-points column;
an optimised build on this machine with one thread (`RAYON_NUM_THREADS=1`).
Every run ran alone, one process at a time, twice per form and dataset, in the
order 0.1, 0.8, 0.4 and then 0.4, 0.8, 0.1. The time is the step's own,
summed over the points, the better of the two runs; the two runs of a form
differed by at most 0.4 s on the dino and 8% on the Seoul bull. The renders and
iterations, counted over the run, were the same in both runs, and so were the
normals. "At the limit" counts the fits that ran all 20 iterations. "Moved"
counts the points more than 1° better or worse than the cap of 0.1, then those
more than 5° better or worse.

| Dataset, form | Median, mean | < 1°, < 2°, < 5° | Moved better / worse | Renders | Iterations | At the limit | Time |
|---|---|---|---|---|---|---|---|
| Seoul bull, 0.1 (before) | 16.65°, 22.23° | 1.5%, 3.4%, 18.4% | – | 50,992 | 33,276 | 458 | 5.17 s |
| **Seoul bull, up to 0.8** | **16.44°, 22.19°** | **1.9%, 3.4%, 18.4%** | **21 / 29, 7 / 9** | **42,506 (−17%)** | **24,318 (−27%)** | **125** | **4.61 s (−11%)** |
| Seoul bull, up to 0.4 | 16.75°, 22.69° | 1.9%, 3.8%, 18.4% | 20 / 31, 7 / 10 | 43,665 (−14%) | 25,503 (−23%) | 167 | 4.63 s (−10%) |
| Kerry Park, 0.1 (before) | 6.47°, 15.23° | 9.4%, 18.3%, 43.5% | – | 104,763 | 62,864 | 763 | 14.70 s |
| **Kerry Park, up to 0.8** | **6.40°, 15.23°** | **9.2%, 18.6%, 43.5%** | **48 / 45, 12 / 15** | **90,357 (−14%)** | **47,534 (−24%)** | **243** | **12.96 s (−12%)** |
| Kerry Park, up to 0.4 | 6.40°, 15.22° | 9.2%, 18.3%, 43.7% | 47 / 46, 13 / 15 | 92,237 (−12%) | 49,602 (−21%) | 328 | 13.12 s (−11%) |
| dino, 0.1 (before) | 0.75°, 2.24° | 61.5%, 80.9%, 94.0% | – | 463,419 | 292,113 | 3,200 | 108.67 s |
| **dino, up to 0.8** | **0.74°, 2.21°** | **61.0%, 80.5%, 94.0%** | **14 / 13, 2 / 4** | **451,199 (−2.6%)** | **278,890 (−4.5%)** | **2,925** | **107.35 s (−1.2%)** |
| dino, up to 0.4 | 0.75°, 2.21° | 61.1%, 80.6%, 94.0% | 14 / 12, 2 / 4 | 451,879 (−2.5%) | 279,534 (−4.3%) | 2,936 | 107.06 s (−1.5%) |

The points that moved most under the cap of 0.8 moved both towards and away
from the stored normal: Seoul bull 194 went from 47.8° to 0.1° and 109 from
57.7° to 22.3°, while 273 went from 11.0° to 71.5° and 191 from 25.2° to 50.6°;
Kerry Park 248 went from 69.8° to 0.8° and 276 from 55.0° to 5.4°, while 31 went
from 2.5° to 58.1° and 308 from 28.7° to 83.4°; dino 483 went from 60.2° to
5.4°, while 992 went from 0.4° to 28.3°. Summed over the points that moved more
than 5°, the error changed by −24° on the Seoul bull, +5° on Kerry Park and −12°
on the dino. The dino's starts lie about as far from the stored normals as the
others', a median of 32° against 34° and 35°, yet the growing cap saved it
little; why was not measured.

**Decision.** The tilt cap grows, doubling up to 0.8 (`MAX_GROWN_TILT_STEP`).
Every share within 5° and every mean is unchanged or better, the medians are
lower, the shares within 1° and 2° move by at most half a percentage point,
about as many points move better as worse on Kerry Park and the dino, while
on the Seoul bull more move worse (29) than better (21) though their summed
error falls, and it makes 4.5% to 27% fewer
iterations and 2.6% to 17% fewer renders and takes 1.2% to 12% less time. A cap
of 0.4 makes more renders and iterations than 0.8 on every dataset and raises
the Seoul bull's median and mean.

## A working grid turned with the plane (2026-11-10)

**Question.** The step laid its working grid once, on the starting square, and
read every later plane by sliding each sample along its fixed reference ray.
After a large turn the part of the plane a whole-grid score reads is the
starting square sheared onto the plane, about `1/cos θ` of a patch side along
the turn, not the square the patch has once it is turned there, and a second
run, which lays its grid on the turned square, reads other pixels. Does laying
the grid again at every fitted stage, with a cap on each stage's turn and
whole-grid rounds whose cap halves on a reversal, let repeated passes settle,
and at what cost?

**The problem.** On `seoul_bull_sculpture_ground_truth_v02` point 255, whose
patch side is 0.87 m and whose three views are within 4.1° of each other at
15.5 m, straddling a canopy edge in front of tree trunks, the step on the one
grid turned 69.6° with σ 36.6°, just under the weak-turn rule's 70°. At that
turn the grid's 24 rows still cover the same 22 px of the reference
photograph vertically but span about 2.4 m along the turned plane, where the
0.87 m square turned there has a footprint of 21 × 8 px. Six passes turned
69.6°, 15.6°, 3.9°, 4.4°, 3.5° and 8.9°. Points still turning more than 5° on
the fourth pass numbered 56 on seoul_bull v02, 49 on kerry_park v02 and 10 on
dino_dog_toy v01.

**The prototype.** The design was chosen on a prototype written in numpy on the
bindings. It reproduces the step's projections to 10⁻⁶ px and its ZNCC to
4·10⁻⁷, but it fits with Nelder–Mead rather than Levenberg–Marquardt, scores
plain ZNCC over the views' mean rather than the robust cell score per view, and
fits the views jointly rather than growing them one at a time and combining
their planes. On point 255 it ran 17 starts, the stored normal and 20° and 40°
off it at 8 azimuths each, then 5 repeated passes from the stored normal. The
spread is the largest angle between any two of the 17 answers.

| Variant | Spread, all 17 starts | Spread, stored and 20° off (9) | Turns, passes 2–5 |
|---------|----------------------:|-------------------------------:|-------------------|
| Staged, grid kept on the starting square, tilt free | 117.5° | 106.6° | 52.2°, 90.0°, 90.0°, 66.2° |
| Staged, laid again per stage, tilt free | 134.8° | 124.8° | 9.9°, 50.1°, 53.3°, 110.3° |
| Staged, kept, small windows' tilt held | 49.6° | 34.9° | 4.4°, 3.2°, 4.3°, 7.6° |
| Staged, laid again per stage, small windows' tilt held | 83.3° | 81.7° | 1.9°, 6.3°, 3.8°, 1.3° |
| Staged, kept, 12° cap | 46.3° | 33.5° | 4.4°, 3.2°, 4.2°, 7.5° |
| Staged, laid again per stage, 12° cap (fixed, at most 12 rounds) | 13.8° | 12.5° | 1.1°, 3.6°, 2.9°, 3.9° |
| A cost on the turn instead of a cap (12° costs 0.01 / 0.04 of score) | 66.5° / 77.2° | 41.4° / 41.6° | 36.3°, 2.6°, 0.1°, 0.1° / 10.2°, 9.5°, 8.1°, 9.5° |

With the fixed 12° cap every start used all 12 whole-grid rounds: 12° a round to
arrive, then 2° to 12° a round with no net drift, because the template laid
again moves the optimum of a flat score. The cost on the turn walked about 3°
(0.01) or 0.9° (0.04) a round in one direction and stopped wherever the round
limit fell. The small windows carry almost no information about the tilt: on
point 255 the 11×11 window's ZNCC varies only from 0.719 to 0.735 over every
tilt up to 36°, so a small window whose tilt is free wanders, to 71° to 84° in
the prototype and 35° in the step itself. The cap bounds that wandering without
holding the tilt, which the "tilt held" rows show is worse once the grid is laid
again. Clipping the support to the turned square's own pixels in the
reference, scored by plain ZNCC, peaked at the 80° edge of the search, in
directions that depended on the view, so the turned square keeps `W` samples,
interpolated where its footprint is under `W` px.

The prototype with the cap that halves on a reversal, against the step on one
grid, on the same 17 starts and 5 passes; the category is the point's under the
step on one grid (ok: stable; A1, A2, C: the categories of the ground-truth
sweep's unstable points). Its two kerry_park 228 starts at 91° from the
reference's line of sight score −1 in the prototype and cannot move; the step's
`tilt_patch` never makes such a start.

| Point | Category | Spread, step on one grid | Spread, prototype | Prototype's turns, passes 2–5 | Prototype's answer from the stored normal |
|---|---|---:|---:|---|---:|
| seoul_bull v02 74 | ok | 6.1° | 0.2° | ≤ 0.1° | 0.9° |
| kerry_park v02 81 | ok | 3.0° | 2.3° (0.2° from the stored and 20° starts) | 0.0° | 3.3° |
| kerry_park v02 228 | ok | 1.5° | 38.1° (the other 15 within 0.1°) | 0.0° | 4.0° |
| dino v01 919 | ok | 11.0° | 0.1° | ≤ 0.1° | 2.9° |
| dino v01 942 | ok | 10.5° | 0.1° | ≤ 0.1° | 3.1° |
| seoul_bull v02 255 | A2 | 114.9° | 1.2° | 0.2°, 1.6°, 1.4°, 0.4° | 72.0° |
| seoul_bull v02 205 | C | 53.9° | 2.2° | 2.4°, 2.0°, 1.5°, 1.6° | 34.6° |
| kerry_park v02 39 | A2 | 114.7° | 1.4° | 0.6°, 0.7°, 0.4°, 0.1° | 66.8° |
| kerry_park v02 302 | A1 | 88.4° | 0.3° | 0.1°, 0.0°, 0.0°, 0.1° | 47.5° |
| dino v01 25 | A2 | 96.2° | 106.3° (42.5° from the stored and 20° starts) | 24.8°, 10.3°, 0.5°, 39.8° | 22.5° |

dino 25 stays unstable, with a best score of 0.916. The maintainer judged a
shift of about 4° on a point stable before acceptable.

**The step.** Built as the specification describes, with the defaults
`stage_turn_cap_deg` 12, `min_stage_turn_cap_deg` 0.5 and `max_grid_rounds`
16. On point 255, five passes from the stored normal turned 62.4°, 4.4°, 0.3°,
0.1° and 0.1°; with `turned_support` off they turned 69.6°, 15.6°, 3.9°, 4.4°
and 3.5°, the step before the change. The binding test of that point holds the
second and third passes under 5°.

**The step with the turned support off is the step before it.** Every finite
point seen in two or more images of the three ground truths (274 on
seoul_bull v02, 387 on kerry_park v02, 1243 on dino_dog_toy v01), put on the
bench from its stored normal and run once with `turned_support = false` in a
release build of the change, gave the same turned track and the same report,
the new fields aside, bit for bit, as a release build of the step before the
change.

**Cost.** The step's own time per point, on one thread
(`RAYON_NUM_THREADS=1`) in release builds on this machine, on the same 60
random points of each ground truth (seeded, every finite point seen in two or
more images), each started from its stored normal on the bench with photographs
decoded once beforehand. Each form ran alone, three passes over the points, and
the time is the best pass's.

| Ground truth | Before the change | Turned support off | Turned support on (default) |
|---|---:|---:|---:|
| seoul_bull v02 | 17.1 ms | 18.3 ms | 26.5 ms (+55%) |
| kerry_park v02 | 24.0 ms | 24.1 ms | 30.2 ms (+26%) |
| dino_dog_toy v01 | 52.6 ms | 53.1 ms | 60.6 ms (+15%) |

Laying the grid per stage alone had been estimated at 6% to 9% of the step;
the rest is the whole-grid rounds after the first, each a whole-grid fit, and
the template render each fitted stage and final reading adds. Why the share is
largest on the Seoul bull was not measured. The turned support off costs what
the step before it did, within the run-to-run spread.

**Decision.** The turned support is the default. The cap, the floor and the
round limit are first values; the quality of the new default across many
points is evaluated separately.

## σ in the plane's own frame (2026-11-11)

**Question.** σ was read from the information about the starting chart's tilt
as if a unit of tilt were a radian. At a plane turned `θ` from the start a unit
along the turn is `cos² θ` radians and across it `cos θ`, so σ was overstated
along a large turn, 4 times at 60° and 8.5 times at 70°. σ is the cheapest
candidate for telling a determined normal, one the step reaches from any start,
from an undetermined one, and the overstatement is largest on exactly the
points that turn far from the mean viewing direction solving starts from. What
does reading σ in the angular frame of the plane it is at change, and does it
separate the two kinds better?

**The change.** Every σ in degrees is read from the information expressed in
that plane's angular frame, `Jᵀ · I⁰ · J` with `J` the chart Jacobian at the
plane (§ [The plane's precision](grown-plane-normal.md#the-planes-precision)).
Nothing else changed: the plane each estimate and the combination reach, the
agreement distance and the selection's prediction are as they were, so a point
moves only where the selection's stop at `target_sigma_deg`, the weak-turn rule
or the low-confidence verdict reads a different σ.

**The ground truths.** `refine_normals` at the defaults on every finite point
of the five ground truths, from the stored normals, before and after the change
in release builds; σ (a) from the same step run on the bench for each point
from its stored normal. "Moved" is the angle between the normal written before
and after.

| Ground truth | Points | Moved > 1° | Moved > 5° | Outcomes changed | Low confidence | Median σ (a) | 90th percentile σ (a) |
|---|---:|---:|---:|---|---:|---:|---:|
| dino_dog_toy v01 | 1243 | 1 | 0 | none | 45 → 45 | 1.66° → 1.66° | 2.42° → 2.41° |
| kerry_park v01 | 382 | 2 | 1 | 1 weak turn → turned | 186 → 184 | 3.26° → 3.03° | 27.6° → 19.6° |
| kerry_park v02 | 387 | 1 | 0 | none | 197 → 194 | 3.56° → 3.31° | 36.9° → 20.8° |
| seoul_bull v01 | 266 | 0 | 0 | none | 172 → 164 | 9.14° → 7.21° | 63.5° → 34.5° |
| seoul_bull v02 | 274 | 3 | 3 | 2 weak turns → turned | 164 → 166 | 8.67° → 6.88° | 69.3° → 51.8° |

No point joined no view where it had joined one, or the other way. The low
confidence counts are of turned points, so a weak turn now made can add one.

**Separation from the mean viewing direction.** Every point of the sweep that
labelled the ground truths' points (`ok`: stable; `A1`: unstable but
determined; `A2`: undetermined), run once from the mean viewing direction of
its views at the defaults: 1391 `ok`, 172 `A1` and 516 `A2` points. The
separation, the probability that a random `A2` point's σ (a) exceeds a random
`ok` or `A1` point's, went from 0.961 to 0.962. The shares flagged by a bar on
σ (a):

| Bar | `ok` flagged | `A1` flagged | `A2` caught |
|---|---:|---:|---:|
| σ > 5°, before | 5.7% | 45.9% | 89.0% |
| σ > 5°, after | 2.8% | 33.1% | 84.5% |
| σ > 8°, before | 2.2% | 30.2% | 81.4% |
| σ > 8°, after | 0.9% | 19.8% | 71.3% |
| σ > 3.25°, after (5.7% of `ok`) | 5.8% | 46.5% | 90.9% |
| σ > 5.28°, after (2.2% of `ok`) | 2.2% | 30.8% | 82.4% |

σ (a) after the change is a median 0.80 of σ before (10th percentile 0.37), and
13 weak turns were made. At the same share of `ok` points flagged the bar
catches one or two more `A2` points in a hundred and flags about half a point
more of the `A1` ones: the fix moves the trade-off along nearly the same curve,
as did a trial, before this change, of the approximate correction
`σ·cos²(turn)`. Eleven `ok` points that the bar at 8° flagged before, σ (a)
before → after, degrees, with the turn from the mean viewing direction, which
the change did not move:

| Point | Turn | σ (a) |
|---|---:|---|
| dino v01 678 | 50.1° | 14.9 → 7.1 |
| dino v01 1001 | 25.2° | 70.9 → 62.1 |
| kerry_park v01 274 | 31.3° | 12.8 → 9.9 |
| kerry_park v02 319 | 10.4° | 11.5 → 11.1 |
| kerry_park v02 271 | 31.8° | 12.8 → 9.8 |
| seoul_bull v02 160 | 13.7° | 21.5 → 20.5 |
| seoul_bull v02 96 | 37.3° | 24.3 → 17.3 |
| seoul_bull v02 18 | 23.6° | 9.5 → 8.5 |
| seoul_bull v02 241 | 34.3° | 14.5 → 10.7 |
| seoul_bull v02 159 | 15.2° | 11.1 → 10.3 |
| seoul_bull v02 14 | 38.0° | 17.0 → 11.1 |

Only dino 678 falls under 8°; the others stay over it, most turned too little
for the chart to matter.

**Cost.** The change reads one 2×2 Jacobian and one 2×2 product per σ, a
handful per point against thousands of renders. `refine_normals`'s wall time
on the 32 threads did not rise: 7.1, 1.6, 1.5, 0.7 and 0.8 s before, part of
it beside a compile, and 5.3, 1.4, 1.2, 0.7 and 0.8 s after.

**Decision.** σ is read in the plane's own frame: it is the angular quantity
it is reported as, and it no longer depends on the normal the step starts
from. The thresholds that read it were set on the chart's σ; setting them
again is an open question
([grown-plane-normal-open-questions.md](../../drafts/grown-plane-normal-open-questions.md)).

## The three-way ladder (2026-11-25)

**What was tried.** At each rung of the selection the pick is grown jointly
with a partner from the same rung, one plane for the two views with a shift
for each, each view compared with the reference only
(§ "The three-way ladder" of the spec). Before the change every pick was
grown alone. The arm adopted compares each view with the reference only,
keeps the wide pairs, counts a joint growth as two views towards
`max_selected_views` and grows jointly on every rung.

**The study.** On a sample of 200 ground-truth points of `seoul_bull`,
`kerry_park`, `dino_dog_toy` and `seattle_backyard`, each run from five
starting normals (the mean viewing direction, two cone starts and two
perturbed starts):

| Arm | points with two or more answers | one answer where the two-view ladder gave several / the reverse |
|-----|---|---|
| two-view ladder | 59 | — |
| three-way ladder, reference comparisons only | 42 | 27 / 10 |
| the same without the wide pairs | 40 | 31 / 12 |
| a joint growth counted as one pick | 43 | 26 / 10 |
| joint growths on the first rung only | 45 | 24 / 10 |
| each view also compared with the other | 54 | 24 / 19 |

Starts with no answer stayed at 11 to 14 of 1000 (12 before), so the gain is
not from refusing. The gain was on the Seoul bull (6 of 40 points with
several answers against 11) and the dino (4 of 60 against 12), not Kerry Park
(25 of 60 against 26), and about the same at every width of the views' weak
axes and every shape of the triangle the reference and two views make. The
renders per point were the same, 216, and the time per point about the same.
In a blind review of 40 points where the two answers differed, the reviewer
accepted the three-way ladder's normal on 36 and the two-view ladder's on 35.
There was no gain on points the sample did not select from ("fresh" points),
on 120 of which 32 to 36 had several answers against 31, or on the demo
scene's exact truth (1174 of 1600 trials right against 1183).

**The too-far check.** As prototyped, a joint growth was one estimate to the
distance test, so a view whose own plane disagreed with the others joined
when it had a partner: on the tests' disagreeing-view scene the view at 38°,
grown with the one at 25°, joined at a distance of 1.6 and the normal ended
5.3° off with σ 0.89°, where the two-view ladder left the view out and ended
within a degree. Two forms of a check before a joint growth is taken were
tried, each holding each view's own plane (one Gauss–Newton step of its
residual alone from the joint plane) to the combination's distance test
against the plane kept before the growth: (A) a view too far is left out and
the other grown alone; (B) a view too far refuses the joint growth and both
are grown alone. The view's own plane is not added to the plane it is tested
against: added, its own information dominates the mean, and the disagreeing
view measured 1.70, under the cutoff, against 3.74 without it. Against the
ladder without a check, on the study's 1093 ground-truth trials:

| | no check | A | B (built) |
|---|---|---|---|
| disagreeing-view scene: error / weakest σ | 5.27° / 0.89° | 0.08° / 1.01° | 0.08° / 1.01° |
| trials whose output changes | — | 19 (17 over 0.5°) | 19 (all over 0.5°) |
| change of those, median / 90th pct / max | — | 4.4° / 16.2° / 18.8° | 2.8° / 11.3° / 53.4° |
| changed answers nearer the two-view ladder's than the stored normal | — | 16 of 19 | 17 of 19 |
| changed answers nearer the two-view ladder's than before the check | — | 10 of 19 | 11 of 19 |
| points with two or more answers over five starts (two-view ladder 59) | 42 | 42 | 42 |
| review 5's 40 non-control points changed | — | 0 | 0 |

Neither form touches seoul_bull v02 point 255, whose joint growth is on the
first rung with no plane kept before it, nor any two-view point. B is built:
it leaves every single view to the combination, as the two-view ladder did.

**On the four ground truths.** Every finite point of a copy of
`seoul_bull_sculpture_ground_truth_v02`, `kerry_park_ground_truth_v02`,
`dino_dog_toy_ground_truth_v01` and the `seattle_backyard` candidate
ground truth v04, from its stored normal, at the defaults, with the two-view
ladder and with the three-way ladder as built, with the too-far check; the
change is the angle between the two normals the step ends at.

| dataset | points | two-view points | changed over 0.5° | over 2° | over 10° | change of those over 0.5°, median / 90th pct / max | low confidence before → after | weak turn / none joined before → after | CPU ms per point before → after |
|---|---|---|---|---|---|---|---|---|---|
| seoul_bull | 274 | 21 | 182 | 119 | 42 | 3.77° / 18.5° / 52.2° | 169 → 170 | 3 / 0 → 3 / 0 | 42.2 → 35.2 |
| kerry_park | 387 | 11 | 253 | 144 | 49 | 2.63° / 17.9° / 58.6° | 194 → 200 | 0 / 3 → 3 / 4 | 61.4 → 60.8 |
| dino_dog_toy | 1243 | 11 | 451 | 74 | 2 | 0.91° / 2.51° / 18.0° | 45 → 50 | 0 / 0 → 0 / 0 | 96.5 → 99.2 |
| seattle_backyard | 281 | 6 | 214 | 118 | 24 | 2.43° / 10.8° / 54.2° | 210 → 216 | 0 / 0 → 0 / 0 | 71.6 → 62.6 |
| all | 2185 | 49 | 1100 | 455 | 117 | 1.58° / 10.5° / 58.6° | 618 → 636 | 3 / 3 → 6 / 4 | 80.2 → 79.7 |

The CPU time is per call, one call per point, six worker processes on a
shared machine, both steps run in the same session; other sessions gave
71.4 → 76.7 ms and, with ten workers, 99.2 → 102.9 ms over all points, so
the difference is within the machine's noise. The check adds no render: the
views' own steps come from the read that judges the growth. Against the
ladder without the check, 16 of the 2185 points change by more than 0.5°.
The 49 points seen by two views, which have no partner, gave the same
normal, σ, outcome and low-confidence verdict bit for bit. The study's own
sample was rerun with the step as built: on all 1093 of its ground-truth
trials it gave the study's three-way ladder's normal bit for bit before the
check, and the prototyped check B's normal bit for bit with it.

**Decision.** The three-way ladder replaces the two-view ladder, with the
too-far check. Its partner rule, its reading of a joint growth's information
in the selection's model, its wide pairs by a joint growth's pick only, and
a first-rung joint growth with no plane to be checked against are open in
[grown-plane-normal-open-questions.md](../../drafts/grown-plane-normal-open-questions.md).
