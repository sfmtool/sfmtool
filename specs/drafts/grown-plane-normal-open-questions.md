# Grown Plane Normal: Open Questions

**Status:** Draft. Questions about the constants and rules of a built step, and
the tests it does not have yet; nothing here changes the step until a question
is settled.

Amends: [core/bench/grown-plane-normal.md](../core/bench/grown-plane-normal.md)
§ "Open questions" and § "Testing". The measurements cited are in
[core/bench/grown-plane-normal-measurements.md](../core/bench/grown-plane-normal-measurements.md).

## Purpose

`grown_plane_normal` estimates a patch's normal by fitting one plane to the
photographs, growing a window from the point outward in each of a few picked
views and combining the views' planes by their information. Most of its numbers
were set on a handful of points or on the same points that score them, and some
of its rules were the first that worked. This draft keeps the questions still
open about them in one place, with the evidence on each, so that a later
measurement can settle them. A question that is settled is deleted here and its
answer folded into the spec.

## Questions

- **The calibration of σ.** With the information read through the Sobel
  gradient, σ is somewhat large in the middle of the errors and still small in
  their tail: 63% of the dino's points and 54% of the points whose stored
  normal was judged right are within σ at the 2.75° target, against 39% for a
  calibrated σ, and 87% and 75% within 2σ, against 86%. Whether τ should be
  raised, read from the data, or σ reported with a floor, and how the pairs'
  reuse of views should enter it.
- **The agreement numbers.** Whether τ = 0.01 is too cautious: it scales every
  σ, so it sets how many estimates agree, when the selection stops and how often
  the report says low confidence. Whether 3σ and the 0.5 floor are the right
  bars; they were set on four points in a Python prototype.
- **The weak-turn rule's thresholds.** 70° and 3 were chosen on the same 62
  points that score them, and every combination near them also beat turning
  every time; whether they hold on points not yet judged, and whether σ (a) is
  the right σ once its calibration is settled. They, the σ target and the
  low-confidence bar were set when σ was read in the starting chart, which
  overstated σ along a large turn by up to `1/cos² θ`; σ is now read in the
  plane's own angular frame, and whether to set them again on that σ is open.
- **Points where every view is weak.** On dino 1, six views within 5° of the
  reference, each view's own plane is so poorly determined (σ 15° to 171°) that
  their weighted mean is 4.6° to 5.4° off, where fitting the six together
  reached 0.48°: where each view's score is this flat in the tilt, the mean of
  their quadratic models is a poor stand-in for their summed score. One idea,
  not built: once each view's shift is fixed, fit the tilt alone to the sum of
  the views' robust scores. Whether to do that, and how the step would tell such
  a point from one where the mean is right.
- **Narrow-view points.** On a point whose views all lie within about 10° of
  the reference, the plane has low precision (dino 933: 2.62° off, σ 3.5°,
  against 1.16° for the plane through the patch's 2×2 pieces, each fitted along
  its sightings' rays). Whether to hand such points to a
  cell-based step.
- **The ladder's constants.** The first rung at 15° held the judged points where
  12° lost one, and the ratios 1.4 and 2.0 moved the dataset medians by 0.15° or
  less; whether a ratio read from the spread of the track's angles, or a ladder
  that ends at a fixed set of angles, does better.
- **The selection's model.** The predicted information is
  `g·(α d dᵀ + β e eᵀ)` with `α` and `β` read from the views matched so far;
  whether a model that reads the view's texture as well as its geometry, or the
  reference's information along each direction, picks better, and what the
  target σ and the budget (`max_selected_views`) should be once τ is settled.
- **The three-way ladder's first choices.** Three rules of the joint growth
  are the ones the evaluated prototype used, not designs, and its too-far
  check leaves two questions:
  - *The partner.* The pick is the one the two-view ladder chose, and the
    partner the view of the same range whose geometric prediction `g·d dᵀ`
    added to the pick's has the largest smaller eigenvalue; whether the pair
    should instead be the best pair over the rung, read the model's `α` and
    `β`, or read the views' texture.
  - *The selection's model.* A joint growth's information is read as the
    pick's own when `α` and `β` are taken, divided by the pick's gain alone,
    though it holds both views'; whether to split it, or to divide by the two
    gains summed.
  - *The wide pairs.* A joint growth is in a pair by its pick only, so on the
    wide pairs' test scene, four views on opposite sides of the reference, one
    pair is matched where the two-view ladder matched two.
  - *A first-rung joint growth.* The too-far check holds each view of a
    joint growth to the plane kept before it, and on the first rung no plane
    is kept yet, so a first-rung joint growth is taken on its scores alone.
    On `seoul_bull_sculpture_ground_truth_v02` point 255, seen by three views
    within 4.1° of each other and grown as one first-rung joint growth, eight
    passes from the stored normal turn it 69.6°, then 5.3°, 8.2°, 1.2°, 5.8°,
    8.0°, 7.5° and 4.3°, each within its weakest σ of 15° to 21° and flagged
    low confidence, where the two-view ladder turned it 62.4°, then 4.4°,
    0.3°, 0.1°, 0.1°, 2.6°, 1.8° and 1.3°. Whether a first-rung joint growth
    should be checked against something, such as each view's own plane
    against the other's.
  - *What the check changed.* On the study's 1093 ground-truth trials the
    check changed 19 answers, by a median of 2.8° (90th percentile 11.3°, at
    most 53.4°); 11 of them moved nearer the two-view ladder's answer and 17
    lie nearer it than the stored normal. Which of the 19 are better has not
    been judged.
- **The pairs' rules.** Whether the widest pairs, each view in one pair, up to
  three, are the right pairs, or whether a pair should lie on opposite sides of
  the reference or be wider than the widest view's angle from the reference;
  whether halving a pair's information is the right discount for its reuse of
  views, and whether the plane should be the mean with that discount rather than
  with the full information.
- **The pairs' grid.** Whether a pair is compared on the reference's working
  grid, as built, or on a grid of its own, for example one centred on the
  bisector of the two views' rays, where both renders are foreshortened alike.
- **The window schedule.** Whether the fractions `[1/8, 1/5, 1/3, 1/2]` of the
  grid's side are the right schedule.
- **The cheaper growths' constants.** The early stop's margin of 0.25 and its
  first stage, the second fitted window; the second growth from the starting
  plane on the second rung only; and the shift-only fit's window, the second
  fitted stage's, and its two whole-grid iterations are constants of the step,
  each kept on one sweep of the ground truths because it saved time while the
  judged points stayed at 52 of 63 and every dataset share moved by about half
  a percentage point or less. Whether other values save more without moving
  points is not measured.
- **The optimiser.** The prototype's pattern search took larger first steps, up
  to 0.08 tilt units and 1 px, and could leave a basin a local fit stays in.
  Whether the Levenberg–Marquardt fit reaches what the pattern search reached
  on the prototype's points is not measured, and its three constants were chosen
  on synthetic scenes only.
- **Blur matching the other way.** A view finer than the reference is read from
  the pyramid level the bilinear-mip rule picks at the starting plane, once per
  view. Whether one level chosen at the start is enough for a view whose
  footprint changes much as the plane turns, and whether the reference should
  instead be blurred to the view's sampling. In the prototype, blurring the
  reference to the view's sampling did not change the single-view results on
  dino point 810.
- **A view's keypoint in a wide view.** Image 62 of dino point 810, 80° from the
  reference, has a keypoint-implied shift about 6 px in y from where its
  single-view growth settled; whether its keypoint is off in that view is not
  known. The step has no search to cover it, and a fit of the keypoints before
  the step is what would.
- **A score that does not reward a smaller support.** With the turned support,
  at a grazing plane the turned square's `W` rows are interpolated from fewer
  reference pixels: at 70°, its 24 rows cover about 8 px of the reference.
  Interpolated rows are correlated, so the ZNCC over them overstates the
  evidence, and a score that counts pixels rather than samples might be the
  right one. In the prototype, clipping the support to the turned square's own
  pixels and scoring plain ZNCC peaked at the 80° edge of the search, in
  directions that depended on the view, so plain ZNCC on a support that shrinks
  with the tilt is not it.
- **Whether `W` should follow the turned footprint**, rather than staying the
  starting square's.
- **Whether each view's pyramid level should be chosen again** on the grid laid
  at each stage, since a view's map from the grid changes as the square turns
  (see also "Blur matching the other way").
- **The turned support's defaults.** The cap of 12°, the floor of 0.5° and the
  16 rounds are first values, from the prototype.
- **The pairs' held shifts.** Each pair holds its two views' shifts at the
  combined plane for every round; moving them to each round's plane by their
  normal matrices is an alternative not measured.
- **What the step reports.** σ along the weakest and strongest directions and
  the low-confidence verdict are settled; which of the two σ the verdict reads
  is not. The rest of `GrownPlaneSequence` is what the step knows and records,
  and is open to change once a person reading it through the binding says what
  is missing or unused.

## Tests not written

- **A depth error.** A patch centre off along the reference ray, whose shifts
  the views absorb. A depth error large against the distance to the point
  changes each view's scale as well as its shift (on the tests' scene, half a
  unit at 4 units fitted a plane 7° off), so the scene needs a longer focal
  length than the tests' 160 px to keep the error small while the shift is
  several px.
- **σ against the spread** of the fitted normal under added noise.
- **A pair refused under its floor.**
