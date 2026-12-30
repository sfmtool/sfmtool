# A bounded cost for each observation in bundle adjustment (amendment)

**Status:** Draft. Decided (2026-12-29): not adopted. The cap was built in the
kernel and failed its confirmation there; see
[Why it is not adopted](#why-it-is-not-adopted). The rest is the proposal as it
was made, but for the note on the guard under "What it removes".

Amends [`../core/geometry/bundle-adjustment.md`](../core/geometry/bundle-adjustment.md)
§ "The kernel", § "The plain solve", § "The passes" and § "The solve". Bundle
adjustment moves camera poses and 3D points so that each point projects where
its images observed it, and sums a robust cost over those observations. This
draft bounds the cost one observation can carry: an observation that fits far
worse than the rest, or whose point is behind its camera, costs a constant and
steers nothing, and counts in full again once it fits. The bound replaces two
things the solve has now: the cost of `1e6` px for an observation with no valid
projection, and the guard that sets far-off observations aside at the start of
a solve.

## Why it is not adopted

The cap was built in the Rust kernel. The form confirmed there differs from
the one below in two ways, and did better than it in the trials before the
confirmation:

- An observation's cap radius is also no lower than the median residual of its
  own image and of its own point. Each of these two floors is read at the
  start and can only fall, and both are dropped once no step lowers the cost.
- The normal equations take the loss's gradient weight alone, without its
  second-order term.

Against the solve as it is now, on cases of which only a few were in those
trials:

| case | now | the cap |
|---|---|---|
| 320 synthetic draws of a new image that growth force-accepts, starting 4° to 12° off: brought within 0.1°, its good observations within 1 px / kept 1° or more off | 268 / 0 | 160 / 19 |
| a group of images turned 10°, 30° or 60° as a whole, 12 starts on two versions of one early-stage capture: brought back, its camera centres within 0.05 of the capture's spread | 11 of 12 | 6 of 12 |

Every draw the cap loses is among the 240 where the new image has 12 wrong
observations beside 10 good ones; on the 80 with 4 wrong ones the two are
level, at 70. At 60° the cap brings none of the four groups back. In 9 of 10
runs on large sets the cap leaves more images over 5° from the reference, and
two long solves end with an image 31° and 115° off.

It does hold up elsewhere. Growth on 270 new draws, 7,260 images, poses 6,646
within 5° and 453 further off, against 6,580 and 525 now. The passes on the 93
`test-data` starts below end with 4,009 of 4,032 images within 5°, against
3,939. The median error on the large sets falls to 0.16–0.23° in long solves
and 0.38–0.68° in the passes, from 0.74–1.48° and 0.66–1.26°.

The cause is that the cap judges an observation only by its residual. When an
image or a group of images is out of place, its correct observations fit as
badly as wrong ones, so the cap leaves out the evidence that would bring it
back. Growth meets this with an image it has to force-accept, and an
early-stage reconstruction with a group of images that is misaligned with the
rest.

The problems the next section describes stay open. What is planned in the
cap's place is a confidence for each point and observation, read from evidence
other than the residual, such as how well its patches match, how many images
see it, and whether a person verified it. A trusted observation then keeps
pulling however badly it fits, one whose point is behind its camera included,
and a doubtful one is left alone. A first part of that rule was measured:
with the observations a person verified exempt from the cap wherever they have
a valid projection, the cap brings 10 of the 12 turned groups back.
[`sharper-patch-bitmap.md`](sharper-patch-bitmap.md) describes one part of such
a confidence, the covariance of an observation's keypoint.

## What is wrong with the two it replaces

- **The cost of an observation with no valid projection.** Such an observation
  has the residual `(1e6, 0)` and a zero Jacobian row. Its cost is about `1e6`
  loss scales, more than every other observation of an ordinary solve together,
  and it has no gradient. A step that takes one point behind one camera is
  therefore refused whatever it gains elsewhere, and the damping rises until
  the step is too small to cross. On a start with poses a few degrees off, a
  handful of points near camera planes block every step: twelve refused rungs
  in a row, after which the round ends and reports that it converged.
- **The soft-L1 cost in front of the camera.** It has no upper bound. A point
  almost on a camera's plane projects thousands of pixels off, and its one
  observation outweighs what a step gains over the rest.
- **The guard.** It is read once, from the residuals at the start, and an
  observation it sets aside stays out for the whole solve. On a start 5° off,
  most of an image's observations can be over it, and the image is solved from
  the few that are left. A fixed radius is also a pixel value that does not
  follow the fit as it improves.

## The cost

For a solve at loss scale `s`, write `f(r)` for the soft-L1 cost of one
observation with residual `r`, summed over its two components, and

```
charge(R) = 4·s²·(√(1 + R²/(2·s²)) − 1)
```

for that cost at a residual of `R/√2` on each component, a residual norm of
`R`.

- **The cap radius.** `R = 20·σ`, where `σ = median(‖r‖) / 1.17741` over
  every observation the solve is given, at the current accepted state. An
  observation with no valid projection counts as larger than every other. `R`
  is computed again after every accepted step. When the median is not finite,
  because more than half the observations have no valid projection, `R` is a
  fallback radius the caller gives, `20 · sigma_px` in the plain solve. The medians come from
  `sfmtool_core::numeric`.
- **An observation's cost** is `min(f(r), charge(R))`. One whose cost is at
  the cap contributes `charge(R)` to the cost and nothing to the gradient or
  the normal equations.
- **No valid projection.** An observation whose point is behind its camera,
  outside the lens's domain, under
  [the in-front floor](../core/geometry/bundle-adjustment.md#the-in-front-floor)
  or not finite costs `charge(R)`, with no gradient. Crossing behind a camera
  therefore never costs less than staying in front at any residual, and never
  costs more than the worst observation that is in front.
- **No set-aside.** Every observation the caller includes stays in the solve
  from its first iteration to its last. One over the cap takes part again in
  the iteration after it comes under.
- **Step acceptance.** A trial step is accepted when the capped cost falls,
  the old and the new state both costed under the `R` of the state the step
  starts from. `R` then changes for the next iteration, so the cost reported
  for consecutive iterations is not one series; each acceptance compares like
  with like.
- **Protected observations** are capped at the same `R`, at their own wider
  loss scale, so their cap is higher than an ordinary observation's and they
  are the last to stop steering.

`20` is the multiple the guard uses now (`guard_sigmas`), read against the
solve's own current fit in place of the noise level its caller measured before
it.

## What it removes

- `INVALID_RESIDUAL` as a cost. `residual_norms` still reports `+∞` for an
  observation with no valid projection at the final state.
- The guard: `BundleSolveOptions::guard_sigmas`, `guard_spared`,
  `BaInputError::GuardSigmas`, the first round's guard test in the kernel, and
  the `guard_sigmas` and `guard_spared` the passes hand each solve. A caller
  that spares a newly posed image from the guard needs something in its place:
  the cap leaves out that image's observations while they fit badly, and they
  are the evidence that would move the image into place.
- The degenerate exit counts the included observations that have a valid
  projection at the start, in place of those the guard keeps.

The decision steps between the passes' solves (the mismatch and track tests,
the image classes, the resection of stuck images) are unchanged: they decide
what a solve is given, and the cap bounds what each given observation can do
inside it.

## Measurements

Measured in a numpy copy of the plain solve with inverse-depth free points,
lens and per-image adjustments held, whose cost trace matches the kernel's to
`2e-12` on three synthetic problems. The measurements on the Rust kernel are
in [Why it is not adopted](#why-it-is-not-adopted).

**The four `test-data` captures.** Starts are each ground truth and each solve
file with poses turned 2° or 5°, with and without 10% or 30% of keypoints
moved; the counts are images within 5° / within 1° of the reference.

| | passes, 93 starts, 4,032 images | single solves, 31 starts, 1,344 images |
|---|---|---|
| now | 3,945 / 3,302 | 1,090 / 621 |
| the cap | 3,985 / 3,332 | 1,267 / 974 |
| starts with more / fewer images within 5° | 14 / 3 | 14 / 2 |

The starts with fewer, each against the solve as it is now and against the
same solve with its last bits perturbed:

| start | now | the cap |
|---|---|---|
| passes, `seattle_backyard` ground truth, 5°, 30% moved | 26 of 26 | 25 |
| passes, `kerry_park` ground truth, 5°, 30% moved | 48 of 48 | 47 |
| passes, `dino_dog_toy` ground truth, 5°, 30% moved | 83 of 85 (82 perturbed) | 81 |
| single solve, `seoul_bull_sculpture` ground truth, 5°, 30% moved | 1 of 17 (3 perturbed) | 0 |
| single solve, `seoul_bull_sculpture` solve file, 5°, 30% moved | 5 of 17 (4 perturbed) | 1 |

Three more passes starts keep every image within 5° and have fewer within 1°:
8 → 6 of 17, 26 → 24 of 26 and 59 → 56 of 85.

**A video capture of about 12,000 frames**, in sets of 937 to 1,000 of its
images with drifted poses; median rotation error against the reference:

| | long solves | chains of 20-iteration solves | default passes |
|---|---|---|---|
| now | 0.74–1.48° | 1.28°, 1.67° | 0.65–1.26° |
| the cap | 0.15–0.25° | 0.19–0.26° | 0.34–0.60° |

Images within 5° of the solve's own converged result, in the passes on one
set: 925 of 937 now, 923 with the cap.

**Crossings.** In every solve measured, no observation's cost fell by its
point crossing behind its camera. A round in which no rung of the damping
ladder finds a downhill step still occurs: 4 of 611 passes solves on the small
captures, none of 34 on the large sets.

## The case it makes worse

On an early-stage capture with hand-laid patches, one group of images was
turned as a whole about the scene, with no other change. The table gives the
distance of the group's camera centres from the reference after the passes, as
a share of the capture's spread:

| turn | 10° | 30° | 60° |
|---|---|---|---|
| now | 0.014 | 0.014 | 0.011 |
| the cap | 0.026 | 0.306 | 0.598 |

The solve as it is now brings the group back at 30° and 60° and the cap does
not. What brings it back is the pull of observations between `20·σ` and the
200 px guard radius. A cap no lower than 200 px brings the group back too, and
on `seattle_backyard` with 30% of keypoints moved that same cap leaves 7 of 26
images within 5°: by its residual alone, an observation of a turned group
cannot be told from one whose keypoint moved. On an earlier version of the
same capture, neither the solve as it is now nor any cap brings the group
back.

A group of images consistent among themselves and misaligned with the rest is
moved by one transform, in a step outside the solve, and that step is not
built. Until it is, the cap gives up this rescue.

## Open questions

- **A turned group.** Whether the group step above comes before the cap, or
  the cap ships with the loss stated.
- **A pull on protected observations.** A protected observation is one a
  person verified, so pulling it back from behind its camera is wanted where an
  ordinary one is left alone. A pull strong enough to bring protected
  observations back (5 left behind over 18 displaced cases, against 45 now)
  bent the rest of the capture (inner rotation error 6.6° and 8.9°, against
  1.2° and 1.8° now); one weak enough to bend nothing (0.63° and 0.62°)
  brought almost none back (71 left behind). The solve has no per-point
  confidence to scale a pull by.
- **Holding an image a step would throw.** A large early step can move an
  image until every observation of it is over the cap, and nothing then pulls
  it back. Holding the pose of an image that a trial step would take from at
  least half its observations under the cap to fewer kept 934 of 937 images
  within 5° in one long solve, against 914 without, and lost 3 of 85 on one
  `dino_dog_toy` start.
- **The multiple.** `20` was compared with `10`, `40` and `80` on the worst
  starts only.
- **A round with no downhill step.** It ends `Converged` now. It still occurs
  under the cap and is not convergence; it needs an outcome of its own.

## Not measured

In the numpy copy: fisheye models (`kerry_park` was run as a pinhole) and solves
with a lens or per-image adjustments released. The Rust kernel ran both on the
`test-data` starts, and the cap gained images within 5° in each. In neither:
moved keypoints on the large sets; a rig.
