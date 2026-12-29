# A bounded cost for each observation in bundle adjustment (amendment)

**Status:** Draft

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
  that spared a newly posed image from the guard needs nothing in its place,
  since no observation is set aside.
- The degenerate exit counts the included observations that have a valid
  projection at the start, in place of those the guard keeps.

The decision steps between the passes' solves (the mismatch and track tests,
the image classes, the resection of stuck images) are unchanged: they decide
what a solve is given, and the cap bounds what each given observation can do
inside it.

## Measurements

Measured in a numpy copy of the plain solve with inverse-depth free points,
lens and per-image adjustments held, whose cost trace matches the kernel's to
`2e-12` on three synthetic problems. Nothing here is measured on the Rust
kernel yet.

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

The Rust kernel; fisheye models (`kerry_park` was run as a pinhole); solves
with a lens or per-image adjustments released; moved keypoints on the large
sets; a rig.
