# Bounds on the per-image adjustments in bundle adjustment (amendment)

**Status:** Draft

Amends [`../core/geometry/bundle-adjustment.md`](../core/geometry/bundle-adjustment.md)
§ "The per-image release" and § "The per-image corrections", which state that
nothing bounds how far an image's adjustment moves from its camera's shared
value and point back here.

**What is to be built.** Each per-image adjustment a solve releases is kept
inside a fixed interval about its camera's shared value, whatever the
observations ask for:

| Adjustment | Bound | Unit |
|---|---|---|
| Log focal scale `t_i` | `±0.10` | fraction of the camera's focal |
| Principal-point offset `a_i`, each axis | `±0.05` | short side of the image |
| Radial correction `e_i`, each coefficient | `±0.05` (to be confirmed, below) | `ρ` |
| Rolling-shutter rates `ω_i`, each component | open (below) | radians per short side of readout |

An image whose adjustment ends at a bound is reported, because it is far more
likely to be a misplaced image than a lens that moved that far.

## Why

The prior that holds an image's adjustment near the mean of its camera's images
is Gaussian, so its pull grows only linearly with the deviation. An image with
few observations and a wrong pose has residuals of tens of pixels, and reducing
them by a large change to its own focal or principal point costs less than the
prior charges. The first round's loose width, `0.1`, is there to stop exactly
this, and does not: it is a width, not a limit. The step guards reject only a
focal that is not positive and a principal point outside the image.

Two saved states of one early-stage reconstruction, of a 200-megapixel
capture with one shared lens, show the result:

- In the first, one image with 9 observations has a focal adjustment of
  `−0.606`, a focal of 39% of the camera's, and a principal point 835 px from
  the shared one. Its median reprojection error is 13 px. Two more images are
  at `+0.145` and `−0.102`; the median magnitude over the images is `0.009`.
- In the second, saved after the per-image focal was held again, the same
  image has a principal-point offset of `−0.093` of the short side and radial
  correction coefficients of `(0.196, 0.054)`. Five more images are between
  `0.041` and `0.061` on a principal-point axis, two of them with 39 and 76
  observations and median errors near 2 px; the median magnitude is `0.008`.

The images concerned belong to groups whose poses disagree with the rest of the
reconstruction. The adjustment absorbs the pose error instead of exposing it,
and the image then looks acceptable by its residuals.

A real lens does not move this far between photographs. In the checked-in
ground truths the largest per-image values are:

| Ground truth | Focal | Principal point | Radial correction | Rates |
|---|---|---|---|---|
| `dino_dog_toy` v01 (85 images) | 0.050 | 0.027 | (0.006, 0.025) | 0.006 |
| `seoul_bull_sculpture` v02 (17) | 0.009 | 0.029 | (0.006, 0.004) | 0.004 |
| `seattle_backyard` v01 (26) | 0.006 | 0.012 | (0.005, 0.003) | 0.019 |

The focal and principal-point bounds are about twice the largest value in that
table, so they bind on none of these files. They are stated as what a lens can
do, a tenth of the focal and a twentieth of the image, and not derived from the
solve: a limit derived from the images' spread would widen with the very images
it is meant to stop. The derived prior widths keep their role inside the
interval.

## The method

Three ways to keep an adjustment inside an interval were considered.

**A step guard**, rejecting a candidate step in which some image leaves its
interval, as the existing guards reject a principal point outside the image. A
rejected step raises the damping of the whole solve, so one image pressing on
its bound would shorten every other image's and point's step in every
iteration. Rejected.

**A bounded parameter**, solving `u_i` with `t_i = b·tanh(u_i/b)`. The interval
holds exactly and needs no test. But the parameter's column is scaled by
`1 − (t_i/b)²`, which is zero at the bound, so an image that reaches its bound
has no gradient to leave it by. A later solve that starts from the stored
adjustment, after the image's pose has been corrected by hand, would leave it
where it is. Correcting such images is what the bound is for. Rejected.

**A bounded step by active set**, which is proposed. The parameters stay as
they are, and each iteration solves its linear system subject to the intervals:

1. A released slot that is at a bound, and whose gradient (data, prior and
   holds together) points out of the interval, is pinned for the iteration, by
   the pinning the solve already applies to slots a camera does not release.
2. The damped system is solved. If the step takes a free slot across its bound,
   that slot's step is fixed at the distance to the bound, its column times
   that distance moves to the right-hand side, the slot is pinned and the
   system is solved again. This repeats until no free slot crosses.
3. The candidate is then compared by the damping ladder as any other.

A slot at a bound is released again by step 1 as soon as its gradient points
inward, so an image whose pose is later corrected comes back into the interval
by itself. The other images' steps are those of the constrained problem, not
shortened, and the re-solve in step 2 keeps the mean holds of the radial
correction and the rates satisfied, since the remaining slots absorb the fixed
slot's displacement. A clipped step without the re-solve would shift a held
mean and be rejected by the hold's stiff prior.

The cost is one more factorisation of the dense reduced system in each
iteration where a slot newly reaches a bound, and none otherwise.

**What the interval is measured from.** A camera that releases a per-image
parameter holds its shared value for the round and the adjustments are centred
on it at the round's start, so the interval is on the parameter itself:
`|t_i| ≤ 0.10`, each `|a_i| ≤ 0.05`. In `s` the focal's interval is
`[−0.095, +0.105]`.

**A start outside the interval.** Every round starts with each released
adjustment projected into its interval. That covers a stored adjustment from a
file written before the bounds, such as the `−0.606` above, and the small
excess the re-centring after a round can give an image at a bound when the
mean moves away from it. The projection changes that image's intrinsics, so
its residuals rise; the round's noise level is measured after it. An
adjustment the solve holds is left as it is given.

**The prior widths.** An image whose parameter ends a round at a bound gives no
sample of that parameter to the width's derivation: its deviation is the
bound's, not the data's. It still counts in the mean the re-centring takes.

**Settings.** `ImagePriorOptions` gains the four bounds as one
`ImagePriorWidths`-shaped value, `bound`, each entry positive, or infinite for
no bound. The Python `image_prior` argument and the reconstruction-level
adjustment pass it through. The defaults are the table's.

**The result.** `BundleAdjustment` reports, per image and released parameter,
whether the adjustment ended at a bound. The reconstruction-level adjustment
carries the report to its callers. What the viewer, `sfm xform` and the
inclusion passes do with it is not part of this amendment (open questions).

**Parity.** A solve in which no adjustment reaches a bound takes the same steps
as today, bit for bit, since step 1 pins nothing and step 2 does not re-solve.
A solve under infinite bounds is today's solve.

## Measurements to make

Before the standing spec takes the amendment, on the implementation:

- The per-image cases of
  [`bundle-adjustment-measurements.md`](../core/geometry/bundle-adjustment-measurements.md)
  on `dino_dog_toy` and the other three test-data captures, with the bounds at
  their defaults: no adjustment reaches a bound and every figure is unchanged.
- A start with an image misplaced on purpose on each test-data capture: without
  the bounds its adjustment runs away, with them it ends at a bound and is
  reported, and the other images' poses and adjustments are closer to the
  reference than without.
- The same after the misplaced image's pose is corrected: a second solve
  brings its adjustment back inside the interval.
- The two early-stage states above: which images end at a bound, and how the
  others' residuals and adjustments change.
- The count of re-solves per iteration, beside the solve's time.
- The radial correction's bound. The largest coefficient in the ground truths
  is `0.025` and the runaway above is `0.196`; `0.05` separates them, and is
  to be checked against the correction's effect in pixels at the domain end on
  each capture.

## Open questions

- **The rolling-shutter rates.** The largest rate in the ground truths is
  `0.019`, and the existing guard already rejects a readout step farther from
  the identity than `0.5`. Whether the rates need an interval of their own, and
  whether it should follow from the frame's readout time where that is known,
  is to be decided from a capture where the rates run away. None has been seen.
- **The mean.** An image at a bound still moves the mean its camera takes after
  a round. A group of misplaced images at one bound would move the shared
  value. Whether the re-centring should leave out images at a bound, or take a
  median, is to be measured on the early-stage states.
- **What reads the report.** An image at a bound is evidence of a misplaced
  pose. The inclusion passes could class it with the stuck images, and the
  viewer could select such images after an adjustment. Both wait on the wider
  work on groups of images that are consistent among themselves and misaligned
  with the rest, where a group is moved by one transform and not one image at a
  time.
- **Per-camera bounds.** A lens without autofocus or stabilisation moves by
  nothing, and a caller who knows that could set a tighter interval per camera.
  The derived width already holds such a camera's images close, so this is left
  out until a case needs it.
