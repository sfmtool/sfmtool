# Growing a Reconstruction

## Purpose

Growing a reconstruction is incremental Structure-from-Motion from a seed, as
one complete loop: the caller supplies poses for a few seed images, a focal
length, and clusters of matched features (each a group of feature positions in
several images that likely show the same surface point), and the loop adds
the rest of the images one at a time. It resects the image that sees the most
points with a position, triangulates a point for each cluster once two or more
posed cameras see it, and every few images runs a bundle adjustment, until no
remaining image clears its acceptance gate; a final adjustment then releases
the focal. With a frontier window set, each adjustment refines a bounded
subset of the posed cameras, so growth over thousands of images costs the
same per image however many images are already posed.

The loop is `grow_reconstruction`, in
[reconstruction_growth.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth.rs),
bound in `sfmtool.geometry` by
[reconstruction_growth.rs](../../../crates/sfmtool-py/src/geometry/reconstruction_growth.rs).
It is a growth loop built from the resection most correspondences first
([most-correspondences-first-resection.md](most-correspondences-first-resection.md)),
the growth steps ([growth-steps.md](growth-steps.md)) and the adjustment step
([point-subset-adjustment.md](point-subset-adjustment.md)), with its own policy
for the choices the steps leave open:
which image to resect next (the one with the largest count), what to do with
an image whose resection is weak (defer it, then try it under a verification
adjustment and undo that if it fails), when to adjust and over which cameras
and points, and how to finish (release the focal). The policy's own state,
the deferred and tried sets, the adjustment-set mask and the saved state a
rejected force-accept restores, is private to it. How the pieces of growth fit
together, and the state they share, is in
[reconstruction-growth.md](reconstruction-growth.md).

## Inputs

Flat cluster-observation arrays (`cluster_indexes`, `image_indexes`,
`positions_xy` in full pixels), the shared camera intrinsics at a fixed
focal, seed poses (`quaternions_wxyz`, `translations`, and the posed-image
index list), and options:

- `ba_window` (default 0 = unbounded): the number of most-recently-posed
  cameras each growth adjustment refines. 0 refines every posed camera.
- `anchor_every` (default 0 = never): every `anchor_every`-th growth
  adjustment instead refines a covisibility-spread subset of all posed
  cameras (capped at 150), so cameras far apart in registration order but
  covisible in space are periodically re-coupled and accumulated drift is
  pulled back. Anchoring modifies the frontier window, so it only bites
  where there is one: at `ba_window = 0`, or while the posed count is
  still inside the window, every adjustment already refines every posed
  camera and `anchor_every` has nothing to change.
- `ba_cluster_cap` (default 0 = all): the adjustments are restricted to
  the best-`cap` clusters by span (distinct observing images, ties to the
  lower cluster id); resection, triangulation, and the next-best-view
  count always see every cluster. The per-observation adjustment-set mask
  the cap produces is maintained whether or not the cap binds — at
  `cap = 0` it simply starts all-true — because the force-accept path
  below edits it.
- `min_obs` (default 8, at least 1), `accept_gate` (default 0.35, finite
  and not negative), `seed` for the RANSAC.
- `free_points` (default `FreePointPolicy::CROSS`): whether the adjustments'
  storage decision may store a point as a direction, and a direction as a
  position again ([bundle-adjustment.md](bundle-adjustment.md) § "Free points:
  inverse depth and the storage decision"). `FreePointPolicy::NO_CROSS` keeps every
  triangulated point a position.

`grow_reconstruction` returns a `GrowError` before it computes anything
when `image_indexes` or `positions_xy` is not as long as `cluster_indexes`,
`quaternions_wxyz` or `translations` is not as long as `posed_indexes`,
`cluster_indexes` decreases, the camera carries a rolling shutter the
projection cannot apply (`Length`, `ClusterIndexesDecrease`, `Camera`),
`accept_gate` is negative or not finite (`AcceptGate`, worded as
`resect_images_most_correspondences_first`'s error of that name), or
`min_obs` is 0 (`MinObs`): a floor of 0 would let the force-accept pose
an image with no observation of a finite point, which the resection itself
never takes. The binding
raises each as `ValueError`.

Having checked its arrays once, it registers images through
`resect_checked_most_correspondences_first` in
[most_correspondences_first.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/most_correspondences_first.rs),
the function behind `resect_images_most_correspondences_first` that checks
nothing, and runs the growth steps' loops through
crate-private functions that check nothing: `count_finite_point_observations`,
`gather_rows`, `inlier_fraction_within` and `fill_unplaced_points` in
[steps.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/steps.rs),
the loops behind `count_observations_of_finite_points`,
`gather_image_correspondences`, `pose_inlier_fraction` and
`triangulate_unplaced_points`, and `resect_one` in
[reconstruction_growth.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth.rs),
the ladder behind `resect_pose` ([absolute-pose.md](absolute-pose.md) §
"Resect a pose"), which takes the observations' bearings from its caller. At
its start it lists each image's observation rows, which every registration
gathers through rather than scanning the arrays for each candidate, and
converts every observation's pixel to a bearing for its force-accepts; a
registration converts the pixels of the correspondences it gathers, which
gives the same bearings.

Its last argument is a `&Progress`
([python-progress.md](../../python-progress.md)). It reports a `Register
images` phase, with a count of posed images in the unit `image` that starts at
the seed count and a note of how many images were registered; under it a
`Growth adjustment` phase for each bundle adjustment; and then a `Finishing
adjustment` phase. Each adjustment is passed its phase, so the adjustment
step's three phases, and under them the selection's phases and the kernel's
rounds and iterations, are reported under it. The registration takes the
first 0.9 of the fraction, by posed images over all images, and the finishing
adjustment the rest. A cancelled `Progress` stops the call with
`GrowError::Cancelled`: it is checked before each candidate, and the
adjustment under way stops between its iterations. The binding raises that as
`InterruptedError`. Reporting changes no bit of the result.

## Next-best-view growth

Growth registers images by `resect_images_most_correspondences_first`
([most-correspondences-first-resection.md](most-correspondences-first-resection.md)):
it repeatedly poses the un-posed image with the most observations of finite
points (`count_observations_of_finite_points` over the un-posed images that
are not deferred) — at least `min_obs` of them, the same floor the batch
primitive applies — by the same estimate-then-refine ladder as batch
resection ([batch-resection.md](batch-resection.md); `resect_pose`'s, on
the image's gathered correspondences, with every image at `seed` and the
poses of up to three covisible posed neighbours as the fallback's initial
poses), gating it at `accept_gate ×` the median accepted-so-far fraction.
That bar is a median over the growth images accepted so far, which growth
passes to each call as its accepted fractions and extends with the call's,
so the first resection after the seed is ungated: there are no accepted
samples to take a median of yet. An image the call rejects, whose resection
gave no pose or fell under the bar, growth defers rather than rejects: it is
left out of the candidates of the calls that follow until an adjustment
re-arms it.

Each call is given a limit of the acceptances left before the next growth
adjustment is due, `ba_every − since_ba` with `ba_every =
clamp(n_img / 10, 3, 8)`. A call that reaches its limit is followed by that
adjustment and another call. A call that stops because no candidate clears
`min_obs` ends growth when every un-posed image, deferred or not, has no
observation of a finite point, and otherwise passes to the retry and the
force-accept below. The cancellation check before each candidate is the
call's.

When every candidate is deferred, one adjustment + retriangulation pass
re-arms them; if growth still stalls, the strongest deferred candidate is
force-accepted without building points from it, the adjustment runs, and
the candidate is kept if either its all-observation inlier fraction rose
into the accepted band or at least half of its P3P consensus
observations survive the adjustment as inliers. The consensus test is
what makes verification meaningful for an image whose observations are
mostly wrong matches: its consensus clusters are promoted whole into the
adjustment set and its non-consensus observations quarantined out of it,
so the adjustment measures the registration claim rather than the junk.
An image with no P3P consensus is posed by the neighbour-initialised fallback,
on the test data's tracks with keypoints moved at a median residual of 18 to
50 px, and the verification adjustment can move it because every growth
adjustment's guard spares the nearest half of each image's observations
([below](#bounded-adjustments)).
A rejected force-accept restores the poses, the points, the
adjustment-set mask and the adjustment cadence exactly as they were — the
verification adjustment leaves nothing behind — and the image stays
un-posed for good.

After each accepted image, clusters that now have two or more posed views
are triangulated in (`triangulate_unplaced_points`, inside the call). The
inlier fraction a
force-accepted image is judged by is `pose_inlier_fraction` at 3 px over its
correspondences gathered after the adjustment.

## Bounded adjustments

A growth adjustment runs every few accepted images. It is the adjustment step
([point-subset-adjustment.md](point-subset-adjustment.md)) with the camera
held, in passes at their defaults but `max_passes`, which is 3
(`GROW_MAX_PASSES`): a growth adjustment is followed by more growth and
another adjustment, and the finishing adjustment runs the passes to their
end. Neither fits the poses the set-aside observations agree on
(`set_aside_poses` is off in both): growth reads no such report. Growth's
refill places a point through every observation of its cluster, mismatches
included, and the passes' consensus start places it again through the
observations that agree before the first solve
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)), so
the noise level the passes read their loss and guard in is the tracks' and
not the mismatches'
([bundle-adjustment-measurements.md § Growth on the passes](bundle-adjustment-measurements.md#growth-on-the-passes)).

The reconstruction is partial during growth, and σ, read over the images that
already fit, is a tenth or two of a pixel, so two bounds the passes read in
units of σ are widened for growth's adjustments, by rules with no fixed
number of pixels:

- **The guard spares the nearest half of each posed image's observations**
  (`GROW_SPARED_FRACTION`, 0.5, through
  `PointSubsetAdjustmentOptions::guard_spared`): those whose residuals at the
  start are no more than the median of the image's own, points at infinity
  among them. An image can start an adjustment tens of pixels off: a
  force-accepted one posed by the fallback, or one whose camera is misplaced
  and joined to the rest by a few points, whose residuals are large and all
  point one way. A guard of 20σ, a few pixels, would leave all its
  observations out of every solve, and they are the evidence that brings it
  in; the passes' resection of stuck images does not stand in for them where
  fewer than 12 observations are left to find a consensus among. The bound
  is the image's own because no bound in pixels fits both an image a pixel
  off and one a hundred off. The farther half is not spared, because most of
  an image's mismatches are in it, and a solve over mismatches 100 px off
  pulls the image's pose toward them; it passes the guard on a later pass
  once the image has moved to where it fits. For an image that fits, the
  nearest half is under the guard anyway, and the rule changes nothing.
- **The set-aside floor** (`AdjustmentPassesOptions::set_aside_floor_fraction`,
  [bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)) is a
  sixtieth of the image's larger dimension
  (`GROW_SET_ASIDE_FLOOR_FRACTION`), 8 px on an image 480 px across and
  about 270 px on one of 200 megapixels: the mismatch and track tests set
  aside nothing nearer. Without it 5σ, under a pixel, sets aside good
  observations of images not yet at their poses, and the images added after
  them are placed by fewer. The floor does not widen the guard: an
  observation over 20σ that is not among its image's nearest half stays out of
  that solve, though it is not set aside.

Nothing else exempts these observations: they are solved at the loss scale of
the others, and the passes set aside those that still disagree by more than
the floor once the image has moved, so an image whose pose is wrong is not
held in by its own observations. The finishing adjustment has neither rule.
Both are measured, with what they cost
([bundle-adjustment-measurements.md § Growth's guard and set-aside floor](bundle-adjustment-measurements.md#growths-guard-and-set-aside-floor)).

A growth adjustment runs
over the observations the adjustment-set mask keeps (its `candidates`) in the
cameras below (its `images`), with no cap and a minimum track length of 1, so
that the point subset is every such observation of a placed cluster. Its
camera set is bounded:

- **Frontier:** the `ba_window` most-recently-posed cameras (registration
  order, force-rejected images removed). Refines where growth is
  happening; cost is constant per adjustment regardless of total posed
  count.
- **Anchor:** every `anchor_every`-th adjustment refines a
  covisibility-spread subset of all posed cameras instead (the
  covisibility thinning's banded selection, capped at 150), once the
  posed count has outgrown the window. Spread cameras include pairs that
  are far apart in registration order but observe the same clusters,
  which is what re-couples a long loop and bounds drift.

After every adjustment, points for clusters outside the adjustment's
observation set are re-triangulated from the full observation set at the
updated poses (the adjustment re-triangulates only what it was given, and
the next-best-view count must see full connectivity).

Each cluster carries a representation beside its row, a position or a
direction. Triangulation writes positions; an adjustment hands each point in
its observation set in at the representation it holds, and under the default
crossing its storage decision stores it as a direction where its rays give no
depth at the noise the adjustment measures, and as a position again where a
later adjustment finds one. A direction is a unit world-frame row: a
resection reads positions only, so resection, the next-best-view count and the
acceptance inlier fractions leave the directions out, while every adjustment
keeps them, and the refill does not overwrite them. A residual of a direction
is read through the rotation alone, as the kernel reads it. The crossing
reaches only the clusters inside an adjustment's observation set: a direction
outside it is wiped by the adjustment and refilled as a midpoint position, as
under `FreePointPolicy::NO_CROSS`. With a binding `ba_cluster_cap`, the crossing
decides only the clusters the cap keeps, which are the ones seen by the most
images; the far clusters it leaves out are triangulated as positions by the
refill and never decided. With `ba_window` 4, `anchor_every` 2 and a cap of 150
on a scene of about 280 clusters, the cap keeps no far cluster, so windowed
growth stores no far point as a direction, as with the crossing off; with a cap
of 280 it keeps nearly all of them and they are decided. With far points stored as directions, an image whose
observations are mostly of the far field has fewer correspondences to resect
against, which is what the crossing costs growth; on a synthetic orbit with a
far field 10⁶ units out every image still registers, as many as with the
crossing off. Every adjustment growth runs ends with a converged final round on
the real tracks measured (49 adjustments over the seoul bull, seattle, dino
and Kerry Park solves and the Kerry Park ground truth), so the storage decision
is read at a converged level, and growth with the crossing takes 0.43 to 0.87 of the time it takes
with the crossing off
([bundle-adjustment-measurements.md](bundle-adjustment-measurements.md#cost)).

Everything covisibility-driven here rests on the dense cluster
covisibility ([cluster-covisibility.md](../features/cluster-covisibility.md)),
which is only built up to `MAX_DENSE_IMAGES` (4096) images.
Past that bound the kernel degrades instead of failing: neighbour ranking
for the resection fallback falls back to the first posed image, the
anchor subset to the frontier window, and the finishing subset to every
posed camera.

## Finishing

A final adjustment, the same step with the focal released where the camera's
model admits it, in passes at their defaults but `set_aside_poses`, which
is off, runs on a covisibility-spread subset of the posed cameras (capped
at 120; the focal is a single global parameter, so a spread subset
conditions it) — at or below that many posed cameras,
and wherever the covisibility is unavailable, the subset is every posed
camera. It is followed by the same refill the growth adjustments use, at
the released focal: only the clusters the finishing adjustment wiped are
re-triangulated, and the clusters inside its observation set keep the
positions it refined. Outputs are computed from the full observation set.

## Output

`quaternions_wxyz`, `translations`, the posed mask, `points` (NaN rows
for never-triangulated clusters), `point_at_infinity` (which rows are unit
directions), the released `focal`, and per-observation residual norms at the
final state: inf for an observation in an image left unposed, of a point not
placed, or of a point or direction the camera does not see, by the rule
[absolute-pose.md](absolute-pose.md#definitions) defines.

## Python bindings

`sfmtool.geometry.grow_reconstruction(cluster_indexes,
image_indexes, positions_xy, camera, quaternions_wxyz, translations,
posed_indexes, *, ba_window=0, anchor_every=0, ba_cluster_cap=0,
min_obs=8, accept_gate=0.35, seed=0, free_points_cross=True,
progress=None)` (its dict carrying `point_at_infinity`), NumPy in/out,
following the geometry submodule's conventions.

## Testing requirements

- `grow_reconstruction` reports the phases and the count above, gives the
  same bits with and without a `Progress`, and returns `GrowError::Cancelled`
  for a `Progress` cancelled before the call, at a growth adjustment or at
  the finishing adjustment.
- An `accept_gate` that is NaN, infinite or negative, and a `min_obs` of 0,
  are refused with `AcceptGate` and `MinObs` before anything is computed,
  and the bounds themselves (a gate of 0, a floor of 1) are accepted; the
  binding raises `ValueError` for each refusal.
- Synthetic orbit (known poses, known focal): a small seed grows to full
  registration; camera errors under similarity alignment within tight
  bounds; released focal near truth.
- `ba_window` at or above the posed count reproduces the unbounded
  adjustment's result on the same input; a bounded window still registers
  the full synthetic orbit.
- `anchor_every` on a synthetic loop long enough to outrun the finishing
  adjustment's 120-camera spread subset yields lower final camera error
  than a frontier-only window of the same size. Below that length the
  finishing pass is effectively global and the two configurations
  converge to the same answer up to platform float noise, so the
  default-run test asserts only that anchoring does not degrade an
  already-converged loop; the discriminative 140-camera comparison is a
  minutes-scale `#[ignore]`d test run by hand.
- Gates: images with junk-dominated observations are deferred, then
  force-accepted only when verification passes; a rejected force-accept
  leaves poses, structure and the adjustment set unchanged.
- What the guard's sparing does, through the adjustment step: on the
  synthetic orbit, an image turned 1.5° from its pose, about 18 px, with the
  passes' resection kept from running, ends within 0.05° of its pose
  relative to the first image and with nine tenths
  of its observations within a pixel when the guard spares its observations,
  and stays more than 1.4° off with none within a pixel when it does not.
- The observations spared are the nearest half of each posed image's own, a
  direction's among them, with none of an un-posed image or an unplaced
  point, checked on an image a few pixels off and one 60 to 90 px off.
- In one growth adjustment from the true state, an observation 3 px off,
  between 5σ and the guard, pulls its point; with no set-aside floor it is set
  aside and does not.
- A misplaced seed image with good keypoints and 10 observations, turned 1°,
  2° or 6° from its pose, comes back within 0.3° of it with every image
  registered; without the sparing it stays off.
- A force-accept's adjustment spares the image too: on the synthetic
  orbit, an image at a neighbour's centre, turned 8° from it, with 10 good
  observations and 12 mismatches 50 to 120 px off, has no P3P consensus and
  is deferred, and over 8 consecutive captures growth brings it in by the
  force-accept, within 0.1° of its pose relative to the first image and with
  every good observation within a pixel, on at least 6, and never keeps it 1°
  off. With the guard sparing every observation of every image it is brought
  in on 4, and with none spared on none.
- Degenerate inputs (no seed poses, no triangulable clusters, all images
  below `min_obs`) return the input state with empty growth, not an error.
- The crossing: on the synthetic orbit with a far field 10⁶ units out, every
  image registers, as with the crossing off; at least 80% of the far clusters
  come back unit directions with finite residuals under a pixel, and no near
  point does; with the crossing off no point is a direction. On the orbit
  alone no point is a direction.
- Directions and resection: the one test of what a resection can use (a
  position, not a direction or a `NaN` row) holds for the gathered
  correspondences, the next-best-view count and the acceptance inlier
  fraction, each checked on a position, a direction and a `NaN` row; an image
  that sees only far clusters the adjustments stored as directions is not
  registered while every other image is, over five draws; and a rejected
  force-accept restores each cluster's representation with the poses, the
  structure and the adjustment set, checked on the saved state directly and
  through growth with a far field present.
- The representation that comes back is the one the last adjustment left: on
  a far field 10⁵ units out where the finishing adjustment stores a point in
  the other representation than growth left it in, and on every far-field
  test above, a row is a unit direction exactly where `point_at_infinity` is
  set.

## Non-goals

Loop-closure-style global relaxation beyond the anchor adjustments (a final
global solve is the downstream consumer's concern).
