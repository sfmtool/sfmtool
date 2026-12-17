# Making the bundle adjustment faster, and scaling it to 10,000 images

**Status:** Draft. Amends
[core/geometry/bundle-adjustment.md](../core/geometry/bundle-adjustment.md)
("The reduced camera system", and "Schur complement" and "Factorization" in
"The solve") and
[core/reconstruction/bundle-adjust.md § Stopping the trailing solve
early](../core/reconstruction/bundle-adjust.md#stopping-the-trailing-solve-early).
Nothing here is decided. The measurements below are taken; the proposals are
ranked by them, and each says what it would change in the solve's output.

The staged bundle adjustment eliminates the points and solves the reduced
camera system `S` as one dense matrix, which it forms and factors again on
every rung of every damping ladder. That is fast at the sizes of the test
data, and it is most of the time of an adjustment of a few hundred images
with per-image releases, where one Levenberg–Marquardt iteration takes about
2 s. A dense `S` also grows as the square of the image count in memory and
as the cube in time, so it cannot reach about 10,000 images. This draft
measures where the time goes on a 333-image walking video and proposes, for
each range of sizes, changes that make the adjustment faster **without
changing the problem it solves**: the same robust cost, the same prior and
penalties, and the same minimum.

## What "the same problem" means here

Every proposal keeps each round's cost function and its minimum. They differ
in how close they stay to today's output:

- **Bit for bit.** The same arithmetic in another order of tasks, with each
  entry still written by one task in a fixed order, as "Parallel and
  deterministic" in
  [bundle-adjustment.md § The solve](../core/geometry/bundle-adjustment.md#the-solve)
  requires.
- **The same steps to rounding.** Another solver of the same damped linear
  system, as the Cholesky factorization is to LU today (the two steps differ
  by about `10⁻¹¹` relative).
- **The same minimum by another path.** A different step on some iterations,
  with every round still run to its own convergence test. The trim before
  each round reads the state the round before left, so a different path can
  keep a few different observations in the next round; such a proposal is
  checked by comparing the kept sets and the final state with today's on the
  test data and on the walking video.

The scanlines race chooses between two problems, rows and columns
([bundle-adjust.md § The rolling-shutter
scanlines](../core/reconstruction/bundle-adjust.md#the-rolling-shutter-scanlines)).
A tighter early stop keeps each solve's problem, and changes the answer only
where it stops a solve that would have won.

## Measurements

### The input and the two configurations

A 333-image walking video: an out-and-back hike, with a distant mountain seen
from most images. The first round kept 18,188 points and 461,633
observations. The machine is an i9-14900HX, with 32 rayon threads.

- **Config A** is `BundleAdjustOptions::default()`: every camera held, so the
  reduced system is 2,002 wide, 4 pinned lens slots and 333 × 6 pose slots.
- **Config B** releases the distortion, each image's focal and principal
  point, each image's radial correction and rolling-shutter rates, with the
  scanlines set to rows. The reduced system is 4,674 wide, a 12-slot lens
  head and 333 × 14 image slots.

The timings are from the first round of the default schedule, the median per
rung, best of three runs. Every try was accepted on its first rung. The
per-iteration phases are the solve's detail phases `linearise`, `normal
equations` and `damping ladder` in
[bundle_adjust.rs](../../crates/sfmtool-core/src/geometry/bundle_adjust.rs),
which a detailed `Progress` records
([gui/operation-progress.md § Turning on
detail](../gui/operation-progress.md#turning-on-detail)); the split of a try
into elimination and factorization was timed around `eliminate_points` and
`solve_reduced` in
[reduced_system.rs](../../crates/sfmtool-core/src/geometry/bundle_adjust/reduced_system.rs).

### One iteration

| Phase | A, seconds | B, seconds |
|---|---|---|
| linearise, per iteration | 0.017 | 0.028 |
| normal equations, per iteration | 0.066 | 0.538 |
| one ladder try: forming `S` and the right-hand side (Schur elimination) | 0.207 (70% of the try) | 1.10 (67%) |
| one ladder try: Cholesky factorization | 0.066 (22%) | 0.44 (27%) |
| one ladder try: triangular solves, step, guards and cost | about 0.017 | about 0.056 |
| one ladder try, whole | 0.297 | 1.64 |

An iteration of one try is then about 0.38 s for A and 2.2 s for B. In B the
elimination is half of the iteration, the normal equations a quarter and the
factorization a fifth. B's whole call took 39 to 51 s over the three runs,
about 35 s of it in its 16 iterations.

Config A's elimination, 0.207 s, is twice the 0.093 to 0.100 s that
[bundle-adjustment-measurements.md § Cholesky factorization and one-triangle
assembly](../core/geometry/bundle-adjustment-measurements.md#cholesky-factorization-and-one-triangle-assembly)
gives for a 333-image reconstruction of a hiking video, and its normal
equations twice the 0.033 s there. The two inputs differ (18,207 points and
461,985 observations there), and that section gives 0.20 s for the
elimination in a run under heavier load, so the difference is not read here
as a slowdown of the code. Step 1 of the plan measures both on one input.

### The race

A full run in the viewer of config B with the scanlines `Unknown` took 409 s:
about 234 s for the rows solve and 174 s for the columns solve, which the
early stop stopped at round 1, iteration 38, trailing by 141,905 units of
`σ̄²` (286,383 with rows, 428,288 with columns). The two solves share the
thread pool, so the race's time is about the sum of the two. Within the
columns solve, over about 40 iterations, the damping ladder took 133 s (77%),
the normal equations 23 s and the linearisation 1.6 s. A typical iteration's
ladder took 1.6 s, and one that tried several rungs 3 to 18 s.

### The structure of the reduced system

The coupling of images `i` and `j` is `‖L_i⁻¹ S_ij L_j⁻ᵀ‖_F`, read on `S`
scaled by its block Jacobi factor (`L_i` the Cholesky factor of the diagonal
block `S_ii`), so it is 0 for two images that share nothing and of order 1 for
two that each fix the other.

| Measure | A | B, points only |
|---|---|---|
| image pairs with coupling ≥ 10⁻¹ / 10⁻² / 10⁻³ / 10⁻⁴ | 1.6% / 18% / 63% / 81% | 2.3% / 31% / 68% / 89% |
| image pairs per image (each pair counted once) with coupling ≥ 10⁻¹ / 10⁻² / 10⁻³ | 2.7 / 30 / 104 | not measured |
| share of the squared coupling within an image gap of ≤ 1 / 5 / 10 / 50 | 63 / 92 / 96 / 99.3% | 57 / 87 / 92 / 98.9% |

The scaled condition number is 3.3·10⁴ for A and 1.3·10⁶ for B.

The image gap is the difference of the two images' indexes, which on this
input is the capture order. The median coupling is 0.32 at a gap of 1, 0.052
at 5, 0.024 at 10, 6·10⁻³ at 50 and 1.5·10⁻⁴ at 200. Where the return leg of
the hike passes the places of the outbound leg there are no cross-links of
note; instead the distant mountain gives a floor of about 10⁻² between images
0 to 270.

B's whole `S` is dense: 98% of its pairs couple at 10⁻¹ or more. The
per-camera prior and the mean hold of the per-image parameters
([bundle-adjustment.md § The per-image
release](../core/geometry/bundle-adjustment.md#the-per-image-release) and
[§ The per-image corrections](../core/geometry/bundle-adjustment.md#the-per-image-corrections))
add `w·(I − 𝟏𝟏ᵀ/n)` and `(w_h/n²)·𝟏𝟏ᵀ` over each released parameter's slots,
whose off-diagonal part is one rank-one term per camera and released
parameter. With one camera and eight per-image parameters (the log focal
scale, two principal-point offsets, two radial-correction coefficients and
three rates) that is a term of rank exactly 8, coupling every pair of images.
The row "B, points only" above is `S` without it.

Long tracks, those with more than 50 observations, are 14% of the points and
51% of the observations, and carry only 1.8% (A) and 3.5% (B) of the
off-diagonal coupling, but 47% of what coupling they carry lies at gaps over
30. Forming `S` costs, per point, a product for each pair of the point's
camera-block rows, so a point of track length `L` costs in proportion to
`L²`. From the shares above, the long tracks hold about two thirds or more of
`Σ L²` (about 2,546 points of mean length 92.5, at least 2.2·10⁷, against at
most 50 · 226,200 ≈ 1.1·10⁷ for the other points), so most of the elimination's work goes to the tracks
that couple the images least.

### Preconditioned conjugate gradients on one iterate

Preconditioned conjugate gradients (PCG) solve `S x = b` by repeated products
with `S` and solves with a preconditioner `M`, an approximation of `S` that
is cheap to solve with. The table is for the damped `S` of one iterate at
`λ = 3·10⁻⁵`, iterations to a relative residual of 10⁻⁶ / 10⁻¹⁰, with the time
to 10⁻¹⁰. The bands and the threshold are along the image index, which is the
capture order here.

| A | Iterations | Seconds |
|---|---|---|
| direct (Cholesky and solves) | | 0.055 |
| no preconditioner | no convergence in 3,000 | |
| block Jacobi | 299 / 371 | 0.38 |
| band of 5 blocks | 141 / 164 | 0.19 |
| band of 10 blocks | 108 / 122 | 0.17 |
| threshold block incomplete Cholesky, blocks ≥ 3·10⁻² (4.9% of blocks) | 105 / 121 | 0.16 |
| threshold block incomplete Cholesky, blocks ≥ 10⁻³ (62%) | 26 / 28 | 0.14, and 1.0 s to build, serial and untuned |

At `λ = 10⁻³` about half as many iterations were needed. At 10⁻¹⁰ the PCG step
agreed with the direct step to `4·10⁻¹²` to `3·10⁻¹¹` relative, as close as
the Cholesky and LU steps are to each other.

| B | Iterations | Seconds |
|---|---|---|
| direct | | about 0.36 |
| block Jacobi | 1074 / 1455 | 6.5 |
| rank-8 term through Woodbury, block Jacobi on the rest | 658 / 889 | 4.5 |
| rank-8 term through Woodbury, band of 2 blocks | 537 / 599 | 3.3 |
| rank-8 term through Woodbury, threshold incomplete Cholesky ≥ 10⁻² | 449 / 709 | |

Every incomplete Cholesky and every band wider than 2 blocks on B met
non-positive pivots and needed a diagonal shift of 10⁻² to 1 (the threshold
row above, 0.1). A PCG iteration cost 4.5 to 5 ms with block Jacobi or a band
and 13 to 30 ms with the fuller incomplete Cholesky factors; the dense
product `S·x` alone is 1.0 ms (A) and 4.2 ms (B).

### Products without forming `S`

`S·x` can be computed from its parts without forming `S`: the camera blocks
`H_cc` (`h_cc` in the code, damped), the camera–point blocks `W` and the
inverted damped point blocks `V⁻¹`, as `H_cc·x − W·(V⁻¹·(Wᵀ·x))`, plus the
prior. A naive version took 33 ms (A) and 85
to 90 ms (B), against 1.0 and 4.2 ms for the dense product in parallel. `W`
alone is 89 MB (A) and 244 MB (B), where `S` is 32 MB and 175 MB.

### At 10,000 images

At 10,000 images `S` is about 60,000 wide for A, about 29 GB, and about
140,000 wide for B, about 157 GB. Scaling the measured factorization by the
cube of the width gives a factorization of the order of 30 minutes for A, on
every rung, and of the order of 3 hours for B.

## At hundreds of images: keep the direct solve

At the sizes seen now an iterative solve does not pay. The best PCG on A took
0.14 s against 0.055 s for the factorization and its solves, and on B at least
3.3 s against about 0.36 s. Forming `S`, not factoring it, is the largest cost of a
ladder try, and PCG on a formed `S` saves only part of the factorization;
PCG without forming `S` saves the elimination but needs a product 20 to 30 times
the dense one's, a hundred times or more per solve. The direct solve stays.
Four changes make the adjustment faster at these sizes, ranked here by what
the measurements say they are worth.

### 1. Stop the trailing scanlines solve sooner

**Worth:** up to the trailing solve's whole time, 174 s of the 409 s race,
on every call that races a camera's scanlines; nothing on any other call.

The early stop fires when, for `K = 3` pairs in a row, the gap `D` exceeds
both `T = 100` and the **budget term**, the trailing solve's mean decrease
over its last three iterations times the iterations it has left, counted as
those left in the round plus `max_iters` for each later round
(`EarlyStopRule::judge` in
[race.rs](../../crates/sfmtool-core/src/reconstruction/bundle_adjust/race.rs);
[bundle-adjust.md § Stopping the trailing solve
early](../core/reconstruction/bundle-adjust.md#stopping-the-trailing-solve-early)).
At the default `max_iters` of 60 and three rounds, at iteration 38 of the
first round 142 iterations are left, 120 of them in rounds that have not
started. The stop at a gap of 141,905 means the columns solve's recent
decrease had only then fallen below about 1,000 units per iteration; `T` had
been passed long before. The stop followed the stated rule; the rule is
loose because it assumes the trailing solve goes on falling at its current
rate through the later rounds, whose costs are over other observations at a
smaller loss scale and do not continue the first round's.

Proposals, each to be replayed on recorded trajectories with
[`scripts/scanlines_race_early_stop.py`](../../scripts/scanlines_race_early_stop.py)
before it is adopted:

- **Count only the round's own iterations** in the budget term. At the same
  point the budget would have been 22 iterations, and a gap of 141,905 out of
  reach at any rate under about 6,450 per iteration.
- **Let the decreases fall off.** Model the next decreases as a geometric
  series fitted to the last few (a ratio `q < 1` read from them) and use its
  sum over the iterations left, `rate·(1 − q^left)/(1 − q)`, in place of
  `rate·left`. A Levenberg–Marquardt solve's decreases fall roughly so once
  it nears a minimum, and the series still allows for a large remaining fall
  while the decreases do not shrink.

When the run above was taken the trajectories were not recorded, so where
either rule would have stopped the columns solve is not known. What a tighter
rule risks is stopping a solve that would have overtaken; the replay counts
such stops on the inputs of
[bundle-adjust-measurements.md § Stopping the trailing solve of a scanlines
race](../core/reconstruction/bundle-adjust-measurements.md#stopping-the-trailing-solve-of-a-scanlines-race)
and on the walking video.

### 2. Form `S` faster

**Worth:** the elimination is 54% of an A iteration and 50% of a B iteration,
on every adjustment; the share a faster elimination saves is unmeasured.
Bit for bit.

The elimination splits `S` by columns: each image is one task, and one more
task owns the lens head and visits every point (`eliminate_points` in
[reduced_system.rs](../../crates/sfmtool-core/src/geometry/bundle_adjust/reduced_system.rs)).
In the earlier measurement that one task took 0.040 s of A's 0.10 s, and
0.18 s of 0.20 s under load, while the image tasks ran beside it. Three
changes keep each entry written by one task in today's order, so the output
does not change:

- **Skip the lens task when every lens slot is pinned.** In A no lens slot is
  released, and every entry the lens task writes is then overwritten by
  `pin_slot` with an identity row and column and a zero gradient entry. Which
  slots a round pins for being unreleased is known before the elimination,
  so the task can be left out when they cover the whole head, and A's
  elimination takes the image tasks' time alone.
- **Split the lens head** into one task per lens column, or per few columns,
  where lens slots are released, as in B's 12-slot head, so that no one task
  visits every point for all of the head.
- **Visit only a point's own rows.** Each task walks every row of every
  observation of each point it visits and keeps those in its columns, so a
  point of track length `L` is scanned `L` times over; an index of each
  point's rows by task would scan each once. The scan is likely small beside
  the products, so this is measured before it is built.

### 3. Split B's normal equations

**Worth:** up to 0.54 s of B's 2.2 s iteration, against 0.066 s in A.

The phase holds four parts
([bundle_adjust.rs](../../crates/sfmtool-core/src/geometry/bundle_adjust.rs),
the `normal equations` phase): `camera_normal_equations`, in parallel, whose
products grow as the square of the camera block's width (22 columns in B
against 8 in A); the point blocks `V_p` and the products `W`, in parallel;
the per-image prior, `w·(I − 𝟏𝟏ᵀ/n)` over each released parameter, which is
8 × 333² ≈ 9·10⁵ additions and should take a few milliseconds; and
`image_info_blocks`, each image's data-only block with its points eliminated,
which the derivation of the prior's widths reads. `image_info_blocks` runs
serially, a 14 × 3 by 3 × 3 by 3 × 14 product per observation, about
3·10⁸ multiply-adds, at every iteration, but the derivation reads only the
round's last one (`info` after the iteration loop). Computing it once, from
the last linearisation, after the round's iterations end gives the same
blocks bit for bit; running it in parallel by image is bit for bit too.
Which part holds the time is to be measured before either is done; the
arithmetic points at `image_info_blocks` and at the width of
`camera_normal_equations`.

### 4. Fewer eliminations when a rung is retried

**Worth:** nothing on A and B as measured, since every try was accepted on its
first rung; in the race's columns solve, the rungs after the first took
roughly 69 s of its 133 s ladder (133 s less about 40 first rungs of 1.6 s).
Not exact.

`S` cannot be reused across rungs: the damping `λ` enters each point's block
before it is inverted, `V_p + λ·diag(V_p)`, and the elimination subtracts
`W_p·(V_p + λ·diag(V_p))⁻¹·W_pᵀ`, which is not linear in `λ` (the ladder in
[bundle_adjust.rs](../../crates/sfmtool-core/src/geometry/bundle_adjust.rs);
"Schur complement" in [bundle-adjustment.md § The
solve](../core/geometry/bundle-adjustment.md#the-solve)). An eigendecomposition
of each scaled `V_p` would make every point's term a sum of three fixed
matrices with weights `1/(μ_k + λ)`, but the weights differ per point, so
forming `S` at a new `λ` still visits every point. An inexact variant damps
only the reduced system on the rungs after the first, keeping the first
rung's eliminated points: the step differs from today's on those rungs, each
still judged on the true cost, so the round reaches the same minimum by
another path. It saves the elimination, about two thirds of a rung, on each
retried rung. Fewer rungs by another rule for `λ` (raising it by the ratio of
the predicted and actual decreases rather than fourfold) is the same kind of
change. Both rank last at these sizes; the first proposal removes the
trailing solve's retried rungs along with the rest of it.

## From thousands to about 10,000 images

### An iterative solve of the reduced system

Past a width at which the dense factorization dominates, the reduced system
is solved by PCG, to a relative residual of 10⁻¹⁰, where the step agrees with
the direct one to about `10⁻¹¹`, so the Levenberg–Marquardt path is today's
to rounding. Two preconditioners measured well on A and are proposed:

- **A block band** of 5 to 10 image blocks along a covisibility order (below):
  108 to 164 iterations, cheap to build, and its storage linear in the image
  count.
- **A threshold block incomplete Cholesky factor**, keeping the blocks whose
  coupling is above a threshold: 105 to 121 iterations keeping 4.9% of the
  blocks, 26 to 28 keeping 62%. Its size and build cost grow with the blocks
  kept, so the threshold is chosen against them; the build measured here is
  serial and untuned.

The blocks below the threshold are dropped from the preconditioner only,
never from the product, so the system solved is `S` itself.

### The per-camera prior and hold as a low-rank term

The per-image prior and the mean hold add, for each camera `c` and released
per-image parameter `k`, a term `γ_ck·u_ck·u_ckᵀ`, with `u_ck` the indicator
of that parameter's slots over the camera's images in the round and
`γ_ck = −w/n` (the prior) plus `w_h/n²` (the hold, for the corrections). With
`U` holding the `u_ck` as columns and `C = diag(γ_ck)`, `S = S₀ + U·C·Uᵀ`,
where `S₀` keeps the prior's diagonal `w·I` and everything else. `S₀` has the
points' structure alone; `U·C·Uᵀ` couples every pair of a camera's images.

- The product `S·x = S₀·x + U·(C·(Uᵀ·x))` costs the low-rank part a few
  passes over the slots.
- The preconditioner is built on `S₀`, as `M₀`, and applied to the whole by
  the Woodbury identity:
  `M⁻¹ = M₀⁻¹ − M₀⁻¹U·(C⁻¹ + UᵀM₀⁻¹U)⁻¹·UᵀM₀⁻¹`, with `M₀⁻¹U` solved once
  per rung. `C` has negative entries for the prior on the
  focal and principal point, so the small matrix `C⁻¹ + UᵀM₀⁻¹U` is symmetric
  but need not be positive definite; it is factored by LU. A parameter whose
  `γ` is zero adds no column.

On B this took block Jacobi from 1074 / 1455 iterations to 658 / 889, and
made the band and threshold factors usable. It also takes the hold's
stiffness, `σ_n²·10¹²` along the mean, out of the matrix the preconditioner
approximates. The direct solve could use the same split with a sparse factor
of `S₀`; the dense solve does not need it.

### The order the band follows

The band follows a **covisibility order**, computed from the reduced system,
not the image index. The index is the image name order, which on a video is
the capture order and on a collection of photographs says nothing about which
images see the same scene. Nothing in the adjustment assumes that images
close in index see the same scene, and this keeps it so. The order is the reverse Cuthill–McKee order of the graph
whose edges are the image pairs with coupling, or shared-point count, above a
threshold: on a video it should come out close to the capture order, and on
any input it puts strongly coupled images close together. This follows the
covisibility thinning, whose sweep goes by isolation and breaks only exact
ties by index, so its kept set does not depend on how the images are
numbered ([core/features/covisibility-selection.md §
Thinning](../core/features/covisibility-selection.md#thinning)). The order is
computed once per round, when the kept observations are fixed. The threshold
incomplete Cholesky factor is ordered the same way, which also bounds its
fill.

### Products from a sparse `S`, or without forming it

At 10,000 images a dense `S` is 29 GB (A) and its product is bound by memory
traffic. Two products keep the system exact:

- **A sparse `S`**, holding every non-zero image-pair block. On the walking
  video 81% of A's pairs couple at 10⁻⁴ or more, so at this size it is not
  sparse; how many blocks per image are non-zero at 10,000 images, where each
  image sees a smaller part of the scene, is not measured.
- **No `S` at all.** The product from `W`, `V⁻¹` and `H_cc`, measured at 33 ms on
  A, naive. Its cost and its memory (89 MB for `W` on A) grow with the
  observations, linearly in the image count, where a sparse `S` grows with the
  pairs of images that share points. Its cost per point is linear in the
  track's length where forming `S` is quadratic, so the long tracks, two
  thirds of the elimination's work, cost it about half its work, their share
  of the observations.

Which is cheaper depends on how many image pairs share points at that size,
and is measured on the first input that large. The preconditioner is formed
either way, from the strong blocks alone, which a pass over the points can
form without the weak ones.

### Choosing between the direct and the iterative solve

The solve chooses by the reduced system's width: below a width set from
measurements (where the dense factorization's time passes that of PCG with
its preconditioner), the direct solve runs as today, so every solve of the
sizes measured here keeps its exact, bit-for-bit result. Above it, PCG runs.
A PCG solve that does not reach its tolerance within an iteration cap rejects
the rung, as a singular system does today, and the ladder raises `λ`.

### Why not an exact sparse factorization

A sparse Cholesky factorization of `S₀` in a fill-reducing order would keep
direct, exact steps. The distant mountain's floor of coupling near 10⁻²
between most of the images makes that hard: those blocks are small but not
zero, and in any order an image coupled to 270 others fills in its factor's
rows toward a dense band of that width. Dropping them is what the threshold
preconditioner does; a direct factor cannot drop them without changing the
system.

### Beyond one solve

For the largest reconstructions, or where even the observations do not fit:

- **Partitioned adjustment.** Overlapping parts of the image set are
  adjusted separately and joined over the images and points they share,
  repeating until the shared variables agree. Each pass is cheap and the
  parts run in parallel; it reaches the whole problem's minimum only when
  repeated to agreement, so it serves as a start for, or a fallback from, the
  whole solve, not a replacement.
- **Local adjustment during growth.** Growth can already adjust a window of
  the most recent images (`ba_window`), with periodic anchor adjustments of a
  covisibility-spread subset capped at 150 images (`anchor_every`), and it
  finishes on a spread subset capped at 120
  ([core/geometry/grow-reconstruction.md](../core/geometry/grow-reconstruction.md)).
  The dense cluster covisibility those subsets read is built only up to 4096
  images ([core/features/cluster-covisibility.md](../core/features/cluster-covisibility.md)).
  At 10,000 images the finishing adjustment over every image is the place
  the iterative solve is for.

### Risks

- **Conditioning.** B took 449 to 1455 iterations at `λ = 3·10⁻⁵`, where A
  took 26 to 371: about four times as many with the same kind of
  preconditioner, and that with the rank-8 term taken out of it. The kernel
  fixes no gauge ([bundle-adjustment.md §
  Non-goals](../core/geometry/bundle-adjustment.md#non-goals)), so seven
  directions of `S` are held only by the damping where no point constraint
  holds them, and a smaller `λ` gives a larger condition number; the halving
  of A's iterations at `λ = 10⁻³` is consistent with that but does not show
  it. `λ` halves after every accepted step, so it is smallest as a round
  nears its minimum.
- **Non-positive pivots.** Every incomplete Cholesky factor and every band
  wider than two blocks on B needed a diagonal shift. A shift changes only
  the preconditioner, not the solution, but a shift too large slows PCG.
- **Growth with the image count.** How the iteration count grows from 333 to
  10,000 images is not measured. On a video the band's coupling is local, so
  it should grow slowly; on a collection whose images all see one landmark it
  may not.

## Point subsets and stochastic methods

A subset of the points does not shrink `S`, whose width is set by the images
and the released parameters, so it leaves the factorization as it is. It
shrinks the elimination, the normal equations and the linearisation, which
are about three quarters of an iteration in both A and B.

Stochastic first-order methods, which step along the gradient of a random
subset of the residuals, do not suit this problem: the adjustment is a
least-squares problem with a scaled condition number of 3.3·10⁴ to 1.3·10⁶, and
a first-order method needs a number of steps that grows with the condition
number, where a Gauss–Newton step takes the curvature into account. They also
reach the minimum only as their step length goes to zero.

What can save time is a **spread subset for the early iterations**: the first
iterations of the first round run on a subset chosen by
`select_point_subset_of_tracks` with `PointOrder::Spread` and a minimum of
observations in each image
([core/reconstruction/point-subset.md](../core/reconstruction/point-subset.md)),
which can also take only some observations of a long track, and the round
continues on all points to its convergence test. The later rounds run as
today. The minimum is the same, reached by another path. On B, a subset with a
quarter of the observations would make an iteration about 0.9 s rather than
2.2 s; run for half of B's 16 iterations, it would save about 10 s of the
35 s, less whatever extra iterations the full set then takes to settle. That
is an upper estimate, smaller than proposal 1's on calls that race, and
it is the first to try for a call that does not, after proposal 2.

## Open questions

- Where the tighter early-stop rules would have stopped the race above, and
  whether either stops a solve that would have won on the replay's inputs.
- How the normal equations' 0.54 s in B divides between its parts.
- Whether A's elimination now takes 0.2 s or 0.1 s on one input and one load.
- The width at which PCG overtakes the dense solve, with the iteration counts
  and the per-iteration cost of each preconditioner on inputs of 1,000 to
  10,000 images.
- Whether a sparse `S` or the product from `W` is cheaper at those sizes.
- Whether removing the gauge's directions from the iterative solve (holding
  seven parameters, or projecting the gauge out of each PCG iterate) lowers
  the iteration count enough to matter. Holding parameters changes the
  solution only along the gauge, which no residual reads, but it is a change
  to the kernel's interface that the direct solve does not need.

## Steps

1. Measure the parts of the normal equations and A's elimination again, on one
   input and under one load, and record the walking video's race
   trajectories with the `scanlines_race` example.
2. Replay the two tighter early-stop rules on those trajectories and on the
   existing replay inputs; adopt one if it makes no wrong stop.
3. Compute `image_info_blocks` once per round; split the elimination's lens
   task. Both bit for bit, checked with the kernel's parity runs.
4. Build PCG with the Woodbury split, the covisibility order, and the band and
   threshold preconditioners, behind the width switch set so that no solve of
   the test data or the walking video changes; measure on larger inputs.
5. The product without `S`, once an input exists where the dense `S` no longer
   fits.
6. A spread subset for the first round's early iterations, judged by the kept
   sets and final states against today's.
