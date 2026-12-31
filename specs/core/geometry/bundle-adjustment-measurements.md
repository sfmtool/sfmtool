# Bundle Adjustment Measurements

This file records the measurements behind the free-point choices of
[bundle-adjustment.md](bundle-adjustment.md#free-points-inverse-depth-and-the-storage-decision),
and, in its last four sections, those behind the regularization and the
step-guard retry of a released spline, those behind its trend regularization
and reach rule, those behind the per-image release of each image's focal and
principal point, and those behind each image's radial correction and
rolling-shutter rates. Two sections time the parallel Schur
elimination and a cancellation inside the damping ladder, and the one-triangle
elimination and Cholesky factorization that replaced that elimination and
LU. Later sections measure the defaults of the passes and the decision steps
that decide inclusion between solves, the callers moved to the passes, and
the consensus start that holds the passes from a start placed through
mismatches, the guard's sparing and the set-aside floor of growth's
adjustments and of the passes' other callers, the poses the set-aside
observations of an image agree on, the floor of the damping, and, in the last
two sections, the point a camera turns about and where a damping ladder ends.
The sections before those two were measured with a camera's rotation turning it
about the world's origin, and all but the last with a damping ladder of at most
twelve rungs.
Under `FreePointPolicy::CROSS` the bundle adjustment solves every free point in
inverse depth and decides once, at the end of the solve, whether it is stored as
a position or as a direction, by the point-or-bearing test at the noise level
the final round's residuals measure. The alternative measured here, called *the
crossing between rounds*, carried each free point as a position or a direction
for a whole round and re-decided it on the test between rounds; the kernel no
longer has it. The measurements were taken when the inverse-depth solve
replaced it (#709) and when it became the default (#739). They compare the two,
and the inverse-depth solve with the crossing off, on the seoul bull, seattle,
dino and Kerry Park reconstructions and ground truths and on synthetic scenes,
and they bear on where the decision is read, on the anchor, on what `converged`
reports, and on cost. Starts are named by the perturbation of the poses (for
example "1° and 5%", of the camera extents) and the keypoint noise added.

Most sections were measured before the passes, when the adjustment ran in
rounds under a trim schedule: before each round it left out the observations
whose residual was over the round's trim, and every round after the first
re-triangulated the points. *The default schedule* is the one it ran by
default, a 50 px trim at a 5 px loss scale, then 12 px at 2 px, then 4 px at
1 px, and a round written `[(12, 2)]` is one round at a 12 px trim and a 2 px
loss scale. The kernel no longer has a schedule; the sections describe the
runs as they were taken.

## The crossing between rounds

The crossing between rounds carried each free point as a position or a
direction for a whole round and re-decided it on the test between rounds. It
was rejected because the geometry of a round was then solved with the point in
the representation it had, and the solve fitted that representation: over ten
cameras and 300 points with 0.76 px of noise, a track
1,500 units out whose rays score 33 at the true poses scores 38 at the end of a
solve that starts it finite and 6 at the end of one that starts it as a
direction, so a borderline track keeps the representation it starts with, and
over six cameras and 40 points one round bends the poses by up to half a degree
to fit a far track as whichever it is given. A marginal track needs several
rounds to settle (on a Kerry Park solve with 1 px of keypoint noise the points
changing at each of the seven re-estimations of an eight-round schedule are
137, 39, 26, 14, 7, 6 and 7). And a round that stops on its iteration budget
far from convergence measures a level that is mostly pose error, makes points
with a depth directions at it, and the next round bends the poses to fit them:
on the Kerry Park solve with five iterations a round, from poses perturbed by
1° and 5% of the camera extents and 1 px of keypoint noise, the first
re-estimation measures 3.1 px and makes 633 of its 886 points directions, and
the solve ends with 658 directions and a median residual of 2.03 px, against
1.05 px with the crossing off.

The same happens on the synthetic scene of the kernel's test
`an_unconverged_round_keeps_points_with_depth`, whose thirty points 250 to 395
units out carry a depth at the converged level but not at three pixels: with
three iterations a round, the crossing between rounds made at least 25 of them
directions at its first re-estimation.

In inverse depth `ρ = 0` is a value the solve can reach, so a point carries no
representation through a round and the poses are not fitted to one chosen
before it; a far
point stays well conditioned because its inverse depth is close to linear in
the observations; and nothing is decided at a round boundary, so a rough round
cannot demote anything. Over 24 far tracks spanning the threshold in each of
four noise draws on the ten-camera scene above (96 tracks, 0.81 px of noise),
the verdict at the result agrees with the verdict at the true poses on 85
tracks solved in inverse depth, on 83 carried as positions and on 74 carried as
directions; the scores read at the result move from those at the true poses by
−7.2 to +13.7 on average per draw in inverse depth and by −11.8 to −13.6 when
carried as directions.

## Translation observability in inverse depth

**Translation observability needs only the pinning directions already had.** For
`ρ > 0` the translation column is the Euclidean point's (`ρ·J` at `p̃ = ρ·p_cam`
is `J` at `p_cam`), and the Schur complement is invariant under an invertible
reparametrisation of a point, so the reduced camera system is the Euclidean one
up to the Marquardt damping. Measured at the first linearization of the first
round, where both parametrisations read the same state, the translation blocks
of the reduced system agree to the printed digits for the images observing the
most far points (on the Kerry Park solve with 1 px of keypoint noise up to 30%
of an image's observations on points more than fifty times farther from their
anchor than the camera is), with smallest-to-largest eigenvalue
ratios of 0.09 to 0.65. Only `ρ = 0` exactly makes the column zero, and that is
the case the existing pin covers; no damping that reads the column's size is
needed.

## Re-reading the anchor every round

**The anchor is re-read at the start of every round.** The anchor only chooses
the parametrisation, but the bound at `ρ = 0` and the singularity at the anchor
are places a point cannot move through, and an anchor left at the input poses
can sit away from cameras a rough start has moved. Because the re-estimation
reads a position between rounds anyway, `ρ` keeping its meaning across rounds
buys nothing. Measured on the default schedule, the two choices store the same
representation for every point, and agree on the median residual to 0.001 px,
on every start up to 1° and 5% on the seoul bull ground truth, the Kerry Park
solve and the seoul bull `sift_files` solve. From 4° and 20% on the
Kerry Park solve, at 200 iterations a round, where both converge, the anchor at
the input poses stops the second round after 17 iterations and the result keeps
3,002 observations under 4 px, with 165 directions and 9 points disagreeing with
the test at the converged level; re-anchored, the second round runs 102
iterations further and the result keeps 3,120 (3,016 with the crossing off),
with 147 directions and none disagreeing.

## Deciding at the end of an unconverged solve

**The decision is read at the end of an unconverged solve too.** A final round
that stops on its iteration budget measures a level that still carries pose
error, which errs toward a direction, and `converged: false` says so. Not
deciding was measured as the alternative, storing each point as the solve left
it. On the Kerry Park solve from 1° and 5% with 1 px of keypoint noise,
counting the points whose stored representation disagrees with the test at the
converged level of 0.77 px:

| Iterations a round | Final level (px) | Decided: dirs, disagree, median (px) | Not decided | Crossing between rounds | Crossing off: disagree, median |
|---|---|---|---|---|---|
| 5 | 1.00 | 225, 74, 1.17 | 8, 155, 0.96 | 658, 434, 2.03 | 116, 1.05 |
| 10 | 0.85 | 185, 34, 1.01 | 8, 151, 0.87 | 537, 303, 1.54 | 115, 1.00 |
| 20 | 0.77 | 155, 1, 0.90 | 1, 155, 0.77 | 222, 17, 0.90 | 136, 0.78 |
| 40 (converges) | 0.77 | 158, 1, 0.90 | 1, 158, 0.77 | 218, 16, 0.90 | 155, 0.77 |
| 60, from 4° and 20% (converges) | 0.77 | 149, 5, 0.89 | 1, 151, 0.77 | 265, 53, 0.96 | 176, 0.84 |

"Not decided" is the same solve with the decision skipped, and the crossing
between rounds is the alternative of
[The crossing between rounds](#the-crossing-between-rounds). Deciding is
closer to the converged answer at every budget. The solve's own `ρ` makes few
points directions, because noise puts the best `ρ` of a far point above zero
about half the time, so leaving it undecided keeps nearly every far point
finite. The 20-iteration run does not meet the convergence test, though its
level has already settled at the converged one, so a rule that decided only
after convergence would leave it undecided. No budget brings back the mass
demotion of the crossing between rounds: at five iterations the decision makes
225 of the 886 points directions, against 658, and the median residual is
1.17 px, against 2.03.

## Unconverged ends at the default budget

**At the default budget an unconverged end is rare, and its level is the
converged one.** Every caller runs 60 iterations a round. Measured through the
reconstruction-level adjustment, which is what `sfm xform --bundle-adjust` and
the viewer's Bundle Adjust run, with each camera's focal and distortion released
where its model admits them, over thirteen inputs -- the incremental and global
solves of `seoul_bull_sculpture`, `seattle_backyard`, `kerry_park` and
`dino_dog_toy` converted to embedded patches and a spline camera
(`SFMTOOL_FISHEYE` for Kerry Park, `SFMTOOL_PINHOLE` for the others), the Kerry
Park global solve after `--find-points-at-infinity`, the Kerry Park ground
truth, the seoul bull
ground truth, the Kerry Park solve and the seoul bull `sift_files` solve -- each
clean and from poses perturbed by 0.2° and 1%, 1° and 5%, and 4° and 20% of the
camera extents with 1 px of keypoint noise: 48 of the 52 solves run (four from
4° and 20% exit degenerate), 6 of those end with an unconverged final round,
none of them from a clean start, and in 5 more an earlier round stops on its
budget and the final round converges. Each unconverged end is compared with the
same input solved at 3,000 iterations a round, where every round converges:

| Input | Start | Level, decided / converged (px) | Directions, decided / converged | Disagree | Disagree at the converged level |
|---|---|---|---|---|---|
| seoul bull global solve | 0.2° and 1% | 0.823 / 0.825 | 0 / 3 | 3 | 3 |
| dino incremental solve | 0.2° and 1% | 1.082 / 1.087 | 1 / 5 | 6 | 6 |
| Kerry Park global solve, points at infinity found | 1° and 5% | 0.733 / 0.733 | 735 / 737 | 2 | 2 |
| Kerry Park global solve, points at infinity found | 4° and 20% | 0.311 / 0.311 | 532 / 532 | 0 | 0 |
| seoul bull `sift_files` solve | 4° and 20% | 0.693 / 0.705 | 34 / 34 | 6 | 6 |
| seoul bull ground truth | 4° and 20% | 0.672 / 0.670 | 5 / 15 | 12 | 12 |

"Disagree" counts the free points whose stored representation differs from the
converged solve's, and the last column the same count when the unconverged state
is decided at the converged solve's level. The levels agree to within 2%, and
deciding at the converged level changes no point, so where the two answers
differ it is because the poses and points differ, not the level. The three from
4° and 20% are solves that failed: their final rounds keep 476 of 4,172, 732 of
3,007 and 552 of 1,277 observations, and their 3,000-iteration references
failed too (median residuals of 48.2 px on the seoul bull ground truth,
165 px on the seoul bull `sift_files` solve and 12.5 px on the Kerry Park
global solve with points at infinity), so those three rows compare two failed
states.

## Collapsed solves that report convergence

**`converged` reports the iteration budget, not success.** It says whether the
final round met its convergence test, and a solve that has collapsed meets it as
readily as one that has recovered. Of the 48 solves of
[Unconverged ends at the default budget](#unconverged-ends-at-the-default-budget), 8 more report
`converged: true` from a collapsed state, and their points are decided all the
same:

| Input | Start | Final round keeps | Median residual, crossing on (px) | Directions | Crossing off (px) |
|---|---|---|---|---|---|
| seoul bull incremental solve | 4° and 20% | 20 of 3,258 | 106.7 | 2 | 89.8, 227 points deleted |
| seoul bull global solve | 1° and 5% | 63 of 2,921 | 92.1 | 13 | 50.6, 243 points deleted |
| dino incremental solve | 1° and 5% | 587 of 85,805 | 322.7 | 0 | 249.9, 1,139 points deleted |
| dino global solve | 1° and 5% | 100 of 81,324 | 311.1 | 0 | degenerate exit |
| seattle incremental solve | 4° and 20% | 2,257 of 14,448 | 18.1 | 77 | 0.95, 205 points deleted |
| seattle global solve | 4° and 20% | 909 of 14,386 | 27.8 | 48 | 2.31, 233 points deleted |
| Kerry Park global solve | 4° and 20% | 724 of 2,797 | 9.2 | 163 | 51.3 |
| Kerry Park ground truth | 4° and 20% | 640 of 3,767 | 14.8 | 22 | 19.3 |

The Kerry Park incremental solve from 1° and 5% is borderline (30 of 70 kept,
3.69 px; 5.39 px off). A collapse shows in the final round's kept count and the
median residual, not in `converged`. It is not specific to the crossing: with
the crossing off the same starts collapse in six of the eight, and reach 0.95
and 2.31 px only on seattle, in a draw the five-draw table under
[Rough starts with the lenses released](#rough-starts-with-the-lenses-released)
shows to be the one of five where that happens.

Growth's adjustments end converged in every case measured, all 49 of them, on
the tracks of the seoul bull, seattle and dino incremental solves, each camera
of the Kerry Park global solve, the Kerry Park solve and the first camera of the
Kerry Park ground truth. `rotation_init` validates no rotation
edge on any of these inputs, which have no far field; on the binding tests'
synthetic far-field scene its finishing adjustment converges for each of four
seeds.

## Remedies at short budgets

**Remedies, measured where budgets are short.** An unconverged end changes the
answer only at budgets well under the default. From 1° and 5% with 1 px of
keypoint noise, at 5, 10 and 20 iterations a round, each candidate rule is
compared with the converged solve of the same input, counting disagreements as
above:

| Input | Iterations | Level / converged level | As decided | At the converged level | At the previous round's level | At a robust level | No demotion | One more final round | Not decided |
|---|---|---|---|---|---|---|---|---|---|
| Kerry Park solve | 5 | 1.30 | 106 | 91 | 236 | 104 | 161 | 87 | 165 |
| Kerry Park solve | 10 | 1.10 | 78 | 81 | 159 | 94 | 161 | 70 | 163 |
| Kerry Park solve | 20 | 1.00 | 14 | 14 | 11 | 79 | 161 | 13 | 160 |
| Kerry Park global solve | 5 | 1.51 | 192 | 160 | 356 | 160 | 137 | 181 | 150 |
| Kerry Park global solve | 10 | 1.18 | 121 | 114 | 168 | 115 | 137 | 115 | 145 |
| Kerry Park global solve | 20 | 1.01 | 44 | 42 | 52 | 65 | 137 | 27 | 135 |
| Kerry Park ground truth | 5 | 1.56 | 10 | 4 | 20 | 5 | 15 | 19 | 26 |
| Kerry Park ground truth | 10 | 1.81 | 12 | 2 | 18 | 5 | 15 | 14 | 25 |
| Kerry Park ground truth | 20 | 1.18 | 2 | 0 | 15 | 0 | 15 | 13 | 25 |
| seoul bull `sift_files` solve | 5 | 1.46 | 9 | 2 | 25 | 2 | 0 | 3 | 0 |
| seoul bull `sift_files` solve | 10 | 1.25 | 2 | 1 | 16 | 1 | 0 | 2 | 0 |
| seoul bull `sift_files` solve | 20 | 1.00 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | | | 590 | 511 | 1,076 | 630 | 939 | 544 | 994 |

"As decided" is the kernel's rule, the final round's measured level. "At the converged level" decides the same state
at a level no solve can know before it converges, and shows how much of the
error the level accounts for; it is not a bound, and a rule that reads another
level does better than it in a few rows. "At the previous round's level" decides
at the level measured at the end of the second round, "at a robust level" at
1.4826 times the median absolute per-axis residual over the observations the
final round kept, "no demotion" keeps a position every free point handed in as a
position, "one more final round" runs the last schedule round again from where
the solve stopped, at the same budget, and decides there, and "not decided"
stores the solve's own `ρ`. What the table shows:

- **The level is the smaller part of the error.** Deciding at the converged
  level takes the total from 590 disagreements to 511. Those 511 come from
  deciding at poses and points that are not yet the converged ones, which no
  level corrects.
- **The previous round's level is higher**, its trim being wider and its poses
  rougher, and makes more directions: 1,076.
- **A robust level is lower than the converged one even where the level has
  settled** (0.59 to 0.61 px on the two Kerry Park inputs at 20 iterations,
  whose levels are within 1% of the converged 0.77, though the solves have not
  converged): the residuals have heavier tails than a Gaussian, whose spread
  the median-based estimate assumes. It makes far points finite that the
  converged solve stores as directions, 79 against 14 on the Kerry Park solve at
  20 iterations.
- **Not demoting is right only where the converged solve makes no direction.**
  It agrees on the seoul bull `sift_files` solve. On the two Kerry Park solves
  it leaves every one of the 161 and 137 converged directions finite at every
  budget, and on the Kerry Park ground truth, whose 9 bearings are handed in as
  directions, it leaves finite the 15 points the converged solve demotes. It
  is the asymmetric guard the point-or-bearing work measured and rejected, and
  it fails here for the same reason.
- **One more final round** removes 46 disagreements in all, at 0.01 to 0.30 s,
  converges in 1 of the 12 runs, and is worse than deciding on the Kerry Park
  ground truth. On the
  seoul bull global solve from 1° and 5%, which collapses to between 63 and 92
  kept observations at these budgets, it raises the disagreements from 0 to 3 to
  between 86 and 117, and at the default budget, on the Kerry Park global solve
  with points at infinity from 4° and 20%, from 0 to 441. A run to convergence
  is what it approximates, and that is a larger `max_iters`, which is the
  caller's to choose.

So the decision is read at the final round's measured level whether or not that
round converged, `converged: false` and the progress line saying when it did
not. At the default budget the level of an unconverged end is the converged
level; at budgets short enough that it is not, what remains is the unconverged
state, which only more iterations change.

## Rough starts with the lenses released

**Rough starts with the lenses released.** The crossing changes which rough
starts the reconstruction-level adjustment recovers from, in both directions,
and with every lens released neither setting recovers reliably from 4° and 20%.
Over five perturbation draws each, the median residual after the solve with the
crossing on and off:

| Input | Start | Crossing on (px) | Crossing off (px) |
|---|---|---|---|
| dino global solve | 0.2° and 1% | 1.62 to 2.71 | 5.20 to 32.98 |
| Kerry Park global solve | 1° and 5% | 0.89, 2.40, 2.13, 1.41, 2.13 | 3.80, 0.94, 1.07, 0.78, 3.39 |
| Kerry Park global solve | 4° and 20% | 3.18 to 16.03 | 28.20 to 151.61 |
| Kerry Park ground truth | 4° and 20% | 14.83 to 58.12, lower in four draws | 19.34 to 92.67 |
| seattle incremental and global solves | 4° and 20% | 18.06 and 27.81 in the first draw; 19.16 to 120.48 in the others | 0.95 and 2.31 in the first draw; 26.19 to 70.12 and one degenerate exit in the others |
| seoul bull incremental solve | 1° and 5% | 0.81 to 1.10 in three draws; 22.3 and 22.5 in two | 0.82 in three draws; 20.3 and 32.5 in two |

With the lenses held, the first seattle draw recovers with the crossing on as
well (1.11 and 0.99 px, against 0.93 and 0.90 off).

## Disagreements left at a converged end

**What the crossing left at a converged end, inverse depth does not.** From 4°
and 20% the Kerry Park result disagrees with the test at the converged level on
5 points at 60 iterations and on 3 at 200 (both converge, at the level of
0.77 px), where the crossing between rounds left 53 and 35. Read at the
result's own measured level, which is what `sfm analyze --depth-reliability`
lists, the counts are 35 and 50: that level is the stored measure over every
observation, and the 13 observations over 4 px, which the adjustment's last
trim left out and the stored measure's gate passes, raise it to 0.86 and
0.89 px, where the decision read the 0.77 px of the observations it solved on.

## Cost

**Cost is the solve's own.** The crossing changes how many iterations the
rounds take, not what an iteration costs. Seconds, best of five runs alternating
crossing off and on (three for the 1° and 5% starts and for dino growth, seven
for `rotation_init`), on the inputs above:

| Caller | Input | Off (s) | On (s) | On / off |
|---|---|---|---|---|
| reconstruction-level adjustment | seoul bull incremental solve | 0.169 | 0.151 | 0.89 |
| reconstruction-level adjustment | seoul bull global solve | 0.292 | 0.471 | 1.62 |
| reconstruction-level adjustment | seattle incremental solve | 0.904 | 0.746 | 0.83 |
| reconstruction-level adjustment | seattle global solve | 0.668 | 0.456 | 0.68 |
| reconstruction-level adjustment | Kerry Park global solve | 0.225 | 0.120 | 0.53 |
| reconstruction-level adjustment | Kerry Park global solve, points at infinity found | 0.180 | 0.255 | 1.42 |
| reconstruction-level adjustment | dino incremental solve | 11.903 | 8.852 | 0.74 |
| reconstruction-level adjustment | dino global solve | 9.965 | 5.480 | 0.55 |
| reconstruction-level adjustment | Kerry Park ground truth | 0.400 | 0.226 | 0.57 |
| reconstruction-level adjustment | Kerry Park solve | 0.110 | 0.053 | 0.48 |
| reconstruction-level adjustment | seoul bull `sift_files` solve | 0.042 | 0.030 | 0.72 |
| reconstruction-level adjustment | seoul bull ground truth | 0.033 | 0.021 | 0.64 |
| reconstruction-level adjustment, from 1° and 5% | Kerry Park solve | 0.516 | 0.394 | 0.77 |
| reconstruction-level adjustment, from 1° and 5% | Kerry Park ground truth | 1.216 | 1.397 | 1.15 |
| reconstruction-level adjustment, from 1° and 5% | Kerry Park global solve | 0.156 | 0.418 | 2.68 |
| reconstruction-level adjustment, from 1° and 5% | seattle global solve | 1.516 | 1.833 | 1.21 |
| `grow_reconstruction` | seoul bull incremental solve | 0.339 | 0.295 | 0.87 |
| `grow_reconstruction` | seattle incremental solve | 2.445 | 2.103 | 0.86 |
| `grow_reconstruction` | Kerry Park solve | 0.745 | 0.515 | 0.69 |
| `grow_reconstruction` | Kerry Park ground truth, first camera | 0.418 | 0.180 | 0.43 |
| `grow_reconstruction` | dino incremental solve | 46.658 | 27.771 | 0.60 |
| `rotation_init` | synthetic far-field scene, four seeds | 0.059 to 0.432 | 0.056 to 0.430 | 0.92 to 1.03 |

`rotation_init` has no opt-out, so its "off" column was timed through a switch
built for the measurement and not kept.

Timed round by round, an iteration costs the same in either parametrisation:
3.4 ms off and 3.6 ms on for the seoul bull global solve, and 1.198 s and
1.209 s for the 11 iterations of the first round of the dino global solve. The
re-estimation under the crossing costs 0.08 to 0.09 s a round on the dino global
solve, against 0.03 off, and the decision 0.015 s. The slower runs take more
iterations: the seoul bull global solve takes 59, 16 and 17 iterations a round
off and 60, 60 and 17 on; the Kerry Park global solve with points at infinity,
13, 11 and 11 off and 28, 6 and 9 on; the seattle global solve from 1° and 5%,
39, 11 and 36 off and 53, 22 and 24 on; the Kerry Park ground truth from 1°
and 5%, 29, 25 and 37 off and 25, 33 and 55 on. The dino global solve saves the same
way, with 11, 32 and 34 off and 11, 6 and 26 on. The Kerry Park global solve
from 1° and 5% takes longer because its second round runs the whole budget and
the solve recovers, to 0.886 px, where with the crossing off that round stops
after 15 iterations and the solve ends at 3.797 px. The time is spent on the
path the solve takes rather than on any step the crossing adds, so the
crossing's own work holds nothing to remove.

## The default schedule against the crossing between rounds

The default schedule over the four inputs of the point-or-bearing work, clean
and degraded (poses perturbed by 0.2° and 1% of the camera extents, 1 px of
keypoint noise, both, and 1° and 5% with 1 px), and the same 1° and 5% start
with five iterations a round, every free point crossing and the focal held.
"Disagree" counts the points whose stored representation the test at the
result's own measured noise disagrees with; "dirs" are the directions in and
out. Every default-iteration run converges.

| Input | Start | Between rounds: dirs, disagree, median (px) | Inverse depth: dirs, disagree, median (px) |
|---|---|---|---|
| Kerry Park ground truth | clean | 9 → 9, 0, 0.167 | 9 → 3, 0, 0.165 |
| Kerry Park ground truth | 1 px keypoints | 9 → 12, 0, 1.016 | 9 → 12, 0, 1.022 |
| Kerry Park ground truth | 0.2° and 1%, 1 px | 9 → 12, 1, 1.018 | 9 → 12, 1, 1.021 |
| Kerry Park ground truth | 1° and 5%, 1 px | 9 → 12, 1, 1.018 | 9 → 12, 1, 1.019 |
| seoul bull ground truth | clean | 14 → 14, 0, 0.256 | 14 → 13, 0, 0.254 |
| seoul bull ground truth | 1 px keypoints | 14 → 14, 0, 0.913 | 14 → 14, 0, 0.913 |
| seoul bull ground truth | 0.2° and 1%, 1 px | 14 → 14, 0, 0.911 | 14 → 14, 0, 0.912 |
| seoul bull ground truth | 1° and 5%, 1 px | 14 → 14, 1, 0.921 | 14 → 14, 0, 0.925 |
| Kerry Park solve | clean | 0 → 0, 0, 0.173 | 0 → 0, 0, 0.173 |
| Kerry Park solve | 1 px keypoints | 0 → 174, 27, 0.863 | 0 → 134, 7, 0.869 |
| Kerry Park solve | 0.2° and 1%, 1 px | 0 → 213, 34, 0.892 | 0 → 161, 2, 0.899 |
| Kerry Park solve | 1° and 5%, 1 px | 0 → 218, 33, 0.897 | 0 → 161, 10, 0.901 |
| seoul bull `sift_files` solve | every start | 0 → 0, 0 | 0 → 0, 0 |
| Kerry Park ground truth | 1° and 5%, 5 iterations | 9 → 43, 78, 3.75 | 9 → 27, 83, 1.39 |
| seoul bull ground truth | 1° and 5%, 5 iterations | 14 → 24, 114, 4.29 | 14 → 13, 87, 1.51 |
| Kerry Park solve | 1° and 5%, 5 iterations | 0 → 658, 58, 2.03 | 0 → 225, 272, 1.17 |
| seoul bull `sift_files` solve | 1° and 5%, 5 iterations | 0 → 75, 228, 6.29 | 0 → 9, 276, 2.81 |

On the converged Kerry Park runs the disagreements fall from 27 to 34 to 2 to
10, and the directions from 174 to 218 to 134 to 161: the crossing between
rounds left marginal far points still settling as directions when the three
rounds ended, and inverse depth settles them within the rounds. The
disagreements on the converged degraded runs are read at the result's own
level, a little above the level the decision read; at the decision's level
every converged run in the table agrees with the test on every point. On the
clean Kerry Park ground truth the solve makes 6 of its 9 bearings finite
(156, 157, 176, 268, 269 and 270), where the crossing between rounds makes
none. The six score 9 to 16 at the input, 9 to 16 after the solve that carries
them as directions, and 28 to 34 after the one that carries them in inverse
depth. They are depth
the capture supports. Rebuilt synthetically on the Kerry Park ground truth's
own geometry -- its poses, lenses and finite points, with the observation
patterns of its 9 bearings repeated five times (45 far tracks) and 0.21 px of
noise, over four draws (ten for the tracks truly at infinity) -- tracks that
are truly at infinity are made finite by the inverse-depth solve in 0 of 450
cases (mean score 0.5 to 1.8, against 0.2 to 1.1 at the true poses). Tracks
truly 2,500 m out score about 37.9 to 42.8 at the true poses and 41.3 to 46.1
after the inverse-depth solve, which makes 166 of 180 finite, but about 3.8 to
4.6 when carried as directions: the crossing between rounds makes 2 of 180
finite and the crossing off 0. At 5,000 m 9 of 180 are finite at the true
poses and 26 of 180 after the inverse-depth solve. A lens error moves the
scores of true bearings further in inverse depth than when they are carried as
directions: with the focal 1% off, the mean score of the truly infinite tracks
is about 58 to 66 against about 35 under the crossing between rounds, and 1 of
180 is made finite; with it 0.3% off, the mean score is about 7 to 9 against
about 4, and none is made finite. The five-iteration
disagreements are read at the result's own level, which unconverged poses put
at 3.1 to 12 px on the three inputs other than the Kerry Park solve, a level at
which the test calls most points bearings; the decision's level, read over the
observations the final round kept, is 1.0 to 1.3 px there. Those runs leave 28
to 315 points unscored, each in the representation it was handed in with. No input produced a
`NaN` point.

## A weakly supported spline tail

These measurements are behind the tail regularization of a released spline,
the rule that the penalty places a coefficient no observation supports, and
the held-distortion retry at the step guard
([bundle-adjustment.md](bundle-adjustment.md) § "The solve"), and they were
taken with the second-difference penalty alone: the trend regularization,
which is the default, was off, as `bspline_trend: None` turns it off. The same
`dino_dog_toy` releases and tail fixture runs under the default are in
[The trend regularization](#the-trend-regularization), beside these. They were taken
on a reconstruction of the `dino_dog_toy` images through one `SFMTOOL_PINHOLE`
camera: `f ≈ 1459.3`, 2040 × 1536 pixels, 20 spline coefficients,
`bspline_rho_max = 0.8635`. The adjustment ran the default schedule
`[(50, 5), (12, 2), (4, 1)]` (trim px, loss scale) through the Python binding,
`EditedReconstruction(SfmrReconstruction.load(path)).bundle_adjust(...)`, which
gives the viewer's Bundle Adjust result exactly. The reconstruction is kept
locally and not checked in; rerunning these tables on it is the manual check
of a change to the spline release. A is the reconstruction before the
release, and B is what
releasing A's focal and distortion under the default schedule gave before
either change.

**The tail has almost no support.** With 20 coefficients there are 19 knot
spans over `[0, ρ_max]`. Of the 17,575 kept observations, the last coefficient,
`c19`, is touched by 1 (at `ρ = 0.849`, the outermost); `c18` by 23; `c17` by
134; `c16` by 412. The outermost twentieth of the radius holds 1 of the 17,575
observations, so the last span is nearly empty at any knot count, and the end
of the curve has behaved poorly across several knot counts. A's last three
coefficients are 0.0163, −0.0075 and 0.0601,
and its end slope `1 + δ'(d_max)` is 5.47.

**Without either change.**

| Start | Release | Schedule | Median residual (px), before → after |
|-------|---------|----------|--------------------------------------|
| A | held | default | 0.674 → 0.674 |
| A | focal | default | 0.674 → 0.674 |
| A | focal + distortion | default | 0.674 → 0.7928 |
| A | focal + distortion | `[(50, 5)]` only | 0.674 → 0.798 |
| A | focal + distortion | `[(12, 2)]` only | 0.674 → 0.751 |
| A | focal + distortion | `[(4, 1)]` only | 0.674 → 0.667 |
| B | focal + distortion | default | 0.7928 → 0.7928 |
| B | held | default | 0.7928 → 0.678 |

Every released run, whatever the schedule, ends with the last three
coefficients near 0.0125, 0.0225 and 0.0073 and an end slope of about 0.01,
where the monotonicity limit is 0. Read on a grid, the slope falls from about
1.06 at `ρ = 0.795` to about 0.57 near `ρ = 0.852`, inside the imaged field
(the far corner is at `ρ ≈ 0.875`). B's residuals are worse than A's at every
radius, including the centre, where the spline cannot act: the median in the
innermost radial bin rises from 0.52 to 0.59 px, while the mean radial bias
got smaller. So the release did not make the lens curve worse at the centre;
it stopped the poses and points from converging. The coefficient fitted to
one observation drives the end of the curve to the limit, the guard then
rejects every joint step, the damping rises until the tiny-step test fires,
and the round reports convergence with the poses and points unsettled.

**With the tail regularization alone** (`SMOOTHING = 1e-6`, the refit's
weight):

| Start | Release | Schedule | Median residual (px), before → after | Last three coefficients | End slope |
|-------|---------|----------|--------------------------------------|-------------------------|-----------|
| A | focal + distortion | default | 0.674 → 0.6775 | 0.0130, 0.0160, 0.0156 | 0.98 |
| A | focal + distortion | `[(50, 5)]` only | 0.674 → 0.7987 | 0.0125, 0.0225, 0.0073 | 0.013 |
| A | focal + distortion | `[(12, 2)]` only | 0.674 → 0.7497 | 0.0123, 0.0225, 0.0073 | 0.013 |
| A | focal + distortion | `[(4, 1)]` only | 0.674 → 0.6664 | 0.0137, 0.0160, 0.0168 | 1.05 |
| B | focal + distortion | default | 0.7928 → 0.6782 | 0.0130, 0.0159, 0.0155 | 0.97 |
| B | held | default | 0.7928 → 0.6776 | unchanged | 0.000 |

The single-stage medians are the schedule's, not the release's: with nothing
released, A goes to 0.7991 under `[(50, 5)]` alone and to 0.7500 under
`[(12, 2)]` alone, and with the focal alone released to 0.7990 and 0.7497. So
those rows measure the stall by their end slopes, not their medians.

**With both changes.** "Final round" is how the final round ended (see
[bundle-adjustment.md](bundle-adjustment.md) § "The solve", "Termination"):

| Start | Release | Schedule | Median residual (px), before → after | Last three coefficients | End slope | Final round |
|-------|---------|----------|--------------------------------------|-------------------------|-----------|-------------|
| A | held | default | 0.674 → 0.674 | unchanged | 5.47 | converged |
| A | focal + distortion | default | 0.674 → 0.6761 | 0.0130, 0.0164, 0.0159 | 0.97 | converged |
| A | focal + distortion | `[(50, 5)]` only | 0.674 → 0.7990 | unchanged | 5.47 | settled at the guard |
| A | focal + distortion | `[(12, 2)]` only | 0.674 → 0.7496 | 0.0123, 0.0224, 0.0074 | 0.019 | settled at the guard |
| A | focal + distortion | `[(4, 1)]` only | 0.674 → 0.6664 | 0.0137, 0.0160, 0.0168 | 1.05 | converged |
| B | focal + distortion | default | 0.7928 → 0.6760 | 0.0131, 0.0163, 0.0158 | 0.97 | converged |
| B | held | default | 0.7928 → 0.6776 | unchanged | 0.000 | converged |

Under the default schedule the release from A ends 0.002 px above A's median,
and B released again ends at 0.6760, below B held; neither reaches A's own
median, so a release is not guaranteed to end at or below the held
adjustment's median. Under `[(12, 2)]` alone the round still ends at the
monotonicity limit, and now says so. Under `[(50, 5)]` alone the spline does
not move: the round takes 8 held steps and no full step, because from an end
slope of 5.47 the full step at each iteration's `λ` overshoots past the limit,
the held step at that `λ` is accepted and halves `λ`, and the next full step
overshoots further. The default schedule's first round does the same; its
second takes 5 full and 13 held steps and settles at the guard, and its third
converges on 23 full steps.

**The synthetic tail fixture.** The tests of
[bundle-adjustment.md](bundle-adjustment.md) § "Testing requirements" ("A
weakly supported spline tail") use this case scaled down: `f = 250`, 10 images,
a 20-coefficient spline over `[0, 0.835]`, at most 1, 3, 12 and 30
observations in the last four knot spans, ±0.3 px of noise, and A's last three
coefficients as the start (end slope 5.61), with the poses and points settled
with the lens held. The runs below release the focal and the spline under the
default schedule, over 20 noise draws (seeds 3, 7, 11, 19, 23, 31, 41, 53, 61,
77, 89, 101, 127, 151, 199, 211, 307, 401, 509 and 1009) at 1000, 1500 and
2000 points, 60 runs in all.

At 1500 points and seed 77, without either change the release ends with an
end slope of 0.000 and reports the final round converged, while the median
falls from 0.1568 to 0.1525 px, so on this scene the median does not show the
stall. With the tail regularization alone, and with both changes, it ends at
an end slope of 1.57, converged, at 0.1530 px.

*A coefficient that gained support within a round ran away.* With both
changes but with a coefficient released in every linearization where it had
support, the tail ran away on 5 of the 60 runs: the last coefficient to
32,152 (1000 points, seed 101), 69,425 (seed 199) and 5.3 million (2000
points, seed 307), and the last two to 1.74 and 4.16 (1000 points, seed 509,
end slope 166) and 0.596 and 1.342 (2000 points, seed 19, end slope 52). On
1000 points and seed 101 the outermost observation sits at `ρ = 0.7943`,
0.003 inside the last span, and the poses and points the round starts from
put it just short of that span: the last coefficient's data diagonal is
exactly 0 at the round's first linearization, so no penalty row includes it,
and 8.5·10⁻⁴ at the second, falling from there, against 6.5·10⁴ for the
coefficient two places before it. Released from the second linearization
with that column and no row, it rose on every accepted step, to 26,913 by the
round's last iteration and 32,152 at its end, and the next round, whose rows
include it, started from a penalty cost of 7.2·10⁹. With such a
coefficient kept pinned until the next round, as the kernel then did, no
coefficient of the 60 runs was larger than 0.112 in magnitude. The kernel now
gives every coefficient its penalty rows from the round's start, which holds
such a coefficient as it gains support.

*What the 60 runs showed with the coefficient held until the next round.*
These runs left out every penalty row that touched an unsupported
coefficient and held that coefficient at its input.
Every spline comes back monotone, and the median rises by at most 0.0004 px
(1500 points, seed 31) against a held adjustment from the same start. No
final round reports convergence with the end slope under 0.05: the two runs
that end under it, at 0.0001 (1000 points, seed 199) and 0.010 (2000 points,
seed 41), report not converged. The end slope is not bounded away from 0 or
from the start, for two reasons:

- On 12 runs the last coefficient was pinned for the whole solve and kept its
  starting 0.0601 while its neighbours moved, which left an end slope
  between 0.0001 and 9.3 (9.31 at 2000 points and seed 307, 9.12 at 1000
  points and seed 101): a coefficient no data reached held its value.
- On 9 runs the last coefficient had support from the one observation in the
  last span, and its penalty row did not keep the end slope near 1: it ended
  between 0.010 and 0.40 (for example 0.14 at 1500 points and seed 11, 0.18
  at 1000 points and seed 41, both converged). This is the penalty weight.

*With every row kept and the penalty placing an unsupported coefficient.*
This is the kernel's rule: every interior row enters, a coefficient with no
support at the round's start is placed by the penalty, and one that loses its
support within a round keeps its value until the next. Over the same 60 runs
every spline comes back monotone, no coefficient is larger than 0.112 in magnitude (0.1121 at 1000
points and seed 127), and the median rises by at most 0.0004 px against a held
adjustment from the same start (1500 points, seed 31). No final round reports
convergence with the end slope under 0.05: the three runs that end under it,
at 0.0024 (2000 points, seed 151), 0.0053 (2000 points, seed 401) and 0.037
(2000 points, seed 19), report not converged. The end slopes run from 0.0024
to 3.16, and the wild start survives on none of the runs:

- On 17 runs no observation reaches the last span at the end of the solve,
  and the last coefficient continues the two before it in a straight line,
  to a second difference below 10⁻⁸. The end slope is then the continuation's,
  between 0.0053 and 3.16 (3.16 at 1500 points and seed 23, a tail of
  0.0185, 0.0502 and 0.0819; 0.0053 at 2000 points and seed 401, where the
  continuation ends near the monotonicity limit and the round is not
  converged).
- On the 43 runs in which an observation reaches the last span, the end
  slope ends below 0.5 on 11, between 0.0024 and 0.42 (0.14 at 1500 points
  and seed 11, 0.18 at 1000 points and seed 41, both converged, as before).
  This is the penalty weight, kept as a decision for now
  ([bundle-adjustment.md](bundle-adjustment.md) § "The solve", "The weight is
  a decision for now").

The end slope's upper value of 3.16 is larger than the coefficients' slope
suggests because the clamped knots bunch at the domain end: the last two
Greville abscissae are a third of a knot span apart, against a full span
between interior ones, so a tail that is straight in the coefficients has
three times the slope departure `δ'` at the domain end that it has inside
the domain.

On the `dino_dog_toy` case every coefficient has support (the last from its
one observation), so the rule changes nothing there: under the default
schedule A goes from 0.674 to 0.6761 px with a tail of 0.0130, 0.0164 and
0.0159 and an end slope of 0.97, and B from 0.7928 to 0.6760 px with a tail
of 0.0131, 0.0163 and 0.0158 and an end slope of 0.96, both converged: the
medians and tails of the run with both changes above. With the trend
regularization every one of these releases converges in every round, at an
end slope near 1.03 ([The trend regularization](#the-trend-regularization)).

## The trend regularization

These measurements are behind the trend regularization of a released spline
and the reach rule of its fisheye step guard
([bundle-adjustment.md](bundle-adjustment.md) § "The solve", "The trend
regularization" and "The reach"): its weight, its support weight `κ`, and what
its being the default costs. "Off" is `bspline_trend: None`; "`κ`" is
`SplineTrendOptions { support_weight: κ, cubic: true }`, and `κ = 10⁻²` is the
default.

**A dense lens.** `test-data/images/kerry_park/kerry_park_ground_truth_v02.sfmr`
(48 images, two `SFMTOOL_FISHEYE` cameras of 480 × 480 pixels with six
coefficients each, 3602 observations out to 243 px from the principal point),
released from its own lenses through the kernel binding with the focal and the
spline, schedule `[(12, 2), (4, 1)]`, 30 iterations a round, free points kept
in their representation. Every run's rounds converge. The adjustment off moves
the stored lenses 0.11% and 0.04% in focal and 0.05 and 0.01 px in the curve,
the largest difference in the radius at one incidence angle over the observed
radii; the rows below are against it.

| Setting | Focal, camera 0 / 1 | Curve moved, px | Median residual, px, camera 0 / 1 |
|---|---|---|---|
| off | 130.10 / 128.93 | | 0.1534 / 0.1415 |
| `κ = 10⁻³` | −0.00% / −0.00% | 0.00 / 0.00 | 0.1534 / 0.1415 |
| `κ = 10⁻²` | −0.02% / −0.07% | 0.00 / 0.04 | 0.1535 / 0.1420 |
| `κ = 10⁻¹` | −6.49% / −5.35% | 1.83 / 0.54 | 0.1878 / 0.1836 |
| `κ = 10⁻²`, weight `κ·d_ref·d_ref/(d_ref + dᵢ)`, trend profiled | −1.64% / −1.38% | 0.40 / 0.76 | 0.1551 / 0.1456 |

The last row is the weight that falls by at most half across the
coefficients, with the trend profiled out of the penalty: it pulls the
outermost coefficients, whose data diagonals are 3% to 7% and 29% to 34% of
the camera's largest, by several percent of their data, and moves both lenses
past what the adjustment moves them on its own. The kernel's weight leaves
them within it at `κ = 10⁻²`.

**Saturated relaxed fisheye solves.** The relax-on members of the pick-suite
runs under `C:/DataSets/workspace-prep/pick-suite/runs/relax-on/` whose
`SFMTOOL_FISHEYE` map flattens short of its observations: OmniTemple1's
`h17` to `h25` (1920 × 1920 circular fisheye images whose black corners are
1358 px from the principal point, four coefficients, `θ_max` near 117°) and
OmniHilltop's `h24`, released from their own lenses as the dense lens is. The
reach is the radius `θ = 179.9°` maps to; the farthest observation is 1190 px
from the principal point on every OmniTemple1 member (the 99th percentile is
960 px) and 1002 px on OmniHilltop's. Every round of every run stops on its
iteration budget, except the first round of `h23`, which converges, off and
on: these are poorly converged solves (medians of 2.6 to 6.8 px), and the
table reads where their maps go, not how well they fit.

| Member | Reach off, px | Reach at `κ = 10⁻²`, px | Median off → on, px |
|---|---|---|---|
| OmniTemple1 h17 | 1060 | 1639 | 6.21 → 6.10 |
| OmniTemple1 h18 | 1273 | 1579 | 2.58 → 2.63 |
| OmniTemple1 h19 | 1083 | 1590 | 6.76 → 7.12 |
| OmniTemple1 h20 | 1081 | 1579 | 6.07 → 6.03 |
| OmniTemple1 h21 | 1088 | 1672 | 5.83 → 6.22 |
| OmniTemple1 h22 | 1049 | 1600 | 5.62 → 6.32 |
| OmniTemple1 h23 | 1334 | 1338 | 4.66 → 4.66 |
| OmniTemple1 h24 | 1058 | 1711 | 5.79 → 6.32 |
| OmniTemple1 h25 | 1082 | 1596 | 6.62 → 7.08 |
| OmniHilltop h24 | 1308 | 1316 | 4.62 → 4.60 |

Off, seven of the ten maps reach less far than their farthest observation, so
the observations past the reach have no ray; at `κ = 10⁻²` every map reaches
past its farthest observation, and all but OmniTemple1's `h23` and
OmniHilltop's `h24` past the 1358 px corners. With the trend profiled and the
weight that falls off as `t/(1 + d/t)²`, `h17`'s map reached 1068 px: the
outermost coefficient's data diagonal is 0.1% of the camera's largest and the
one before it 20%, so only the outermost weighed in the profiled trend, which
followed it. Fitting the trend to the coefficients by their data instead
reaches 1640 px with the same weight.

**The tail fixture.** The 60 runs of "A weakly supported spline tail" above,
released with the trend off and at three support weights
(`trend_tail_fixture_measurement`). "End slope" is `1 + δ'(d_max)`, where the
truth's is 1; "shape off at the corner" is how far the map lands from the
truth's straight line at the frame's far corner (`ρ = 1.358`) after the
least-squares scale over `ρ ≤ 0.7` takes out the focal's trade with the scene's
depth.

| Setting | End slope, min / median / max | Runs outside `[0.5, 2]` | Largest coefficient | Shape off at the corner, px, median / max | Median rise against a held adjustment, px, max | Final round at the guard |
|---|---|---|---|---|---|---|
| off | 0.002 / 1.010 / 3.161 | 21 | 0.112 | 71.4 / 292.0 | +0.0003 | 6 |
| `κ = 10⁻³` | 0.004 / 0.999 / 2.378 | 13 | 0.095 | 27.2 / 203.7 | +0.0004 | 5 |
| `κ = 10⁻²` | 0.898 / 0.999 / 1.134 | 0 | 0.029 | 3.8 / 18.9 | +0.0004 | 0 |
| `κ = 10⁻¹` | 0.902 / 0.990 / 1.083 | 0 | 0.027 | 3.0 / 13.0 | +0.0010 | 0 |

Every final round that does not converge settles at the guard; none runs out
of iterations. On the 20 runs with an observation in the last span at the
fixture's start, the end slope off runs from 0.143 to 3.161, and at
`κ = 10⁻²` from 0.954 to 1.076. `κ = 10⁻³` leaves a third of the runs
outside `[0.5, 2]`, too weak a pull for the one observation in the last
span; `10⁻¹` places the tail no better than `10⁻²` here, and bends the dense
lens above.

**The `dino_dog_toy` case.** The reconstructions A and B of "A weakly
supported spline tail" above, released with the focal and the spline through
the kernel binding with the trend off and at `κ = 10⁻²` (free points crossing,
as the reconstruction-level adjustment does). The rows off reproduce that
section's medians, tails and end slopes; "Rounds" is each
`RoundReport::end` in `BundleAdjustment::rounds`.

| Start | Schedule | Trend | Median residual (px), before → after | Last three coefficients | End slope | Focal | Rounds |
|---|---|---|---|---|---|---|---|
| A | default | off | 0.674 → 0.6761 | 0.0130, 0.0164, 0.0159 | 0.97 | 1461.7 | guard, guard, converged |
| A | default | `10⁻²` | 0.674 → 0.6754 | 0.0116, 0.0127, 0.0132 | 1.03 | 1465.8 | converged ×3 |
| A | `[(50, 5)]` only | off | 0.674 → 0.7990 | unchanged | 5.47 | 1458.6 | guard |
| A | `[(50, 5)]` only | `10⁻²` | 0.674 → 0.7986 | 0.0122, 0.0134, 0.0138 | 1.02 | 1462.1 | converged |
| A | `[(12, 2)]` only | off | 0.674 → 0.7496 | 0.0123, 0.0224, 0.0074 | 0.006 | 1459.2 | guard |
| A | `[(12, 2)]` only | `10⁻²` | 0.674 → 0.7501 | 0.0121, 0.0132, 0.0136 | 1.03 | 1463.1 | converged |
| A | `[(4, 1)]` only | off | 0.674 → 0.6664 | 0.0137, 0.0160, 0.0168 | 1.05 | 1461.4 | converged |
| A | `[(4, 1)]` only | `10⁻²` | 0.674 → 0.6662 | 0.0114, 0.0124, 0.0129 | 1.03 | 1466.5 | converged |
| B | default | off | 0.7928 → 0.6760 | 0.0131, 0.0163, 0.0158 | 0.96 | 1461.8 | guard, guard, converged |
| B | default | `10⁻²` | 0.7928 → 0.6754 | 0.0116, 0.0127, 0.0132 | 1.03 | 1465.8 | converged ×3 |

With the trend every release converges in every round, from either start and
under every schedule, at an end slope of 1.02 to 1.03, and A and B end on the
same lens. The medians move by at most 0.0007 px, and the focal ends 0.2% to
0.4% above the release without it, which the curve's outer coefficients
absorbed before: the trend reads a lower, straighter tail than the one
observation in the last span gave it.

**What the default costs.** On the kernel's noise-free planted-spline scenes
(`opt_bspline_recovers_a_planted_spline` and the tests beside it), a release
with `κ = 10⁻²` leaves the recovered map 0.3 to 1.5 px off the planted one on
the four fisheye scenes and 1.1 to 11.8 px off on the pinhole ones, and the
co-released pinhole focal at 263.3 against 250, where the release without the
trend recovers them exactly. Those scenes reach their outermost coefficients
with few observations, as a real lens's rim is reached, but the observations
are exact, so the coefficients' data are right and the trend, which the
planted curve does not follow, is not. With the principal point
co-released as well (`opt_f_opt_bspline_and_opt_pp_recover_together_on_a_*`),
the trend leaves the pinhole's principal point 0.12 px off the planted one,
where without it the recovery is within 0.01 px, and the fisheye's map
0.071 px off, its principal point still within 0.01 px. Those tests check
exact recovery with the trend off.

With 0.3 px of keypoint noise (`add_noise`, draws 3, 7, 11, 19 and 23;
`noisy_recovery_measurement`), the largest pixel-map error over the field the
data reach, `f·(θ + δ(θ))` against the truth for the fisheye and, for the
pinhole, the same free of the focal–depth trade (the truth's radial coordinate
rescaled by the best factor within ±15%, `pinhole_map_px_scale_free`):

| Scene | Off, px (per draw) | `κ = 10⁻²`, px (per draw) | Mean off / on |
|---|---|---|---|
| fisheye, focal held | 1.09, 0.66, 1.05, 0.26, 0.47 | 0.76, 1.28, 1.55, 0.18, 0.28 | 0.71 / 0.81 |
| fisheye, focal and spline | 2.10, 0.62, 0.90, 0.34, 0.12 | 2.09, 0.65, 1.07, 0.32, 0.22 | 0.81 / 0.87 |
| fisheye far field | 6.41, 2.78, 2.18, 3.21, 2.87 | 3.63, 3.34, 2.07, 2.43, 2.83 | 3.49 / 2.86 |
| pinhole, focal held | 0.11, 0.23, 0.09, 0.12, 0.03 | 0.33, 0.39, 0.35, 0.22, 0.15 | 0.12 / 0.29 |
| pinhole, focal and spline | 0.79, 0.18, 0.46, 0.72, 0.22 | 0.79, 0.61, 0.69, 0.72, 0.87 | 0.47 / 0.74 |
| pinhole far field | 1.10, 0.73, 0.66, 0.82, 1.09 | 1.16, 1.03, 0.97, 1.31, 1.12 | 0.88 / 1.12 |

Read against the truth without the trade, the pinhole maps are off by 0.28 to
3.86 px with the trend off and 1.23 to 4.72 px with it on on the focal-held
scene (means 1.86 and 2.93), and by 2.7 to 17.1 px on the focal-and-spline
scene under either setting, whose focal spreads from 235.6 to 264.4: a
noisy, narrow pinhole scene does not fix its focal against its depth. The
pinhole's maps are the default's cost, a fraction of a pixel where the pixels
can see it (0.12 against 0.29 px on the focal-held scene, 0.88 against
1.12 px in the far field); the fisheye's are a wash.

The rescaling that takes out the focal–depth trade also absorbs most of the
planted pinhole spline (the zero spline is 9.89 px off it read directly and
1.42 px after the rescaling), so the tests read the pinhole's **shape**
instead: the map less the best-fitting linear term of its difference from
the truth (`map_shape_px`), which neither a focal nor its trade with the
depth changes, and on which the zero spline is 3.03 px off. Over eight draws
(3, 7, 11, 19, 23, 29, 31 and 37), the error of each setting against that of
the zero spline, a release that recovers nothing:

| Scene, noise, metric | Off, px | `κ = 10⁻²`, px | Zero spline, px |
|---|---|---|---|
| fisheye, focal held, 0.3 px, pixel map | 0.26 to 1.41 | 0.18 to 1.55 | 8.52 |
| pinhole, focal held, 0.3 px, shape | 0.05 to 0.49 | 0.36 to 0.70 | 3.03 |
| pinhole, focal and spline, 0.3 px, shape | 0.49 to 2.17 | 1.26 to 2.86 | 3.03 |
| pinhole, focal and spline, 0.1 px, shape | 0.12 to 0.92 | 1.26 to 2.39 | 3.03 |
| fisheye far field, 0.3 px, pixel map | 2.18 to 6.41 | 2.07 to 3.63 | 6.56 |
| fisheye far field, 0.1 px, pixel map | 0.84 to 1.31 | 1.38 to 2.03 | 6.56 |
| pinhole far field, 0.3 px, without the trade | 0.14 to 1.10 | 0.97 to 1.31 | 1.58 |
| pinhole far field, 0.1 px, without the trade | 0.06 to 0.38 | 0.81 to 1.19 | 1.58 |

At 0.3 px the far-field scenes and the pinhole's focal-and-spline scene leave
no bound that both settings meet with a margin under the zero spline, so their
tests take 0.1 px. There the two pinhole scenes show the trend's cost: it
recovers only part of their spline (the shape error at 0.1 px is 1.26 to
2.39 px with it and 0.12 to 0.92 px without it), and its error does not
shrink with the noise, from 1.26 to 2.86 px at 0.3 px, so it is the trend's
bias rather than the noise. That leaves their bounds a margin of 0.18 to
0.53 px on each side over draws 3, 7 and 11, and 0.11 px over the worst of
the eight draws on the focal-and-spline scene. The tests check both
settings on draws 3, 7 and 11, with bounds of 2 px, 1.0 px, 2.5 px, 3 px and
1.4 px for the fisheye focal-held, pinhole focal-held, pinhole
focal-and-spline, fisheye far-field and pinhole far-field scenes, each of
which a release holding the spline at zero fails.

The reference `d_ref` is not what pulls those coefficients. On the pinhole
scene whose far field carries the spline, the outermost coefficient's data
diagonal is 0.1% to 1.5% of the largest and the one before it 8% to 42%,
with no dense cluster setting the largest. Taking `d_ref` as the median or
the lower quartile of the supported coefficients' diagonals, with the trend
on in every solve:

| Test (bound) | `d_ref` the largest | the median | the lower quartile |
|---|---|---|---|
| pinhole far field carries the spline (map) | 11.8 px | 8.7 px | 3.5 px |
| pinhole focal and spline released together (focal 250) | 263.3, map 5.0 px | 245.5, map 2.1 px | 248.9, map 0.53 px |
| planted pinhole spline (map, 0.3 px) | 1.06 px | 0.61 px | passes |
| fisheye far field carries the spline (map, 1.0 px) | 1.49 px | 1.46 px | passes |
| tail fixture, four draws | passes | 25.9 px off the shape at the corner (bound 25) | end slope 1.95 (bound 1.25) |

A lower reference pulls the pinhole rims less, and in the same measure
leaves the tail fixture's one-observation coefficient where its noise puts
it: no reference does both.

## Per-image intrinsic adjustments

These measurements are behind the per-image release
([bundle-adjustment.md](bundle-adjustment.md#the-per-image-release)) and the
`.sfmr` columns it writes
([sfmr-file-format.md](../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional)).

### The evidence for adjusting per image

The first measurements were made by an experiment outside the tree, a joint
bundle adjustment of poses, points and intrinsics with a Huber loss and nothing
trimmed. Each is a **held-out** median reprojection error: the solve is fitted
on half the points; the other half are then triangulated with the poses and
intrinsics fixed, and their reprojection error is measured. A parameter that
only fits noise lowers the fitted half's error and not the held-out half's.

**`dino_dog_toy`** (85 photographs, a Pixel 7 Pro main camera, 6.81 mm f/1.85
with optical image stabilisation, 2040×1536, EXIF subject distance 0.15 to
0.45 m). Its candidate ground truth has one shared `SFMTOOL_PINHOLE` camera, and
its residuals grow radially toward the image edge in a way no single shared
camera fits.

| Released | Held-out median |
|----------|-----------------|
| shared focal and radial distortion (baseline) | 0.818 px |
| + shared principal point, tangential, thin prism, aspect and skew | 0.757 px |
| + per-image focal | 0.732 px |
| + per-image principal point | 0.322 px |
| + per-image focal and principal point | 0.280 px |

- The per-image principal-point offsets spread over about 21 px in x and 20 px
  in y (1.4% and 1.3% of the short side, 1536 px), about a shared offset of
  roughly (−7, +19) px. They drift along the capture sequence and correlate only
  weakly with the direction of gravity in the camera frame, which fits the
  stabilised lens's position at the moment of capture.
- The per-image focal scale spreads over 1.3 to 1.6%, and correlates at −0.89
  with the EXIF `SubjectDistance`: focus breathing.
- Without a prior, one image with 63 observations moved its principal point by
  −626 px, which is why the per-image release has a prior.

**`seoul_bull_sculpture`** (17 images, 270×480, `SIMPLE_RADIAL`, its checked-in
ground truth) shows the same effect at a smaller size: held-out median 0.233 px
at the baseline, 0.199 px with a shared principal point (a shared x offset of
about −10.6 px), 0.142 px with a per-image principal point. The per-image
offsets spread over about 3.2 px in x and 3.7 px in y (1.2% and 1.4% of the
short side, 270 px), and the focal scale over 0.5%.

Kerry Park (two fisheyes on a rig) was not measured. Both datasets measured are
hand-curated ground truths, cleaner than what a solve produces: their noise
level is low and their adjustments spread less than an ordinary
reconstruction's would. The spreads show that the effect is real and how large
it is in these two, not what width a prior should have in general, which is why
the release derives the width from each solve instead of fixing it. The
experiment is not reproducible in the tree: the dino ground truth is not checked
in, and a script that repeats the held-out measurement on the checked-in ground
truths is an [open question](bundle-adjustment.md#open-questions).

### The release on the dino candidate

The kernel's own release, run through `EditedReconstruction.bundle_adjust` on
`dino_dog_toy_ground_truth_candidate_v009.sfmr` (85 images, one
`SFMTOOL_PINHOLE` camera of 2040×1536 whose spline has four coefficients, 21557
observations with inline keypoints, not checked in). These are fitted medians,
the report's `median_residual_after`, not held-out ones, under the kernel's
soft-L1 rather than the experiment's Huber; the start's median is 0.898 px.

| Released | `[(inf, 1)]` | default schedule |
|----------|--------------|------------------|
| nothing (poses and points) | 0.758 px | 0.718 px |
| shared principal point | 0.715 px | 0.695 px |
| per-image principal point | 0.322 px | 0.320 px |
| per-image focal and principal point | 0.286 px | 0.285 px |
| the same, with the spline | 0.286 px | 0.284 px |

- Released per image alone, the principal point's derived width is 0.0131 of
  the short side (20.1 px) under `[(inf, 1)]` and 0.0130 (19.9 px) under the
  default schedule, and the solved offsets' standard deviation 19.5 px on each
  axis, against the experiment's 20 to 21 px. The camera's principal point moves
  to (1013.7, 789.6) px, an offset of (−6.3, +21.6) px from the centre. Six and
  seven images end beyond two widths.
- With the focal released per image as well, the focal scale's width is 1.2%
  under both schedules and the scales' standard deviation 1.2%, against the
  experiment's 1.3 to 1.6%; the principal point's width is 1.2 to 1.3%. Both
  focal figures are of the log focal scale `ln(1 + s)`, which the release
  solves; the stored scales `s` have the same standard deviation to 0.5%, and
  their arithmetic mean ends at `7.5·10⁻⁵` where the mean of `ln(1 + s)` is
  zero, about `var(s)/2`.
- No point is deleted in any of the runs.

The derivation first weighted each image by `1/v`, its own variance. On this
reconstruction every image's focal scale is determined to a variance far under
the spread (`√v` about 0.0004 against a spread of 0.012), and that weight let
the few best-determined images decide the focal width alone: 0.37 to 0.50% of
the focal, half the scales' standard deviation of 0.93 to 1.0%, with 38 to 46
of the 85 images beyond two widths. Weighting each image by `1/(s² + v)`, its
precision as a sample of the spread, gives the widths above, with six to ten
images beyond two widths.

### Recovery on synthetic scenes

On the per-image tests' scenes (60° pinhole, images looking from a cap of
directions at points of their own), a planted spread of offsets of 0.4% of the
short side over forty images is derived 21 to 31% above it, on three noise
draws, with sixty observations per image at 0.5 px of noise, and 4 to 47% above
it with 25 observations at 0.7 px, where each image's variance is about the
spread's square: high, as the derivation's leftover error is expected to be.
Deriving again on the same observations moves the width by under 2% over five
more rounds. Images that all look at the same point,
from one arc or from a cap of directions, leave the per-image focal and
principal point a family of exact solutions, the critical motion for a varying
focal: from noise-free observations such scenes end with residuals under
`10⁻⁶` px and offsets 0.4 to 0.9 px from the planted ones, which only the prior
chooses among.

## Per-image radial corrections and rolling-shutter rates

These measurements are behind the two further per-image corrections of an
`SFMTOOL_PINHOLE` camera, each image's radial correction and its
rolling-shutter rates
([../camera/sfmtool-pinhole-kernels.md § Per-image
corrections](../camera/sfmtool-pinhole-kernels.md#per-image-corrections)), and
their release
([bundle-adjustment.md § The per-image
corrections](bundle-adjustment.md#the-per-image-corrections)). They bear on
five decisions: the radial correction has two coefficients; the rolling
shutter is the full rotation field on a known scanlines setting rather than a
per-image shear; a camera whose setting is not known runs one solve with rows
and one with columns rather than solving for a weight between them; the mean
of each correction over a camera's images is held; and the prior widths' loose
cap and floor.

### Cross-validation with a scratch solver

These numbers come from an independent bundle adjustment written with scipy
in a scratch directory outside the tree, **not from the kernel**. They show
that the corrections predict held-out points better; they do not show the
physical cause.

**Data.** `dino_dog_toy_ground_truth_candidate_v012.sfmr` in the maintainer's
local `dino_dog_toy_ws` (not checked in): 85 handheld Pixel 7 Pro images at
2040×1536, 1176 points, 23731 observations; one `SFMTOOL_PINHOLE` camera with 8
spline coefficients, `bspline_rho_max` 0.84, focal 1447.8 px, with per-image
focal and principal point released. EXIF focus distance 0.15 to 0.48 m,
exposures mostly 1/120 s, every EXIF orientation 1.

**Method.** Plain least squares keeping every observation (no trim, no robust
loss), with the per-image focal and principal-point priors at the kernel's
derived widths for v012 (0.0134 and 0.0131). 5-fold cross-validation by point:
each fold's held-out points are re-triangulated through the trained cameras,
the corrections included, and their reprojection RMS over all observations is
the score. Solves were capped at 150 to 400 evaluations; 100 against 400
changed the held-out RMS by under 0.0003 px.

The scratch solver wrote the rolling-shutter term in the kernels' optical frame
(y down) with the readout position in focal units: `t_o = (v − cy_i)/f_i` for
rows and `t_o = (u − cx_i)/f_i` for columns. For each image the stored model's
readout position is a fixed multiple of it, `t = (f_i/m)·t_o` with
`m = min(width, height)`, and matching the two displacements gives the stored
rates as `ω = (m/f_i)·(ωx, −ωy, −ωz)` of the scratch solver's, for rows and for
columns. `m/f_i` is about 1.06 here (`1536/1447.8`), varying by the ±1.3% of the
per-image focal scale. So the two are the same family of maps image by image,
and every fit and held-out score here carries over unchanged. Two things
differ slightly: a prior width in the stored unit is about 1.06 times the
scratch solver's width quoted below, and the kernel's mean hold weights the
images by `m/f_i`, which varies too little to matter.

**Held-out RMS, px:**

| Terms added to v012 | Held-out RMS |
|---|---|
| none (baseline, as v012) | 0.386 |
| shear alone | 0.344 |
| rolling shutter, rows, alone | 0.331 (better than shear in all 5 folds) |
| 2-coefficient correction (σ 2·10⁻³) + rolling shutter, rows | **0.2304** |
| 2-coefficient correction + rolling shutter, columns | 0.2374 |
| 2-coefficient correction + shear | 0.2384 |
| 2-coefficient correction + shear + rolling shutter, rows | 0.2254 |

Rows beat both columns and shear in all 5 folds. Adding shear on top of
rolling shutter with rows is better in all 5 folds too, but the two terms
inflate each other: 1.55 px and 1.9 px at the image edge together, against
0.76 px and 1.34 px apart, so the bundle adjustment does not combine them. The
shear is `Δx = a·x + s·y`, `Δy = s·x − a·y` per image, two parameters, with no
scanlines setting: to first order, rolling shutter with rows or with columns
is a linear map of the image plane, and once the part a rotation of the pose
and a change of focal absorb is removed, what remains is this traceless
symmetric map. The full rolling-shutter field fits better in every fold and
has a physical reading, so it is the correction the kernel has; whether to
offer the shear as a fallback is an [open
question](../camera/sfmtool-pinhole-kernels.md#open-questions).

**One coefficient against two.** At a tighter prior (σ 5·10⁻⁴), a
one-parameter quadratic correction, δ ∝ ρ² (a multiple of `(ρ/ρ_max)²` added to
`δ`), with rolling shutter gives 0.257 against 0.255 for the two-coefficient
correction with rolling shutter, the two-coefficient form better in all 5
folds. The `k1`-type one-parameter form, δ ∝ ρ³, was not tested in a re-solve;
both δ ∝ ρ² and δ ∝ ρ³ lie in the span of the two-coefficient basis.

**Prior widths.** For the radial correction, σ is quoted as `δ` at the domain
end (`e_1`, since `B1(ρ_max) = 1`):

| Radial σ | Held-out RMS | Note |
|---|---|---|
| 2.5·10⁻⁴ | 0.281 | rate mean free |
| 5·10⁻⁴ | 0.255 | rate mean free |
| 1·10⁻³ | 0.238 | rate mean free |
| 2·10⁻³ | 0.230 | rate mean free |
| 2·10⁻³ | 0.2384 | mean held, with shear |
| 4·10⁻³ | 0.2374 | mean held, with shear |
| 8·10⁻³ | 0.2374 | mean held, with shear |

| Rate σ | 1·10⁻³ | 2·10⁻³ | 4·10⁻³ | 8·10⁻³ |
|---|---|---|---|---|
| Held-out RMS | 0.2553 | 0.2549 | 0.2548 | 0.2548 |

The held-out error is flat for the radial correction at σ ≥ 4·10⁻³ and for the
rates at σ ≥ 2·10⁻³: past those widths the priors do no work beyond the mean
hold. This is why `10⁻²` is loose enough for the derived widths' cap.

With the mean of the rates free, the mean `ωx` over the images grew from
−7·10⁻⁴ to −1.7·10⁻³ as the rate prior widened, with no change in held-out
error (in the scratch solver's units; in the stored unit that `ωx` has the same
sign and is about 6% larger, −7.4·10⁻⁴ to −1.8·10⁻³). The mean rate is a
near-gauge, which is why the bundle adjustment holds it.

**By distance from the centre** (held-out RMS, px):

| ρ | [0, 0.3) | [0.3, 0.5) | [0.5, 0.6) | [0.6, 0.7) | [0.7, 0.75) | [0.75, 0.83) |
|---|---|---|---|---|---|---|
| baseline | 0.330 | 0.395 | 0.436 | 0.549 | 0.670 | 0.612 |
| 2-coefficient + rolling shutter, rows | 0.196 | 0.242 | 0.255 | 0.307 | 0.362 | 0.576 |

The outermost band has about 85 observations.

**Fitted sizes.**

- The rolling-shutter displacement at the centre of the bottom edge has a
  median of 1.3 px and a maximum of 5.5 px; its lag-1 autocorrelation along the
  capture sequence is about 0.4, so it changes from one photograph to the next
  rather than following a slow drift.
- The per-image radial correction is several pixels at ρ = 0.75 and
  correlates at −0.98 with the EXIF focus distance in dioptres, which is what
  focus-dependent distortion would give.
- The poses rotate by a median of 0.15° to 0.24° when the terms are added.
- Earlier residual fits, with the poses and points held, found no missing
  shared lens term: decentering, thin prism, aspect ratio and skew were all at
  the noise level. Only per-image fields remained, which is why no other part
  of the lens is adjusted per image.

**A continuous readout blend.**
`t = λ·(v − cy_i)/m + (1 − λ)·(u − cx_i)/m`, the rows position at `λ = 1` and
the columns position at `λ = 0`, with one `λ ∈ [0, 1]` per camera and shared
rates. The scratch solver wrote it in focal units in the optical frame,
`λ·(v − cy_i)/f_i + (1 − λ)·(u − cx_i)/f_i`, which is this `t` times `m/f_i`,
the same fit with the rates rescaled as above. The solve's cost (px², priors
included) at fixed `λ`:

| λ | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| cost | 1190.3 | 1196.1 | 1187.1 | 1150.5 | 1134.0 |

The cost is not convex in `λ`: the wrong choice (`λ = 0`, columns, here) is a
local minimum. Released from 0, `λ` stayed at 0; released from 0.5 and from 1,
it ended at 1, rows. Rows and columns differ by about 56 px², about 840 in χ²
units at the 0.258 px noise level. This is why a camera whose scanlines are
`UNKNOWN` runs two solves rather than solving for a weight
([../reconstruction/bundle-adjust.md § The rolling-shutter
scanlines](../reconstruction/bundle-adjust.md#the-rolling-shutter-scanlines)).

**A focus-tied radial correction.** One shared two-coefficient shape per
camera, scaled for each image by its centred EXIF focus distance in dioptres
(two parameters per camera rather than two per image). With shear it gives
0.2467, and 0.706 in the outermost band, worse than free per-image coefficients
there. With a small free per-image remainder (σ 5·10⁻⁴) and shear it gives
0.2361, better than free coefficients with shear in all 5 folds. It needs a
focus value for every image: EXIF `SubjectDistance`, or the solved per-image
focal scale as a stand-in, which correlates at 0.96 with the dioptres. Whether
to add it is an [open
question](../camera/sfmtool-pinhole-kernels.md#open-questions).

**Caveats.** One capture from one phone. A scratch solver with plain least
squares rather than the kernel's soft-L1 and trim schedule, and capped
evaluations. Cross-validation shows that the terms predict held-out points
better, not what physically causes the residual they remove.

### The kernel's release on the dino candidate

The kernel, through its binding, on
`dino_dog_toy_ground_truth_candidate_v012.sfmr` in the maintainer's local
`dino_dog_toy_ws` (not checked in), with 85 images, 1245 points and 24931
observations (the file gained points after the scratch experiments' 1176 and
23731), keeping every observation (one round of `(inf, 1000)`, which a derived
prior runs twice) with the free points kept in their representation, releasing
the focal, the spline, each image's focal and principal point, and with them
each image's radial correction and rates on `ROWS`. Training RMS per
component, with no held-out score:

| Solve | Training RMS, px | Time |
|---|---|---|
| as stored, no step | 0.2500 | |
| re-solved with no new terms | 0.2494 | 6.6 s |
| with both corrections, rows | **0.1443** | 13.5 to 20 s |
| with both corrections, columns | 0.1486 | 15 s |

against the scratch solver's 0.256 without the terms and 0.149 to 0.164 with
them (two-coefficient correction and rows, fixed widths). On rows the derived
widths were `2.96·10⁻³` for the radial correction and `1.28·10⁻³` for the rates
(the focal's `0.0150`, the principal point's `0.0131`). The fitted radial
correction has a median size of 1.9 px at `ρ = 0.5`, 4.9 px at `ρ = 0.75` and
6.6 px at `ρ_max`, with a largest of 22.5 px at `ρ = 0.75`; its coefficients
spread `2.0·10⁻³` in `e_0` and `6.9·10⁻³` in `e_1`, so the one width pooled over
both sits near `e_0`'s spread and holds `e_1` more tightly than its own spread
would (an [open question](bundle-adjustment.md#open-questions)). The rates
spread `1.1·10⁻³` to `1.5·10⁻³` per component, and their displacement at the
centre of the bottom edge has a median of 1.0 px and a largest of 5.3 px,
against the scratch solver's 1.3 and 5.5 px. The mean rates ended within
`2·10⁻⁷` of zero, their start, under `2·10⁻⁴` of their spread, and the mean
radial correction was zero to rounding after its move into the spline: the
mean hold of width `10⁻⁶` holds the mean far inside any width.

The reconstruction-level adjustment's race on the same file, which chose rows,
is in
[../reconstruction/bundle-adjust-measurements.md](../reconstruction/bundle-adjust-measurements.md#the-first-race-on-the-dino-candidate).

## The bounds on the per-image adjustments

These measurements are behind the fixed intervals the per-image adjustments are
kept in ([bundle-adjustment.md § The bounds on the per-image
adjustments](bundle-adjustment.md#the-bounds-on-the-per-image-adjustments)):
±0.10 on the log focal scale, ±0.05 of the short side on each principal-point
axis, ±0.05 on each radial coefficient and ±0.10 on each rolling-shutter rate.
"Off" is the same build with the four bounds infinite.

**On the ground truths nothing changes.** The default passes with
every per-image release the camera takes, bounds on against off. On the ground
truths every adjustment and camera is equal bit for bit, no solve is added and
no image is at a bound:

| Ground truth | Median residual, start to end, px | Largest log focal | Principal point | Radial | Rate |
|---|---|---|---|---|---|
| seoul bull v02 | 0.101 → 0.083 | 0.006 | 0.020 | 0.004 | 0.003 |
| seattle backyard v01 | 0.057 → 0.053 | 0.005 | 0.009 | 0.007 | 0.017 |
| kerry park v01 | 0.167 → 0.149 | 0.003 | 0.002 | | |
| kerry park v02 | 0.150 → 0.130 | 0.002 | 0.002 | | |
| dino dog toy v01 | 0.112 → 0.107 | 0.046 | 0.030 | 0.021 | 0.005 |

The largest values stored in these files are a log focal of 0.050 (dino), a
principal point of 0.029 (seoul bull), a radial coefficient of 0.025 and a rate
of 0.019. So the ±0.05 on the radial coefficients is twice the largest seen,
and the ±0.10 on the rates five times. The dino candidates of the sections above
are not checked in and were not solved again under the bounds.

From the checked-in solve files, whose cameras start without adjustments,
seattle's solve is again the same bit for bit. In the other two, steps of the
first round cross a bound and no image ends at one. Dino's ends at a median of
0.337 px either way, its centres within 6·10⁻⁴ of the camera extent of the
unbounded solve's (median 9·10⁻⁶). Seoul's ends at 0.193 px against 0.195 px,
its centres a median of 1.4·10⁻³ of the extent apart.

**One displaced image.** One image of a ground truth is turned about a random
axis and moved by a fraction of the camera extent. Then the plain solve runs
over all of its observations, or over ten of them, with a 2 px loss and at most
200 iterations a round. 38 cases at each displacement, over the four captures;
an image within 0.5° and 0.01 of the extent of its reference pose is
"recovered":

| Displacement | Recovered, off | Recovered, on | Adjustment past a bound, off | Reported, on |
|---|---|---|---|---|
| 2°, 0.02 | 38 | 38 | 0 | 0 |
| 5°, 0.05 | 33 | 33 | 0 | 0 |
| 15°, 0.15 | 30 | 31 | 2 | 2 |
| 40°, 0.4 | 16 | 17 | 8 | 5 |

- The bound stops the adjustment absorbing the error, but that alone seldom
  corrects the pose: of the ten images whose adjustment ran past a bound, two
  are recovered with the bounds on. In all, three images are recovered only with
  the bounds, one only without them.
- No recovered image is reported, but not every misplaced one is: of the 33 not
  recovered with the bounds on, 7 are reported. The others settled at a wrong
  pose with their adjustments inside the intervals.
- In one case, on the seoul bull's 17 images, a 40° displacement ends worse
  with the bounds on: the displaced image and 13 others end at a bound. In every
  other case the displaced image is the only one reported.
- Given its reference pose and solved again, each of the 7 reported images comes
  back inside its interval, to within 0.3° of its reference, and is no longer
  reported.

Through the passes a single displaced image is resected or held stuck before
its adjustment can absorb anything, and the results on and off are equal. So
are those of a group turned together about the scene, 13 images of dino and 5 of
seattle by 1° to 10°, but for small differences: no adjustment reaches a bound,
although the seattle group stays up to 9.8° off. The report does not find a
group that agrees among itself.

**The rates need a bound.** The same test on 11 images of seattle and 8 of the
seoul bull, every observation, with all four bounds on, against the rates alone
unbounded: of the 19 images displaced by 40°, 13 are recovered with the rates
bounded and 6 without, and of those displaced by 15°, 17 and 15. In six of
the nine cases that differ the unbounded rates end past 0.1, between 0.15 and
0.28, with the image 17° to 64° off. A free rate turns the image over its
readout, which takes the place of the rotation the pose is missing.

**An early-stage capture.** Two reconstructions of a 200-megapixel early-stage
capture with one shared lens: 143 images, 1513 points, 9496 observations, and
adjustments stored by solves without bounds. In the first, one image with 9
observations holds a focal scale of −0.606 (−0.93 in the log), and others
principal points up to 0.24 of the short side off. In the second, one image
with 9 observations holds a principal point 0.093 off and a radial coefficient
of 0.196. One default adjustment of each:

| | First, off | First, on | Second, off | Second, on |
|---|---|---|---|---|
| Median residual, px (from 1.288 and 1.404) | 0.821 | 0.825 | 0.887 | 0.885 |
| 75% and 90% quantiles, px | 1.57, 3.89 | 1.58, 4.12 | 1.71, 4.02 | 1.71, 4.11 |
| Images past a bound at the start, with observations | 5 | 5 | 3 | 3 |
| Of them, brought inside and fitting | 5 | 3 | 3 | 2 |
| At a bound and reported | | 2 | | 1 |
| Shared focal, px (from 10437.1 and 10531.9) | 10578.8 | 10581.0 | 10538.3 | 10537.7 |
| Costs reported by the solves | 725 | 648 | 592 | 488 |
| Iterations that added a solve | | 330 | | 167 |
| Solves added | | 537 | | 248 |

- The other images barely differ between on and off: their centres by a median
  of 3·10⁻⁴ and 1·10⁻⁴ of the camera spread, and at most 3·10⁻³.
- The images reported end stuck, hundreds of pixels off, and the bounds do not
  repair them. In the first file they are the image with 9 observations, at a
  median residual of 1068 px, and one with 18 observations, whose stored
  principal point is 0.18 and 0.24 of the short side off on the two axes, at
  258 px. In the second file it is the image with 9 observations, at 312 px.
  One more image of the first file ends stuck, not at a bound.
- Without bounds the derived widths draw the same three images' adjustments
  back to within 0.02, and they are classed fitting: the first file's at medians
  of 136 and 1.7 px, the second's at 1.7 px. So moving a stored runaway to its
  bound can cost an image that a solve started from the stored value keeps.
- Without the pose that goes with a moved adjustment, the first file's starting
  cost over every observation is 8.9·10⁶ rather than 8.9·10⁴, and no step of
  the ladder lowered the first pass's cost: four of the five images were left
  stuck at a bound with medians of 330 to 6050 px.

**Cost.** Where no step crosses a bound nothing is added. From the solve files,
the seoul bull's passes added 16 factorizations in 15 of the 128 costs reported
and dino's 7 in 7 of 99. On the early-stage capture, where images stay at their
bounds, an iteration that added any added 1.5 to 1.6 on average.

## Parallel elimination and cancellation inside the ladder

This section measures the Schur elimination run in parallel, bit for bit as
the serial loop over both triangles that came before it, with the reduced
system factored by LU, and the solve polling for a cancel inside each
damping-ladder rung. The next section,
[Cholesky factorization and one-triangle assembly](#cholesky-factorization-and-one-triangle-assembly),
measures the elimination and factorization that replaced them. The timings were taken on a 333-image reconstruction of a hiking video
with 18,207 points and 461,985 kept observations in its first round, so a
reduced system of 2,002 columns (4 lens, 6 per image) at the base width. The
cameras were held, and the runs were of the first round of the default schedule
with a budget of three iterations, whose ladders ran 1, 8 and 6 rungs. The
machine was an i9-14900HX (24 cores, 32 threads, capped at 4 GHz), shared with
other work that kept 10 to 16 of its threads busy throughout, so the times
vary by up to 2× from run to run with the code unchanged. The LU factorization
is serial in both, and its time moved from 2.2 to 5.1 s with the load alone.
Seconds per rung, median over the 15 rungs of each run:

| Stage | Serial, two runs | Parallel, three runs |
|---|---|---|
| Schur elimination | 6.4, 9.0 (fastest rung 3.6) | 2.6, 3.3, 2.8 (fastest rung 1.9) |
| LU factorization and solve | 2.5, 3.1 | 2.2, 5.1, 4.7 |
| back-substitution | 0.019, 0.026 | 0.034, 0.022 |
| cost | 0.029, 0.036 | 0.028, 0.023 |

The three iterations took 175 and 262 s serially and 161 and 138 s in
parallel. The elimination is 2 to 3 times faster under that load, short of the
6 times the column ownership gave in an unloaded measurement of the
elimination alone, and the factorization is now the larger part of a rung. The
first parallel run in the table formed every pair's whole block in the lens
task. The other two form only the lens columns there. The difference between
them is within the load's noise. Every parallel run's output was identical to the
serial run's in every bit: poses, points, cameras, tracks, the report and the
cost each iteration reported.

The cost's sum stays serial. A sum of per-thread partial sums would round
differently from the serial sum, and the cost decides whether a rung's step is
accepted. Summing the 461,985 terms in one pass takes under a millisecond.

A cancellation took 7.0 and 127.3 s to return when the solve polled only
between iterations: the second landed at the start of an 8-rung ladder. With a
poll at the top of each rung, every 1024 points of the elimination and before
each factorization, the call returned 0.18 to 1.97 s after the flag was set,
over cancels set 1.5, 3, 6, 15, 25 and 35 s into the solve. The longest waits
are a factorization already under way, which is not interruptible.

On the test-data reconstructions the change costs nothing visible: the seoul
bull ground truth with its cameras held took 0.04 s before and 0.05 to 0.07 s
after, the waking of the thread pool on a solve that small. The 17-image seoul
bull solve with every release on took 1.3 to 2.0 s before and 1.4 to 1.8 s
after. The 85-image dino solve with its focal released took 2.6 to 2.8 s before
and 1.7 to 2.7 s after.

## Cholesky factorization and one-triangle assembly

The reduced system is assembled one triangle at a time and factored by a
blocked Cholesky factorization, with LU where that fails, and the normal
equations' camera side is accumulated in parallel
([bundle-adjustment.md](bundle-adjustment.md#the-solve), "One triangle of the
reduced system", "Factorization" and "Parallel and deterministic"). The
timings were taken on the 333-image reconstruction of the section above, with
its cameras held, on the same machine. They compare the code of that section,
the parallel elimination of both triangles with LU, against this one, run one
after the other so that both meet the same load. The load still moved the
times by up to 2× between runs, so each figure below is from runs taken
together.

First round of the default schedule, three iterations, whose ladders ran 1, 8
and 6 rungs in both. Seconds per rung, median over the 15 rungs, and the
whole call:

| Stage | Both triangles and LU | One triangle and Cholesky |
|---|---|---|
| Schur elimination | 0.70 (0.69 to 0.76) | 0.093 to 0.100 |
| factorization and solve | 0.98 (0.95 to 1.02) | 0.048 to 0.054 |
| rung | 1.69 (1.65 to 1.78) | 0.158 to 0.162 |
| normal equations, per iteration | 0.065 to 0.077 | 0.033 to 0.034 |
| the call | 26.0 s | 2.8 to 2.9 s |

The elimination's lens task, the one task that visits every point, took
0.040 s of the elimination's 0.10 s, and the normal equations' lens task
0.016 s of their 0.034 s. In one run taken under heavier load the rung took
0.30 s, the elimination 0.20 s and the factorization 0.076 s, and there the
lens task took 0.18 s of the elimination's 0.20 s. On one
thread the same call took 48 s; on five, 11 s.

The factorization alone, timed on the 2,002-column reduced system of the first
rung of that round, assembled by the elimination of both triangles, best of
five: nalgebra's unblocked LU took 2.4 s
under the load of that moment, its unblocked Cholesky 0.62 s, and the blocked
factorization 0.072, 0.053, 0.058, 0.066, 0.088 and 0.11 s at tiles of 32, 64,
96, 128, 192 and 256 columns, which is why the tile is 64. On one thread the
blocked factorization took 0.25 s at a tile of 64 or 128.

A full default adjustment, three rounds to convergence, ran 143 iterations
and 202 rungs in both. With both triangles and LU it took 492 s, of which the
elimination took 191 s, the factorization 282 s and the normal equations
12 s. With one triangle and Cholesky it took 43 s and, in a second run under
more load, 53 s, of which the elimination took 18 and 25 s, the factorization
9 and 13 s and the normal equations 6 s.

**Closeness.** At the first rung of each of the three iterations above, the
step of the new solve differed from the step of the old one, both triangles
assembled serially and factored by LU on the same inputs, by `9.5·10⁻¹²`,
`2.7·10⁻¹²` and `3.4·10⁻¹⁵` of its norm. The lower triangles of the two
systems differed by at most `10⁻¹⁵` of the largest entry. Most of the step's
difference is the factorization's and the old system's own asymmetry: Cholesky
and LU on the same new system differed by `7.7·10⁻¹²`, and LU on the old
system with its upper triangle mirrored from its lower differed from LU on the
old system as assembled by `1.2·10⁻¹¹`. After the full adjustment the two
results differ by at most `1.9·10⁻¹²` of the camera centres' extent in a
point, `1.5·10⁻¹⁴` in a camera centre and `3·10⁻¹³` degrees in a rotation,
the costs reported after each iteration by at most `2.8·10⁻¹¹` relative and
the final cost by `3·10⁻¹⁵`, and the median residual is 0.4564239935998 px in
both. No point changed between a position and a direction.

On six test-data adjustments, each with three rounds to convergence (the seoul
bull ground truth `_v01` with its cameras held; its `_v02` with every release;
the seoul bull and dino solve files with focal, distortion and principal point
and with the focal released; the Kerry Park ground truth `_v02` with focal and
distortion; and the seattle backyard solve file with every release), each run
took the same number of iterations and the same round ends before and after,
and the results differ by at most `1.5·10⁻¹¹` of the extent in a point,
`10⁻¹²` in a camera centre, `4·10⁻¹¹` degrees in a rotation and `10⁻¹²` in
any reported cost. Best of five runs, the seoul bull ground truth held took
0.11 s before and 0.075 s after, every release on `_v02` 0.52 s and 0.23 s,
and the dino solve with its focal released 2.5 s and 0.83 s.

**Determinism.** The three-iteration run gave the same bits on 1, 5 and 32
threads and from run to run, in every pose, point and reported cost, and so
did each of the six test-data adjustments on one thread and on 32.

**Cancellation.** A cancel set 0.3, 0.4, 0.7, 1.5, 2.2, 3, 6, 9, 15, 25 and
35 s into a full adjustment returned 0.090 to 0.125 s after the flag was set,
against 0.18 to 1.97 s with the elimination of both triangles and LU, whose
longest waits were an LU factorization already under way. In the runs whose
phases were read, the damping ladder ended 5 to 31 ms after the flag was set
and the round 20 ms after that; the remaining 70 ms or so is the call's own
work after its rounds end.

## The passes' defaults

This section measures the defaults of the passes and the decision steps of
[bundle-adjustment.md § Deciding inclusion between solves](bundle-adjustment.md#deciding-inclusion-between-solves),
step 2c-iii of
[../../drafts/bundle-adjustment-inclusion.md](../../drafts/bundle-adjustment-inclusion.md).
Each setting was varied on its own from the defaults, through the Python
binding `bundle_adjust_in_passes`, with every camera, per-image adjustment,
radial correction and rolling-shutter rate held as stored, as the passes hold
them by default, and every image posed on its own: the kernel has no rig, so
the Kerry Park images were not tied to their rig.

**The captures.** Four test-data ground truths: `seoul_bull_sculpture` `_v02`
(17 images, 1,220 observations), `kerry_park` `_v02` (48 images, 3,602),
`seattle_backyard` `_v01` (26 images, 2,377) and `dino_dog_toy` `_v01` (85
images, 23,432). The last is the 85-image object capture whose figures chose
the 5σ inlier test and the per-image σ of the mismatch test. Three captures
were not used to choose any default: a 156-image hilltop capture from a
two-fisheye 360° camera (1.72 million observations), a 62-image capture from
the same kind of camera (79,498) and a 260-image subset of a 2,078-image walk
with a two-fisheye camera, every eighth of its frames, keeping the points
still seen twice (35,767 observations). The two captures used before that
were cheapest to run, the 349-image object capture and the 337-image
tabletop capture, were run again at the defaults chosen here.

**The starts and the pixels.** Each capture was adjusted from four kinds of
start:

- *Real*: the stored pixels, from the reference as stored and from two
  perturbations of it, each image turned 0.2° about a random axis and its
  centre moved 0.5% of the extent of the camera centres (a tenth of both on
  the 349-image capture, as before). Scored against the reference.
- *Synthetic*: pixels projected from the reference through each image's own
  intrinsics, plus the reference's own residual vectors shuffled among each
  image's observations, so that the truth is the reference and the noise has
  the capture's own distribution and per-image level, its tail included.
  From the reference and from a perturbation.
- *Synthetic with outliers*: the same, with 2% of the observations moved by
  3 to 300σ, log-uniform, in a random direction, from two perturbations.
- *Displaced*: synthetic pixels, a perturbation, and three images with at
  least 40 observations turned 20° and moved 10% of the extent, from two
  seeds.

Errors are read after a similarity alignment whose rotation is the mean of
the images' relative rotations and whose scale and shift are fitted to the
camera centres given that rotation, so that a capture with a short baseline
is aligned by its orientations. The figures are the median and worst image's
rotation error and the worst centre error as a share of the extent.

### At the defaults

The defaults as now set (the `settled_fraction` of 0.003 below, with the
stopping rule and the keep test that the last two subsections describe),
against the default schedule from the same start. σ, the share set aside and the passes
are those of the first perturbed start, at the end of the passes. Rotation
errors are median / worst, in degrees; a displaced image counts as brought back under 1°.

| Capture | σ (px) | Set aside | Passes | Real, perturbed: passes / schedule | With outliers: passes / schedule | Displaced images brought back: passes / schedule |
|---|---|---|---|---|---|---|
| seoul bull | 0.077 | 3.9% | 3 | 0.037 / 0.058 against 0.004 / 0.009 | 0.039 / 0.075 against 0.028 / 0.086 | 6 of 6 / 0 of 6 |
| Kerry Park | 0.120 | 1.7% | 3 | 0.017 / 0.282 against 0.008 / 0.125 | 0.020 / 0.087 against 0.022 / 0.138 | 6 of 6 / 5 of 6 |
| seattle backyard | 0.046 | 1.6% | 3 | 0.005 / 0.013 against 0.001 / 0.007 | 0.012 / 0.031 against 0.012 / 0.070 | 6 of 6 / 1 of 6 |
| dino | 0.094 | 0.5% | 3 | 0.001 / 0.020 against 0.004 / 0.247 | 0.003 / 0.021 against 0.005 / 0.247 | 6 of 6 / 0 of 6 |
| hilltop, 156 images | 0.49 | 1.6% | 3 | 0.077 / 0.271 against 0.077 / 0.275 | 0.012 / 0.122 against 0.011 / 0.138 | 3 of 3 / 2 of 3 |
| 62 images | 0.46 | 5.7% | 5 | 0.181 / 3.33 against 0.625 / 135 | 0.043 / 2.95 against 0.396 / 155 | 2 of 3 / 0 of 3 |
| walk subset, 260 images | 0.195 | 2.9% | 5 | 0.135 / 2.25 against 0.115 / 1.05 | 0.114 / 6.37 against 0.111 / 2.62 | 3 of 3 / 1 of 3 |

The passes set aside 79% to 90% of the injected outliers on the sound
captures. Each adjustment of the four test captures took under a second; on
the hilltop capture the passes took 23 s in three passes from a perturbed
start, best of two runs, where they took 13 s in two passes under the earlier
stopping rule and the schedule 107 s, on a shared machine. The walk subset's
worst images, 2.25° and 6.37° off, are an image of 3 observations, which the
image classes call unconstrained; over its 257 images of 6 or more the worst
are 1.11° and 1.28°. The 349-image
capture settled in 2 passes 0.010° from its reference and the 337-image
tabletop capture in 2 passes 0.037° from its reference (0.043° in the draft's
figures), both the same at a `settled_fraction` of 0.001 and 0.003.

The last two rows are the captures the stopping rule and the keep test were
changed for, both described below: the 62-image capture's camera model fails
over part of each image, and the walk subset's passes settled after one pass
from a perturbed start. Under the earlier rules the 62-image capture ran to
the pass limit 6.37° off at worst, and the walk subset settled with σ at
14.7 px. The seattle backyard, dino and hilltop rows each take one pass more
than they did, since the passes now run at least to the third loss scale,
and end within 0.01° of where they did.

### Each setting

Each row varies one setting from the defaults. A run counts as better or
worse when its worst rotation error moved by more than 0.02° from the
defaults' on the same start; the runs are those of the six sound captures
(not the 62-image capture), 36 to 45 per row.

| Setting | Values tried | Better / worse runs | Passes to their limit | Mean change in passes | Kept, changed or provisional |
|---|---|---|---|---|---|
| `loss_scale_sigmas` [40, 16, 8] | [8]; [16, 8]; [20, 10, 5]; [40, 16, 8, 4]; [80, 32, 16] | 3/2; 3/0; 0/3; 0/0; 1/3 | none | −0.3 to +0.4 | kept |
| `guard_sigmas` 20 | 10, 15, 30, 50, ∞ | 3/1, 2/0, 0/0, 0/1, 0/0 | none | under ±0.2 | kept |
| inlier test 5σ (classes, tracks, resection) | 3, 4, 6, 8 | 0/0, 0/3, 0/0, 0/0 | 3 and 8 runs at 3σ and 4σ | +0.7, +0.9 at 3σ and 4σ | kept |
| `stuck_fraction` 0.5 | 0.3, 0.4, 0.6 | 0/0 each | none | 0 | provisional |
| `leave_stuck_fraction` 0.6 | 0.5, 0.7, 0.8 | 0/0 each | none | 0 | provisional |
| both `readmit_sigmas` 4 | 3, 4.5, 5 | 0/0 each | none | under ±0.05 | kept |
| `set_aside_sigmas` 5 | 4, 6, 8, 10, 15, ∞ | see below | 2 runs at 4σ | +1.3 at 4σ, −0.2 to −1.4 above | kept |
| `min_observations` 6 | 4, 10, 15 | 1/0, 0/1, 0/0 | none | 0 | provisional |
| `min_image_observations` 10 | 5, 20, 50 | 0/0, 0/0, 0/1 | none | under 0.05 | kept |
| `min_track` 2 | 3 | 0/7 | none | +0.2 | kept |
| `settled_fraction` 0.001 | 0, 0.0003, 0.003, 0.01 | 0/3, 0/0, 1/1, 1/1 | 6 runs at 0 | +1.7, +0.8, −0.7, −1.1 | changed to 0.003 |
| `max_passes` 8 | 4, 16 | 0/0 each | 3 runs at 4 | — | kept |
| `settled_sigma_fall` 0.1 | 0.05, 0.2, 1 | 0/0 each | none | 0 | new, kept |
| resection `keep_fraction` 0.6 | 0, 0.5, 0.7 | 0/0 each | none | 0 | new, kept |
| resection `min_consensus` 12 | 6, 8, 20 | 0/0 each | none | 0 | provisional |

**The loss scales and the guard.** No schedule of loss scales and no guard
moved the worst rotation error by more than about 0.05° on any run. The
schedule [16, 8] and a guard of 15σ were better on two or three runs of 36
to 45 and worse on none, too few and too small a gain to change a default
on. Without the guard, the 62-image capture's worst image
moved 15° from the reference start, against 4.4° with it. A guard
of 10σ kept out of every solve one displaced image of the walk subset, which
then stayed 29° off. Both are kept.

**The inlier test.** At 3σ and 4σ the track test, which reads the same
bound, kept changing more than the settled share of the observations from
pass to pass, and the passes ran to their limit on Kerry Park, the seattle
backyard, the walk subset and the hilltop capture, where at 4σ one sound
image was also classed stuck and its pose replaced 7 times. At 6σ and 8σ
nothing changed on the sound captures. 5σ is kept.

**The mismatch bound.** On the synthetic captures, whose truth is known, the
worst rotation error from the truth, in degrees, averaged over the starts:

| `set_aside_sigmas` | seoul bull | Kerry Park | seattle backyard | dino | hilltop |
|---|---|---|---|---|---|
| no outliers: 4 / 5 / 6 / 8 / 10 / ∞ | 0.058 / 0.095 / 0.094 / 0.088 / 0.075 / 0.075 | 0.085 / 0.085 / 0.077 / 0.106 / 0.180 / 0.180 | 0.042 / 0.033 / 0.038 / 0.038 / 0.038 / 0.038 | 0.021 / 0.019 / 0.020 / 0.020 / 0.020 / 0.020 | — |
| with outliers: 4 / 5 / 6 / 8 / 10 / ∞ | 0.056 / 0.070 / 0.085 / 0.056 / 0.060 / 0.071 | 0.096 / 0.098 / 0.098 / 0.095 / 0.121 / 0.142 | 0.038 / 0.038 / 0.054 / 0.048 / 0.048 / 0.053 | 0.017 / 0.017 / 0.017 / 0.016 / 0.016 / 0.016 | 0.131 / 0.122 / 0.115 / 0.114 / — / 0.109 |
| the schedule, no outliers / with | 0.070 / 0.112 | 0.138 / 0.121 | 0.038 / 0.074 | 0.132 / 0.229 | — / 0.138 |

No bound is best on every capture. 10σ and over leave Kerry Park twice as far
from the truth, and 4σ ran the walk subset's passes to their limit and set
aside 7% of its observations. 5σ is among the best on each capture and is
kept. Against the references themselves the bounds of 8σ and over move the
seoul bull and Kerry Park less, but the reference is not the truth, as the
next part shows.

**The stopping share.** A share of 0 ran the passes to their limit on the
hilltop capture and the walk subset, where the share changed fell under 0.1%
and stayed between 0.02% and 0.05%. Raising the default to 0.003 settled
the hilltop capture in 2 passes rather than 4, Kerry Park's synthetic starts
in 2 rather than 4, the seattle backyard's real starts in 2 rather than 4 and
the walk subset's in 3 rather than 5, with every rotation error within 0.04°
of 0.001's except one displaced start of the walk subset, which ended 2° closer
to the truth. 0.01 settled sooner still but left one seattle backyard start
0.024° further off; 0.003 is the default. These runs were made before the
settling pass had to read the last loss scale.

The two settings added since, `settled_sigma_fall` and the resection's
`keep_fraction`, were varied on the four test captures from six starts each,
and `settled_sigma_fall` also on the walk subset from four; they changed no
answer there. What chose them is in the last two subsections.

**The settings that change nothing measured.** The stuck share, the leaving
share, the consensus floor and `min_observations` changed no answer on the
sound captures, where no image was stuck but those displaced, which every
value brought back. They stay provisional: the one capture that exercised the
stuck class, the 62-image capture below, was not helped by any value. The
re-admission margins and `min_image_observations` also changed nothing, over
a range wide enough to say that they do not matter on these captures, and
are kept. `min_track` 3 set aside 43% of the walk subset's observations, most
of whose points have short tracks, and moved it 15° to 27°; 2 is kept.
`max_passes` 8 is kept: passes that settle took at most 5, and the only runs
that reached 8 at the defaults, on the 62-image capture, did not settle at 16
either.

### Kerry Park's and the seoul bull's moves from their references

From the reference as stored, the passes move Kerry Park's image 41, the
right fisheye of frame 18 with 35 observations, 0.282° from the reference,
and the seoul bull's image 0 0.058°, both more than the draft's 0.041° from
sound references. Neither move is the passes going wrong:

- **Kerry Park.** One of image 41's observations is 20 px from where its
  point projects once the mismatch test has set it aside (170σ); the
  reference, solved with it, has it 3 px off. Set aside, the image turns
  0.28°; with the mismatch test off, 0.09°. The rig, which
  the passes do not use, says which is right. Over the 24 frames the
  right-from-left rotation of each frame was compared with the mean over the
  frames of the same answer. In the reference, frame 18 is the frame furthest
  from that mean, 0.218° (median over frames 0.051°); after the passes it is
  0.021° (median 0.045°, worst frame 0.095°); with the mismatch test off it
  stays 0.137°, and the schedule leaves it 0.133°. Image 41 and its left
  partner both move, 0.28° and 0.16°, toward agreeing with the rig. The
  reference's image 41 was held off by the mismatch.
- **The seoul bull.** Image 0 has five observations set aside, 10σ to 17σ
  (0.8 to 1.3 px) from their points, and turns 0.058°; at a bound of 8σ it
  turns 0.018°. The capture's own precision is about that size: on its
  synthetic starts, with the truth known, the passes end 0.070° to 0.095° at
  worst from the truth and the schedule 0.070° to 0.112°, averaged over the
  starts with and without outliers (the mismatch bound's table), so a move of 0.058° from a reference solved with every observation
  is within what 1,220 observations of 17 images can say.

### A camera model that fails over part of each image

The 62-image capture is from a camera with two fisheyes, each modelled as an
`OPENCV_FISHEYE` lens. In the reference, 13% of the observations are 100 to
170 px from their points, all of them 1,440 to 2,016 px from the image
centre, the outer ring of the 3,840 px image, against a σ of 0.87 px. In 12
images most observations lie in that ring, and under half are within 5σ.
The image classes call these images stuck, the resection finds a pose at
which more of their observations fit, keeps it, and does so again on later
passes: from the reference start it kept 24 new poses in 8 passes and left
the worst image 4.4° and a centre 25% of the extent off; from the perturbed
starts 6.4° and 25%. With the resection off (a consensus floor no image
reaches) the passes settled in 4 passes 0.44° off at worst from the
reference start, and with the stuck class off (a `stuck_fraction` of 0)
0.42°; from a perturbed start 2.6° and 2.7°, where the schedule ended 135°
off. From the perturbed starts a stuck share of 0.1 or 0.2 still left 8 to
11 images stuck and the passes 5.8° to 20° off. Turning the resection off
would leave a displaced image where it is: with it off, two of three displaced images on this capture and
one of three on the hilltop capture stayed 12° to 20° off. No setting of the
stuck share, the leaving share or the consensus floor tells the two cases
apart; the keep test, more observations within 5σ at the new pose than at the
old, accepted a pose fitted to observations the camera model cannot place.
From the reference the poses it kept fitted under 3 points of share more than
the image's own, at shares of 0.14 to 0.43.

**The keep fraction.** The keep test now also asks that at least
`keep_fraction` of the image's observations be within 5σ at the new pose, so
that a pose at which the image would still be stuck is not kept, and the
passes do not resect again an image whose kept pose the next solve left
stuck. Rotation errors are the worst image's, centre errors the worst as a
share of the extent; the displaced starts give the displaced images' errors
and the worst of the other images:

| Start | Before: passes, worst rotation, worst centre | After: `keep_fraction` 0.6 |
|---|---|---|
| reference | 8, at the limit; 4.38°, 24.8% | 3; 0.49°, 0.76% |
| perturbed | 8, at the limit; 6.37°, 24.7% | 5; 3.33°, 4.97% |
| synthetic with outliers | 8, at the limit; 20.5°, 37.2% | 4; 2.95°, 3.84% |
| displaced, seed 1 | 8, at the limit; displaced 0.28° to 0.29°; the others 15.4°, 30.2% | 4; displaced 0.20°, 0.31° and 12.2°; the others 2.17°, 2.5% |
| displaced, seed 2 | 8, at the limit; displaced 0.37° to 0.41°; the others 14.3°, 30.5% | 4; displaced 0.32°, 0.33° and 19.5°; the others 2.65°, 3.5% |

From the real starts no pose is kept, and the passes end where they end with
the resection off. A `keep_fraction` of 0.7 gave the same answers as 0.6; 0.5
kept poses of two sound images and left the second perturbed start 4.94° off
where 0.6 left it 2.86°; 0, with the passes not resecting an image again,
settled in 3 to 5 passes rather than running to the limit, but still left
the real starts 4.4° to 4.7° off. The displaced image each displaced start
leaves is one whose own observations lie mostly in the outer ring: at the
pose the resection finds for it, 35% and 24% of them fit, as few as at the sound images beside it,
so no share of its observations tells it from them. On the sound captures the
displaced images' resected poses fit 71% to 100% of their observations, and
every value of `keep_fraction` up to 0.7 brought every one back.

### The walk subset from a perturbed start

On the walk subset the perturbation moved centres by 0.8 m in a scene where
many points are a few metres from the cameras. The first σ, read at the
start, was 23.6 px, so the first solve ran at a loss scale of 940 px. It
converged by its own test at a σ of 14.7 px, and the decisions at that σ set
aside 0.006% of the observations, resected nothing and classed no image
stuck, so the passes settled after one pass, 2.07° off at worst. Run on with
a share of 0, the second pass ended at 11.3 px, the third at 0.21 px, and the
passes reached 0.195 px and 2.2° by the eighth, against the schedule's
1.05°; from the reference itself the passes end 1.06° off, since the
subset's weakly seen images, three of them unconstrained, keep every method
over 1°. No setting
of the defaults then changed this: the stopping rule read the decisions, not
whether σ was still falling.

**The stopping rule.** The passes now settle no sooner than the pass that
reads the last loss scale, and not after a pass over whose solve σ fell by
more than `settled_sigma_fall`, a tenth, of the σ it was read in. From the
same start they ran 5 passes, σ ending each at 14.7, 11.3, 0.21, 0.199 and
0.195 px, and ended 0.135° off at the median, against 0.388° settled after
one, and 1.11° at worst over the 257 images of 6 or more observations,
against 2.07°. From the synthetic start with outliers, 0.114° and 1.28°
against 0.388° and 2.07°. Either rule alone gave the same passes, since σ
fell by 23% over the second pass. Where the first solve reaches the noise,
the first rule adds passes the decisions would not: the seattle backyard,
dino and hilltop captures settle in 3 passes where they settled in 2, within
0.01° of where they settled before.

## The reconstruction-level adjustment in passes

Step 3a of
[../../drafts/bundle-adjustment-inclusion.md](../../drafts/bundle-adjustment-inclusion.md)
made the passes the default of the reconstruction-level adjustment
([../reconstruction/bundle-adjust.md](../reconstruction/bundle-adjust.md)).
Each ground truth was adjusted from itself through
`EditedReconstruction.bundle_adjust` with every camera held, once at the
default, the passes, and once under the explicit default schedule, the
default before the step. The movement is that of the camera centres from the
ground truth after a similarity fitted to them, and the rotation change the
largest of an image's; the time is the best of three runs on one thread of
the calling process, the solves on the rayon pool.

| Ground truth | Run | Time | Median residual | Centres moved (median, worst) | Worst rotation | Deleted | σ, passes, set aside |
|---|---|---|---|---|---|---|---|
| seoul bull `_v02` | schedule | 0.02 s | 0.101 → 0.100 px | 0.1, 0.3 mm | 0.009° | 0 | |
| | passes | 0.02 s | 0.100 → 0.093 px | 0.9, 2.4 mm | 0.061° | 5 | 0.077 px, settled after 3, 43 |
| Kerry Park `_v02` | schedule | 0.07 s | 0.150 → 0.148 px | 2.2, 12.6 mm | 0.121° | 0 | |
| | passes | 0.08 s | 0.149 → 0.143 px | 6.4, 109.2 mm | 0.282° | 2 | 0.120 px, settled after 3, 60 |
| dino `_v01` | schedule | 0.25 s | 0.112 → 0.111 px | 0.0, 0.0 mm | 0.006° | 0 | |
| | passes | 0.18 s | 0.112 → 0.111 px | 0.0, 0.1 mm | 0.020° | 0 | 0.093 px, settled after 3, 118 |
| seattle backyard `_v01` | schedule | 0.05 s | 0.057 → 0.057 px | 0.1, 0.3 mm | 0.008° | 0 | |
| | passes | 0.04 s | 0.057 → 0.055 px | 0.3, 1.3 mm | 0.014° | 0 | 0.046 px, settled after 3, 38 |

The "before" median differs between the two runs where the passes delete
points, since both medians are over the points that survive. No image was
stuck or unconstrained. The larger moves under the passes are the ones
[§ Kerry Park's and the seoul bull's moves from their references](#kerry-parks-and-the-seoul-bulls-moves-from-their-references)
explains: Kerry Park's image 41, the worst centre and rotation, turning
toward agreeing with the rig once its mismatched observation is set aside,
and the seoul bull's image 0 within the capture's own precision. The points
deleted are those the passes left set aside, whose tracks no place fits
within 5σ. The times are within the runs' spread of each other: these
ground truths start converged, so the passes settle at their minimum of three
passes, each a short solve.

**The race under the passes.** On the race tests' synthetic scenes (12
`SFMTOOL_PINHOLE` images, rates planted on rows or on columns), the race's two
plain solves after the passes stop the solve on the other setting at round 2,
iteration 1, the first pair of the derived prior's second run, at a gap of
1729 and 1645 units, and choose the planted setting; under the default
schedule the rule stopped it at round 2, iteration 6 and 3. On the seoul bull
`_v01` ground truth switched to `SFMTOOL_PINHOLE,coeffs=4`, releasing the focal,
the spline and the rates (`sfm xform --bundle-adjust
image_rolling_shutter=on`), the race after the passes stops columns at round
1, iteration 11, at a gap of 112 units over 1199 observations; on the
binding tests' seoul bull fixture switched to `SFMTOOL_PINHOLE,coeffs=6` with
both corrections released, whose two solves ended nearly level under the
schedule and were not stopped, it stops columns at round 1, iteration 8, at a
gap of 103 units. The early stop keeps its use under the passes: both solves
run over one set from one state, so every pair is judged.

## Growth and the rotation initialisation on the passes

Step 3c-ii of
[../../drafts/bundle-adjustment-inclusion.md](../../drafts/bundle-adjustment-inclusion.md)
ran growth's adjustments, its finishing adjustment and the rotation
initialisation's finishing adjustment on the passes, measured them against
the schedule each runs, and kept each on the schedule. The passes matched or
came near the schedule on tracks without mismatches, and lost images and
poses where many keypoints were moved to random pixels, for the reason the
draft's open question "A contaminated start" gives.

**Growth.** `grow_reconstruction` at its defaults was given the tracks of each
test-data reconstruction below, one camera's images, its three images seeded
at their poses in that file (the image with the most observations and the
two most covisible with it), and the camera without per-image adjustments.
The poses grown were compared, by image name, with the dataset's ground
truth (seoul bull `_v02` for its solve file) after a similarity fitted to the
camera centres; centres are in metres. The passes ran three at most in each
growth adjustment and at their defaults in the finishing adjustment, the
release unchanged. Times are the best of three runs.

| Tracks | Run | Registered | Time | Centres (median) | Rotation (median, worst) | Median residual |
|---|---|---|---|---|---|---|
| seoul bull `_v01` | schedule | 17/17 | 0.18 s | 5.2 mm | 0.14°, 0.42° | 0.25 px |
| | passes | 17/17 | 0.14 s | 6.7 mm | 0.31°, 0.66° | 0.23 px |
| seoul bull `_v02` | schedule | 17/17 | 0.15 s | 20.7 mm | 0.32°, 1.26° | 0.17 px |
| | passes | 17/17 | 0.14 s | 21.3 mm | 0.32°, 1.29° | 0.16 px |
| seoul bull solve file | schedule | 17/17 | 0.26 s | 43.5 mm | 1.81°, 3.10° | 0.28 px |
| | passes | 17/17 | 0.20 s | 30.8 mm | 1.93°, 3.10° | 0.26 px |
| seattle `_v01` | schedule | 26/26 | 0.34 s | 13.4 mm | 1.00°, 1.32° | 0.11 px |
| | passes | 26/26 | 0.35 s | 13.0 mm | 1.00°, 1.33° | 0.11 px |
| seattle solve file | schedule | 26/26 | 0.35 s | 13.4 mm | 1.46°, 1.84° | 0.21 px |
| | passes | 26/26 | 0.43 s | 13.3 mm | 1.48°, 1.82° | 0.21 px |
| Kerry Park `_v02`, camera 0 | schedule | 24/24 | 0.27 s | 23.4 mm | 0.03°, 0.16° | 0.13 px |
| | passes | 24/24 | 0.25 s | 23.9 mm | 0.07°, 0.15° | 0.13 px |
| Kerry Park `_v02`, camera 1 | schedule | 24/24 | 0.22 s | 7.4 mm | 0.03°, 0.22° | 0.12 px |
| | passes | 24/24 | 0.23 s | 13.4 mm | 0.07°, 0.28° | 0.11 px |
| dino `_v01` | schedule | 85/85 | 4.23 s | 5.6 mm | 0.66°, 1.35° | 0.59 px |
| | passes | 85/85 | 2.07 s | 5.6 mm | 0.67°, 1.37° | 0.64 px |
| dino solve file | schedule | 85/85 | 4.34 s | 5.3 mm | 1.09°, 2.07° | 0.84 px |
| | passes | 85/85 | 2.47 s | 5.6 mm | 1.07°, 2.05° | 0.94 px |

The rotations are the shared camera's, without the ground truths' per-image
adjustments, so a degree of error on seattle is the model's and not growth's.
Every test of growth on its synthetic orbits also passed on the passes.
The same runs with a share of the keypoints moved to uniformly random pixels
(the same draw for both runs) are where the passes fall behind:

| Tracks, keypoints moved | Schedule | Passes |
|---|---|---|
| seoul bull solve file, 10% | 17/17, 40 mm, 1.97° | 17/17, 250 mm, 22.6° |
| Kerry Park camera 0, 10% | 24/24, 19 mm, 0.07° | 23/24, 17 mm, 0.06° |
| seoul bull solve file, 20% | 17/17, 72 mm, 1.66° | 8/17, 11 mm, 1.80° |
| seattle `_v01`, 20% | 24/26, 25 mm, 0.82° | 19/26, 12 mm, 0.68° |
| Kerry Park camera 0, 30% | 24/24, 0.32 m, 2.23° | 24/24, 7.0 m, 39.0° |
| dino `_v01`, 30% | 85/85, 5.7 mm, 0.68° in 3.5 s | 25/85, 0.22 m, 126° in 122 s |

Each cell is the images registered, the median centre error and the median
rotation error; the passes' column is with the guard at 10σ in the growth
adjustments for the 20% rows, the setting that did best there. The seoul bull
ground truths at 30% fail under both. Two effects, each followed through the
passes' reports:

- **A contaminated start.** Growth's refill triangulates a cluster through
  every observation, so with 30% of keypoints moved most points are off, and
  σ at the start of the first growth adjustment on the dino tracks was 16.7 px
  (57 px at the start of a finishing adjustment after growth on the schedule).
  The loss and guard scale with it, the first solve is close to least squares
  over the moved keypoints, and the reconstruction slides. On the seoul bull
  solve file at 10%, one growth adjustment's first pass rotated an image by
  6° and the median rotation error rose from 2.3° to 18°, from a start at
  σ 0.38 px with the guard at 20σ, 7.6 px, which kept most moved keypoints in;
  at 10σ it did not. On its own, the finishing adjustment on the passes after
  growth on the schedule kept every image registered but moved Kerry Park
  camera 0 at 30% to 6.8 m and the dino tracks at 30% to 13.9°.
- **The guard against a new pose.** A force-accepted image that growth
  rejected had no P3P consensus and was posed by the neighbour-initialised
  fallback, tens of pixels off (§ "Growth on the passes" below), while σ is
  about 0.2 px, so the guard leaves most of its observations out and its
  verification adjustment cannot bring it in: on the seoul bull solve file at
  20%, image 8 ended at 13% within 3 px, under the acceptance bar of 18%,
  where the schedule brought it to 59%, and growth stopped at 8 images.

Loss scales of 2σ to 40σ, guards of 3σ to 20σ and none, and one to eight
passes were tried on the moved-keypoint cases; none kept every case at the
schedule's registrations and errors. One pass registered every image on the
seoul bull solve file at 10%, but a single pass decides nothing between solves.

**The rotation initialisation.** On the synthetic far-field scenes of its
tests (6 seeds each of 10 and 24 images, 0.2 px noise), the passes at their
defaults matched the schedule to 0.0003° in rotation and 10⁻⁴ of the scene's units in the centres, with every inlier
fraction, now counted within 5σ, at 0.999 or 1, in 0.03 to 0.12 s against
0.05 to 0.17 s. With 10% of keypoints moved, the 10-image scene of seed 0
improved from a median centre error of 0.88 to 0.0005 of the scene's units,
the cameras being 0.4 apart, and inlier fractions of 0.19 to 0.83. Every other seed posed a core of only
the seed pair, the translation growth finding no third image; there the
passes start from σ of about 88 px over the pair's observations, and the
pair's relative rotation moved from 0.003° to 0.07° off to 5.6° to 43°, with
every inlier fraction 0, where the schedule kept it, and four of the eleven
counted 0.73 to 0.79 of the observations within 4 px.

## The consensus start on the passes

These runs decided the consensus start of the adjustment in passes and its
default
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)):
before the first solve every point that is not held is placed again by the
consensus fit at a bound of `mismatch.set_aside_sigmas` (5) times σ, read in
up to four rounds from the start's σ down, and what the fit names is set
aside. They repeat the measurements of § "Growth and the rotation
initialisation on the passes" above, step 3c-ii's, of growth and the rotation
initialisation on the passes
([../../drafts/bundle-adjustment-inclusion.md](../../drafts/bundle-adjustment-inclusion.md)
§ "A contaminated start") with the start on and off, against the schedule
each caller runs today, and check the start on clean data. Growth and the
rotation initialisation were switched to the passes for these runs only, by a
build that is not in the repository, as step 3c-ii switched them. These runs
read every round's bound in the median's σ alone; § "The consensus start's
bound from the lower quartile" below repeats them with the bound read in the
lower of it and the lower quartile's σ, as the start reads it now.

**Growth.** `grow_reconstruction` at its defaults was given the tracks of one
camera's images of a test-data file, the camera without per-image
adjustments, and three images seeded at their poses in that file: the image
with the most observations and the two that share the most points with it.
A share of the observations, drawn at random with seed 7, had its keypoint
moved to a pixel drawn uniformly over the frame. Each growth adjustment ran
at most three passes, the finishing adjustment the default passes, the
release unchanged. The poses grown were compared by image name with the
dataset's ground truth (seoul bull `_v02` for its solve file) after a
similarity fitted to the camera centres. Each cell is the images registered,
the median centre error, the median and worst rotation error, the median
residual over every observation of the result, and the time, the best of
three runs at 0% and one run otherwise. The draw differs from step 3c-ii's,
so the rows with keypoints moved are not the same cases as its table's.

| Tracks | Moved | Schedule | Passes | Passes with the consensus start |
|---|---|---|---|---|
| seoul bull solve file | 0% | 17/17, 43.5 mm, 1.81° (3.10°), 0.28 px, 0.21 s | 17/17, 32.4 mm, 1.89° (3.06°), 0.26 px, 0.80 s | 17/17, 49.3 mm, 1.89° (4.41°), 0.24 px, 0.15 s |
| | 10% | 17/17, 50.6 mm, 1.66° (2.85°), 0.37 px, 0.63 s | 17/17, 50.0 mm, 1.58° (2.70°), 0.34 px, 3.97 s | 8/17, 13.4 mm, 1.22° (2.35°), 0.22 px, 0.10 s |
| | 20% | 9/17, 69.9 mm, 7.87° (8.50°), 0.58 px, 0.32 s | 7/17, 20.8 mm, 1.58° (2.61°), 0.52 px, 0.65 s | 9/17, 420 mm, 7.80° (10.40°), 0.30 px, 0.21 s |
| | 30% | 6/17, 14.8 mm, 2.86° (3.33°), 7.52 px, 0.23 s | 6/17, 384 mm, 74.3° (131°), 49.8 px, 5.73 s | 7/17, 11.2 mm, 1.60° (2.13°), 0.40 px, 0.10 s |
| Kerry Park `_v02`, camera 0 | 0% | 24/24, 23.3 mm, 0.03° (0.16°), 0.13 px, 0.25 s | 24/24, 23.8 mm, 0.07° (0.15°), 0.13 px, 0.47 s | 24/24, 25.0 mm, 0.07° (0.18°), 0.13 px, 0.23 s |
| | 10% | 24/24, 30.8 mm, 0.09° (0.20°), 0.16 px, 0.59 s | 24/24, 27.5 mm, 0.08° (0.19°), 0.15 px, 0.59 s | 24/24, 26.4 mm, 0.05° (0.14°), 0.13 px, 0.27 s |
| | 20% | 24/24, 36.4 mm, 0.12° (0.25°), 0.19 px, 1.75 s | 22/24, 26.9 mm, 0.20° (0.26°), 0.18 px, 3.34 s | 24/24, 22.3 mm, 0.08° (0.19°), 0.14 px, 0.26 s |
| | 30% | 22/24, 2.09 m, 13.8° (81.4°), 0.41 px, 1.96 s | 16/24, 6.20 m, 154° (171°), 61.0 px, 47.8 s | 23/24, 27.1 mm, 0.07° (0.23°), 0.15 px, 0.31 s |
| seoul bull `_v01` | 0% | 17/17, 5.2 mm, 0.14° (0.42°), 0.25 px, 0.19 s | 17/17, 6.7 mm, 0.31° (0.66°), 0.23 px, 0.21 s | 17/17, 8.0 mm, 0.43° (1.22°), 0.21 px, 0.12 s |
| | 20% | 17/17, 442 mm, 11.9° (58.9°), 0.91 px, 0.83 s | 17/17, 13.2 mm, 0.34° (0.80°), 0.59 px, 0.30 s | 17/17, 7.6 mm, 0.88° (1.32°), 0.27 px, 0.13 s |
| seattle `_v01` | 0% | 26/26, 13.3 mm, 0.98° (1.32°), 0.11 px, 0.25 s | 26/26, 12.8 mm, 0.98° (1.33°), 0.11 px, 0.26 s | 26/26, 12.9 mm, 0.80° (1.13°), 0.10 px, 0.30 s |
| | 20% | 26/26, 16.0 mm, 0.53° (2.31°), 0.17 px, 0.81 s | 21/26, 11.9 mm, 0.91° (1.09°), 0.17 px, 0.37 s | 26/26, 13.2 mm, 0.75° (1.11°), 0.12 px, 0.30 s |
| dino `_v01` | 0% | 85/85, 5.6 mm, 0.66° (1.35°), 0.59 px, 4.69 s | 85/85, 5.6 mm, 0.67° (1.37°), 0.64 px, 2.01 s | 85/85, 5.8 mm, 0.68° (1.38°), 0.52 px, 2.30 s |
| | 10% | 85/85, 5.7 mm, 0.66° (1.33°), 0.71 px, 9.30 s | 85/85, 5.6 mm, 0.66° (1.35°), 0.83 px, 1.95 s | 85/85, 5.9 mm, 0.70° (1.46°), 0.57 px, 2.66 s |
| | 20% | 85/85, 5.8 mm, 0.67° (1.33°), 0.98 px, 6.54 s | 85/85, 5.5 mm, 0.65° (1.33°), 1.39 px, 2.93 s | 85/85, 5.7 mm, 0.73° (1.37°), 0.66 px, 2.56 s |
| | 30% | 85/85, 5.5 mm, 0.69° (1.35°), 68.0 px, 2.98 s | 29/85, 274 mm, 26.7° (160°), 65.5 px, 160 s | 85/85, 5.7 mm, 0.69° (1.42°), 0.85 px, 2.64 s |

The rotations are the shared camera's, without the ground truths' per-image
adjustments, so the degree of error on seattle is the model's and not
growth's. With the start, the passes register every image of the dino, Kerry
Park and seattle tracks at every share measured but Kerry Park's 30% (23 of
24), at the clean runs' errors, where without it they lost 56 of 85 images
of the dino tracks and 8 of 24 of Kerry Park's at 30%, and the schedule left
Kerry Park's 30% 2.09 m and 13.8° off and the seoul bull `_v01` at 20% 0.44 m
off. On clean tracks the start changes the errors by no more than the
passes' own spread against the schedule, but for the seoul bull `_v01`,
whose worst rotation error rose from 0.66° to 1.22°, and the seoul bull
solve file, whose worst rotation error rose from 3.06° to 4.41° and median
centre error from 32.4 mm to 49.3 mm. With 20% moved on the seoul bull
`_v01` tracks the passes without the start held too, at a lower median
rotation error, 0.34° against 0.88°.

The seoul bull solve file, 17 images and 623 points, is the exception: with
keypoints moved, growth stops early under all three, and which one registers
the most changes with the draw. At 10% and 20% with the draws of seeds 7, 8
and 9:

| Moved | Schedule | Passes | Passes with the consensus start |
|---|---|---|---|
| 10% | 17, 17, 17 | 17, 8, 17 | 8, 17, 17 |
| 20% | 9, 17, 17 | 7, 8, 11 | 9, 8, 11 |

Each cell is the images registered with each draw. The stops are the second
effect step 3c-ii found, the guard against a new pose: a force-accepted
image with no P3P consensus is posed by the neighbour-initialised fallback,
tens of pixels off, while σ is about 0.2 px, so the guard leaves most of its
observations out of its verification adjustment and growth rejects it. The consensus start does not change that, and on these tracks
the schedule still registers more images at 20%.

**The rotation initialisation.** `rotation_init` was run on the far-field
scene of its tests (`far_field_scene` with 130 near and 160 far clusters and
0.2 px of noise), 10 images, scene seeds 11 to 16, with 10% of keypoints
moved to random pixels. Each cell is the images posed and the median and
worst rotation error after aligning to the truth.

| Seed | Schedule | Passes | Passes with the consensus start |
|---|---|---|---|
| 11 | 10, 0.021° (0.031°) | 10, 0.003° (0.004°) | 10, 0.010° (0.023°) |
| 12 | 2, 0.008° | 2, 13.3° | 2, 0.009° |
| 13 | 2, 0.022° | 2, 5.15° | 2, 0.011° |
| 14 | 2, 5.72° | 2, 5.75° | 2, 0.007° |
| 15 | 2, 0.009° | 2, 42.6° | 2, 0.009° |
| 16 | 10, 0.015° (0.029°) | 10, 0.005° (0.010°) | 10, 0.013° (0.032°) |

On the two-image cores, where the passes start from σ of 60 to 210 px, the
consensus start brings σ to 0.2 to 0.7 px before the first solve and the pair
ends within 0.011° of the truth, where without it it ended 5° to 43° off and
the schedule 5.7° off on one seed. On the ten-image cores it is between the
schedule and the passes without it, all within 0.04°. Without moved
keypoints, on the six seeds of 10 and of 24 images, the start moves the
passes' median rotation error by at most 0.0005°, but on one 24-image
scene, where it brought it from 0.032° to 0.008°, the schedule's 0.007°; on
4 of those 12 scenes no round lowered σ and nothing changed. The 24-image scenes with 10% moved
pose nothing under any of the three.

**Clean starts.** The reconstruction-level adjustment at its defaults
(`EditedReconstruction.bundle_adjust`) was run on each test-data file as it
stands, with the start off and on. The table gives the largest difference
between the two answers and, beside it, the largest change the adjustment
itself made to the file's poses with the start off.

| File | Median residual, off / on | Between the answers | The adjustment's own move |
|---|---|---|---|
| seoul bull `_v01` | 0.221 / 0.219 px | 0.185°, 7.4 mm | 0.398°, 22.9 mm |
| seoul bull `_v02` | 0.093 / 0.091 px | 0.022°, 1.1 mm | 0.061°, 3.0 mm |
| seoul bull solve file | 0.255 / 0.239 px | 0.377°, 15.7 mm | 0.987°, 70.4 mm |
| dino `_v01` | 0.111 / 0.109 px | 0.036°, 0.15 mm | 0.020°, 0.14 mm |
| dino solve file | 0.938 / 0.921 px | 0.072°, 1.2 mm | 0.156°, 2.0 mm |
| seattle `_v01` | 0.055 / 0.055 px | 0.016°, 1.1 mm | 0.014°, 1.2 mm |
| seattle solve file | 0.209 / 0.194 px | 0.120°, 8.5 mm | 0.199°, 8.3 mm |
| Kerry Park `_v02` | 0.143 / 0.143 px | 0, 0 | 0.282°, 119 mm |

The answers differ by less than the adjustment moves the file, or by about as
much on the dino and seattle ground truths, where it moves them by
hundredths of a degree; on Kerry Park no round lowered σ and the answer is
the same. The times were within a few hundredths of a second of each other.

**The default.** The start is on by default: it holds every contaminated
start measured on the dino, Kerry Park, seattle and seoul bull `_v01` tracks
and on the rotation initialisation's two-image cores, where the passes
without it lost images of the dino tracks at 30%, of Kerry Park's at 20% and
30% and of the seattle tracks at 20%, and left the two-image cores 5° to 43°
off. On the reconstruction-level adjustment's clean starts it changes the
answer by about the adjustment's own reach or less; on clean growth it
raises the worst rotation error on the seoul bull `_v01` and solve-file
tracks, as above. Its bound is the mismatch test's, five σ, so the start
sets aside what the first pass's mismatch test would, read before the solve
rather than after it.

**What this says about switching.** On these runs the rotation
initialisation's finishing adjustment held on the passes with the start
wherever the schedule did, and on one seed where the schedule did not; it
runs on them, with its far field started at the direction of its rays
(§ "The rotation initialisation on the passes" below). Growth on the passes with the start holds
the contaminated dino, Kerry Park and seattle tracks better than the
schedule, but the seoul bull solve file still loses images to the guard
against a new pose at 10% and 20%, and the seoul bull `_v01`'s worst clean
rotation error is higher, so growth should move only once the guard's effect
on a force-accepted image is settled.

### The rotation initialisation on the passes

These runs decided the move of the rotation initialisation's finishing
adjustment to the passes at their defaults, with the consensus start
([rotation-init.md § 4](rotation-init.md#4-translation-growth)). They were
taken on the committed code, its schedule reached through
`RotationInitOptions::schedule`, an option step 4a of
[../../drafts/bundle-adjustment-inclusion.md](../../drafts/bundle-adjustment-inclusion.md)
removed, on the scenes of the table above:
`far_field_scene` with 130 near and 160 far clusters and 0.2 px of noise,
scene seeds 11 to 16, the same seeds of the moved keypoints, `min_images` 2
and `max_images` 40, in a release build. Times are the best of three calls. These runs read the
consensus start's bound in the median's σ alone; § "The consensus start's
bound from the lower quartile" below gives what reading it in the lower
quartile's as well changes.

**The far field's start.** Run as the runs above ran it, with each far-field
cluster entering the passes at the midpoint the growth triangulated, the
passes with and without the consensus start left every posed image of 4 of
the 12 clean scenes (10 images, seed 14; 24 images, seeds 11, 14 and 15)
classed stuck and ended `Degenerate` after one pass, with 123 to 265 points
set aside, every inlier fraction 0 and the rotations 0.011° to 0.31° off,
where the schedule ended 0.003° to 0.048° off; with no guard the 10-image
scene held and the three 24-image ones did not. The kernel reads a marked
row as a direction, and a midpoint of nearly parallel rays near the cameras
or behind them, read as a direction from the world origin, misses its
observations, which the schedule's re-triangulation rounds replaced and the
passes do not. Each far-field cluster now starts at the mean of its observed
rays turned into the world by the posed rotations, and a cluster the growth
left unplaced takes no part. With that start the passes end every clean scene
at the schedule's rotations, and without the consensus start they hold the
two-image cores the table above shows them losing.

**Clean scenes.** On the 12 clean scenes the passes with the consensus start
end within 0.001° of the schedule's median rotation error (0.0025° to
0.0473° against 0.0024° to 0.0479°) and within 0.00002 of the scene's units
of its median centre error on the cores of 10 to 12 images, with the same
inlier fractions, now counted within 5σ: 1 on every 10-image scene, 0.98 to
1 on the 24-image cores of 11 and 12 images, and 0.62 to 1 on the 24-image
cores of all 24, where the schedule's are 0.63 to 1. On those three cores the
passes leave 232 to 245 of about 280 points placed, setting the rest aside,
where the schedule keeps them all
([../../../reports/2026-12-23-spec-audit.md](../../../reports/2026-12-23-spec-audit.md#carried-from-findings-files)).
They took 0.06 to 0.08 s on the 10-image scenes against 0.08 to 0.15 s, and
0.03 to 0.60 s on the 24-image ones against 0.04 to 0.94 s.

**10% of keypoints moved.** Each cell is the images posed, the median and
worst rotation error, the median centre error in the scene's units on a core
of 10 (the cameras about 0.4 apart), the inlier fractions and the time.

| Seed | Schedule | Passes without the start | Passes (the default) |
|---|---|---|---|
| 11 | 10, 0.021° (0.031°), 0.89, 0.22–0.26, 0.29 s | 10, 1.52° (12.9°), 0.87, 0.17–0.66, 1.27 s | 10, 0.010° (0.023°), 0.80, 0.51–0.60, 0.31 s |
| 12 | 2, 0.008°, 0.70–0.74, 0.08 s | 2, 0.009°, 0.48–0.51, 0.06 s | 2, 0.009°, 0.47–0.50, 0.10 s |
| 13 | 2, 0.022°, 0.69–0.77, 0.10 s | 2, 0.030°, 0.44–0.48, 0.14 s | 2, 0.011°, 0.44–0.48, 0.25 s |
| 14 | 2, 5.72°, 0.05, 0.06 s | 2, 0.007°, 0.48–0.50, 0.08 s | 2, 0.007°, 0.47–0.49, 0.06 s |
| 15 | 2, 0.009°, 0.67–0.78, 0.12 s | 2, 0.010°, 0.44–0.51, 0.03 s | 2, 0.009°, 0.44–0.50, 0.15 s |
| 16 | 10, 0.015° (0.029°), 1.09, 0.24–0.28, 0.39 s | 10, 0.005° (0.007°), 0.0004, 0.80–0.87, 0.32 s | 10, 0.013° (0.032°), 1.14, 0.51–0.60, 0.36 s |

The two-image cores end within 0.012° under the default, where the schedule
left seed 14's 5.7° off. On the ten-image cores the default stays within
0.04°, and the passes without the start, from the rays' direction, turned
seed 11's images by up to 12.9°. The centres of both ten-image cores are as
far off under the default as under the schedule, two to three times the
cameras' spacing, where the passes without the start placed seed 16's within
0.0004. The inlier fractions are
lower than the schedule's on the two-image cores because they count within
5σ, about 1 px, rather than 4 px. The 24-image scenes with 10% moved pose
nothing under any of the three.

**The defaults' core size.** At `min_images` 8 and `max_images` 14, the
defaults, every scene above but three is posed the same; the 24-image scenes
of seeds 12, 13 and 16 stop at 14 images, where the default ends 0.0093°,
0.0066° and 0.0049° off in median rotation against the schedule's 0.0146°,
0.0056° and 0.0054°, with the same inlier fractions.

**Other callers.** The binding `sfmtool.geometry.rotation_init` runs the
default, the passes; no command, script or other crate function calls the
rotation initialisation. Run on the pinhole-equivalent tracks of one camera
of each test-data ground truth (the seoul bull `_v02`, seattle `_v01`, Kerry
Park `_v02` camera 0 and dino `_v01`), with and without 10% of keypoints
moved, it poses nothing under the schedule or the passes: no rotation edge
validates, or the largest component holds 2 to 4 images. None of those
captures has the far field it needs.

### The consensus start's bound from the lower quartile

These runs decided that each round of the consensus start reads its bound in
the lower of σ at the residuals' median and σ at their lower quartile
(`CONSENSUS_START_QUANTILE`), rather than in the median's alone
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)). They
were taken on a build that also switched growth to the passes, each growth
adjustment at most three passes and its finishing adjustment the default
passes, as in the runs above, with the guard sparing a newly force-accepted
image's observations in its verification adjustment, the rule growth runs
now (§ "Growth on the passes" below).
The rule kept the median's σ as the stopping test: a round is kept where it
lowers that σ and followed by another while it falls by more than
`settled_sigma_fall`.

**Why the median stopped the start.** On growth's synthetic arc capture (14
images on an arc of 72° about a cylinder of 120 points, every point in every
image, 0.2 px of noise, 30% of keypoints moved to random pixels, three images
seeded at their poses, seed 5), the first growth adjustment, over six
images, started at σ 178.7 px. Its residual norms were 0.10, 0.15, 0.58,
211.7 and 790 px at their 5%, 10%, 25%, 50% and 75% points: about a quarter
were the noise's, and the median read the points placed through moved
keypoints. A round at five times the median's σ, 893 px, named 12
observations, lowered σ to 164.6 px, a fall of 8%, and ended the start; the
first pass turned an image by 33° and the passes ended `Degenerate`. Rounds
from the same start at fixed bounds read σ of 33.4 px at 300 px, 0.20 px at
100 px and 0.16 to 0.17 px from 20 px down. The lower quartile reads σ at
0.76 px, so the first round is at 3.8 px: it sets aside 131 observations and
31 points with no consensus, σ falls to 0.16 px, and growth registers all 14
images within 0.1°.

Three candidates were tried against the median's bound: keeping on while σ
fell at all, up to four or eight rounds, which from 893 px lowered the bound
by a few percent a round and registered every image on 4 and 2 of the six
draws of that row; the lower of the median's σ and the σ read at the 10th or
the 25th percentile of the same residuals; and the 25th percentile's σ only
where the median's was more than `set_aside_sigmas` times it, which leaves
every start with a lower share of mismatches as it was, and which held 66 of
the 72 arc draws below and 2289 images within 5° on the test-data draws
below. Reading the bound at a lower percentile at every round held the most
arc draws and test-data draws; the 10th percentile was the weaker of the two on the test data
(1520 images within 5° on the 50 runs below, against 1585 at the quartile)
and, on the rotation initialisation's clean 24-image scene of seed 15, left
no point placed.

**The arc captures.** Draws registering all 14 images, of seeds 1 to 6, the
findings file's table, with 30% of keypoints moved:

| Arc | Which images see a point | Points | Schedule | Passes, the median's bound | Passes, the quartile's |
|---|---|---|---|---|---|
| 72° | every image | 120 | 6 | 3 | 6 |
| 72° | every image | 320 | 6 | 4 | 6 |
| 72° | those within the cone of cos 0.4 | 120 | 6 | 3 | 6 |
| 72° | those within the cone of cos 0.4 | 320 | 6 | 3 | 6 |
| 180° | every image | 120 | 6 | 5 | 5 |
| 180° | every image | 320 | 6 | 6 | 6 |
| 180° | those within the cone of cos 0.4 | 120 | 6 | 3 | 3 |
| 180° | those within the cone of cos 0.4 | 320 | 6 | 6 | 6 |
| 360° | every image | 120 | 4 | 6 | 6 |
| 360° | every image | 320 | 6 | 6 | 6 |
| 360° | those within the cone of cos 0.4 | 120 | 6 | 4 | 5 |
| 360° | those within the cone of cos 0.4 | 320 | 6 | 6 | 6 |

The passes register every image on 67 of the 72 draws, against 55 with the
median's bound and the schedule's 70; the 72° arc, where the starts are
furthest from the noise, holds on all 24. The 180° arc with 120 points and
the cone loses images on three draws under either bound. The grid took 58 s
with the quartile and 193 s with the median, the draws that fail taking the
longest.

**Growth on the test data's tracks.** The runs of the findings file's
second finding, 50 runs (five sets of tracks, 0% to 30% of keypoints moved,
seeds 7 to 9), and 48 more draws, seeds 10 to 15 at 20% and 30% on the seoul
bull solve file and `_v01`, seattle `_v01` and Kerry Park camera 0. Each
cell is the images registered, those within 5° of the ground truth after a
similarity fitted to the nearer half of the camera centres, and the runs
registering every image.

| Runs | Schedule | Passes, the median's bound | Passes, the quartile's |
|---|---|---|---|
| The 50 runs | 1639, 1560, 37 | 1634, 1607, 41 | 1644, 1585, 41 |
| The 48 further draws | 834, 757, 20 | 870, 671, 30 | 880, 733, 28 |
| Both | 2473, 2317, 57 | 2504, 2278, 71 | 2524, 2318, 69 |

The dino tracks and the runs without moved keypoints are unchanged. Every
run that differs is on 20% or 30% of keypoints moved, where the three runs
end in different places draw by draw: of the 50 runs, seven differ, the
quartile losing 22 images within 5° over five of them (the seoul bull `_v01`
at 30% with seed 7, 10 to 0; the solve file at 20% with seed 9, 17 to 11;
seattle at 30% with seed 8, 26 to 22), and of the 48 further draws 19
differ, the quartile gaining 62 (Kerry Park at 30% with seeds 10 and 15, 0 to
22 and 0 to 17; the seoul bull `_v01` at 30% with seed 12, 0 to 15; the
solve file at 20% with seed 12, 0 to 11). Over both sets the quartile holds
as many images within 5° as the schedule and 40 more than the median's
bound. Without the guard sparing the force-accepted image, the 50 runs register 1594 images, 1593 within 5°,
against 1600 and 1592 with the median's bound. The 50 runs took 75 s and
90 s in two runs with the quartile against 71 s and 92 s with the median,
and 54 s against 57 s without the guard's rule: no change beyond the runs'
spread.

**The consensus start's earlier runs.** Of the growth table of § "The
consensus start on the passes" above, with seed 7, the passes with the start
register the same images on the dino, seattle and Kerry Park tracks at every
share, at median rotation errors within 0.16° of those, and the seoul bull
`_v01`'s at 0% to 20% within 0.19°; on the seoul bull
solve file at 0% at 44 mm and 1.48° (3.5°) against 49.3 mm and 1.89°
(4.41°), at 20% at 96 mm and 4.12° against 420 mm and 7.80°, and at 30% 6
images against 7; on the seoul bull `_v01` at 30% 9 images, the worst at
1.0°, against 12 at a median of 5.2°. Every draw of that section's second table, on the solve file, registers the
same count.

**Clean starts.** The reconstruction-level adjustment at its defaults on
each test-data file as it stands, as in § "The consensus start on the
passes": the median residual after it, the start's first bound, the
largest difference between the two answers, and the largest move the
adjustment makes to the file's poses with the median's bound. Times are the
best of five.

| File | Median residual, median's / quartile's | First bound | Between the answers | The adjustment's own move | Time |
|---|---|---|---|---|---|
| seoul bull `_v01` | 0.219 / 0.211 px | 1.088 / 0.975 px | 0.117°, 4.7 mm | 0.233°, 18.0 mm | 0.24 / 0.26 s |
| seoul bull `_v02` | 0.091 / 0.090 px | 0.428 / 0.374 px | 0.048°, 2.3 mm | 0.075°, 3.4 mm | 0.18 / 0.17 s |
| seoul bull solve file | 0.239 / 0.232 px | 1.281 / 1.136 px | 0.458°, 25.8 mm | 1.014°, 65.1 mm | 0.20 / 0.22 s |
| dino `_v01` | 0.109 / 0.109 px | 0.474 / 0.446 px | 0.006°, 0.04 mm | 0.038°, 0.2 mm | 0.52 / 0.42 s |
| dino solve file | 0.921 / 0.911 px | 4.131 / 3.811 px | 0.060°, 0.6 mm | 0.224°, 3.1 mm | 0.36 / 0.40 s |
| seattle `_v01` | 0.055 / 0.054 px | 0.242 / 0.230 px | 0.004°, 0.7 mm | 0.025°, 1.6 mm | 0.06 / 0.06 s |
| seattle solve file | 0.194 / 0.193 px | 0.954 / 0.876 px | 0.046°, 2.5 mm | 0.147°, 6.1 mm | 0.10 / 0.10 s |
| Kerry Park `_v02` | 0.143 / 0.140 px | 0.636 / 0.577 px | 0.070°, 51 mm | 0.282°, 119 mm | 0.12 / 0.13 s |

The quartile's σ is 5% to 13% under the median's on every file, as residuals
with tails heavier than noise's give, so the bound is that much tighter, the
start sets aside more observations (on Kerry Park 102, where with the
median's bound no round lowered σ), and the answers differ by at most two
thirds of the adjustment's own move, and by about half of it or less on every
file but the seoul bull `_v02`.

**The point-subset adjustment.** On the scenes of
[point-subset-adjustment.md § Measurements](point-subset-adjustment.md#measurements),
the seoul bull and dino runs end the same, inlier fractions and σ, under
either bound; Kerry Park's fraction is 0.627 against 0.629 at caps of
3000 / 250 and 0.956 against 0.972 at 120 / 40. At several focals the seoul
bull's fractions are the same, and Kerry Park's are 0.08, 0.17, 0.93, 0.22
and 0.11 against 0.05, 0.14, 0.93, 0.27 and 0.13. Times are within a few
hundredths of a second of each other, and 0.51 s against 0.64 s for Kerry
Park's five focals.

**The rotation initialisation.** On the scenes of § "The rotation
initialisation on the passes" above, the quartile's bound changes no clean
10-image scene's median rotation error by more than 0.0001°. On the 24-image
scenes it moves seed 12's from 0.0087° to 0.0098° and seed 15's two-image
core from 0.047° to 0.038°, and leaves the rest. With 10% of keypoints moved
it moves seed 13's two-image core from 0.011° to 0.007° and leaves the other
five seeds as they were. The calls took 0.03 to 0.72 s with the quartile
and 0.03 to 1.40 s with the median, best of three; each scene's two times are
within the runs' spread of each other but the 10-image scene of seed 11 with
10% moved, 0.30 s against 1.40 s.

## Growth on the passes

These runs decided the move of growth's adjustments to the passes, step 3c-ii
of
[../../drafts/bundle-adjustment-inclusion.md](../../drafts/bundle-adjustment-inclusion.md)
([grow-reconstruction.md § Bounded adjustments](grow-reconstruction.md#bounded-adjustments)):
each growth adjustment runs at most three passes (`GROW_MAX_PASSES`), the
finishing adjustment the default passes, both with the consensus start at
the lower quartile's bound, and a force-accept's verification adjustment
spares the new image's observations from the guard
(`PointSubsetAdjustmentOptions::guard_spared`), all of them; § "Growth's guard
and set-aside floor" below measures the rules that replaced that one. The runs
were taken on the committed code, the schedule reached through `GrowOptions::schedule`, an
option step 4a removed, in a release build, with the harnesses of § "The consensus start's bound from the
lower quartile" above. Times are one run of each unless a table says
otherwise.

**Why the guard spares a force-accepted image.** Every force-accept that
growth on the passes rejected, followed through on the seoul bull tracks (the
solve file at 10% and 20% of keypoints moved, `_v01` at 30%), had no P3P
consensus: the resection fell back to refining from the poses of covisible
neighbours, and the pose it kept had a median residual of 18 to 50 px over the
image's correspondences, none to 12% of them within 3 px. At σ of 0.14 to
0.15 px the guard, 20σ, left nearly all of them out of the verification
adjustment, the image was classed stuck, the resection of stuck images found
no consensus either, and the image ended with 0 to 5% of its observations
within 3 px, under the acceptance bar; the schedule's 30 px trim brought the
same image to 33% and kept it. Sparing its observations from the guard alone
gives the solve the image to move, while the loss scale, the in-front floor
and the decision steps treat them as any other, so an image whose pose is wrong
is not held in by its own observations. The sparing also spares the image's
mismatches: on a synthetic sweep with mismatches 20 to 60 px off, it rejects
about as many force-accepted images that the unspared adjustment keeps as it
keeps images that the unspared adjustment rejects
([../../../reports/2026-12-23-spec-audit.md](../../../reports/2026-12-23-spec-audit.md#carried-from-findings-files)).
Protecting them instead, the
kernel's `protected` mask, let the image fit by moving its own points, which
no step could then set aside, and accepted wrong poses: 1484 images within 5°
on the 50 runs below against 1560 under the schedule
([../../../reports/2026-12-23-spec-audit.md](../../../reports/2026-12-23-spec-audit.md#carried-from-findings-files)).

**The test data's tracks.** The 50 runs (five sets of tracks, 0% to 30% of
keypoints moved, seeds 7 to 9) and 48 further draws (seeds 10 to 15 at 20% and
30% on the seoul bull solve file and `_v01`, seattle `_v01` and Kerry Park
camera 0) of § "The consensus start's bound from the lower quartile". Each
cell is the images registered, those within 5° of the ground truth after a
similarity fitted to the nearer half of the camera centres, the runs
registering every image, and the time of all the runs.

| Runs | Schedule | Passes |
|---|---|---|
| The 50 runs | 1639, 1560, 37, 51.9 s | 1642, 1584, 41, 41.3 s |
| The 48 further draws | 834, 757, 20, 26.2 s | 880, 743, 28, 38.4 s |
| Both | 2473, 2317, 57, 78.1 s | 2522, 2327, 69, 79.7 s |

By tracks, the images within 5° over both sets under the schedule and the
passes: the dino tracks 848 and 850, every image under the passes, where the
schedule lost two at 30%; Kerry Park camera 0 466 and 468; seattle 529 and
557; the seoul bull `_v01` 264 and 271; and the seoul bull solve file 210 and
181, the one set of tracks where the passes hold fewer. The runs that differ
are all at 20% and 30%, where each ends in a different place draw by draw: on
the seoul bull solve file at 20% with seed 13 the schedule registers all 17
within 5° and the passes 12, none within 5°, and on the seoul bull `_v01` at
30% with seed 12 the schedule 5, none within 5°, and the passes all 17, 15
within 5°. The
draws of the committed code match those of the scratch build of the section
above but on four runs at 30%, which differ by one to three images.

**The arc captures.** Growth's synthetic arc capture of the section above,
seeds 1 to 6, with 30% of keypoints moved. Each cell is the draws registering
all 14 images and those that also end within 1° in median rotation.

| Arc | Which images see a point | Points | Schedule | Passes |
|---|---|---|---|---|
| 72° | every image | 120 | 6, 6 | 6, 6 |
| 72° | every image | 320 | 6, 6 | 6, 6 |
| 72° | those within the cone of cos 0.4 | 120 | 6, 6 | 6, 6 |
| 72° | those within the cone of cos 0.4 | 320 | 6, 6 | 6, 6 |
| 180° | every image | 120 | 6, 5 | 5, 5 |
| 180° | every image | 320 | 6, 6 | 6, 6 |
| 180° | those within the cone of cos 0.4 | 120 | 6, 3 | 3, 3 |
| 180° | those within the cone of cos 0.4 | 320 | 6, 6 | 6, 6 |
| 360° | every image | 120 | 4, 3 | 6, 5 |
| 360° | every image | 320 | 6, 6 | 6, 6 |
| 360° | those within the cone of cos 0.4 | 120 | 6, 0 | 5, 0 |
| 360° | those within the cone of cos 0.4 | 320 | 6, 6 | 6, 6 |

The passes register every image on 67 of the 72 draws, the schedule on 70,
and end every image within 1° on 61, the schedule on 59. The whole grid took
13.1 s on the passes and 11.8 s on the schedule.

**Clean starts.** The same growth on each test-data file's tracks with no
keypoint moved. Each cell is the images registered, the median centre error,
the median and worst rotation error, the median residual over every
observation of the result and the time, the best of three runs.

| Tracks | Schedule | Passes |
|---|---|---|
| seoul bull `_v01` | 17/17, 5.2 mm, 0.14° (0.42°), 0.25 px, 0.12 s | 17/17, 9.1 mm, 0.49° (1.36°), 0.21 px, 0.10 s |
| seoul bull `_v02` | 17/17, 20.7 mm, 0.32° (1.26°), 0.17 px, 0.12 s | 17/17, 22.2 mm, 0.31° (1.30°), 0.16 px, 0.12 s |
| seoul bull solve file | 17/17, 43.5 mm, 1.81° (3.10°), 0.28 px, 0.19 s | 17/17, 43.7 mm, 1.48° (3.54°), 0.24 px, 0.16 s |
| seattle `_v01` | 26/26, 13.3 mm, 0.98° (1.32°), 0.11 px, 0.19 s | 26/26, 13.2 mm, 0.76° (1.10°), 0.10 px, 0.26 s |
| seattle solve file | 26/26, 13.3 mm, 1.42° (1.83°), 0.21 px, 0.31 s | 26/26, 12.9 mm, 1.48° (1.81°), 0.19 px, 0.31 s |
| Kerry Park `_v02`, camera 0 | 24/24, 23.3 mm, 0.03° (0.16°), 0.13 px, 0.21 s | 24/24, 23.2 mm, 0.05° (0.14°), 0.13 px, 0.22 s |
| Kerry Park `_v02`, camera 1 | 24/24, 7.4 mm, 0.02° (0.22°), 0.12 px, 0.18 s | 24/24, 18.2 mm, 0.11° (0.28°), 0.10 px, 0.19 s |
| dino `_v01` | 85/85, 5.6 mm, 0.66° (1.35°), 0.59 px, 3.21 s | 85/85, 5.8 mm, 0.70° (1.44°), 0.50 px, 2.00 s |
| dino solve file | 85/85, 5.3 mm, 1.09° (2.07°), 0.84 px, 3.17 s | 85/85, 5.7 mm, 1.04° (2.08°), 0.86 px, 2.02 s |

The rotations are the shared camera's, without the ground truths' per-image
adjustments. Every set of tracks registers every image under both, the
median rotation errors within 0.35° of each other, the median residuals
equal or lower on the passes but on the dino solve file, 0.86 px against
0.84 px. The seoul bull `_v01`'s worst rotation error is 1.36° against
0.42°, as § "The consensus start on the passes" found, and Kerry Park camera
1's median centre error 18.2 mm against 7.4 mm. The dino tracks take 2.0 s
against 3.2 s; the others are within a few hundredths of a second.

**The decision.** Over the 98 runs the passes hold as many images within 5°
as the schedule, register 49 more and every image on 12 more runs, in about
the same time; on the arcs they register every image on three draws fewer and
end within 1° on two more, and on clean tracks they register every image as
the schedule does, with errors close to the schedule's but on the seoul bull
`_v01`'s worst rotation, 1.36° against 0.42°, and Kerry Park camera 1's
median centre error, 18.2 mm against 7.4 mm. By tracks the passes hold fewer
images within 5° on the seoul bull solve file alone, 181 against 210, and
more on seattle, 557 against 529. Growth
runs on the passes; `GrowOptions::schedule`, which reached the schedule for
these runs, went in step 4a.

## Growth's guard and set-aside floor

These runs decided the two rules each growth adjustment has besides the
passes' defaults
([grow-reconstruction.md § Bounded adjustments](grow-reconstruction.md#bounded-adjustments)):
its guard spares the nearest half of each posed image's own observations, and
its mismatch and track tests have a set-aside floor of a sixtieth of the
image's larger dimension. The section above left growth on the passes behind
the schedule on the seoul bull solve file's tracks. On further draws of those
tracks the gap was systematic: over 80 draws at 10% of keypoints moved and 80
at 20%, growth on the passes held 1156 and 583 images within 5° against the
schedule's 1308 and 891. Two bounds in units of a σ of about 0.15 px caused it.
A force-accept's verification adjustment spared all the new image's
observations, its mismatches 100 px off among them, and those pulled its pose;
and the mismatch test, at 5σ, set aside good observations of images not yet at
their poses.

The designs compared, all in one build:

- **Before**: the guard spares all the observations of a force-accepted image
  and none elsewhere; no floor.
- **Guard floor**: no observation is spared; every growth adjustment's guard is
  at least a sixteenth of the image, 30 px on 480, and the set-aside floor is
  on.
- **Half, new image**: the guard spares the nearest half of a force-accepted
  image's observations; the set-aside floor is on.
- **Half, every image**: the rules growth has.
- **No floor**: the same without the set-aside floor.

The schedule's figures are those of the runs taken before it was removed; the
build's *before* gives the same results as the passes' runs beside them on
all 13 draws compared.

**A misplaced camera.** Synthetic orbits of 12 images around 240 points, 800 px
images at a focal of 700 px, 0.2 px of noise. An image is brought in where it
ends within 0.5° and 0.1 of its true pose (the orbit's radius is 10) and
every other image within 0.5°.

*A misplaced seed.* Growth from three seeds, one of them turned by 0.5° to 4°
or shifted by 0.1 to 1.5, its keypoints good but all but some of its
observations removed; 20 draws of each of four turns and four shifts. Each
cell is the draws of 80 that bring it in.

| Observations left, displacement | Before | Guard floor | Half, new image | Half, every image | No floor |
|---|---|---|---|---|---|
| 10, turned | 8 | 80 | 12 | 80 | 80 |
| 10, shifted | 8 | 44 | 7 | 77 | 77 |
| 16, turned | 75 | 80 | 75 | 80 | 80 |
| 16, shifted | 79 | 79 | 79 | 80 | 80 |
| 30, turned | 79 | 80 | 78 | 80 | 80 |
| 30, shifted | 79 | 80 | 80 | 80 | 80 |
| 60, turned | 80 | 80 | 80 | 80 | 80 |
| 60, shifted | 77 | 80 | 79 | 80 | 80 |

With 10 observations the passes' resection has too few for a consensus of 12,
and a guard that spares nothing leaves out all of them, though they are good
and point one way. A guard floor in pixels brings in the image only while its
residuals are under the floor: of the shifts of 0.8 it brings in 4 of 20 and
of 1.5 none.

*One growth adjustment by itself*, from the true state but for one image with
10, 16 or 30 good observations, turned by 1°, 3° or 8° or shifted by 0.2, 0.6
or 1.5: 720 runs as an ordinary adjustment and the same 720 as the
verification of that image. With 16 or 30 observations every design brings it
in on every run, the passes' resection helping. With 10 the runs of 240 are:

| Adjustment | Before | Guard floor | Half, new image | Half, every image |
|---|---|---|---|---|
| Ordinary | 0 | 128 | 0 | 240 |
| Verification | 240 | 128 | 240 | 240 |

*A force-accepted image with mismatches.* The capture of growth's test of the
force-accept: an image at a neighbour's centre, turned from it, with 10 good
observations and mismatches displaced from their features; 40 draws a row.
Each cell is the draws that keep it at its true pose; no design kept it at a
wrong one.

| Turn, mismatches, their distance | Before | Guard floor | Half, new image | Half, every image | No floor |
|---|---|---|---|---|---|
| 4°, 12, 20 to 60 px | 23 | 22 | 37 | 36 | 38 |
| 4°, 12, 50 to 120 px | 13 | 37 | 38 | 38 | 38 |
| 8°, 12, 20 to 60 px | 24 | 20 | 38 | 38 | 38 |
| 8°, 12, 50 to 120 px | 15 | 37 | 34 | 34 | 36 |
| 12°, 12, 20 to 60 px | 23 | 19 | 33 | 32 | 34 |
| 12°, 12, 50 to 120 px | 14 | 27 | 28 | 26 | 28 |
| 8°, 4, 20 to 60 px | 39 | 39 | 39 | 39 | 39 |
| 8°, 4, 50 to 120 px | 39 | 40 | 39 | 39 | 39 |
| All 320 | 190 | 241 | 286 | 282 | 290 |

**The scale of the image.** The same orbit with 20% of keypoints moved, the
poses turned by up to 0.4° and the points moved by 0.03, over one growth
adjustment of three passes, on 12 draws; then the same with the image, the
focal and every pixel 4 and 24 times as large. About 210 of some 1000
observations are set aside with the floor. With the floor a sixtieth of the
image the set differs from the original size's by at most one observation,
which sits at a bound. With a floor of 13.3 px at every size, what a sixtieth is at the
original, it differs by up to 78 observations at 4 times the size and by up
to 94 at 24 times, where the floor is under 5σ and does nothing. With no floor
it does not differ. Growth as a whole still depends on the scale through its
resections, whose bounds are 3 and 4 px at every size.

**The test data's tracks.** The harness of § "Growth on the passes", on draws
not used there. Each cell is the images registered within 5° of the ground
truth, and after it those registered but further off.

| Tracks, moved, draws | Schedule | Before | Guard floor | Half, new image | Half, every image | No floor |
|---|---|---|---|---|---|---|
| seoul bull solve file, 10%, 30 | 500, 1 | 421, 63 | 471, 22 | 493, 17 | 487, 17 | 439, 65 |
| seoul bull solve file, 20%, 30 | 326, 68 | 224, 74 | 370, 38 | 435, 35 | 454, 22 | 342, 64 |
| seoul bull solve file, 30%, 30 | 150, 78 | 189, 49 | 187, 121 | 178, 152 | 219, 131 | 231, 42 |
| seoul bull `_v01`, 30%, 20 | 118, 148 | 116, 162 | 240, 86 | 170, 167 | 201, 129 | 195, 118 |
| seattle `_v01`, 20%, 10 | 252, 4 | 256, 4 | 260, 0 | 259, 1 | 260, 0 | 259, 1 |
| seattle `_v01`, 30%, 20 | 366, 79 | 433, 59 | 507, 2 | 492, 18 | 492, 18 | 500, 3 |
| Kerry Park camera 0, 20%, 10 | 240, 0 | 240, 0 | 240, 0 | 240, 0 | 240, 0 | 240, 0 |
| Kerry Park camera 0, 30%, 20 | 414, 38 | 353, 127 | 431, 48 | 408, 72 | 408, 71 | 408, 72 |
| dino `_v01`, 30%, 3 | 252, 0 | 255, 0 | 255, 0 | 255, 0 | 255, 0 | 255, 0 |
| All 173 | 2618, 416 | 2487, 538 | 2961, 317 | 2930, 462 | 3016, 388 | 2869, 365 |

Draw by draw, sparing half of every image holds more images within 5° than
*before* on 82 draws and fewer on 14, than the schedule on 84 and 21, than the
guard floor on 31 and 23, than sparing the new image alone on 27 and 15, and
than no floor on 41 and 22 (p = 0.02 by a sign test). The guard floor holds
fewer images that are wrong, 317 against 388; it is not used because it fails
on the misplaced camera above. The floor's gain is on the seoul bull solve
file at 10% and 20%; on it at 30%, on seattle at 30% and on the seoul bull
`_v01` the runs without a floor register fewer wrong images. On the seoul bull
solve file at 30% growth registers more wrong images than *before*, 131
against 49, with the 30 more right ones. Most of them are in draws that fail as
a whole: 102 of the 131 are in 8 draws with no image within 5°, against 36 of
the 49 in 4 such draws *before*.

*Before* and sparing half of every image were run again on draws used in none
of the comparisons above or in choosing between the designs. Each cell is the
images within 5°, and after it those registered but further off.

| Tracks, moved, draws | Before | Half, every image |
|---|---|---|
| seoul bull solve file, 10%, 60 | 886, 72 | 983, 17 |
| seoul bull solve file, 20%, 60 | 472, 158 | 808, 121 |
| seoul bull solve file, 30%, 60 | 261, 257 | 428, 254 |
| seoul bull `_v01`, 30%, 20 | 107, 174 | 294, 40 |
| seattle `_v01`, 30%, 20 | 436, 58 | 503, 13 |
| Kerry Park camera 0, 30%, 20 | 314, 164 | 452, 26 |
| All 240 | 2476, 883 | 3468, 471 |

On these draws of the seoul bull solve file at 30% the count of wrong images
does not rise.

**The arc captures.** Those of § "Growth on the passes", 14 images on an arc of
180° or 360° about a cylinder of 120 points, a point seen within the cone of
cos 0.4 (20 draws of each arc) or by every image (10 of each), with 30% of
keypoints moved: 60 draws. A draw is right where every image registers and the
median rotation error is under 1°. Sparing half of every image is right on 42
draws, *before* on 38, with no draw right only before; the schedule is right on
31. Every image registers on 60, 56 and 49 draws.

**Clean starts.** No keypoint moved; every design registers every image. Each
cell is the median centre error, then the median and worst rotation error.

| Tracks | Schedule | Before and no floor | Half, every image |
|---|---|---|---|
| seoul bull `_v01` | 5.2 mm, 0.14°, 0.42° | 9.1 mm, 0.49°, 1.36° | 5.7 mm, 0.27°, 0.64° |
| seoul bull `_v02` | 20.7 mm, 0.32°, 1.26° | 22.2 mm, 0.31°, 1.30° | 21.5 mm, 0.32°, 1.31° |
| seoul bull solve file | 43.5 mm, 1.81°, 3.10° | 43.7 mm, 1.48°, 3.54° | 25.5 mm, 1.63°, 2.96° |
| seattle `_v01` | 13.3 mm, 0.98°, 1.32° | 13.2 mm, 0.76°, 1.10° | 12.7 mm, 0.84°, 1.22° |
| seattle solve file | 13.3 mm, 1.42°, 1.83° | 12.9 mm, 1.48°, 1.81° | 13.4 mm, 1.45°, 1.82° |
| Kerry Park `_v02`, camera 0 | 23.3 mm, 0.03°, 0.16° | 23.2 mm, 0.05°, 0.14° | 39.1 mm, 0.08°, 0.18° |
| Kerry Park `_v02`, camera 1 | 7.4 mm, 0.02°, 0.22° | 18.2 mm, 0.11°, 0.28° | 14.7 mm, 0.10°, 0.27° |
| dino `_v01` | 5.6 mm, 0.66°, 1.35° | 5.8 mm, 0.70°, 1.44° | 5.8 mm, 0.68°, 1.37° |
| dino solve file | 5.3 mm, 1.09°, 2.07° | 5.7 mm, 1.04°, 2.08° | 5.3 mm, 1.07°, 2.07° |

On the dino `_v01` the run without a floor differs from *before* by 0.1 mm and
0.04°. Kerry Park camera 0 ends further off with the floor, 39.1 mm against
23.2 mm. The answer on these tracks varies by about as much as the two differ,
so the same tracks were varied in four ways, 60 times each, and grown both
ways. The figures are the medians over the 60 of the median centre error, the
median of the paired differences with its 95% bootstrap interval, and the runs
in which the floor's is the larger.

| Tracks grown | Before | Half, every image | Paired difference | Larger |
|---|---|---|---|---|
| each of two disjoint random halves of the tracks, averaged | 32.0 mm | 33.0 mm | +0.8 mm (0.0 to 1.4) | 37 of 60 |
| as many tracks as there are, drawn with replacement | 34.3 mm | 35.1 mm | +1.2 mm (0.0 to 3.0) | 38 of 60 |
| a random 90% of the tracks | 31.2 mm | 39.2 mm | +5.9 mm (2.4 to 8.6) | 47 of 60 |
| every keypoint moved by a further 0.05 px per axis | 29.2 mm | 35.8 mm | +0.2 mm (-0.5 to 2.3) | 32 of 60 |

The two halves' answers differ from each other by a median of 53.1 mm *before*
and 52.3 mm with the floor, root mean square over the images. The 23.2 mm is
near the lower end of the range *before* gives when the tracks vary, 21.4 to
46.2 mm between the 10th and 90th percentiles of the draws with replacement,
where the floor gives 24.1 to 48.9 mm. So the floor costs about 1 mm in 33 on
tracks like these, about 6 mm on this file's own when a tenth of them is left
out, and most of the 15.9 mm between the two single runs is variation.

## The set-aside floor in the passes' other callers

These runs decided that the default of
`AdjustmentPassesOptions::set_aside_floor_fraction` stays 0 and that only
growth's adjustments set a floor
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)). They
compared 0 with a sixtieth, growth's value, in each other caller of the
passes: the reconstruction-level adjustment
([../reconstruction/bundle-adjust.md](../reconstruction/bundle-adjust.md)),
which `sfm xform --bundle-adjust` and the viewer run; growth's finishing
adjustment, which is the point-subset adjustment at its defaults; and the
rotation initialisation's finishing adjustment. No caller gained: the
reconstruction-level adjustment ended further from the ground truth on six
of the nine test-data files, the floor brought misplaced images back on some
draws and lost them on others, and the rotation initialisation kept a point
placed through a mismatch. Cost is counted in passes, each one solve, since
the runs shared a machine.

**The reconstruction-level adjustment on the test data.**
`EditedReconstruction.bundle_adjust` with every camera held, through the
`passes` argument, on the six ground truths and the three solve files, from
20 starts each: the file as stored; two with each image turned 0.2° and its
centre moved 0.5% of the extent of the camera centres; nine with 10%, 20% or
30% of the keypoints moved to uniformly random pixels, three draws of each;
six with three images of at least 40 observations turned 3°, 8° or 20° and
moved 2%, 5% or 10% of the extent, two draws of each; and two with three
images turned 8° and moved 5% of the extent and 10% of the keypoints moved.
Errors are against the dataset's ground truth (the seoul bull `_v02` for its
solve file) after a similarity fitted to the camera centres. The stored
start's cells are the median and worst rotation error, the median centre
error and the observations set aside.

| File | Stored start, no floor | Stored start, a sixtieth | Mean of the median rotation error, 20 starts | Starts where the floor's is lower / higher by 0.01° | Mean passes |
|---|---|---|---|---|---|
| seoul bull `_v01` | 0.139°, 0.316°; 2.5 mm; 73 | 0.374°, 0.873°; 7.5 mm; 9 | 0.198° → 0.342° | 2 / 17 | 4.5 → 3.0 |
| seoul bull `_v02` | 0.072°, 0.094°; 1.2 mm; 47 | 0.022°, 0.048°; 0.6 mm; 0 | 0.061° → 0.038° | 13 / 3 | 3.5 → 3.0 |
| seoul bull solve file | 1.605°, 2.925°; 46.2 mm; 73 | 1.751°, 3.166°; 41.8 mm; 7 | 1.607° → 1.718° | 5 / 15 | 4.5 → 4.0 |
| Kerry Park `_v01` | 0.037°, 0.139°; 6.4 mm; 147 | 0.048°, 0.139°; 6.0 mm; 8 | 0.041° → 0.050° | 2 / 10 | 3.2 → 3.0 |
| Kerry Park `_v02` | 0.020°, 0.258°; 5.0 mm; 103 | 0.034°, 0.260°; 5.7 mm; 7 | 0.027° → 0.035° | 0 / 11 | 3.2 → 3.0 |
| seattle `_v01` | 0.036°, 0.063°; 0.4 mm; 66 | 0.012°, 0.020°; 0.1 mm; 0 | 0.058° → 0.028° | 15 / 1 | 3.1 → 3.0 |
| seattle solve file | 1.410°, 1.716°; 14.0 mm; 195 | 1.442°, 1.847°; 13.5 mm; 2 | 1.406° → 1.414° | 6 / 13 | 3.4 → 3.0 |
| dino `_v01` | 0.002°, 0.041°; 0.0 mm; 407 | 0.001°, 0.050°; 0.0 mm; 0 | 0.002° → 0.002° | 0 / 0 | 3.0 → 3.0 |
| dino solve file | 1.058°, 2.057°; 5.4 mm; 369 | 1.094°, 2.044°; 5.6 mm; 4 | 1.062° → 1.092° | 0 / 17 | 3.0 → 3.0 |

Over the 180 starts the floor's median rotation error is lower by over 0.01°
on 43 and higher on 87, and the runs take 562 passes against 628. On these
files σ from the stored start is 0.05 to 0.8 px and a sixtieth of the image
8 to 34 px, so the floor is 42 to 373σ where the test without it is at 5σ:
the floor sets aside nearly nothing but the moved keypoints, 89% of them
against 88% without it. The seoul bull `_v02` and seattle `_v01` then stay
nearer their ground truths, which have the per-image adjustments their own
solves fitted; the seoul bull `_v01`, both Kerry Park files and the three
solve files end further off. The median reprojection error over all the
observations, the set-aside ones among them, is lower without the floor on
177 of the 180 starts (from the stored seoul bull `_v01`, 0.256 px before,
0.214 px without the floor and 0.254 px with it).

**Images out of place.** From the 54 starts with three images displaced and
no keypoint moved, both settings brought every image back, to within 1° of
the worst image from the stored start: the passes' resection of stuck images
does it. With 10% of the keypoints moved as well, the floor left an image of
the seoul bull `_v01` 8.8° off where the run without it ended 0.27° off at
worst, and one of the seoul bull solve file 14.5° off against 7.3°; on the
other draw of that file and on one of the dino solve file both settings left
an image 9° to 10° off. The same three images, turned 3° or 8° and left with
only 10, 16 or 30 of their observations, four draws of each on each file,
count as brought back within 1° and 2% of the extent of where the adjustment
of the same thinned file, at no floor, puts them from the stored poses, so
the reference favours no floor:

| Observations left | No floor | A sixtieth | Images |
|---|---|---|---|
| 10 | 4 | 6 | 216 |
| 16 | 173 | 181 | 216 |
| 30 | 201 | 196 | 216 |

The settings differ both ways from draw to draw: with 16 observations left
the floor brings back more images on 6 draws and fewer on 3, with 30 more on
3 and fewer on 7. The floor does not bring in an image with too few
observations for the resection's consensus of 12: each solve's guard leaves
its observations out, and the floor does not widen the guard. In growth it
is the guard sparing the nearest half of each image's observations that
brings such an image in (§ "Growth's guard and set-aside floor", the *no
floor* column of the misplaced seed), and the reconstruction-level
adjustment has no such rule.

**Two halves of the points.** With no ground truth, an adjustment whose
answer depends less on which points it was given is the more precise. Each
file's points were split at random into two halves, each half adjusted, and
the two answers' poses compared after a similarity fitted to the camera
centres, over the images with at least 12 observations in both halves; 10
splits of each test-data file and 5 of each early-stage file below. The cells
are the median over the splits of the median rotation between the halves.

| File | No floor | A sixtieth | Splits where the floor's halves are nearer |
|---|---|---|---|
| seoul bull `_v01` | 0.357° | 0.638° | 1 of 10 |
| seoul bull `_v02` | 0.109° | 0.157° | 2 of 10 |
| seoul bull solve file | 1.152° | 1.540° | 1 of 10 |
| Kerry Park `_v01` | 0.104° | 0.107° | 4 of 10 |
| Kerry Park `_v02` | 0.069° | 0.067° | 5 of 10 |
| seattle `_v01` | 0.184° | 0.181° | 8 of 10 |
| seattle solve file | 0.541° | 0.695° | 2 of 10 |
| dino `_v01` | 0.008° | 0.008° | 4 of 10 |
| dino solve file | 0.076° | 0.092° | 2 of 10 |
| early stage, first solve | 0.154° | 0.255° | 0 of 5 |
| early stage, second version | 0.201° | 0.191° | 4 of 5 |
| early stage, third version | 0.198° | 0.179° | 3 of 5 |
| early stage, fourth version | 0.072° | 0.102° | 1 of 5 |
| early stage, fifth version | 0.102° | 0.084° | 4 of 5 |
| early stage, sixth version | 0.069° | 0.058° | 5 of 5 |

**An early-stage reconstruction.** A 143-image object capture at 16320 by
12240 pixels, 200 megapixels, at six saved stages: its first solve and five
later versions, each with about 16,000 observations of 4,000 to 5,200 points,
a median of 52 to 63 observations an image and 133 to 136 images with any. A
sixtieth of the image is 272 px, where 5σ is 1.5 to 3.5 px and the 99th
percentile of the stored residuals 5 to 35 px. The reconstruction-level
adjustment from each stage as stored, at no floor, at a six-hundredth and at
a sixtieth; the last three columns compare the poses at a sixtieth with those
at no floor.

| Stage | σ, no floor and a sixtieth | Observations set aside: none, a six-hundredth, a sixtieth | Points set aside: none, a sixtieth | Median residual after, all observations | Median rotation between the two | Images over 1° apart | Largest |
|---|---|---|---|---|---|---|---|
| first solve | 0.68, 1.02 px | 1493, 98, 30 | 168, 24 | 0.90, 1.20 px | 0.124° | 5 | 5.0° |
| second version | 0.56, 0.77 px | 1492, 218, 28 | 39, 5 | 0.75, 0.94 px | 0.119° | 10 | 4.1° |
| third version | 0.57, 0.76 px | 1311, 208, 27 | 28, 7 | 0.74, 0.91 px | 0.117° | 6 | 8.1° |
| fourth version | 0.31, 0.41 px | 1540, 171, 33 | 47, 4 | 0.41, 0.49 px | 0.054° | 7 | 13.1° |
| fifth version | 0.38, 0.47 px | 1177, 73, 34 | 44, 10 | 0.49, 0.56 px | 0.074° | 6 | 5.4° |
| sixth version | 0.39, 0.47 px | 1176, 57, 23 | 50, 7 | 0.50, 0.56 px | 0.057° | 4 | 3.9° |

Without the floor the passes set aside 7% to 10% of the observations; with
it 23 to 34 observations, and a floor a tenth the size sets aside 57 to 218
and ends with about the same σ and poses as a sixtieth, since 27 px is still
far above 5σ. A floor near the scale of σ, in these callers or on the test
data, is not measured. The two settings put 4 to 10 images more than 1°
apart, and nothing here says which is right: the halves above agree better
with the floor at four stages and worse at two, the first solve among them,
by 0.01° to 0.10°. The files were read from copies whose colour model was
replaced with an uncalibrated one, since the build measured does not read
the colour model of the builds that wrote them; the adjustment does not read
it.

**Growth's finishing adjustment.** A harness written to the description in
§ "Growth on the passes" (three seeds at their stored poses, the shared
camera, errors after a similarity fitted to the nearer half of the camera
centres; its clean figures differ a little from that section's), with
the growth adjustments as they are and the finishing adjustment at no floor
and at a sixtieth: each track set once with no keypoint moved, and with 10%,
20% and 30% moved, 10 draws of each share (3 on the two dino sets). The clean
cells are the median centre error and the median and worst rotation error;
the last two columns are the images within 5° of the ground truth and those
registered but further off, over the draws with keypoints moved.

| Tracks | Clean, no floor | Clean, a sixtieth | Moved, no floor | Moved, a sixtieth |
|---|---|---|---|---|
| seoul bull `_v01` | 5.9 mm, 0.32°, 0.70° | 5.1 mm, 0.29°, 0.77° | 443, 54 | 434, 63 |
| seoul bull `_v02` | 19.6 mm, 0.35°, 1.38° | 19.8 mm, 0.45°, 1.45° | 476, 25 | 476, 25 |
| seoul bull solve file | 25.0 mm, 1.75°, 2.98° | 36.3 mm, 2.57°, 3.60° | 390, 43 | 392, 41 |
| seattle `_v01` | 13.0 mm, 0.53°, 0.85° | 12.6 mm, 0.53°, 0.83° | 766, 12 | 766, 12 |
| seattle solve file | 12.8 mm, 1.30°, 1.64° | 13.4 mm, 1.34°, 1.58° | 780, 0 | 780, 0 |
| Kerry Park `_v02`, camera 0 | 11.6 mm, 0.08°, 0.20° | 6.7 mm, 0.05°, 0.14° | 693, 25 | 693, 25 |
| Kerry Park `_v02`, camera 1 | 8.7 mm, 0.06°, 0.27° | 7.2 mm, 0.06°, 0.27° | 695, 25 | 695, 25 |
| dino `_v01` | 4.7 mm, 0.68°, 1.53° | 4.6 mm, 0.65°, 1.41° | 765, 0 | 765, 0 |
| dino solve file | 5.0 mm, 1.04°, 1.98° | 5.3 mm, 1.02°, 1.97° | 765, 0 | 765, 0 |

Over the 228 draws with keypoints moved the finish registers the same images
either way but for two draws: 5773 within 5° and 184 further off without the
floor, 5766 and 191 with it. In the draws where neither registers a wrong
image the floor's median rotation error is lower by a few hundredths of a
degree on most sets (lower by over 0.01° on 41 draws of 76 and higher on 23
at 10% moved, 40 and 22 at 20%, 33 and 29 at 30%), and the centre errors move
both ways: larger on the seoul bull `_v02` at every share and on the seoul
bull solve file at 30% (13.3 to 19.1 mm in the median), smaller on the
seattle solve file. The clean runs are one run each, within the variation
that section measures on resampled tracks.

**The rotation initialisation.** Its tests, with those of growth and the
point-subset adjustment, were run in a build whose default is a sixtieth: 110
passed and 2 failed. `a_contaminated_two_image_core_holds_its_rotation`
requires every point the call returns placed to fit its observations within
3 px, and with the floor a point placed through a moved keypoint came back
12.7 px off: on that scene's images, 1000 px across, the floor is 16.7 px, so
the track test keeps it. The other failure is a count of observations in a test of the
point-subset adjustment, which depends on the default.

## The finishing adjustment's set-aside bound

These runs left growth's finishing adjustment at the passes' default
mismatch bound, 5σ (`MismatchOptions::set_aside_sigmas`), against a looser
bound proposed for it, 10σ
([grow-reconstruction.md § Bounded adjustments](grow-reconstruction.md#bounded-adjustments)).
They were taken on 2026-12-23 with the growth adjustments as they are, the
guard sparing and the set-aside floor of § "Growth's guard and set-aside
floor", in a release build whose finishing adjustment read its bound from
the environment for the runs. Each arm set the mismatch bound and the track
test's bound (`TrackOptions::inlier_sigmas`) to the same multiple of σ, and
both re-admission bounds to 0.8 of it, the default ratio of 4 to 5. One more
arm, 10σ with the track test left at 5σ, was as mixed as 10σ: on the moved
keypoints below it held 5770 images within 5° and 187 further off, losing 17
within 5° on the seoul bull `_v01`, and its halves were nearer than 5σ's on
the same four sets of tracks as 10σ's. Everything else, the consensus start's bound
among it, which reads the mismatch bound, followed from the setting. The
harness is that of § "The set-aside floor in the passes' other callers"; at
5σ it gave that section's figures to every printed digit.

**Clean starts.** Each track set once with no keypoint moved. Each cell is
the median centre error, the median and the worst rotation error; every arm
registers every image within 5°.

| Tracks | 5σ | 7.5σ | 10σ | 15σ |
|---|---|---|---|---|
| seoul bull `_v01` | 5.9 mm, 0.32°, 0.70° | 7.9 mm, 0.34°, 0.85° | 4.1 mm, 0.26°, 0.87° | 5.9 mm, 0.32°, 0.99° |
| seoul bull `_v02` | 19.6 mm, 0.35°, 1.38° | 19.9 mm, 0.47°, 1.48° | 19.8 mm, 0.45°, 1.45° | 19.8 mm, 0.45°, 1.45° |
| seoul bull solve file | 25.0 mm, 1.75°, 2.98° | 34.7 mm, 2.50°, 3.68° | 25.8 mm, 2.06°, 3.15° | 26.5 mm, 2.05°, 3.43° |
| seattle `_v01` | 13.0 mm, 0.53°, 0.85° | 13.0 mm, 0.60°, 0.93° | 12.9 mm, 0.46°, 0.73° | 12.9 mm, 0.49°, 0.72° |
| seattle solve file | 12.8 mm, 1.30°, 1.64° | 12.7 mm, 1.55°, 1.84° | 13.0 mm, 1.54°, 1.83° | 13.4 mm, 1.34°, 1.58° |
| Kerry Park `_v02`, camera 0 | 11.6 mm, 0.08°, 0.20° | 5.9 mm, 0.05°, 0.14° | 6.7 mm, 0.05°, 0.14° | 6.7 mm, 0.05°, 0.14° |
| Kerry Park `_v02`, camera 1 | 8.7 mm, 0.06°, 0.27° | 8.5 mm, 0.06°, 0.27° | 6.9 mm, 0.06°, 0.28° | 6.8 mm, 0.06°, 0.27° |
| dino `_v01` | 4.7 mm, 0.68°, 1.53° | 4.7 mm, 0.67°, 1.49° | 4.6 mm, 0.66°, 1.44° | 4.6 mm, 0.66°, 1.41° |
| dino solve file | 5.0 mm, 1.04°, 1.98° | 5.3 mm, 1.04°, 1.98° | 5.3 mm, 1.04°, 1.98° | 5.3 mm, 1.02°, 1.97° |

A looser bound brings both Kerry Park cameras nearer their ground truth, and
the seoul bull `_v01` at 10σ, but takes the seoul bull `_v02` and both solve
files of the seoul bull and seattle further off in rotation at 7.5σ and 10σ:
the seoul bull solve file's median rotation error is 2.06° at 10σ against
1.75°. The median residual over every observation of the result is higher at
every looser bound on every set of tracks, since more of the observations
over 5σ stay in the solve.

**Keypoints moved.** 10%, 20% and 30% of the keypoints moved to uniformly
random pixels, 10 draws of each share (3 on the two dino sets), 228 draws in
all. Each cell is the images within 5° of the ground truth and those
registered but further off, summed over the draws.

| Tracks | 5σ | 7.5σ | 10σ | 15σ |
|---|---|---|---|---|
| seoul bull `_v01` | 443, 54 | 443, 54 | 417, 80 | 417, 80 |
| seoul bull `_v02` | 476, 25 | 476, 25 | 476, 25 | 476, 25 |
| seoul bull solve file | 390, 43 | 391, 42 | 403, 30 | 404, 29 |
| seattle `_v01` | 766, 12 | 768, 10 | 769, 9 | 769, 9 |
| seattle solve file | 780, 0 | 780, 0 | 780, 0 | 780, 0 |
| Kerry Park `_v02`, camera 0 | 693, 25 | 693, 25 | 693, 25 | 693, 25 |
| Kerry Park `_v02`, camera 1 | 695, 25 | 695, 25 | 695, 25 | 695, 25 |
| dino `_v01` | 765, 0 | 765, 0 | 765, 0 | 765, 0 |
| dino solve file | 765, 0 | 765, 0 | 765, 0 | 765, 0 |
| All | 5773, 184 | 5776, 181 | 5763, 194 | 5764, 193 |

The arms differ on 5 to 7 draws of the 228, all on the seoul bull and
seattle tracks at 20% and 30%. At 10σ and 15σ two draws of the seoul bull
`_v01` at 30% fail as a whole: one that registers all 17 images within 5° at
5σ ends with none, and one with 9 within 5° and 4 off ends with 13 off. On
the seoul bull solve file at 30% one draw with no image within 5° at 5σ ends
with 9 within 5°, and the seattle `_v01` gains three images on two draws.
7.5σ loses images on one draw, of the seoul bull solve file at 20%, 8 within
5° to 5, and gains on four.

**Two halves of the tracks.** Each track set's points split at random into
two disjoint halves, 30 splits, growth run on each half from the same three
seeds, each answer aligned to the ground truth as for the draws above and
the two answers compared over the images both halves registered. The cells
are the median over the splits of the median centre distance between the
halves, then the splits on which 10σ's halves are nearer than 5σ's.

| Tracks | 5σ | 10σ | Splits nearer at 10σ |
|---|---|---|---|
| seoul bull `_v01` | 14.2 mm | 13.4 mm | 20 of 30 |
| seoul bull `_v02` | 15.5 mm | 16.3 mm | 14 of 30 |
| seoul bull solve file | 19.2 mm | 26.0 mm | 10 of 30 |
| seattle `_v01` | 9.4 mm | 8.5 mm | 19 of 30 |
| seattle solve file | 8.6 mm | 9.6 mm | 9 of 30 |
| Kerry Park `_v02`, camera 0 | 13.8 mm | 12.9 mm | 19 of 30 |
| Kerry Park `_v02`, camera 1 | 12.7 mm | 13.8 mm | 11 of 30 |
| dino `_v01` | 1.0 mm | 1.1 mm | 10 of 30 |
| dino solve file | 1.2 mm | 1.1 mm | 18 of 30 |

Both arms register the same number of images on every half. The images
within 5° differ on 9 of the 270 splits, on the seoul bull solve file and
seattle `_v01`: 10σ holds 8 fewer on two splits of the solve file and 12
more on one. The halves agree better
at 10σ on four sets of tracks and worse on five, the seoul bull solve file
most, 26.0 mm against 19.2 mm. 7.5σ and 15σ were not run on the halves.

**The decision.** No looser bound is better across the test data: 10σ and
15σ lose two whole draws of the seoul bull `_v01` with keypoints moved and
take the seoul bull `_v02` and both solve files further from their ground
truths in rotation on clean tracks; 7.5σ holds the moved draws but is
further off in rotation on five clean sets. The earlier measurement, taken
before the growth adjustments had their guard sparing and set-aside floor,
found 10σ better on the seoul bull `_v01`'s worst rotation error and Kerry
Park camera 1's median centre error from clean tracks, and on the halves of
the seoul bull `_v01`, seattle `_v01` and Kerry Park camera 0. With the
growth adjustments as they are, 5σ already gives the seoul bull `_v01` a
worst rotation error of 0.70°, against 0.87° at 10σ; the gains on Kerry Park
camera 1 and on those three sets of halves hold, and the halves of the sets
it did not report, the seoul bull `_v02`, both solve files of the seoul bull
and seattle, Kerry Park camera 1 and dino `_v01`, agree worse, and those of
the dino solve file better. The finishing adjustment keeps the passes'
default bound. Not measured: 7.5σ and 15σ on the halves, and whether the
observations over 5σ fit badly because growth has no per-image camera
adjustment, which the ground truths have.

## The poses the set-aside observations agree on

These runs chose the statistic of `AdjustmentPasses::set_aside_poses`
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)) and
its thresholds, measured 2026-12-23. The passes measure σ from the
observations that already fit, so where a camera is misplaced they set aside
the observations that show it; the report has to tell such an image from one
whose set-aside observations are scattered bad matches. Two statistics were
measured over each fitting image's set-aside observations of included points
at the state the passes ended at: (a) a shared direction, the mean of the
residual vectors against its standard error and the resultant length of their
unit vectors; and (b) agreement on a pose, a RANSAC pose from the set-aside
observations of finite points through the stuck-image resection, and the
counts of set-aside and of included observations within 5σ at that pose.

The statistics were first computed by a prototype of the fit, in Python over
the passes' answer. It differs from the fit the passes run in three ways: its
RANSAC accepted a consensus of 6 correspondences rather than the resection's
floor of 12, so that lower floors could be read from the same runs; it seeded
every RANSAC with 0 rather than from the image; and it read every image with
a set-aside observation of a point not set aside, the stuck ones among them,
where the fit reads only images classed fitting and points classed included.
The comparison of (a) with (b) and the rows of the thresholds' table for
floors of 6 and 8 come from the prototype. Every other figure is the report
of the passes as they are built, read from `EditedReconstruction.bundle_adjust`.

**Starts.** `EditedReconstruction.bundle_adjust` at its defaults with every
camera held, on the six ground truths and the three solve files: the file as
stored; six with 10%, 20% or 30% of the keypoints moved to uniformly random
pixels, two draws each; eight with one or three images of at least 40
observations turned 1°, 3°, 8° or 20° and moved 1%, 2%, 5% or 10% of the
extent of the camera centres; six with a group of images and the points only
they observe turned 2°, 5° or 10° and moved 2%, 5% or 10% of the extent
together, the group 15% or 30% of the images, chosen as a block of
neighbouring cameras; and two with three images turned 8° and moved 5% and
20% of the keypoints moved. An image *ends off* where it ends over 1° or 1% of
the extent from its pose in the file, after a similarity fitted to the
camera centres.

**The shared direction flags scattered matches.** Keypoints moved to random
pixels have residuals that point toward the middle of the frame, from where
the point projects to where the random pixel tends to be, so their mean is
far from zero. In the prototype, at five standard errors over 12 or more
observations, (a) flagged 209 of the 2,214 images in the 54 runs with
keypoints moved, where (b) flagged none; a misplaced camera's residuals are a
field, a rotation about the optical axis or a translation seen through points
at several depths, whose mean can be near zero. (b) was kept.

**The pose's thresholds.** (b) names a pose where at least `M` set-aside
observations agree, at least a share `F` of them, and under a share `G` of
the included ones fit it. Runs of each kind, the images flagged, and for the
displaced starts the displaced images that end off and how they are reported:

| `M`, `F`, `G` | Stored: images flagged of 369 | Keypoints moved: flagged of 2,214 | One or three displaced (72 runs): end off, stuck, flagged; others flagged | Displaced and keypoints moved (18 runs): end off, stuck, flagged | Group displaced (54 runs): group ends off, runs with a flag among those; group back, runs with a flag |
|---|---|---|---|---|---|
| 12, ½, ½ | 0 | 0 | 11, 8, 0; 1 | 16, 11, 0 | 38, 36; 16, 1 |
| 6, ½, ½ (prototype) | 20 | 1 | 11, 8, 1; 119 | 16, 11, 0 | 38, 38; 16, 6 |
| 8, ½, ½ (prototype) | 2 | 0 | 11, 8, 0; 23 | 16, 11, 0 | 38, 38; 16, 1 |
| 12, 0, ½ | 0 | 3 | 11, 8, 0; 1 | 16, 11, 0 | 38, 37; 16, 2 |
| 12, ½, none | 0 | 0 | 11, 8, 0; 1 | 16, 11, 0 | 38, 36; 16, 1 |

The first row is the default: `M` the resection's floor, `F` and `G` the
image classes' `stuck_fraction`. The rows with `F` of 0 and with no `G` apply
those rules to the counts of the fit as built. A lower floor names poses on
the stored files: in the prototype an image of the dino solve file with nine
set-aside observations in one region of the frame was given a pose 0.19° from
its own that fitted 9 of them and 33 of its 366 included ones. Without the
share of the set-aside observations, three images in two runs with keypoints
moved were flagged on 12 or more of many scattered observations. The share of
the included observations changed no flag in these runs; it is the rule that
keeps the set-aside observations from naming a pose the image's own
observations fit as well, as where they were set aside only just over the
bound, which the fit's tests construct.

**What is flagged, and what is missed.** On the group starts the pose named
is the group's displacement: over the flagged images the rotation from the
image's pose is a median 2.20° (10th to 90th percentile 1.95° to 2.51°) for
the 2° groups, 5.01° (4.97° to 5.85°) for 5° and 10.01° (9.22° to 11.20°) for
10°. Of the 326 images flagged in the 54 runs, 160 are in the group and 166
outside it: both sides of the boundary see a part of their observations fit
another pose, and the report does not say which side moved. Images inside
the group with few observations of points outside it set none aside and are
not flagged. Of the 38 runs that end with the group off, 2 have no flag. In
one, a group of three images, two of them are classed stuck; the other, the
seoul bull solve file's 5° group of five images, ends with the group off and
nothing reported. The one run with a flag and the group back is
the dino solve file's 13-image 2° group, where two images outside the group
are flagged. A single displaced image that ends off is classed stuck (19 of
27) or ends 1.0° to 1.5° off and is reported neither way (8 of 27): five have
3 to 10 set-aside observations, under the floor, and three, in runs with 20%
of the keypoints moved, have 14 to 37 on which the RANSAC finds no pose; none
was flagged. Two images are flagged in the runs with single images
displaced: one that was not displaced, in the seoul bull solve file, and in
the dino solve file one of three images turned 1° that ends 0.04° from its
place, at a pose 0.40° from its own. The report is for
misplaced groups, which the passes leave fitting because the points the
group alone observes move with it.

**An early solve of a 143-image capture.** Six saved stages of an early solve
of a 143-image capture, each at the defaults and with each camera's focal
length, distortion, per-image principal point and per-image rolling-shutter
rates released, 11 runs (the first stage's file refuses the release of its
`SIMPLE_RADIAL` camera's focal length). Stages are numbered in the order they
were saved. There is no ground truth, so the comparison is with one solve
over every observation, the passes' decision steps off.

| Stage, run | σ px | Images listed | Attempted | Flagged | One image's other pose: rotation, set-aside agreeing, included agreeing | One solve moves it; the median over images not flagged |
|---|---|---|---|---|---|---|
| 1, defaults | 0.68 | 104 | 33 | 6 | not flagged | 0.34°; 0.16° |
| 2, defaults | 0.56 | 98 | 39 | 7 | 0.53°, 14 of 18, 149 of 378 | 0.22°; 0.22° |
| 2, releases | 0.32 | 100 | 37 | 4 | 2.77°, 17 of 20, 0 of 371 | 2.07°; 0.75° |
| 3, defaults | 0.57 | 98 | 30 | 5 | 0.52°, 14 of 18, 152 of 378 | 0.22°; 0.24° |
| 3, releases | 0.32 | 99 | 32 | 4 | 2.65°, 17 of 21, 1 of 370 | 1.96°; 0.70° |
| 4, defaults | 0.31 | 104 | 41 | 2 | not flagged: 2.09°, 11 of 26, 3 of 357 | 0.37°; 0.18° |
| 4, releases | 0.29 | 108 | 37 | 2 | 2.09°, 13 of 26, 4 of 358 | 2.05°; 0.69° |
| 5, defaults | 0.38 | 106 | 28 | 0 | not flagged: 0.52°, 8 of 17, 15 of 368 | 0.05°; 0.04° |
| 5, releases | 0.33 | 107 | 29 | 1 | 1.81°, 14 of 24, 6 of 359 | 1.39°; 0.46° |
| 6, defaults | 0.39 | 107 | 31 | 2 | 1.13°, 12 of 14, 3 of 371 | 0.07°; 0.07° |
| 6, releases | 0.33 | 107 | 34 | 2 | 1.92°, 12 of 22, 5 of 360 | 1.55°; 0.44° |

*Images listed* are those classed fitting with a set-aside observation of an
included point; *attempted* those with at least 12 of them of finite points.
One image is flagged in every run with the releases, and in three of the six
at the defaults; the table follows it. With the releases its set-aside
observations name a pose 1.8° to 2.8° from its own that at most 6 of its
about 360 included observations fit, one solve over every observation moves
it 1.4° to 2.1°, about three times the median over the images not flagged,
and in four of the five runs it is the image with a pose fitted that the
solve moves most. At the defaults, where the camera's lens is held and σ is
higher, the same image's other pose is 0.5° to 1.1° away where it is flagged,
and the solve moves it no more than the rest. The images one solve moves most
of all, 18° to 80°, have 4 to 25 observations and none or one set aside: they
are weakly held, not misplaced against the points. The observations more
than 20 px off that the finding behind this report counts are mostly in
images not flagged: in stage 2 with the releases, 188 such observations are
set aside in 48 images, 25 of them in the four flagged images. Of the three
images not flagged that hold most of them, with 17, 16 and 12, two have 24
and 20 set-aside observations on which the RANSAC finds no pose, and the
third has 78, of which 12 agree on one. One solve over every observation
brings those observations to a median of 1.5 px, at a σ of 0.49 px against
the passes' 0.32 px, by moving points and cameras together: no one image's
rigid pose explains them.

**Cost.** The fit runs once, after the last pass: at most one RANSAC and
refinement per image with at least the floor's set-aside observations of
finite points, the work of resecting one stuck image. Over the 207 test-data
runs it attempted a median of 4 images per run, 15% of the images (at most
all 85 of the dino ground truth, in a run with half its images displaced
together), and read a median of 2.6% of the observations, at most 32%; on
the early solve, 28 to 41 of about 136 images and 759 to 1,212 of about
16,000 observations. With the report on, the state, the inclusion and the
pass reports are the same as with it off, which the passes' tests check
bit for bit; so are the reconstruction-level adjustment's poses and points
on the nine test-data files, stored and with 20% of the keypoints moved,
where it listed 16 to 85 images and flagged none.

## The damping's floor

These runs compare the floors of
[bundle-adjustment.md § The solve](bundle-adjustment.md#the-solve), stated by
the scene, with one fixed floor of `10⁻¹²` for every entry, which the kernel
had before, and with an arm that floors an inverse depth's entry by nothing.
They were taken on 2026-12-29 through the reconstruction-level adjustment at
its defaults, every camera's focal and distortion released, from the
test-data solve files (Kerry Park's from its ground truth `_v02`) and from an
early solve of another capture. *Cross* solves the free points in inverse
depth, and *no-cross* carries them as positions. A start is named by its
rotation, its shift as a share of the cameras' extent, and its seed; the
keypoints of every start are moved by about 1 px, and those of the early
solve, turned by 0.3°, by half that. *Stuck* is the images the passes list as
stuck, and the errors are of the camera centres after a similarity to the
ground truth, median and largest, in percent of the cameras' extent.

**Units.** Crossing starts restated in units of 1, 2¹⁰ and 2⁻¹⁰. Each cell is
the iterations, the median residual and the largest centre error.

| Start | Fixed, 1 | Fixed, 2¹⁰ | Fixed, 2⁻¹⁰ | By the scene, all three |
|---|---|---|---|---|
| seattle 4°, 20%, seed 8 | 65, 0.92 px, 0.6% | 102, 0.92 px, 0.7% | 53, 0.92 px, 0.7% | 53, 0.92 px, 0.7% |
| dino 4°, 20%, seed 1 | 480, 1.46 px, 11.5% | 362, 2.12 px, 17.9% | 480, 1.42 px, 17.6% | 461, 1.41 px, 10.3% |
| seed 3 | 355, 1.47 px, 14.7% | 62, 1.96 px, 14.1% | 480, 1.46 px, 16.6% | 480, 1.45 px, 16.7% |
| seed 4 | 164, 1.32 px, 1.0% | 239, 1.32 px, 1.0% | 105, 1.32 px, 1.0% | 105, 1.32 px, 1.0% |
| seed 5 | 376, 1.34 px, 1.0% | 64, 9.25 px, 21.9% | 112, 1.34 px, 1.0% | 112, 1.34 px, 1.0% |
| seed 6 | 143, 1.33 px, 0.9% | 182, 1.52 px, 9.1% | 231, 1.33 px, 0.9% | 229 to 232, 1.33 px, 0.9% |
| seed 7 | 273, 1.32 px, 1.0% | 62, 2.20 px, 13.9% | 241, 1.34 px, 7.6% | 269, 1.34 px, 7.2% |
| early solve, seed 3 | 180, 1.35 px | 62, 1.44 px | 180, 1.35 px | 180, 1.35 px |

With the fixed floor the dino file from seed 5 ends at 1.34 px in one unit and
at 9.25 px in another. With the floors stated by the scene, four of the eight
starts end bit-identical in the three units. The other four differ
in their last bits, and only seed 6 turns that into a different end, by
0.0001 px. Three of them, seattle and the dino seeds 6 and 7, reach the LU
fallback of the reduced system, whose row pivoting reads the unit: in the
seattle start the iterations are bit-identical up to the first fallback, and
the next cost differs in its 13th digit. The fourth, the dino seed 4, reaches
no fallback, and is bit-identical up to the pass that resects stuck images,
whose three-point resection compares lengths with fixed numbers. The ground truths, the solve files and the early
solve, adjusted as they stand, are bit-identical in the three units and between
the two floors.

**No floor for an inverse depth.** Over eight seeds at 4° and 20%, crossing,
six of the eight dino starts stopped after about 60 iterations at 1.6 to 9.2 px
(1.47 px or less with either floor) and one seattle start was refused. In the
seattle start a point one image observes has an entry of 5·10⁻²⁷ and a gradient
of −4·10⁻¹², both rounding, beside direction entries of 1.3·10⁵; every step
sends its inverse depth from 0.4 to more than 10¹¹ and is rejected, up to
`λ = 4·10³`, where the ladder ends the solve.

**Seeds.** The two floors at unit 1 from eight seeds of each start. Each cell
is the iterations summed over the seeds, the median over them of the median
residual, and the images stuck in all.

| Starts | Fixed, cross | By the scene, cross | Fixed, no-cross | By the scene, no-cross |
|---|---|---|---|---|
| bull 1°, 5% | 443, 0.813 px, 0 | 443, 0.813 px, 0 | 460, 0.807 px, 0 | 460, 0.807 px, 0 |
| bull 4°, 20% | 2057, 1.101 px, 0 | 1978, 1.092 px, 0 | 1228, 0.842 px, 3 | 1228, 0.842 px, 3 |
| seattle 1°, 5% | 437, 0.942 px, 0 | 416, 0.942 px, 0 | 470, 0.936 px, 0 | 470, 0.936 px, 0 |
| seattle 4°, 20% | 457, 0.945 px, 0 | 453, 0.945 px, 0 | 1505, 0.934 px, 0 | 1489, 0.934 px, 0 |
| Kerry Park 1°, 5% | 613, 1.085 px, 0 | 597, 1.085 px, 0 | 640, 1.081 px, 0 | 640, 1.081 px, 0 |
| Kerry Park 4°, 20% | 290, 1.081 px, 0 | 290, 1.081 px, 0 | 1714, 1.081 px, 1 | 1679, 1.081 px, 1 |
| dino 1°, 5% | 350, 1.339 px, 0 | 350, 1.339 px, 0 | 556, 1.339 px, 0 | 556, 1.339 px, 0 |
| dino 4°, 20% | 2050, 1.336 px, 16 | 1919, 1.339 px, 16 | 1841, 1.336 px, 4 | 1841, 1.336 px, 4 |
| early solve, 0.3° | 1666, 1.321 px, 10 | 1666, 1.321 px, 10 | 1666, 1.321 px, 10 | 1666, 1.321 px, 10 |

A single rough start says little about a floor, since a change of its centres
in the ninth digit moves the end of a solve. The dino start of seed 7 ends with
two images stuck where the fixed floor left none. From centres multiplied by
`1 + ε`, for eight `ε` between `−10⁻⁸` and `3·10⁻⁸`, the fixed floor leaves 2 to
11 images stuck at 1.34 to 1.46 px, and the floors stated by the scene leave 2
at 1.34 px every time.

The no-cross Kerry Park start of seed 8 goes the other way. Its solve fails
with either floor, at 7.37 px with the fixed floor and 7.75 px with the floors
stated by the scene, the centres off by a median of 24% and at most 52%; the
median over the seeds in the table does not show it. From centres multiplied by
the same eight `1 + ε`, the fixed floor ends at 1.90 to 8.12 px, seven of the
eight at 5.95 px or more, and the floors stated by the scene end at 7.45 to
8.61 px, the centres off by a median of 24% every time. At `ε = 10⁻⁹`, run
apart from those eight, they end at 1.55 and 7.46 px.

## The point a camera turns about

These runs compare pivots for the rotation of a pose step
([bundle-adjustment.md](bundle-adjustment.md#the-point-a-camera-turns-about)):
the world's *origin*, which the kernel had before; the camera's own *centre*;
and the scene's *middle*, which the kernel has. Runs marked *own points* turn
each camera about the mean of the points it sees, each weighted by how strongly
it reads the camera's translation, recomputed at every iteration. They were
taken on 2026-12-30.

**Where the origin is.** The low-level solve on eight synthetic scenes of 10
cameras about 7 units from 150 points, with uniform noise of 0.3 px and poses
and points perturbed by up to 0.3°, 0.02 and 0.01 units, at σ 0.2 px and a loss
scale of 5σ. Each scene is solved with its points about the origin and moved 10³,
10⁵ and 10⁶ units from it. Each cell is the median over the scenes of the RMS
residual, that of the median centre error in units, the range of the
iterations, and how many of the eight solves reported that they converged.
*Held* holds every point at its true position.

| Distance | About the origin, no-cross | cross | held |
|---|---|---|---|
| 0 | 0.226 px, 0.0009, 13 to 20, 8 | 0.226 px, 0.0009, 13 to 20, 8 | 0.243 px, 0.0010, 12 to 18, 8 |
| 10³ | 0.226 px, 0.0009, 34 to 37, 8 | 0.226 px, 0.0009, 34 to 49, 8 | 0.243 px, 0.0010, 34 to 40, 8 |
| 10⁵ | 0.287 px, 0.0044, 60, 1 | 0.480 px, 0.0127, 60, 0 | 0.358 px, 0.0085, 60, 0 |
| 10⁶ | 0.503 px, 0.0138, 14 to 17, 8 | 0.503 px, 0.0138, 13 to 17, 8 | 0.550 px, 0.0145, 13 to 19, 8 |

About the scene's middle every distance gives the row at distance 0: 0.226 px in
13 to 19 iterations, and 0.243 px in 12 to 18 with the points held, all of them
converged. About the camera's centre the ends are the same at every distance,
in 21 to 26 iterations, and 20 to 25 with the points held.

**Rough starts and few iterations.** The scene of the test
`an_unconverged_round_keeps_points_with_depth`, whose 30 mid points have a depth
to find, from starts with rotations up to 0.1 rad off about each axis, in six
solves of the iterations given. The first four columns are one set of 36 starts
and the last two a second set of 36. Each cell is the mid points that end stored
at infinity, over all the starts, and the starts with any.

| Iterations | Origin | Centre | Own points | Middle | Second set, origin | middle |
|---|---|---|---|---|---|---|
| 3 | 162, 15 | 952, 36 | 105, 8 | 92, 9 | 198, 18 | 269, 21 |
| 5 | 2, 1 | 913, 36 | 1, 1 | 22, 2 | 36, 2 | 30, 1 |
| 8 | 0, 0 | 538, 29 | 0, 0 | 1, 1 | 9, 1 | 12, 2 |
| 12 | 0, 0 | 133, 10 | 0, 0 | 0, 0 | 2, 1 | 4, 1 |
| 30 | 0, 0 | 0, 0 | 0, 0 | 0, 0 | — | — |

The two sets disagree on which of the origin and the middle leaves fewer points
at 3 iterations, and from 5 on a few starts hold them all, so the middle is no
gain here and no clear loss. About its own centre a camera needs several times
the iterations, and points that have a depth are stored as directions until it
has had them. That rules it out.

**The dino from rough starts.** The reconstruction-level adjustment at its
defaults, from the starts at 4° and 20% of
[the damping's floor](#the-dampings-floor): the images stuck over all the
starts, and the starts from which some camera centre ends more than 10% of the
cameras' extent off.

| Starts | Origin | Centre | Own points | Middle |
|---|---|---|---|---|
| no-cross, 96 | 55, 9 | 39, 6 | 89, 19 | 61, 9 |
| cross, 56 | 192, 18 | 105, 9 | — | 175, 18 |

Own points leaves more images stuck than the origin does: over the no-cross
starts it is worse at 28 and better at 10, and over 32 of the crossing ones
it leaves 125 where the origin leaves 113. That rules it out too. The middle is
level with the origin. The centre is better than both on the crossing starts, a
gain the kernel gives up for the rough starts above. Starting the damping at
10⁻² or 10⁻¹ in place of 10⁻³ does not recover it: over 24 of the crossing
starts the middle leaves 59 stuck, a middle weighted by the translation entries
themselves 64 and 51 so started, the origin
79 and the centre 31.

**The other datasets.** The same adjustment on the files and the starts of the
damping's floor, from 32 seeds of the rougher starts and eight of the others.
Each cell is the iterations summed over the seeds, the medians over them of the
median residual and of the median and the largest centre error, in percent of
the cameras' extent, and the images stuck in all.

| Starts | Origin, cross | Middle, cross | Origin, no-cross | Middle, no-cross |
|---|---|---|---|---|
| bull 1°, 5% | 443, 0.813 px, 0.75/2.0%, 0 | 442, 0.813 px, 0.75/2.0%, 0 | 460, 0.807 px, 0.71/1.9%, 0 | 455, 0.807 px, 0.71/1.9%, 0 |
| bull 4°, 20% | 8511, 1.075 px, 6.97/21.6%, 0 | 9022, 1.069 px, 5.98/21.0%, 0 | 4553, 0.830 px, 0.81/1.7%, 3 | 4511, 0.830 px, 0.82/1.8%, 4 |
| seattle 1°, 5% | 416, 0.942 px, 0.30/0.7%, 0 | 416, 0.942 px, 0.30/0.7%, 0 | 470, 0.936 px, 0.29/0.6%, 0 | 426, 0.936 px, 0.29/0.6%, 0 |
| seattle 4°, 20% | 1887, 0.939 px, 0.29/0.6%, 0 | 1867, 0.939 px, 0.29/0.6%, 0 | 4760, 0.930 px, 0.29/0.6%, 0 | 4824, 0.932 px, 0.29/0.6%, 0 |
| Kerry Park 1°, 5% | 597, 1.085 px, 0.09/0.6%, 0 | 588, 1.085 px, 0.09/0.6%, 0 | 640, 1.081 px, 0.09/0.6%, 0 | 712, 1.081 px, 0.09/0.6%, 0 |
| Kerry Park 4°, 20% | 1262, 1.079 px, 0.08/0.4%, 0 | 1203, 1.079 px, 0.08/0.4%, 0 | 6163, 1.081 px, 0.09/0.5%, 3 | 5710, 1.079 px, 0.09/0.5%, 4 |
| dino 1°, 5% | 350, 1.339 px, 0.22/1.0%, 0 | 339, 1.339 px, 0.22/1.0%, 0 | 556, 1.339 px, 0.22/1.0%, 0 | 659, 1.339 px, 0.22/1.0%, 0 |
| dino 4°, 20% | 8775, 1.354 px, 0.29/7.4%, 113 | 8282, 1.349 px, 0.28/6.7%, 116 | 6857, 1.333 px, 0.23/1.0%, 24 | 7184, 1.334 px, 0.23/1.0%, 33 |
| early solve, 0.3° | 1666, 1.321 px, 10 | 1705, 1.321 px, 10 | 1666, 1.321 px, 10 | 1701, 1.321 px, 10 |

No comparison of the residual, the centre errors or the stuck images over the
seeds of a 4° row differs from an even split at the 5% level by a sign test. On
the ground truths and the solve files as they stand the two pivots end at the
same centre errors to within 0.002% of the extent, in as many iterations to
within 17.

**The largest changes.** A single start can end far from where it did. The
ten largest losses and then the ten largest gains against the origin in the
largest centre error, and the starts among the three with the largest changes
of the stuck images that those leave out, over every seed run at 4°. The bull
crossing is left out, since its cameras end about 20% off with any pivot.

| Start | Largest centre error | Median residual, px | Stuck |
|---|---|---|---|
| Kerry Park, no-cross, seed 16 | 0.3 → 53.4% | 1.07 → 7.87 | 0 → 1 |
| Kerry Park, no-cross, seed 10 | 0.9 → 53.3% | 1.06 → 5.78 | 0 → 2 |
| Kerry Park, no-cross, seed 53 | 0.3 → 51.2% | 1.07 → 1.09 | 0 → 0 |
| Kerry Park, no-cross, seed 14 | 0.4 → 50.7% | 1.09 → 1.16 | 0 → 0 |
| Kerry Park, no-cross, seed 36 | 1.1 → 50.9% | 1.08 → 1.12 | 0 → 0 |
| dino, no-cross, seed 20 | 7.0 → 24.6% | 1.34 → 1.35 | 2 → 3 |
| dino, cross, seed 122 | 1.0 → 13.5% | 1.33 → 1.33 | 0 → 1 |
| dino, cross, seed 108 | 6.3 → 18.2% | 1.39 → 1.40 | 6 → 9 |
| dino, cross, seed 115 | 3.8 → 15.0% | 1.34 → 1.36 | 1 → 4 |
| bull, no-cross, seed 24 | 4.4 → 15.2% | 0.87 → 0.92 | 0 → 1 |
| dino, cross, seed 1 | 10.3 → 20.0% | 1.41 → 1.50 | 8 → 17 |
| dino, no-cross, seed 21 | 1.0 → 8.7% | 1.34 → 1.48 | 0 → 5 |
| dino, no-cross, seed 19 | 8.8 → 10.3% | 1.32 → 1.36 | 1 → 6 |
| Kerry Park, no-cross, seed 20 | 53.2 → 0.8% | 6.13 → 1.08 | 2 → 0 |
| Kerry Park, no-cross, seed 19 | 45.5 → 0.4% | 1.14 → 1.07 | 0 → 0 |
| Kerry Park, no-cross, seed 76 | 22.7 → 2.8% | 3.95 → 1.32 | 0 → 0 |
| dino, no-cross, seed 42 | 12.3 → 1.0% | 1.33 → 1.34 | 6 → 1 |
| dino, no-cross, seed 68 | 12.2 → 1.0% | 1.36 → 1.33 | 3 → 0 |
| dino, cross, seed 120 | 16.9 → 5.6% | 1.43 → 1.35 | 6 → 0 |
| dino, no-cross, seed 39 | 12.2 → 1.0% | 1.33 → 1.33 | 1 → 0 |
| dino, no-cross, seed 72 | 11.4 → 1.0% | 1.34 → 1.33 | 1 → 0 |
| dino, no-cross, seed 87 | 10.5 → 1.0% | 1.33 → 1.33 | 2 → 0 |
| dino, no-cross, seed 89 | 8.8 → 1.0% | 1.33 → 1.33 | 1 → 0 |
| dino, cross, seed 106 | 9.2 → 7.9% | 1.40 → 1.35 | 8 → 2 |

With the translations of the start scaled by eight factors `1 + ε`, `|ε| ≤ 10⁻⁸`,
the Kerry Park losses of seeds 10, 14 and 16 stay lost every time, and seeds 8,
19 and 20, lost eight times out of eight about the origin, are lost once, once
and never about the middle. The start decides which pivot loses, and neither
loses fewer: with 48 further seeds, some centre ends more than 20% off from 7 of
80 starts about the origin and from 9 about the middle, with 8 and 5 images
stuck. Another 40 seeds of the same start, no-cross, lose 7 and 3, with 2 and 0
images stuck, and the median residual, both centre errors and the cost are level
by a sign test. So the images stuck, 1 and 4 over the first sixteen seeds and 3
and 4 over the 32 of the table above, are not a loss of the pivot.

**Early solves with every parameter released.** An early solve of a 136-image
capture and the early solve of the rows above, with the focal, the distortion
and each image's focal and principal point released. *Every observation* counts
them all in one solve, and *passes* is the passes' defaults, crossing. Eight
starts turned by 0.3° with keypoints moved by 0.5 px. Each cell is the
iterations summed, the median residual and the images stuck in all.

| Solve | Origin | Centre | Middle |
|---|---|---|---|
| the 136-image capture, every observation | 960, 0.803 px, 0 | 944, 0.803 px, 0 | 960, 0.803 px, 0 |
| passes | 2880, 0.739 px, 7 | 2866, 0.739 px, 7 | 2880, 0.739 px, 7 |
| the early solve, every observation | 641, 1.450 px, 0 | 453, 1.450 px, 0 | 663, 1.450 px, 0 |
| passes | 2845, 1.260 px, 17 | 2632, 1.259 px, 14 | 2901, 1.260 px, 17 |

**A distortion at its step guard.** The scene of the test
`a_round_settled_at_the_guard_is_not_converged` has a lens that starts unfolded
and observations that are folded back past a radius, which no monotone lens
images, so the guard holds the distortion through the round. From 200 starts,
in 200 iterations, the final cost is higher about the middle than about the
origin on 179 and lower on 21, and its median goes from 3.7·10⁵ to 4.5·10⁵;
about the camera's centre it is 1.6·10⁵. More iterations do not close the gap.
On either pivot 19 of the 200 do not settle. Without the fold every start
reaches a cost of about zero on both. Of 24 other starts, 13 settle within 60
iterations about the origin and 6 about the middle. The same folding of the
observations on real files, below, shows no such loss of cost.

**A start whose lens is folded.** The adjustment with the focal and the
distortion released, crossing, from starts at 1° and 5% and at 4° and 20% with
the keypoints left as they are and the lens folded: every spline coefficient is
lowered so that the map turns back, with a slope of about −0.5, past the radius
that 85% of the camera's observations are within. The files are the solve files
of the bull, seattle and the dino, the ground truths of those (the bull's
`_v02`) and of Kerry Park (`_v01` and `_v02`), and the two early solves. *One
solve* counts every observation, with 200 iterations, and *passes* is the
defaults. *Folded observations* leaves the lens as it is and folds the
observations past that radius back, as the synthetic scene does, on the bull,
seattle and Kerry Park files alone. Each row counts the starts whose final cost
is more than 1% higher and more than 1% lower about the middle, with the
probability of a split as uneven by a sign test.

| Runs | Starts | Higher | Lower | p |
|---|---|---|---|---|
| folded lens, one solve, 10 files | 1280 | 377 | 319 | 0.03 |
| without the dino ground truth | 1152 | 330 | 305 | 0.34 |
| folded lens, passes, 10 files, without the dino's row below | 256 | 70 | 74 | 0.80 |
| folded observations, one solve, 6 files | 192 | 34 | 40 | 0.56 |
| folded observations, passes, 6 files | 448 | 196 | 213 | 0.43 |

One file is worse beyond chance, the dino ground truth from 1° and 5%:

| Dino ground truth, 1°, 5% | Cost, origin → middle | Median residual, px | Higher, lower | p |
|---|---|---|---|---|
| one solve, seeds 1 to 16 | 3.6·10⁷ → 2.3·10⁸ | 10.9 → 53.8 | 11, 4 | 0.12 |
| one solve, seeds 17 to 64 | 3.7·10⁸ → 6.6·10⁸ | 76 → 136 | 36, 10 | 2·10⁻⁴ |
| one solve, all 64 | 2.7·10⁸ → 3.8·10⁸ | 54 → 87 | 47, 14 | 3·10⁻⁵ |
| passes, 32 seeds | 1.3·10⁹ → 1.8·10⁹ | 181 → 198 | 28, 2 | < 10⁻⁴ |

Over the 64 solves the cost is higher by a median factor of 1.21, by 3.3 at the
ninetieth percentile and by 53 at the most. The median centre error is worse on
36 and better on 13, 2.73 → 3.03% of the cameras' extent, while the largest
centre error (22, 20) and the error of the lens (23, 31) are level. Over the 32
runs of the passes the median centre error is worse on 22 and better on 1,
3.36 → 4.07%, with 29 → 26 images stuck. One of them, seed 5, recovers the lens
about the origin and ends at a median residual of 0.11 px; about the middle none
does. From 4° and 20% the cost is level.

Two other measures are worse at the 5% level, both after one solve, counting the
starts on which they change by more than 5%:

- The error of the lens, the median distance in pixels between where the final
  lens and the file's own put the observed rays. On Kerry Park `_v01` it is
  worse on 38 starts and better on 17, 4.42 → 4.57 px, and on the dino ground
  truth from 4° and 20% worse on 25 and better on 6, though its median falls
  from 0.09 to 0.08 px.
- The median centre error from 4° and 20% on the bull. On its solve file it is
  worse on 9 starts and better on none, 15.2 → 15.6% of the extent, and on its
  ground truth worse on 13 and better on none, 13.3 → 14.2%.

No other file's cost is worse at that level.

These starts do not decide the pivot. The spline of an `SFMTOOL_FISHEYE` or
`SFMTOOL_PINHOLE` camera is monotone by
[the model's invariant](../../formats/sfmtool-camera-models.md#the-monotonicity-invariant),
which the solve's step guard and the lens refit hold, so neither can produce
the folded lens the starts have. From the dino ground truth at 1° and 5% every
one of the 64 solves ends with its lens still folded, about either pivot. A
folded lens is to be corrected in the lens model before a solve, and not by the
choice of the pivot. The synthetic scene above is a different case, since its
lens is monotone throughout and its observations are folded.

The folded observations were not run on the dino or the early solves, and the
passes from 1° and 5% were run on neither the dino solve file nor the early
solves.

**A narrow prior.** The scene of the test
`a_narrow_prior_leaves_the_images_mean_free`, whose 20 images share a principal
point 6 px and 4 px from the starting camera's, under a prior of width 10⁻⁵ and
0.3 px of noise, from 200 sets of poses with five draws of the noise each. With
the damping ladder of twelve rungs that the solve then had, more solves ended
short of their optimum about the middle than about the origin: 19 → 49 of the
1000 more than 1% above the lowest cost any solve of the same start reached, in
18 → 34 of the 200 sets, and 12 → 26 over the test's 1.5 px. Counting the sets by
which pivot had the more short solves, 33 were worse and 16 better, p = 0.02. No
solve was short on either pivot under a prior of width 10⁻², with the camera's
own principal point released in place of the images', from the true lens, or
after a second solve from where the first ended. So the optimum is the same, and
the round ended too early. [The next section](#the-end-of-the-damping-ladder)
has the cause and the counts without that limit.

**The scanlines race.** On the synthetic scenes and the files of
[the race's measurements](../reconstruction/bundle-adjust-measurements.md), 17
inputs in all, the race chooses the same setting about the middle as about the
origin on every one, and its early stop falls at the same pair or, on one input,
one iteration later.

## The end of the damping ladder

An iteration raises the damping `λ` fourfold after each step that raises the
cost, and a ladder of such rungs that finds no downhill step ends the round. The
ladder once ended after twelve rungs. It now runs to the cap of `λ`, 10¹², and
ends before it only on two full steps in a row that each raise the cost by less
than 10⁻⁸ relative
([bundle-adjustment.md](bundle-adjustment.md#the-solve)). These runs compare the
two, and were taken on 2026-12-30.

**Why a round ended early.** Ten of the short solves of the narrow prior above
were traced, five about each pivot. All ten ended on twelve rejected rungs, which
the round reported as converged. The weight of the narrow prior, 10¹⁰, is in the
diagonal that the damping scales, so the shift the images have in common is held
back until accepted steps have halved `λ` to about 10⁻⁷. The step that then takes
the shift also moves a weakly determined point by 1 to 6 units and raises the
cost, and it holds only at a far larger `λ`, about 4 in the start with the
largest loss. Twelve rungs from 10⁻⁷ reach 0.06 to 0.5. The rejected steps
predicted a fall of 3 to 49% of the cost. A second solve starts from `λ` = 10⁻³,
and so reaches that damping in seven rungs. In the start with the largest loss it
went from a cost of 203.5 to 178.4 and from 4.84 px to 0.61 px off.

| 1000 solves, 200 sets of poses | Origin, 12 rungs | Middle, 12 rungs | Origin, to the cap | Middle, to the cap |
|---|---|---|---|---|
| more than 1% above the lowest cost | 19 | 49 | 1 | 4 |
| over 1.5 px | 12 | 26 | 1 | 2 |
| stopped on the 60 iterations | 0 | 6 | 19 | 54 |
| iterations | 39232 | 38953 | 39749 | 40301 |

The five solves still short ran out of iterations and report that they did.
Another 1000 solves, from fresh draws of the poses and the noise, gave 13 and 66
short solves about the origin and the middle with twelve rungs and 0 and 3 to the
cap, and 10, 34, 2 and 4 over 1.5 px. None of the three short ones reports that
it converged.

**Held steps.** A rejected step made with a distortion held does not count
towards the two that end the ladder. Three rules were run: twelve rungs, to the
cap with held steps counted, and to the cap with them not counted, which the
kernel has. The starts are the 200 of the scene with folded observations above,
and those of the test `an_unsupported_tail_that_would_fold_is_held` with the
trend regularization off: its own, and 99 with their own lens, poses and points.

| Starts | 12 rungs | Held steps counted | Held steps not counted |
|---|---|---|---|
| folded observations, 200: iterations, rungs, settled at the guard | 18996, 28438, 181 | 18942, 28336, 181 | 18996, 28438, 181 |
| the test's own: cost, iterations, rungs | 0.083, 22, 28 | 0.370, 1, 2 | 0.083, 22, 28 |
| trend off, 99: iterations, rungs, settled at the guard | 6604, 9331, 98 | 6558, 9263, 98 | 6604, 9331, 98 |

Counted, two held steps that leave the cost level end the round where a full step
some rungs higher lowers it. The test's own start then ends where it began, and
two of the 99 at up to 2.2 times the cost. Not counted, every start ends as with
twelve rungs, so no ladder of a round at the guard runs longer than it did. With
the trend on, 200 starts end alike under the three. A held step that ends the
run of level full steps and one that leaves the run as it is give the same
result on all of these starts and on the 1000 above.

**Ordinary solves.** The passes on the four test datasets and the two early
solves, about the middle: the solve files (Kerry Park's ground truth `_v02`) and
ground truths as they stand and from sixteen starts each at 1° and 5% and at 4°
and 20%, crossing and not, and the early solves from nudges of 0.3° and 0.5 px.
Of the 304 runs, nine end at a different cost with the two ladders, four of them
by more than 0.1%. In all they take 43307 iterations with twelve rungs and 43323
to the cap, in 57280 and 57265 rungs, and leave 126 and 125 images stuck. The
solve about the origin, with twelve rungs, took 44194 iterations and left 117
stuck. Three runs end higher by more than 0.1%:

| Start at 4° and 20%, no-cross | Cost, 12 rungs → to the cap | Median residual, px | Iterations |
|---|---|---|---|
| Kerry Park, seed 10, lost on both | 311237 → 328074 | 5.78 → 5.99 | 258 → 300 |
| bull, seed 4 | 2197.7 → 2209.4 | 0.8702 → 0.8710 | 299 → 295 |
| dino, seed 4 | 80951 → 81212 | 1.3312 → 1.3325 | 215 → 226 |

The one that ends lower by more than 0.1% is the dino crossing from 4° and 20%,
seed 2, 81538 → 81373. No start of the synthetic scenes with folded observations
(200) or of the unconverged rounds of 3, 5, 8 and 12 iterations (200 each)
changes its count or its median cost.
