# Clear Inconsistent Colour Measurements

This file records measurements behind clearing inconsistent colour
([clear-inconsistent-colour.md](clear-inconsistent-colour.md)), the step that
flags a view where its colour differs from what its point's other views
agree on and retires the view when too much of its patch is flagged. They
bear on four things: whether the step in `sfmtool-core` is the rule its
design study measured, how the texels its colour test flags compare with the
visibility bits the masked-plane normal's cell-shift test cleared, what
a second run does, and whether a run on the same input repeats.

All of them but those of § "Repeated runs and thread counts", which says
when they were measured, are of 2026-12-17, on the branch that added the
step, cut from `main` at `2c666d065`, on copies of the checked-in files under
`test-data/images/` in a scratch directory. Each file was calibrated first
by `calibrate_colour_model` with default options, then given to
`clear_inconsistent_colour` with default options. No file was passed
through the position bars first; the study's files were not either. The
figures the text says were measured again are of the step as it stands,
which writes no visibility bit, on the same day; on the dino ground truth
and on the dino file with surfaces it flags and retires the same views,
view by view, as the step did when it wrote visibility bits.

## Against the study's prototype

*Question:* is the step the rule the study measured? The study
(2026-12-16, the maintainer's normal-generation study record) built the
rule as a numpy prototype that applied the colour model outside the
product. The step uses the product's own `tile_in_common_colour`. If the two
agree on the bar, the minimum region and the views flagged on the same
files, the port is the method.

Bar on `q` / minimum region in texels, then views flagged / over 0.33 /
over 0.5 of their read texels. Every checked-in file is flat (it holds no
measured patch surface), so a view over 0.5 is retired and the rest of the
flagged views are kept whole.

| File | Views judged | Step: bar / region | Step: flagged / > 0.33 / > 0.5 | Study: bar / region | Study: flagged / > 0.33 / > 0.5 |
|---|---|---|---|---|---|
| `dino_dog_toy` ground truth v01 | 23,432 | 6.84 / 19 | 1,603 / 544 / 419 | 6.9 / 19 | 6.7% of 23,410 flagged, 1.8% over a half (position guard on) |
| `seoul_bull_sculpture` ground truth v01 | 1,277 | 75.7 / 16 | 36 / 0 / 0 | 74.7 / 14 | 43 / 0 / 0 of 1,235 |
| `kerry_park` ground truth v01 | 3,767 | 84.8 / 42 | 75 / 10 / 6 | 84.3 / 47 | 72 / 11 / 6 |
| `seattle_backyard` ground truth v01 | 2,377 | 10.40 / 8 | 340 / 6 / 0 | 10.31 / 8 | 343 / 6 / 0 of 2,365 |
| `dino_dog_toy` solve file | 29,960 | 12.21 / 23 | 895 / 199 / 127 | 12.23 / 23 | 890 / 195 / 124 of 29,961 |
| `seoul_bull_sculpture` solve file | 1,824 | 116.3 / 37 | 61 / 11 / 8 | 117.7 / 37 | 60 / 11 / 7 |
| `seattle_backyard` solve file | 3,971 | 52.7 / 19 | 65 / 1 / 0 | 51.9 / 19 | 65 / 1 / 0 |

The step's dino ground-truth figures are 6.84% flagged and 1.79% over a
half. Every view of every file was judged, but for one view of the dino
solve file, of which no texel was read.

*Result:* the bars agree to within 1.5%, the minimum regions to within two
texels but for `kerry_park` (42 against 47), and the flagged views to within
a few views on every file. The step is the study's rule. The differences
have known sources: the study rendered only points with three or more views
on three files (1,235 of bull's 1,277 views), rebuilt each sample's
photograph position without the rolling shutter, sampled 1.5 million texel
rows for the noise floors where the step samples 500,000, and on the dino
ground truth was run with its position guard, which the step does not have.

Near-identical pairs found: 5,006 (dino ground truth), 318, 1,441, 1,445,
4,287, 364 and 2,056, in the table's order.

### With the views the geometry search brings back

The study's main population is the dino ground truth with the views the
bench's geometry search brings back added as observations: 14,305 views of
images a point's track lacks, found by `sfmtool.bench.search_geometry` from
each point's reference view at a relative ZNCC of at least 0.7, each at the
pixel the search localised it at. The study kept the search's output; the
same views were added to the ground truth through
`clone_with_changes` (tracks and inline keypoints), the result calibrated by
`calibrate_colour_model` and given to the binding,
`SfmrReconstruction.clear_inconsistent_colour`, at its defaults, on the
branch that added the binding. Views flagged / over 0.33 / over 0.5, the
study's figures with its position guard off:

| Views | Step: flagged / > 0.33 / > 0.5 | Study: flagged / > 0.33 / > 0.5 |
|---|---|---|
| all, 37,737 (study 37,715) | 4,939 / 1,925 / 1,474 | 4,925 / 1,919 / 1,458 |
| hand-kept, 23,432 (study 23,410) | 1,760 / 498 / 342 | 1,749 / 488 / 333 |
| brought back, 14,305 | 3,179 / 1,427 / 1,132 | 3,176 / 1,431 / 1,125 |

The step's bar is 4.66 and its minimum region 21 texels, read from 8,566
null views of 8,570 near-identical pairs; the study's were 4.66 and 21 from
8,551 null pairs. The calibration's held-out leftover is 0.192 / 0.222 /
0.341 stops in both. Every view was judged, and the flat points' views over
0.5 were the ones retired: 342 hand-kept and 1,132 brought back.

*Result:* the step flags a brought-back view about three times as often as a
hand-kept one (22.2% against 7.5%) and retires one about five times as
often (7.9% against 1.5%), as the study found. The study counted 23,410
hand-kept views where the step judges 23,432.

## The cell-shift test's bits

*Question:* the masked-plane normal writes a view's visibility bits, and its
third rule, the cell-shift test ([masked-plane-normal.md § Visibility
bits](../bench/masked-plane-normal.md#visibility-bits)), clears some of
them; for a view of a calibrated image the colour test replaces that rule.
How much of what the cell-shift test cleared does the colour test also
find?

The file is the maintainer's local `dino_dog_toy_solve_v01-with-surfaces.sfmr`
(not checked in; 6,156 points, 28,456 observations, 85 images, patch
surfaces measured by the masked-plane normal), read as it stands. The step
was run with both limits at 1, so that no view was retired and every
judged view's flags could be compared with its stored row. A texel counts as
cleared by the cell-shift test where the stored bit is `0` and the
geometric rules, computed again, give `1`.

| | |
|---|---|
| Judged views of measured points | 28,200 |
| Included texels of those views | 15,947,970 |
| of them not seen by geometry | 47,293 |
| of them seen by geometry and stored cleared (the cell-shift test) | 61,623, 0.39% of the seen texels, in 6,962 views |
| of them not seen by geometry and stored set | 0 |
| Texels the colour test flags | 110,581, in 791 views |
| Texels both cleared and flagged | 1,221, 2.0% of the cell-shift test's |
| Views with a cell-shift clear that are also colour-flagged | 362 of 6,962 |

Of the 6,962 views, 6,691 have at most 5% of their seen texels cleared by
the cell-shift test, 262 between 5% and 15%, 9 between 15% and 33%, and
none more. No stored bit is set where the geometric rules computed again
give `0`, so the step's geometry does not contradict what the masked-plane
normal wrote.

*Result:* the two tests find different texels. The colour test flags 2% of
what the cell-shift test cleared, and what the cell-shift test clears is
what a view displaced by under a texel reads as: a shift of its cell against
the surface, and no colour difference outside the one-texel tolerance.
Where the colour test replaces the cell-shift rule, a view displaced by
under a texel keeps those bits.

Measured again, the colour test flags 112,398 texels in 780 views of the
file's measured points, where the table has 110,581 in 791; the table's
other rows were not measured again. With the default limits: 28,200 views
of measured points judged and 3 not judged, with no texel read; 780
flagged, 540 kept whole and 240 retired; 253 views of its flat points
judged, 23 kept whole and 1 retired; no visibility row changed; 9 points
dropped; 148 points whose reference view was flagged, every one given
another reference by the rule among its views with no flag.

## A second run

*Question:* is the step's result a fixed point of the step?

The step run again on its own result, with the same colour model:

| File | First run: bar, flagged, retired | Second run: bar, flagged, retired |
|---|---|---|
| `seoul_bull_sculpture` ground truth | 75.7, 36, 0 | 75.7, 36, 0 |
| `seattle_backyard` ground truth | 10.40, 340, 0 | 10.40, 340, 0 |
| `seattle_backyard` solve file | 52.7, 65, 0 | 52.7, 65, 0 |
| `kerry_park` ground truth | 84.8, 75, 6 | 75.8, 85, 0 |
| `seoul_bull_sculpture` solve file | 116.3, 61, 8 | 115.5, 53, 0 |
| `dino_dog_toy` ground truth | 6.84, 1,603, 419 | 6.20, 1,447, 36 |
| `dino_dog_toy` solve file | 12.21, 895, 127 | 11.18, 982, 37 |
| dino with surfaces | 11.53, 804, 241 | 9.58, 967, 109 |

The dino-with-surfaces row was measured again.

*Result:* where the first run retires nothing the second reports the same
decisions and changes nothing.
Where it retires views, the second run reads a population without them:
the bar falls, and it flags and retires more. The step is run once between
two calibrations. These runs read the test each time; a model calibrated
since `.sfmr` version 21 stores the test its calibration read, and a second
run at the default options judges by that stored bar, the first run's, so
only its consensus of fewer views changes what it flags.

## Repeated runs and thread counts

*Question:* does a run on the same input give the same result in another
process and at another thread count, as § "Determinism and precision" of
the step's spec says? One run of the step from Python on the dino file with
surfaces, calibrated, read a bar of 11.562 with 6,147 points kept, where
other runs read 11.530 with 6,146; what its input was is not known.

These runs are of 2026-12-21, at `5632b37d2`, on copies in a scratch
directory of the `dino_dog_toy` and `seattle_backyard` ground truths v01,
the `seoul_bull_sculpture` ground truth v02, and that v02 calibrated and
then given patch surfaces by `sfm xform --to-patch-surfaces
--refine-normals` (245 of its 275 points measured). Each file was
calibrated by `calibrate_colour_model` at its defaults in two fresh
processes and in a third with `RAYON_NUM_THREADS=1`. The first
calibration's result was given to `clear_inconsistent_colour` at its
defaults in two fresh processes and in one with one thread, runs that judge
by the test the calibration stored, and with `min_null_pairs=99`, a setting
the stored test was not read at, so that the step read the test itself, in
one process at the default thread count and in one with one thread.

| File | Bar / region | Near-identical pairs | Flagged / retired |
|---|---|---|---|
| `dino_dog_toy` ground truth v01 | 6.254 / 17 | 5,006 | 1,931 / 421 |
| `seattle_backyard` ground truth v01 | 11.271 / 8 | 1,445 | 341 / 1 |
| `seoul_bull_sculpture` ground truth v02 | 60.918 / 14 | 303 | 47 / 0 |
| the same with surfaces | 54.769 / 14 | 293 | 34 / 0 |

*Result:* on each file the three calibration reports and colour models
are equal value for value, and the saved files differ only in the entry
that records when they were written. The five step reports are equal in
every field, the per-observation, per-image and per-point columns
included, whether the test was read or stored, and at either thread
count. The dino ground truth has enough views that the noise-floor fit
reads a sample of its texel rows, chosen by a hash, and the floors it
fitted were the same at both thread counts. At this commit a run's result
depends only on its input; the different bar came from a difference in that
run's input or build, not from the run. The bars are not those of the
tables above, which are of the step of 2026-12-17: the colour test has
changed since. The test
`the_step_gives_the_same_result_on_one_thread_as_on_four` in
[inconsistent_colour/tests.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/tests.rs)
runs the step on the demo scene, reading its own test, on one thread and
on four, and checks that the two reports are equal.

## Wall time

On the development machine (Windows), with the photographs already decoded
by the calibration before it, while nothing else ran:

| File | Views | Calibration | Step |
|---|---|---|---|
| `dino_dog_toy` ground truth | 23,432 | 13.1 s | 3.5 s |
| `dino_dog_toy` solve file | 29,961 | 21.2 s | 2.9 s |
| dino with surfaces | 28,456 | 21.3 s | 3.3 s |
| `kerry_park` ground truth | 3,767 | 5.2 s | 0.8 s |
| `seattle_backyard` ground truth | 2,377 | 1.0 s | 0.6 s |
| `seoul_bull_sculpture` ground truth | 1,277 | 0.5 s | 0.4 s |

With other jobs running on the machine the same calls took three to four
times as long: 51.3 s and 12.3 s on the dino ground truth.
