# Clear Inconsistent Colour Measurements

This file records measurements behind clearing inconsistent colour
([clear-inconsistent-colour.md](clear-inconsistent-colour.md)), the step that
flags a view where its colour differs from what its point's other views
agree on and retires the view when too much of its patch is flagged. They
bear on six things: whether the step in `sfmtool-core` is the rule its
design study measured, how the texels its colour test flags compare with the
visibility bits the masked-plane normal's cell-shift test cleared, what
a second run does, whether a run on the same input repeats, what
reading a photograph pixel at `0` changes, and why the expected error is too
small for dark colours on one dataset.

All of them but those of § "Repeated runs and thread counts",
§ "A pixel at 0 read" and § "Dark colours", which say when they were measured, are of 2026-12-17, on the branch that added the
step, cut from `main` at `2c666d065`, on copies of the checked-in files under
`test-data/images/` in a scratch directory. Each file was calibrated first
by `calibrate_colour_model` with default options, then given to
`clear_inconsistent_colour` with default options. No file was passed
through the position bars first; the study's files were not either. The
figures the text says were measured again are of the step as it stands,
which writes no visibility bit, on the same day; on the dino ground truth
and on the dino file with surfaces it flags and retires the same views,
view by view, as the step did when it wrote visibility bits.

Every section but § "A pixel at 0 read" and § "Dark colours" was measured
with a photograph pixel clipped at `0` as well as at `255`, and every section
but § "Dark colours" with mipmaps averaged in stored levels, so their figures
are not those of the step as it stands.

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

## A pixel at 0 read

*Question:* what changes for the calibration and the step when a photograph
pixel is clipped only at `255`, where it was clipped at `0` as well? A texel
over a clipped pixel is not read
([colour-model.md § What is used](colour-model.md#what-is-used)).

Measured on 2026-12-22 on copies of the four checked-in datasets' ground
truths, `seoul_bull_sculpture` v02, `seattle_backyard` v01, `kerry_park` v02
and `dino_dog_toy` v01, each calibrated and then given to the step, both at
their defaults. *Before* is the build at `62ba56c19`, and *after* the build
with the rule changed in `clipped_pixel` alone. Each cell is before → after.

| | bull | seattle | kerry | dino |
|---|---|---|---|---|
| Calibration: texels left out as clipped | 5,730 → 1,413 | 70,244 → 250 | 17,392 → 7,579 | 170,867 → 145,031 |
| points used | 253 → 253 | 263 → 275 | 376 → 376 | 1,231 → 1,231 |
| held-out leftover, stored levels, R | 2.70 → 2.68 | 2.04 → 1.77 | 3.64 → 3.64 | 4.65 → 4.65 |
| G | 2.10 → 2.11 | 1.98 → 1.75 | 3.92 → 3.96 | 4.97 → 4.97 |
| B | 2.85 → 2.90 | 1.48 → 1.40 | 4.45 → 4.49 | 6.01 → 5.99 |
| Bar | 60.9 → 60.3 | 11.27 → 10.86 | 94.4 → 92.9 | 6.25 → 6.47 |
| Minimum region, texels | 14 → 14 | 8 → 9 | 38 → 39 | 17 → 18 |
| Texels read | 692,016 → 699,785 | 1,158,334 → 1,368,365 | 2,011,063 → 2,032,426 | 12,972,523 → 13,050,587 |
| Texels flagged | 1,783 → 1,796 | 10,234 → 13,039 | 8,967 → 9,344 | 290,142 → 282,241 |
| flagged after and not before / before and not after | 16 / 3 | 4,335 / 1,530 | 801 / 424 | 9,259 / 17,160 |
| Views flagged | 47 → 48 | 341 → 374 | 91 → 97 | 1,931 → 1,832 |
| Views retired | 0 → 0 | 1 → 0 | 5 → 6 | 421 → 403 |

*Result:* seattle, whose grass and leaves hold a blue of `0`, gains most: 18%
more texels read, 12 more points in the calibration and a leftover 5% to 13%
lower. On bull and kerry the leftover in blue and green rises by up to 2%.
On dino the bar rises by 3.5%, since its near-black texels, more of
which are now read, differ between near-identical views by more than the
expected error allows for; that drops flags on texels read before as well.

A reconstruction with too few near-identical pairs has its bar read from every
view, and an occluder with a channel at `0` is now among the texels read. On
the demo scene, which has no such pair, twelve of its 1,712 views painted grey
or a green of `(0, 250, 0)` raise the bar so far that none of them is retired;
with two painted, both are.

*By eye.* The views whose flags change by eight texels or more number 284 on
seattle and 922 on dino. In 24 of each drawn at random (seed 20261222), each
shown beside the median of its point's other views, the change is for the
better where it removes a flag from texels that look like the other views',
and for the worse where it adds one there:

| | better | worse | neither |
|---|---|---|---|
| seattle | 8 | 6 | 10 |
| dino | 8 | 1 | 15 |

On seattle the worse ones are flags added on grass and leaves whose detail is
sharper or displaced in one view. On dino most of the 15 are views flagged
over most of their patch, in a colour plainly unlike the other views', both
before and after. On bull four views change at all, three of them
by one or two texels.

## Dark colours

*Question:* on `dino_dog_toy`, texels of near-identical pairs with no channel
over 32 are over the bar about thirty times as often as all texels. Why, and
does another treatment of the chromatic leftover
([clear-inconsistent-colour.md § The statistic](clear-inconsistent-colour.md#the-statistic))
put it right?

Measured on 2026-12-22, at `89c491b04`, on copies of the four ground truths of
§ "A pixel at 0 read", each calibrated and given to the step at the defaults.
The brightness is the largest stored channel of the consensus.

*The cause.* The fit of the noise floors takes the calibration's chromatic
leftover off each squared difference first, as one figure in stops for every
brightness. The colour differences of near-identical pairs grow with
brightness more slowly than that: as a power of the brightness of 0.28 to 0.65
in C1 and C2, except 0.14 in C2 on kerry, where a leftover in stops
would grow at about 0.85. On dino's bright texels, most of the rows, the
leftover is more than the C2 differences show, so the fit leaves that plane no
floor, only the 0.03 levels that stand in for none. Near black a stop is few
levels, so the expected error there is nearly zero. C2 is 95% of `q` at dino's
dark texels over the bar, and without that plane 0.19% of the dark texels are
over. The other three datasets keep a C2 floor and have no excess in the dark.
A constant offset between photographs is not the main cause, and the slope of
the encoding taken from the first view alone explains none of it. The chroma
subsampling of JPEG and the resampling were not measured apart.

*Four treatments*, each built and run:

- **A**, the step as it is: the whole leftover in the fit and in the statistic.
- **B**: the fit takes off only the share of the leftover, from 0 to 1 per
  plane, that the differences show, and the statistic adds the whole. The part
  not taken off is then counted twice, in the floors and in the leftover.
- **C**: that fitted share in both.
- **D**: no chromatic leftover in either, so that the floors carry it.

What the step does under each:

| Bar; views flagged; texels flagged; views retired | A | B | C | D |
|---|---|---|---|---|
| bull | 60.6; 48; 1,792; 0 | 54.4; 45; 1,793; 0 | 60.3; 48; 1,889; 0 | 58.6; 52; 2,042; 0 |
| seattle | 10.9; 331; 12,096; 0 | 10.2; 316; 11,463; 0 | 11.5; 323; 12,219; 0 | 11.6; 322; 12,194; 0 |
| kerry | 93.1; 97; 9,382; 6 | 88.8; 97; 9,228; 5 | 99.3; 100; 9,963; 6 | 130.4; 112; 9,958; 5 |
| dino | 6.5; 1,841; 280,631; 400 | 5.7; 2,129; 317,458; 446 | 8.8; 1,593; 227,927; 332 | 9.1; 1,678; 245,406; 373 |

*Dino's near-identical texels over the bar*, in percent, with the floors
fitted on half the points and judged on the other half, both ways round. An
expected error that is right at every brightness gives 0.27 throughout:

| Brightest channel | A | B | C | D |
|---|---|---|---|---|
| under 32 | 8.09 | 2.98 | 1.08 | 0.12 |
| 32 to 48 | 2.13 | 1.29 | 0.48 | 0.11 |
| 48 to 64 | 1.04 | 0.68 | 0.31 | 0.13 |
| 64 to 96 | 0.44 | 0.26 | 0.44 | 0.20 |
| 96 to 128 | 0.20 | 0.22 | 0.34 | 0.28 |
| 128 to 192 | 0.23 | 0.30 | 0.38 | 0.41 |
| 192 and up | 0.12 | 0.18 | 0.13 | 0.19 |

The texels under 32 are 0.5% of dino's near-identical texels, and those under
64 are 3.7%.

*Unevenness*, judged the same way: the root mean square over the texels of
`log2(share over the bar / 0.27%)`, so that 0 is even:

| | A | B | C | D |
|---|---|---|---|---|
| bull | 0.65 | 0.79 | 0.77 | 0.99 |
| seattle | 0.32 | 0.37 | 0.45 | 0.49 |
| kerry | 0.57 | 0.63 | 0.68 | 0.97 |
| dino | 0.96 | 0.57 | 0.79 | 0.56 |

*By eye.* 24 views drawn at random (seed 434343) from those whose flags
differ between the treatments by eight texels or more, judged with the four
shuffled and unlabelled. The table counts the views in which each looks right;
several can in one view:

| | A | B | C | D | views that could be judged |
|---|---|---|---|---|---|
| dino | 14 | 10 | 7 | 9 | 18 |
| seattle | 6 | 10 | 8 | 8 | 14 |

*Surfaces the masked-plane normal measures* with `colour_reading` on:

| | A | B | C | D |
|---|---|---|---|---|
| bull | 213 | 218 | 216 | 211 |
| seattle | 267 | 265 | 264 | 261 |
| kerry | 288 | 277 | 252 | 220 |
| dino | 1,076 | 1,040 | 1,008 | 911 |

*Reading.* A is the most even on three datasets and looks right most often on
dino, the dataset with the fault, though the samples by eye are too small to
separate A from B. B, C and D lower dino's dark shares, and each is less even
than A on the other three. The step therefore keeps A, whose cost is that
dino's dark texels are flagged too readily. C is the only treatment with neither
a plane left without a floor nor a leftover counted twice, but it needs
its three shares stored with the colour test in the `.sfmr`. A leftover whose
growth with brightness is itself fitted is nearer to the differences measured,
and was not tried.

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
