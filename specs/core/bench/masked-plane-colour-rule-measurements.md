# Masked Plane Colour Rule Measurements

This file records measurements of the colour rule of the masked-plane
normal's visibility bits
([masked-plane-normal.md § The colour rule](masked-plane-normal.md#the-colour-rule)):
for a view of an image the reconstruction's colour model calibrates, the bit
at a texel is cleared where the colour test of clearing inconsistent colour
flags it, in place of the cell-shift rule. They bear on what the rule
changes in a run, how the texels it clears compare with the texels the
cell-shift rule cleared on the same surfaces, how often a reference view
would be flagged, and what the rule costs. The last section,
[The fit read by colour](#the-fit-read-by-colour), records measurements of
the colour reading
([masked-plane-normal.md § The colour reading](masked-plane-normal.md#the-colour-reading)):
what it changes in a run against the fit read by ZNCC, how many views it
leaves out, a cross-validation on held-out views, what it costs, and that
the setting that turns it on, off by default, leaves the step as it was
when off, and what reading a photograph pixel at `0` changes, with the setting
on and off.

All but that last section are of 2026-12-17, on the branch that added the rule, cut from
`main` at `42d9bdcb8`, on copies of the files under `test-data/images/` in a
scratch directory. *Before* is the extension built at `42d9bdcb8`, and
*after* the one built on the branch; both ran on the same input files.
Every measurement but those of [A pixel at 0 read](#a-pixel-at-0-read) was
made with a pixel at `0` clipped as well.

| Name | Input |
|---|---|
| dino with surfaces | the maintainer's local `dino_dog_toy_solve_v01-with-surfaces.sfmr` (not checked in; 6,156 points, 28,456 observations, 85 images, surfaces measured by the masked-plane normal), calibrated by `calibrate_colour_model` at its defaults. The run continues from each point's measured surface |
| dino ground truth | `dino_dog_toy_ground_truth_v01.sfmr` (1,243 points, 23,432 observations), calibrated, then given patch surfaces by `to_patch_surfaces`, every point unmeasured |
| bull v02 | `seoul_bull_sculpture_ground_truth_v02.sfmr` (275 points, 1,220 observations, 17 images), calibrated and given patch surfaces the same way |

Each input was then run through `sfmtool.bench.refine_normals(normal=
"masked_plane_normal")` at its defaults. All 85 and all 17 images are calibrated,
so every view of a point with two views is judged by colour. The colour
test read from each input: a bar of 11.53 and a minimum region of 15 texels
on dino with surfaces, 6.84 and 19 on the dino ground truth, and 55.3 and 15
on bull v02, each from near-identical pairs.

## What a run changes

*Question:* the rule decides bits on the surface the step stores. Does it
change anything else a run writes?

The two results of each input were compared column by column, as
`sfmtool.fileio.read_sfmr` reads them. The content hash and the metadata
differ wherever a column does and are left out of the tables.

| Input | Columns that differ, before against after | Normal change, median / 90th percentile / largest |
|---|---|---|
| dino with surfaces | the visibility bits, the observation readings | 0° / 0° / 0° |
| dino ground truth | the visibility bits, the observation readings | 0° / 0° / 0° |
| bull v02 | the visibility bits, the observation readings | 0° / 0° / 0° |

The patch half-vectors, the height codes, the surfaces' statuses, the
positions, the keypoints and the reference observations are equal value for
value: 6,061, 1,237 and 245 points are measured before and after, with the
same codes. The observation readings differ in the self-similarity ellipse,
which is read on a view's tile through its own bits, and in the rows of the
views left with no bit set, which read nothing and are stored as not
measured: 1 row on dino with surfaces and 55 on the dino ground truth after
the run, none on bull v02, and none on any of the three before.
None of the three files stores patch bitmaps, so none has a score against a
bitmap to compare.

*Result:* in one run the rule changes the visibility bits and what is read
through them, and no normal, frame, height or included texel. The masked
fit, the cells and the texels' membership do not read the bits. So the two
checks the normal-generation study made of surfaces have nothing of the
surfaces to tell apart. The ZNCC of a held-out view through the surface
reads the frame and the heights alone, a held-out view having no bits, and
is the same before and after. The agreement of overlapping patches rendered
into each image compares the same heights before and after, at the pixels
where both patches' texels are visible in the image, so only the set of
pixels it compares at changes; it was not run again, since its march is the
study's prototype and not part of the product.

### With no image calibrated

*Question:* is the step what it was where the colour model calibrates no
image?

Each input with its colour model dropped (`drop_colour_model`) was run with
the after build and compared with the before build's result on the
calibrated input, which read no colour model.

*Result:* on all three inputs every column but the colour model itself
(and the content hash and metadata) is equal value for value, the
visibility bits and the observation readings included.

Clearing inconsistent colour itself, which shares its test with the rule,
was run on the three inputs with both builds: the bar, the minimum region,
every count, every observation's decision, read and flagged texels and
direction, and the result's positions, tracks, keypoints, bits and reference
observations are the same, value for value.

## The texels each rule clears

*Question:* on the same surfaces, how do the texels the colour rule clears
compare with those the cell-shift rule cleared?

The first four rows are over every view of the measured points. The clears
are counted over the views the colour test judges that are not a reference
view, whose bits no third rule decides. A texel is cleared by a rule where
the surface's geometry lets the view see it and the run's bit is `0`.

| | dino with surfaces | dino ground truth | bull v02 |
|---|---|---|---|
| Measured points | 6,061 | 1,237 | 245 |
| Views, and views the colour test judges | 28,220 / 28,217 | 23,405 / 23,405 | 1,127 / 1,127 |
| Included texels of those views | 15,955,447 | 13,456,362 | 620,959 |
| of them seen by the geometry | 15,909,528 | 13,452,622 | 618,696 |
| Cleared by the cell-shift rule (before) | 61,888 in 6,990 views | 91,051 in 7,919 views | 3,598 in 195 views |
| Cleared by the colour rule (after) | 83,009 in 582 views | 248,285 in 1,426 views | 756 in 19 views |
| Cleared by both | 1,151 in 173 views | 4,265 in 529 views | 0 |

The share of a view's seen texels a rule clears, over the views it clears
any of:

| Share cleared | dino with surfaces: cell shift / colour | dino ground truth: cell shift / colour | bull v02: cell shift / colour |
|---|---|---|---|
| at most 5% | 6,711 / 138 | 7,212 / 243 | 159 / 12 |
| 5% to 15% | 272 / 174 | 685 / 465 | 34 / 5 |
| 15% to 33% | 7 / 106 | 22 / 281 | 2 / 2 |
| over 33% | 0 / 164 | 0 / 437 | 0 / 0 |
| of them over 50% | 0 / 113 | 0 / 325 | 0 / 0 |

The bits a run wrote for those views were computed again from the stored
result (the geometry, and the colour test read from the input): they are the
same but for 1, 2 and 0 texels.

*Result:* the two rules clear different texels, as the step's measurements
found
([clear-inconsistent-colour-measurements.md § The cell-shift test's bits](../reconstruction/clear-inconsistent-colour-measurements.md#the-cell-shift-tests-bits)).
The cell-shift rule clears a few texels in 17% to 34% of the views and
never more than a third of one view. The colour rule clears texels in 2% to
6% of the views, in regions, and on the two dino inputs it clears more than
a third of the seen texels in 164 and 437 views and more than half in 113
and 325; 1 and 55 views are left with no bit set. Clearing inconsistent
colour retires a view of a measured point flagged over a third; the
masked-plane normal retires nothing, so such a view keeps its observation
with few or no bits set until that step runs.

### Against the grey structure

*Question:* the colour rule and the cell-shift rule each read the
photographs their own way. Does a third reading, which neither uses,
separate the texels each clears from the texels both keep?

Each judged view's tile through the stored surface was made grey (the mean
of its channels) and normalised to zero mean and unit variance over its
samples that carry data, which takes out exposure and contrast. At each
seen texel the squared difference of a view from the median of the point's
other views was taken, where two others read it. The median and the 90th
percentile of that squared difference, by what the two rules decided for
the texel:

| Texels | dino with surfaces | dino ground truth | bull v02 |
|---|---|---|---|
| kept by both rules (one in 16) | 0.021 / 0.18 | 0.038 / 0.32 | 0.039 / 0.34 |
| cleared by the colour rule alone | 0.055 / 0.44 | 0.085 / 0.66 | 0.081 / 0.97 |
| cleared by the cell-shift rule alone | 0.027 / 0.26 | 0.067 / 0.55 | 0.053 / 0.51 |
| cleared by both | 0.082 / 0.64 | 0.129 / 0.94 | none |

*Result:* the texels the colour rule clears differ from the other views in
normalised grey by 2.1 to 2.7 times the kept texels' median, so a reading
with the exposure and contrast taken out also finds them different. The
texels the cell-shift rule cleared, which the colour rule now keeps set,
differ by 1.3 times the kept texels' median on dino with surfaces and by
1.4 and 1.8 times on bull v02 and the dino ground truth: more than the kept
texels and less than the colour rule's. That is where the colour rule gives
up something the cell-shift rule had: a view displaced by under a texel,
which differs in grey at its edges, keeps its bits there, since the colour
test tolerates a displacement of one texel by design.

Views to look at in SfM Explorer, by point index and by the number in the
image's file name, on dino with surfaces after the run:

- cleared nearly whole by colour: point 3417 in image 75, 2057 in 12, 5243
  in 63, 1871 in 36, 5216 in 36, 2149 in 35, 116 in 37, 4687 in 79;
- cleared by the cell-shift rule and kept by colour: point 2293 in image 20
  (133 texels), 2617 in 55 (114), 2495 in 56 (113), 2254 in 39 (98), 2572
  in 39 (93), 625 in 39 (89);
- points with three or four views cleared by colour: 1020, 1821, 1920,
  2700, 2802, 3948, 4236, 4251, 4405.

On the dino ground truth: point 164 in image 78 and points 165 to 167 in
images 76 and 77 are cleared whole by colour, as are points 285, 291, 310,
311, 313 and 316 in image 37; point 541 in image 39 (165 texels) and points
159 and 433 in image 25 (124 each) were cleared by the cell-shift rule and
are kept by colour; points 0, 975, 4 and 978 have 12 to 14 views cleared by
colour. Images 37 and 36 hold the most views cleared by colour, 115 and
105. On bull v02: point 20 in images 08 and 09 (143 and 158 texels) and
point 8 in images 01 and 02 (59 each) by colour; points 19, 18 and 270 in
image 06 (88, 83 and 82 texels) by the cell-shift rule alone.

## The reference views

*Question:* two views of a point keep every bit the geometry gives them
whatever the third rule says: the observation the stored bitmap is rendered
from, and the view the cells are cut from. How often does the colour test
flag one?

The test's flags were computed again for every view of every measured
point of each run's result.

| | dino with surfaces | dino ground truth | bull v02 |
|---|---|---|---|
| Stored bitmap's reference views judged | 6,060 | 1,237 | 245 |
| of them flagged | 145 (2.4%), 20,378 texels | 56 (4.5%), 9,723 texels | 5 (2.0%), 242 texels |
| of them flagged over a third of their seen texels | 40 | 19 | 0 |
| Other views flagged that kept every bit (the view the cells are cut from) | 61, 7,303 texels | 51, 5,943 texels | 3, 147 texels |
| of them flagged over a third | 14 | 11 | 0 |

*Result:* the colour test flags the stored bitmap's reference view at 2% to
4.5% of the points, and over a third of it at under 2%. Those are the
points whose stored bitmap is rendered from a view the other views disagree
with; clearing inconsistent colour chooses another reference view for each.
The view the cells are cut from is flagged at about 1% to 4% of the points.

## The colour model calibrated again

*Question:* the colour calibration reads each view through its stored
visibility bits. Does it explain the photographs better over the bits the
colour rule leaves?

Each result was calibrated again at the defaults, and the calibration's
held-out leftover read, in stops, common and chromatic.

| Input | Before: common / chromatic | After: common / chromatic |
|---|---|---|
| dino with surfaces | 0.1301 / 0.0561 | 0.1299 / 0.0560 |
| dino ground truth | 0.1804 / 0.0594 | 0.1775 / 0.0581 |
| bull v02 | 0.0815 / 0.0507 | 0.0811 / 0.0498 |

*Result:* the leftover falls on every input, by 0.2% to 1.6% of the common
part. The fall is small and is not independent evidence: the rule clears
the texels whose colour disagrees, and the leftover measures colour
disagreement.

## Wall time

On the development machine (Windows), six threads, the photographs decoded
before the run. Other jobs ran on the machine during every run, so the
figures compare a before and an after taken one after the other and are not
the step's time on an idle machine.

| Input | Before | After | of it the `colour test` stage |
|---|---|---|---|
| dino with surfaces | 188.6 s | 199.7 s | 6.9 s |
| dino ground truth | 129.9 s, 122.2 s | 160.4 s, 165.6 s | 5.8 s, 4.2 s |
| bull v02 | 7.6 s, 10.8 s | 9.4 s, 9.4 s | 0.4 s, 0.3 s |

The stage `colour test` is the one reading of the noise floors, the bar and
the minimum region, before the first point. A detailed run of each build on
the dino ground truth sums each of the step's stages over the points, in
processor time across the threads:

| Stage, summed over 1,237 points | Before | After |
|---|---|---|
| `visibility bits` | 2.8 s | 52.4 s |
| `agreement renders` | 8.7 s | 9.3 s |
| `read again` | 50.1 s | 52.7 s |
| `rounds` | 448.4 s | 442.8 s |
| `surface cells` | 378.9 s | 357.1 s |

*Result:* the colour rule adds one reading of the value, 4 to 7 s on the
two dino inputs, and about 40 ms of processor time a point on the dino
ground truth, whose points have 19 views each: 50 s summed, about 4% of the
step's 1,126 s before, or 8 s of wall time on six threads. The whole-run
times differ by more than that between a before and an after, and by as
much between two runs of one build (7.6 s and 10.8 s on bull v02), so they
show the load on the machine and bound the rule's cost only loosely. The
rule's time is in the colour test's rule, which reads every view of a point
against the others several times, and not in the renders, which take 3 s of
the 52.

## The fit read by colour

The sections above measure the colour rule alone, with every point read by
ZNCC. Under the colour reading, a setting of the masked-plane normal that
is off by default (`MaskedPlaneNormalOptions::colour_reading`), the masked
fit and the texels' membership read a point by colour where the colour
test judges every view of it
([masked-plane-normal.md § The colour reading](masked-plane-normal.md#the-colour-reading)),
and a view flagged over the limit is left out of the fit. The measurements
of this section are of 2026-12-18. *Before* is the extension built at
`0b85620e7`, the tip of the branch that added the colour rule, and *after*
the one built on the branch that added the colour reading. Both ran on the
three inputs above and a fourth:

| Name | Input |
|---|---|
| seattle ground truth | `seattle_backyard_ground_truth_v01.sfmr` (281 points, 2,377 observations, 26 images), calibrated by `calibrate_colour_model` at its defaults, then given patch surfaces by `to_patch_surfaces`, every point unmeasured |

Each was run through `sfmtool.bench.refine_normals(normal="masked_plane_normal")`
at its defaults. Every image of the four is calibrated, so every finite
point is read by colour: 274, 281, 1,243 and 6,156 points on bull v02, the
seattle ground truth, the dino ground truth and dino with surfaces. The
colour test's bar and minimum region are 55.3 and 15, 10.4 and 8, 6.84 and
19, and 11.53 and 15.

### What the colour reading changes in a run

*Question:* how far do the normals, the surfaces and the bits move?

| | bull v02 | seattle ground truth | dino ground truth | dino with surfaces |
|---|---|---|---|---|
| Measured points, before / after | 245 / 217 | 278 / 261 | 1,237 / 993 | 6,061 / 5,479 |
| measured before and not after / after and not before | 32 / 4 | 19 / 2 | 245 / 1 | 619 / 37 |
| Normal change over every finite point, median / 90th percentile / largest | 4.33° / 27.30° / 87.74° | 3.08° / 17.01° / 78.15° | 0.49° / 3.73° / 43.66° | 0.44° / 4.11° / 67.51° |
| over the points measured by both | 4.49° / 22.92° / 73.42° | 3.05° / 16.34° / 78.15° | 0.37° / 2.38° / 17.10° | 0.38° / 3.06° / 65.37° |
| of them changed under 1° / 1° to 3° / 3° to 10° / 10° to 30° / over 30° | 39 / 50 / 61 / 50 / 13 | 64 / 63 / 81 / 45 / 6 | 710 / 210 / 66 / 6 / 0 | 3,979 / 909 / 449 / 89 / 16 |
| Included share of the measured points' texels | 0.944 / 0.955 | 0.960 / 0.866 | 0.995 / 0.968 | 0.970 / 0.923 |
| texels included before alone / after alone, at the points measured by both | 4,698 / 5,185 | 17,514 / 3,777 | 18,052 / 2,069 | 207,672 / 50,089 |
| Height code difference at the texels included by both, median / 90th percentile | 10 / 41 | 10 / 35 | 2 / 12 | 2 / 13 |
| Views of measured points with over a third of their included texels not set | 0 / 3 | 10 / 7 | 439 / 3 | 173 / 12 |
| with no bit set | 0 / 0 | 0 / 0 | 55 / 0 | 1 / 1 |

Why a point is measured before and not after, from the step's report at
every point of each input, the step run on the bench with every
photograph. On dino with surfaces, whose points come in measured, a point
whose masked fit found too few member cells is left as it was by the run
and keeps the surface it had, so the run stores more measured points than
the step measures:

| After | bull v02 | seattle ground truth | dino ground truth | dino with surfaces |
|---|---|---|---|---|
| Measured | 217 | 261 | 993 | 5,385 |
| The masked fit found too few member cells | 38 | 6 | 98 | 121 |
| The cell surface has no centre texel | 18 | 14 | 152 | 647 |
| No cell reading | 1 | 0 | 0 | 2, and 1 with no included texel |

With a sample not read where a photograph pixel under it is clipped, as
the colour test reads a texel, the step measured 220 points of the seattle
ground truth's 281, and one view of its point 20 had no window readable at
half its samples in 400 to 1,100 of 1,225 cells. The step compares such a
sample as it is, and measures 261.

The cells of a point that is not measured are classed unknown over most of
the read square: no view measured a shift there, or the height's σ is over
`max_height_sigma`. Two things make them so. A cell whose texture's
gradients do not sum to zero is weighted by the shift the calibration's
leftover is expected to cause (0.08 stops common to the channels on bull
v02, 0.13 on dino with surfaces and 0.18 on the dino ground truth), so a
cell over smooth shading carries little. And a view that differs from the
reference in colour over a cell gives the cell no shift. By ZNCC the same
cells are members: point 10 of the dino ground truth has 717 member cells
by ZNCC and 6 by colour, and point 572 has 778 and 12.

The largest normal changes among the points measured by both, by point
index, to look at in SfM Explorer: on bull v02, points 61 (73°), 188, 24
(61° each), 12, 20, 266, 256, 51, 207 and 205; on the seattle ground truth,
246 (78°), 164, 275, 82, 110 and 165; on the dino ground truth, 9 (17°),
1088, 524, 1185, 827 and 19; on dino with surfaces, 3575 (65°), 5105,
4476, 6078, 2189 and 5648. Points not measured after: with too few member
cells, 16, 32, 37 and 68 on bull v02, 222, 229, 243 and 268 on the seattle
ground truth, 25, 31, 157 and 181 on the dino ground truth and 215, 484,
518 and 549 on dino with surfaces; with no centre texel, 5, 13, 25 and 70,
then 44, 50, 51 and 133, then 1, 7, 10 and 22, then 0, 80, 149 and 151.

*Result:* the colour reading measures fewer surfaces, 6% to 20% fewer by
input, and moves the normals of the rest by a median of 0.4° on the two
dino inputs and 3° to 4.5° on bull v02 and the seattle ground truth, whose
points have 4 and 8 views each where the dino ground truth's have 19.

### Views over the limit

*Question:* how many views does the over-limit rule apply to?

| | bull v02 | seattle ground truth | dino ground truth | dino with surfaces |
|---|---|---|---|---|
| Views left out of the fit | 0 | 7 | 529 | 212 |
| in points | 0 | 3 | 297 | 200 |
| of them measured | 0 | 3 | 257 | 168 |
| Views over the limit and not left out | 0 | 0 | 0 | 5 |

On the dino ground truth the views left out are mostly of images 36, 35
and 34 (96, 91 and 39 views) and the points with most views left out are
316 (6 views) and 1158, 1024, 781, 620, 617 and 546 (5 each). Before, the
colour rule cleared more than a third of the texels of 437 views of that
input and left 55 with no bit set; after, 3 views have over a third of
their included texels not set, by the geometry, and none is left with no
bit. On dino with surfaces the views
left out are spread over images 34, 13, 35 and 12 (23, 18, 16 and 13
views), and the 5 views over the limit that were not left out are at
points 2390, 3222, 3436, 3817 and 5809, each a point where leaving them
out would leave fewer than two views.

*Result:* the rule applies to 2.3% of the dino ground truth's views, to
0.8% of those of dino with surfaces, and to few or none on the other two.
A view it applies to keeps the bits the geometry gives it.

### The colour reading with no image calibrated

*Question:* is the step what it was where the colour model calibrates no
image?

Each input with its colour model dropped (`drop_colour_model`) was run
with the before build and with the after build.

*Result:* on all four inputs the two results have the same content hash,
and every column is equal value for value; the two files differ in the
time they were written.

### Cross-validation

*Question:* no input has a ground-truth surface. Do the surfaces the
colour reading measures explain a view the fit did not read as well as
those ZNCC measures, and are its normals as stable when a view is taken
out?

For about 150 to 240 points of each input (every `k`-th finite point with
at least four observations), one observation that is not the stored
bitmap's reference was removed from the reconstruction, and the
masked-plane normal run on those points with each build. The held-out view
was then rendered at its keypoint through the surface that run measured,
with the point's other views, and read two ways against them: by the
colour statistic `q` of the held-out view against the others' consensus
(the mean of `min(q, 50)` over its compared texels, and the share of them
over the input's bar), and by the ZNCC of its level against the median
level of the others, which takes the mean and the contrast out and so does
not depend on the colour model's leftover. The leave-one-view-out change
is the angle between the normal of that run and the normal of a run of the
same build with every view. The colour test is the one read from the full
input, the same for both builds.

| | bull v02 | seattle ground truth | dino ground truth | dino with surfaces |
|---|---|---|---|---|
| Points sampled | 177 | 243 | 170 | 153 |
| Measured with the view held out, before / after | 168 / 143 | 238 / 224 | 170 / 139 | 153 / 141 |
| Points measured by both with the held-out view read | 139 | 218 | 139 | 140 |
| Held-out `q`, capped mean, median, before / after | 0.859 / 0.845 | 0.809 / 0.783 | 0.504 / 0.518 | 0.375 / 0.401 |
| after lower at / higher at | 63 / 76 | 97 / 121 | 84 / 55 | 76 / 64 |
| Held-out share over the bar, mean, before / after | 0.005 / 0.004 | 0.018 / 0.019 | 0.024 / 0.024 | 0.014 / 0.015 |
| Held-out ZNCC of level, median, before / after | 0.932 / 0.929 | 0.936 / 0.935 | 0.923 / 0.922 | 0.964 / 0.961 |
| after higher at / lower at | 45 / 94 | 96 / 116 | 67 / 72 | 61 / 77 |
| Leave-one-view-out change at the points both measured both ways, median, before / after | 1.89° / 1.84° | 1.27° / 1.73° | 0.04° / 0.11° | 0.36° / 0.41° |
| its 90th percentile, before / after | 9.97° / 15.91° | 10.48° / 12.78° | 0.95° / 1.61° | 2.05° / 2.61° |

Points where the held-out ZNCC falls most from before to after: on bull
v02, 184 (0.86 to 0.64), 186, 25, 181 and 41; on the seattle ground truth,
108 (0.88 to 0.79), 240, 222 and 194; on the dino ground truth, 192 (0.94
to 0.88). Where it rises most: bull v02 points 21 (0.78 to 0.90), 85 and
126; seattle 165 (0.77 to 0.87) and 217; dino ground truth 642 (0.88 to
0.92) and 1095. On dino with surfaces it falls most at 5223 (0.92 to 0.80) and 3452, and
rises most at 4992 (0.87 to 0.92).

*Result:* on the points both builds measure, the two readings explain a
held-out view about equally. The held-out `q` is lower after at more
points than it is higher on the two dino inputs, and higher after at more
points on bull v02 and the seattle ground truth; the held-out ZNCC is
lower after at more points on every input, by 0.0002 to 0.004 at the
median. The normal moves more when a view is taken out after than before
on three of the inputs at the median and on all four at the 90th
percentile. So on these four captures the colour
reading does not find better surfaces than ZNCC, and it finds fewer.

The loss does not follow the transfer curve or the calibration's leftover
(2026-12-19, on bull v02, the seattle ground truth and every fourth point of
the dino ground truth, with the reading on). Changing the camera response by
hand moved the member cells by +0.2% to −6.3%, and halving the held-out
leftover moved them by +1.8% to −5.5%, where the reading loses 15% to 34%
of them. On the same captures a gain and an offset per tile, which ZNCC
removes and the as-is comparison does not, explain 14% to 60% of the as-is
colour residual against at most 2.3% for an error in the curve, and the
residuals of nearby views in one photograph are correlated (0.36 to 0.47
within 5% of the image diagonal, about 0 beyond 10%). The loss is read as
brightness and colour that differ between photographs region by region,
which the colour model, one record per photograph, does not hold.

### Wall time of the colour reading

On the development machine (Windows), six threads, the photographs decoded
before the run, the before runs and then the after runs one after the
other. Other sessions ran on the machine at times.

| Input | Before | After | Ratio |
|---|---|---|---|
| seattle ground truth | 16.5 s | 30.0 s | 1.8 |
| bull v02 | 7.2 s | 13.1 s | 1.8 |
| dino ground truth | 115.7 s | 286.8 s | 2.5 |
| dino with surfaces | 148.9 s | 449.2 s | 3.0 |

With no image calibrated the after build ran the four in 24.6, 13.3, 153.9
and 212.1 s while other work ran on the machine, and the before build in
16.0, 7.0, 114.1 and 138.6 s; the two do the same work on such an input.

A detailed run over every eighth point of the dino ground truth (156
points, while other work ran on the machine) sums the step's stages in
processor time: `crops` 71 s in the rounds and 59 s in the surface's
reading, `cell shifts` 59 s and 58 s, `view offsets` 15 s and 12 s, the
texels' membership and bits 16 s, and 200 passes for the 156 points. By
ZNCC the whole input's 1,243 points sum to 281 s of `crops`, 130 s of `cell
shifts` and 23 s of `view offsets` in the rounds
([§ Wall time](#wall-time)). A reading by colour
takes each crop into the common colour space, searches three planes with
a weight per sample where ZNCC searches one from summed-area tables, and
runs a point again for each pass that leaves a view out.

*Result:* the colour reading costs 1.8 to 3 times the step's time by
ZNCC, more where points have many views.

### The colour reading as a setting

*Question:* the measurements above have the step read by colour wherever
it can. With the reading made a setting, off by default, does the step
give what it gave before the reading was built with the setting off, and
what the reading gave with it on?

On 2026-12-19, bull v02 and the seattle ground truth, each calibrated by
`calibrate_colour_model` at its defaults, which stores the colour test in
the colour model (`.sfmr` version 21), and given patch surfaces by
`to_patch_surfaces`, were run through
`sfmtool.bench.refine_normals(normal="masked_plane_normal")` with three
extensions: one built at `ced4281f2`, the tip of the branch that stores the
colour test in the colour model, with no colour reading; one built on the
colour reading's commit put on that tip, which reads by colour wherever it
can; and one built with the setting, run with `colour_reading` off, the
default, and on. Each result was saved and loaded again for its content
hash.

| | bull v02 | seattle ground truth |
|---|---|---|
| No colour reading built: content hash, measured points | `f150205b…`, 245 | `6733c300…`, 278 |
| The setting off | `f150205b…`, 245 | `6733c300…`, 278 |
| The colour reading wherever it can | `a3c9a58b…`, 217 | `cfdff6f3…`, 261 |
| The setting on | `a3c9a58b…`, 217 | `cfdff6f3…`, 261 |
| Run time, off / on, one run each | 2.5 s / 5.3 s | 5.4 s / 13.7 s |

*Result:* with the setting off the step writes, to the bit, what it wrote
before the colour reading was built, and with it on what the colour
reading wrote, on both inputs; the measured points are those of the
sections above.

### A pixel at 0 read

*Question:* what changes when a photograph pixel is clipped only at `255`,
where it was clipped at `0` as well? The colour test reads no texel over a
clipped pixel, and the cell's test of the colour reading does not count a
clipped sample
([masked-plane-normal.md § The colour reading](masked-plane-normal.md#the-colour-reading)).
Every measurement above was made with a pixel at `0` clipped.

Measured on 2026-12-22 on copies of bull v02, the seattle ground truth,
kerry_park's second ground truth and the dino ground truth, each calibrated
at the defaults by the build that then ran the step, given patch surfaces by
`to_patch_surfaces`, and run through `refine_normals(method="masked_plane")`.
*Before* is the build at `62ba56c19`. A bit is `0` at every
excluded texel, so the bits at the surface's own texels are counted apart.
The last three rows of each half are over the points measured by both, and
each cell is before → after.

| | bull v02 | seattle | kerry_park v02 | dino |
|---|---|---|---|---|
| **`colour_reading` on**: measured points | 213 → 217 | 265 → 269 | 283 → 285 | 1,074 → 1,076 |
| bits `0`, of every texel of every view | 17,876 → 16,012 | 137,109 → 68,848 | 70,214 → 55,788 | 239,530 → 218,898 |
| excluded texels, counted once per point | 4,233 → 3,242 | 21,069 → 5,925 | 7,994 → 6,404 | 18,220 → 16,243 |
| bits `0` at included texels | 3,039 → 3,522 | 18,346 → 24,343 | 16,672 → 15,981 | 68,442 → 69,779 |
| **`colour_reading` off**: measured points | 245 → 245 | 278 → 278 | 354 → 354 | 1,237 → 1,237 |
| bits `0`, of every texel of every view | 31,178 → 31,177 | 66,309 → 68,636 | 84,919 → 85,126 | 293,229 → 285,756 |
| excluded texels, counted once per point | 7,887 → 7,887 | 6,390 → 6,390 | 11,676 → 11,676 | 3,613 → 3,613 |
| bits `0` at included texels | 2,985 → 2,984 | 19,482 → 21,809 | 12,990 → 13,197 | 268,311 → 260,838 |

*Result:* with the colour reading on, seattle's `0` bits fall by half because
its surfaces grow, not because the views are judged to see more of them: the
excluded texels fall to 28% of what they were. On lawn whose blue is `0` most
samples were not counted, and a surface could keep as few as four of its 576
texels. At the texels a surface includes, more bits are cleared than before.
With the reading off no surface changes, only the bits the colour test clears.

*By eye*, with the reading on. The views whose bits change by eight or more,
at points measured by both, number 1,380 on seattle and 248 on bull. In 24 of
each drawn at random (seed 20261222), a change is for the better where the
patch or the view regains texels that look like the same surface in the other
views, and for the worse where it loses them:

| | better | worse | neither |
|---|---|---|---|
| seattle | 16 | 4 | 4 |
| bull v02 | 13 | 4 | 7 |

Of the 12 points of each with the most changed bits in one view, seattle's are
all better, lawn whose surface held 4 to 77 texels and now holds 530 or
more, and bull's are five better, three worse and four neither. The worst is
bull's point 213, a striped cloth, whose excluded texels rise from 58 to 380.
