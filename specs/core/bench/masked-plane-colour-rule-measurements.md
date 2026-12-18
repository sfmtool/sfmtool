# Masked Plane Colour Rule Measurements

This file records measurements of the colour rule of the masked-plane
normal's visibility bits
([masked-plane-normal.md § The colour rule](masked-plane-normal.md#the-colour-rule)):
for a view of an image the reconstruction's colour model calibrates, the bit
at a texel is cleared where the colour test of clearing inconsistent colour
flags it, in place of the cell-shift rule. They bear on what the rule
changes in a run, how the texels it clears compare with the texels the
cell-shift rule cleared on the same surfaces, how often a reference view
would be flagged, and what the rule costs.

All of them are of 2026-12-17, on the branch that added the rule, cut from
`main` at `42d9bdcb8`, on copies of the files under `test-data/images/` in a
scratch directory. *Before* is the extension built at `42d9bdcb8`, and
*after* the one built on the branch; both ran on the same input files.

| Name | Input |
|---|---|
| dino with surfaces | the maintainer's local `dino_dog_toy_solve_v01-with-surfaces.sfmr` (not checked in; 6,156 points, 28,456 observations, 85 images, surfaces measured by the masked-plane normal), calibrated by `calibrate_colour_model` at its defaults. The run continues from each point's measured surface |
| dino ground truth | `dino_dog_toy_ground_truth_v01.sfmr` (1,243 points, 23,432 observations), calibrated, then given patch surfaces by `to_patch_surfaces`, every point unmeasured |
| bull v02 | `seoul_bull_sculpture_ground_truth_v02.sfmr` (275 points, 1,220 observations, 17 images), calibrated and given patch surfaces the same way |

Each input was then run through `sfmtool.bench.refine_normals(method=
"masked_plane")` at its defaults. All 85 and all 17 images are calibrated,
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
