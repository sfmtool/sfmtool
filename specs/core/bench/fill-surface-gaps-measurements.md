# Filling surface gaps: measurements

The measurements behind [`fill-surface-gaps.md`](fill-surface-gaps.md), the
operation that adds a patch between two neighbouring patches that look like
one surface. They bear on two things: the default of
`FillSurfaceGapsOptions::keypoint_sigma_px`, the noise the operation's bar is
stated in, and whether the operation as built does what its design says on a
real capture, which is how its rules and defaults were accepted, the default
`max_fits` among them (§ "How many fits").

## Keypoint noise

**The question.** The noise bar needs the standard deviation of a keypoint's
localization in pixels. What is it on real photographs, and can it be read
from the reconstruction being filled?

**The measurement** (2026-12-08). For each checked-in ground truth with
perspective cameras, the reprojection error of every observation of a finite
point against its stored position
(`SfmrReconstruction.compute_observation_reprojection_errors`, per image),
and the median of those errors over 1.1774: the median of the length of a
two-dimensional residual whose two axes each have standard deviation `σ` is
`σ · sqrt(2 ln 2)`. The median is used because a few mismatched keypoints
carry much of the sum of squares. Beside it, the reconstruction's RMS
reprojection noise (`reprojection_noise_px`), which is what the bench's fits
weight their rays by.
[`scripts/fill_surface_gaps_measurements.py`](../../../scripts/fill_surface_gaps_measurements.py)
prints the table when given `noise`.

| Reconstruction | Observations | Per-axis `σ` from the median, px | RMS noise, px |
|---|---|---|---|
| `dino_dog_toy_ground_truth_v01.sfmr` | 23,432 | 0.095 | 0.119 |
| `seoul_bull_sculpture_ground_truth_v02.sfmr` | 1,218 | 0.086 | 0.140 |
| `seattle_backyard_ground_truth_v01.sfmr` | 2,377 | 0.048 | 0.063 |
| `seoul_bull_sculpture_ground_truth_v01.sfmr` | 1,233 | 0.213 | 0.468 |

**What it decided.**

- On the three ground truths whose cameras carry per-image adjustments and
  whose poses are converged, the noise is 0.05 to 0.10 px, and the default is
  0.1, the upper end.
- **The reconstruction's own residual is not the keypoint noise.** The two
  seoul_bull files are the same 17 photographs. The older one, whose camera
  is a `SIMPLE_RADIAL` with no per-image adjustment, reads 0.213 px, two and
  a half times the newer one's 0.086: the difference is the lens and pose
  error of the older solve, not the photographs. A bar read from the file
  would be loosest for the file whose surfaces disagree most, so the value
  is an option the caller states, and the default is not derived from the
  reconstruction.

The rule that would replace the constant is one a solve's pose error does
not inflate; none is known.

## The dino ground truth

**The question.** Does the operation find the sites its rule describes on a
real capture, do the fill-ins it measures from scratch land on the surface
their neighbours describe, and what does a run cost?

**The measurement** (2026-12-22, on the tree at #1806 with the default
`max_fits` raised to 8). A scratch copy of
`test-data/images/dino_dog_toy`, 85 photographs of 2040 × 1536 px:

```bash
sfm xform dino_dog_toy_ground_truth_v01.sfmr dino_gt_surf.sfmr \
    --to-patch-surfaces --refine-normals
```

gives 1,243 points, 1,237 of them with a measured patch surface. Then
`sfmtool.bench.fill_surface_gaps(recon, ImagePyramidSet.read(recon))` at its
defaults, on the default pool of a 32-thread machine shared with other work.
The photographs are out of core, so every kernel reads them from their
mipmap ([`mipmaps.md`](../camera/mipmaps.md)).
[`scripts/fill_surface_gaps_measurements.py`](../../../scripts/fill_surface_gaps_measurements.py)
makes the copy, runs these steps and prints the tables of this section and
of § "A second run" when given `dino --work DIR`, and with
`--site-search-time` also the timing run of § "Time". Two runs printed the
same tables. A run on a later tree prints that tree's figures, which move
with the normal refinement, the bench steps and how the photographs are
read; § "What moved the figures since #1549" says which changes moved them
from the first measurement.

| | |
|---|---|
| Candidate pairs | 3,583 |
| Refused: dissimilar size / too close / too few shared images / too few edge texels | 230 / 360 / 182 / 0 |
| Refused: depth edge / crease | 431 / 33 |
| Refused: covered / next to a site | 467 / 888 |
| Sites | 992 |
| Fill-ins written | 924 |
| Dropped: too few views / not converged / mask too small | 61 / 3 / 4 |

Of the 924 fill-ins, every one overlaps both neighbours, by at least 49
texels on each side:

| | |
|---|---|
| `\|parallax_px\|` over the 1,848 sides, median / 90th percentile | 0.074 / 0.283 px |
| `\|z\|`, median / 90th / 99th percentile / largest | 0.52 / 1.99 / 5.46 / 25.5 |
| Sides over `\|z\| = 3` | 4.1% |
| Fill-ins within `\|z\| ≤ 3` of both neighbours / over on one side / on both | 871 / 30 / 23 |
| Observations per fill-in, median | 19, 4 of them added by the geometry search |
| Centre's distance from its placed position, median / 90th percentile | 0.023 / 0.071 half-extents |
| Share of texels included, median | 1.00 |

**What it decided.**

- **The rule finds sites on real relief.** More than a quarter of the
  candidate pairs are sites, and the two line-up tests refuse 464 pairs,
  431 of them as depth edges.
- **A fill-in measured from the mean viewing direction lands on its
  neighbours' surface.** 94.3% agree with both neighbours within three
  standard deviations, and the median distance between a fill-in's surface
  and a neighbour's is 0.074 px of parallax, under the keypoint noise. The
  median `|z|` of 0.52 against the 0.67 a unit Gaussian gives says the
  default noise of 0.1 px is a little above this capture's.
- **A fill-in stays where it was placed**: the 90th percentile of its
  movement is 0.07 half-extents, far inside the gap of its site, so the
  on-its-site test drops none here.
- **The fill-ins that disagree are few and specific**, which is what makes a
  list sorted by `worst_abs_z` worth reading: 53 of the 924 are over
  `|z| = 3` on a side, 23 of them on both. The worst is between points 124
  and 125, 3.6 px from both on the side away from their normals (`z` −25.5
  and −25.3), below the table top the two lie on, and the next between 1128
  and 1131, 1.3 and 2.0 px from them on the side their normals point to
  (`z` 9.1 and 13.8): a fill-in off both neighbours the same way points at
  the fill-in and not at a neighbour.
- **3 fill-ins are dropped as not converged**, still moving by 0.15 to 0.53
  half-extents in their eighth fit.

### How many fits

**The question.** How many fits does a fill-in need after its normal step?
A fit places a view of a measured surface that is not flat by the step
through the surface alone, which moves it at most one grid px
([`patch-keypoint-localization.md`](../patch/patch-keypoint-localization.md)
§ "Through a measured patch surface"), so a fill-in whose views must move
further takes several fits to settle.

**The measurement** (2026-12-22, on the tree at #1806). `fill_surface_gaps`
at `max_fits` 3 and 8 on the same input, for the dino ground truth above and
for the two seoul_bull ground truths, each put through the same
`--to-patch-surfaces --refine-normals`. The time is the shorter of two runs
of each, on a 32-thread machine shared with other work.

| Input | `max_fits` | Sites | Fill-ins written | Dropped: too few views / not converged / mask too small | Within `\|z\| ≤ 3` of both | Sides over `\|z\| = 3` | Time |
|---|---|---|---|---|---|---|---|
| dino `_v01` | 3 | 992 | 900 | 61 / 28 / 3 | 851 | 3.9% | 107 s |
| dino `_v01` | 8 | 992 | 924 | 61 / 3 / 4 | 871 | 4.1% | 82 s |
| seoul_bull `_v02` | 3 | 54 | 39 | 7 / 8 / 0 | 34 | 9.0% | 1.8 s |
| seoul_bull `_v02` | 8 | 54 | 45 | 7 / 1 / 1 | 39 | 8.9% | 1.9 s |
| seoul_bull `_v01` | 3 | 30 | 21 | 2 / 6 / 1 | 19 | 4.8% | 1.2 s |
| seoul_bull `_v01` | 8 | 30 | 26 | 2 / 1 / 1 | 19 | 19.2% | 3.3 s |

The times do not order the two settings: the machine's other work moves them
by more than the extra fits cost. On the dino ground truth read in core, on
the tree at #1794, `max_fits` 3, 5 and 8 dropped 31, 4 and 0 fill-ins as not
converged, and 12 gave the same as 8.

**What it decided.**

- **The default is 8.** 25 of the 28 fill-ins that 3 fits leave unsettled on
  the dino ground truth settle by the eighth. Of those, 24 are written and
  one is dropped for its mask. Every fill-in written at 3 is written at 8
  unchanged, but for its point index, since a fill-in stops at the fit that
  settles it.
- **On the converged ground truths most of the added fill-ins lie on the
  surface**: 20 of the 24 on dino and 5 of the 6 on seoul_bull `_v02` are
  within `|z| ≤ 3` of both neighbours, against 851 of 900 and 34 of 39 of
  those that settle within 3.
- **A fill-in that settles late is more often wrong**, and settling does not
  show that it is right. The worst fill-in of the dino run is one of the
  added ones. On seoul_bull `_v01`, whose poses and lens are the least
  accurate of the three, none of the 5 added is within `|z| ≤ 3` of both
  neighbours, and one lies 4 px off both (`z` 30.6 and 28.7).

### Time

Measured at #1549, on 8 threads, at `max_fits` 3. The site search took 0.1 s
of the run: measured as a run with `keypoint_sigma_px = 1e-6`, which refuses
every pair that reaches the depth-edge test and so measures no fill-in. The
whole run took 170 s of wall time for 992 sites, at most 1.4 core-seconds per
site; the machine was shared with other work, so this is an upper bound. The
cost is the bench steps', and the masked-plane normal's most of all
([`masked-plane-normal.md`](masked-plane-normal.md)). At #1794, also at
`max_fits` 3, the run took 111 s and 130 s of wall time in two runs on the
default pool of 32 threads, on a machine shared with other work, and the site
search under 0.05 s.

### What moved the figures since #1549

The first measurement, at #1549 (2026-12-08), read 1,239 measured surfaces,
3,594 candidate pairs and 992 sites, and wrote 930 fill-ins, dropping 53 for
too few views, 5 as not converged and 4 for a small mask; 97.0% agreed with
both neighbours within `|z| ≤ 3`, 1.7% of the sides were over it, and the
`|z|` 90th and 99th percentiles were 1.43 and 3.60. Two changes since moved
the figures, found by running the script on builds of single trees, each at
its default `max_fits` of 3, with the photographs held in core where the row
says so (a build with `OUT_OF_CORE_LONG_SIDE` raised past their size):

| Tree | Measured surfaces | Pairs / sites | Written | Dropped: too few views / not converged / mask too small | Within `\|z\| ≤ 3` of both | Sides over `\|z\| = 3` |
|---|---|---|---|---|---|---|
| #1549 | 1,239 | 3,594 / 992 | 930 | 53 / 5 / 4 | 902 (97.0%) | 1.7% |
| before #1621, in core | 1,239 | 3,594 / 992 | 930 | 53 / 5 / 4 | 902 (97.0%) | 1.7% |
| #1621, in core | 1,239 | 3,594 / 992 | 905 | 55 / 31 / 1 | 865 (95.6%) | 3.1% |
| #1794, in core | 1,239 | 3,594 / 992 | 904 | 56 / 31 / 1 | 864 (95.5%) | 3.1% |
| #1794, from the mipmaps | 1,237 | 3,583 / 992 | 900 | 61 / 28 / 3 | 851 (94.6%) | 3.9% |

- **#1621** scores a measured surface by its mask and places a view of a
  measured surface that is not flat by the step through the surface alone,
  which moves it at most one grid px per fit
  ([`patch-keypoint-localization.md`](../patch/patch-keypoint-localization.md)
  § "Through a measured patch surface"). It moved the fill-ins and not the
  site search: the input and the refusals are those of #1549. A fill-in whose
  views must move further than one grid px takes more fits to settle, and
  `max_fits` was 3 in these runs, so 31 drop as not converged. On the tree at
  #1794 read in core, 23 of those 31 moved the centre by 0.05 to 0.09
  half-extents in their third fit, against the 0.05 of `settled_half_extents`,
  and `max_fits` 5 drops 4 as not converged and 8 none, writing 931 and 935
  fill-ins, with 3.3% of the sides over `|z| = 3` in both runs. So the larger
  share of sides over `|z| = 3` comes from how #1621 places and scores a
  fill-in's views, and not from the fill-ins it drops as not converged; which
  of its two parts gives it was not separated.
- **#1575** reads every photograph with a side over 1536 px from its mipmap.
  The dino photographs are not region-readable, so a kernel reads their
  level 0 from the mipmap's JPEG copy at quality 95, and their other levels
  from its lossy files, where #1549 read them in core from the decode
  ([`mipmaps.md`](../camera/mipmaps.md) § "Readers that decode the original
  whole"). It moved the input as well as the fill-ins: `--refine-normals`
  measures 1,237 surfaces, not 1,239, and the site search's counts change
  with them.

Every run on this page scored each image the geometry search tried at the
patch's projection. The search now finds the patch in each image first
([`editable-track.md`](editable-track.md)), which these figures do not show;
it can change which images a fill-in gains.

The changes between #1621 and #1794 moved the run read in core by one
fill-in and one drop, which was not traced further.

Neither is a regression of the operation: each is a change made on
purpose, for reasons its spec gives, and 94.6% of the fill-ins still agree
with both neighbours. Of the figures they moved, the count of fill-ins
dropped as not converged is the one a setting of this operation decides,
and the default `max_fits` was raised from 3 to 8 for it (§ "How many
fits").

### A second run

**The question.** What does a run over the first run's answer add?

**The measurement.** The same call on the 2,167 points the first run
returned, on the same tree (at #1549 a second run had 13,905 pairs, 244
sites and 183 fill-ins, 179 of them within `|z| ≤ 3` of both neighbours).

| | |
|---|---|
| Candidate pairs | 13,738 |
| Refused as covered | 7,649 |
| Sites | 254 |
| Sites of the first run among them, of its 924 filled | 0 |
| Sites the first run dropped, tried again, of its 68 | 64, of which 2 written and 62 dropped again (57 for too few views) |
| Fill-ins written | 192 |
| Between an input patch and a fill-in / two fill-ins / two input patches | 144 / 44 / 4 |
| Fill-ins within `\|z\| ≤ 3` of both neighbours | 178 |

**What it decided.** No gap is filled twice: none of the first run's 924
filled pairs is a site again. A second run is not empty, though. Its new
fill-ins are mostly between a patch and the fill-in beside it, pairs that are
`min_separation` apart or a little more, and all 62 of its drops are sites
the first run had dropped already. The spec's § "A second run" states this
as the operation's behaviour, and the operation leaves repeating to its
callers: `sfm xform --fill-surface-gaps` runs one pass each time it is given
([`fill-surface-gaps-command.md`](../../cli/reconstruction/xform/fill-surface-gaps-command.md)).
