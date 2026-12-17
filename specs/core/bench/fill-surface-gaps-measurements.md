# Filling surface gaps: measurements

The measurements behind [`fill-surface-gaps.md`](fill-surface-gaps.md), the
operation that adds a patch between two neighbouring patches that look like
one surface. They bear on two things: the default of
`FillSurfaceGapsOptions::keypoint_sigma_px`, the noise the operation's bar is
stated in, and whether the operation as built does what its design says on a
real capture, which is how its rules and defaults were accepted.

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

**The measurement** (2026-12-08, at the change that added
`bench::fill_surface_gaps`). A scratch copy of
`test-data/images/dino_dog_toy`, 85 photographs of 2040 × 1536 px:

```bash
sfm xform dino_dog_toy_ground_truth_v01.sfmr dino_gt_surf.sfmr \
    --to-patch-surfaces --refine-normals
```

gives 1,243 points, 1,239 of them with a measured patch surface. Then
`sfmtool.bench.fill_surface_gaps(recon, ImagePyramidSet.read(recon))` at its
defaults, on 8 threads of a machine shared with other work.
[`scripts/fill_surface_gaps_measurements.py`](../../../scripts/fill_surface_gaps_measurements.py)
makes the copy, runs these steps and prints the tables of this section and
of § "A second run" when given `dino --work DIR`, and with
`--site-search-time` also the timing run of § "Time". The tables here are
of the tree at #1549; a run on a later tree prints that tree's figures,
which move with the normal refinement and the bench steps.

| | |
|---|---|
| Candidate pairs | 3,594 |
| Refused: dissimilar size / too close / too few shared images / too few edge texels | 238 / 362 / 182 / 0 |
| Refused: depth edge / crease | 427 / 30 |
| Refused: covered / next to a site | 476 / 887 |
| Sites | 992 |
| Fill-ins written | 930 |
| Dropped: too few views / not converged / mask too small | 53 / 5 / 4 |

Of the 930 fill-ins, every one overlaps both neighbours, by at least 8
texels on each side:

| | |
|---|---|
| `\|parallax_px\|` over the 1,860 sides, median / 90th percentile | 0.067 / 0.203 px |
| `\|z\|`, median / 90th / 99th percentile / largest | 0.47 / 1.43 / 3.60 / 19.0 |
| Sides over `\|z\| = 3` | 1.7% |
| Fill-ins within `\|z\| ≤ 3` of both neighbours / over on one side / on both | 902 / 24 / 4 |
| Observations per fill-in, median | 20, 4 of them added by the geometry search |
| Centre's distance from its placed position, median / 90th percentile | 0.021 / 0.069 half-extents |
| Share of texels included, median | 1.00 |

**What it decided.**

- **The rule finds sites on real relief.** More than a quarter of the
  candidate pairs are sites, and the two line-up tests refuse 457 pairs,
  427 of them as depth edges.
- **A fill-in measured from the mean viewing direction lands on its
  neighbours' surface.** 97% agree with both neighbours within three
  standard deviations, and the median distance between a fill-in's surface
  and a neighbour's is 0.067 px of parallax, under the keypoint noise. The
  median `|z|` of 0.47 against the 0.67 a unit Gaussian gives says the
  default noise of 0.1 px is a little above this capture's.
- **A fill-in stays where it was placed**: the 90th percentile of its
  movement is 0.07 half-extents, far inside the gap of its site, so the
  on-its-site test drops none here.
- **The fill-ins that disagree are few and specific**, which is what makes a
  list sorted by `worst_abs_z` worth reading: 28 of the 930 are over
  `|z| = 3` on a side. The worst is between points 124 and 125, 2.7 px from
  both on the side their normals point away from (`z` −19.0 and −18.6), which
  points at the fill-in and not at a neighbour; the next is between 1110 and
  1112, 1.5 px from one and 1.0 px from the other.

### Time

The site search took 0.1 s of the run: measured as a run with
`keypoint_sigma_px = 1e-6`, which refuses every pair that reaches the
depth-edge test and so measures no fill-in. The whole run took 170 s of wall
time for 992 sites, at most 1.4 core-seconds per site; the machine was
shared with other work, so this is an upper bound. The cost is the
bench steps', and the masked-plane normal's most of all
([`masked-plane-normal.md`](masked-plane-normal.md)).

### A second run

**The question.** What does a run over the first run's answer add?

**The measurement.** The same call on the 2,173 points the first run
returned.

| | |
|---|---|
| Candidate pairs | 13,905 |
| Refused as covered | 7,829 |
| Sites | 244 |
| Sites of the first run among them, of its 930 filled | 0 |
| Sites the first run dropped, tried again, of its 62 | 61, of which 1 written and 60 dropped again (52 for too few views) |
| Fill-ins written | 183 |
| Between an input patch and a fill-in / two fill-ins / two input patches | 135 / 43 / 5 |
| Fill-ins within `\|z\| ≤ 3` of both neighbours | 179 |

**What it decided.** No gap is filled twice: none of the first run's 930
filled pairs is a site again. A second run is not empty, though. Its new
fill-ins are mostly between a patch and the fill-in beside it, pairs that are
`min_separation` apart or a little more, and 60 of its 61 drops are sites
the first run had dropped already. The spec's § "A second run" states this
as the operation's behaviour, and the operation leaves repeating to its
callers: `sfm xform --fill-surface-gaps` runs one pass each time it is given
([`fill-surface-gaps-command.md`](../../cli/reconstruction/xform/fill-surface-gaps-command.md)).
