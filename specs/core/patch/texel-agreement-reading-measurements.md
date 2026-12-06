# Texel Agreement Reading: Measurements

These measurements support
[texel-agreement-reading.md](texel-agreement-reading.md), the reading of how
well the photographs agree at each texel of a measured patch surface. They
bear on two things: what the reading costs, and whether the best offsets of
its offset search could be used as heights. They could not, which is why the
search is a diagnostic.

## The data

The four checked-in ground truths, copied out of `test-data` first:
`seoul_bull_sculpture_ground_truth_v02` (bull), `kerry_park_ground_truth_v02`
(kerry), `dino_dog_toy_ground_truth_v01` (dino) and
`seattle_backyard_ground_truth_v01` (seattle). Each copy was given measured
surfaces with
`sfm xform IN OUT --add-patch-bitmaps --to-patch-surfaces --refine-normals method=masked_plane`,
which leaves almost every finite point measured at `R = 24`. The machine has
32 hardware threads.

Two further sets of copies were made from those, through the Python bindings
`sfmtool._sfmtool.bench.refit_points` (Track View's *Fit* and *Commit* of
every point: each observation's keypoint aligned to the render through the
surface, and the point re-triangulated) and
`sfmtool._sfmtool.bench.refine_normals(method="masked_plane")`:

- **fit**: one `refit_points` pass, so the keypoints are fitted to the
  surface the reading reads;
- **alternated**: `refit_points` then `refine_normals`, repeated three times.
  The keypoints' median move per round was 0.03–0.06 px in the first round
  and 0.009–0.021 px in the third.

## Cost

Measured at commit 287b46d7 (dino at ce26ddae, whose reading is the same), wall time of one
`read_reconstruction_texel_agreement` over every measured point, with the
photographs already read.

| Dataset | Points | Views per point | No search | Search ±1 (41 offsets) |
|---|---|---|---|---|
| bull | 245 | 4.6 | 0.02 s (0.10 ms a point) | 0.45 s |
| kerry | 354 | 9.1 | 0.05 s (0.13 ms a point) | 1.19 s |
| dino | 1,239 | 18.9 | 0.32–0.42 s (0.26–0.34 ms a point) | 10.3–11.6 s |
| seattle | 278 | 8.5 | 0.03 s (0.11 ms a point) | 1.01 s |

The reading without a search costs under half a millisecond a point.
The dino figures were taken again on an idle machine, five runs without a
search and two with one, after earlier runs on a loaded machine had taken
29–36 s. An interleaved comparison of the same search at commits 69c65b6d and
ce26ddae on an idle machine took 12.0–12.6 s for both, so the reframe did
not change the search's cost.

The reading without a search renders each view once. A search renders each
view once per offset, 41 times at its defaults.

## Do the search's best offsets make a better surface?

The stored heights are not ground truth, so closeness of the best offsets to
the stored heights says only how far apart two estimates are. Two checks that
trust neither were used instead. Both compare the stored heights with the
stored heights plus each texel's best offset (with excluded texels left out).
These were measured at commit 69c65b6d, whose reading's `base_residuals` is
this reading's residual and whose `offsets` are this search's grid offsets
refined by a parabola. The variants were switched on in that build for the
run and are not in the code.

- **Overlap.** For every pair of measured points whose patch centres are
  closer than 0.7 times the sum of their half-extent spans and whose normals
  are within 60° of each other, the included texels of the first patch's
  surface are carried into the second patch's frame. Where at least 20 of
  them land on the second patch's included texels, the median distance
  between the two surfaces along the second normal (in half-extents, the two
  patches' half-extents averaged geometrically) and the angle between planes
  fitted to the two sets of points are read. A correct height change brings
  overlapping surfaces together.
- **Held-out view.** For each measured point with at least four
  observations, and for each of its first four observations in turn, that
  observation's visibility bits are cleared and the search run without it.
  Its offsets are applied to the stored heights (not at the four centre
  texels, and only where the result stays within the codes' `±1`), and the
  held-out observation's own residual part (`view_residuals`) is read at the
  stored heights and at the new ones, with every view back, as the median
  over the texels where both are read. A correct height change makes the
  view that did not choose it agree better. The same with the offsets
  subtracted is the control for their direction.

In the table, the distance and angle are medians over the overlapping pairs.
"Pairs closer" is the share of pairs whose distance falls with the offsets.
"Held-out better" is the share of cases whose held-out residual falls with
the offsets; a case the offsets leave unchanged counts as not better. "+
beats −" is the share of cases where adding the offsets does better than
subtracting them.

| Variant | Dataset | Stored: distance, angle | Stored + offset | Pairs closer | Held-out better | + beats − |
|---|---|---|---|---|---|---|
| base | bull | 0.063, 6.6° | 0.204, 24.5° | 15% | 44% | 76% |
| base | kerry | 0.016, 1.4° | 0.060, 21.3° | 7% | 37% | 77% |
| base | dino | 0.012, 1.5° | 0.028, 9.0° | 13% | 39% | 74% |
| base | seattle | 0.056, 5.8° | 0.186, 14.9° | 11% | 50% | 87% |
| winpx8 | bull | 0.063, 6.6° | 0.103, 24.3° | 33% | 52% | 74% |
| winpx8 | kerry | 0.016, 1.4° | 0.020, 4.4° | 38% | 50% | 73% |
| winpx8 | dino | 0.012, 1.5° | 0.018, 3.7° | 28% | 42% | 65% |
| winpx8 | seattle | 0.056, 5.8° | 0.117, 22.4° | 24% | 51% | 80% |
| winpx16 | bull | 0.063, 6.6° | 0.075, 11.3° | 40% | 56% | 70% |
| winpx16 | kerry | 0.016, 1.4° | 0.018, 1.9° | 46% | 55% | 71% |
| winpx16 | dino | 0.012, 1.5° | 0.014, 2.2° | 41% | 48% | 62% |
| winpx16 | seattle | 0.056, 5.8° | 0.084, 17.7° | 32% | 61% | 79% |
| noanchor | bull | 0.063, 6.6° | 0.198, 23.0° | 18% | 44% | 76% |
| noanchor | kerry | 0.016, 1.4° | 0.063, 21.3° | 9% | 36% | 75% |
| noanchor | dino | 0.012, 1.5° | 0.028, 9.1° | 15% | 41% | 75% |
| noanchor | seattle | 0.056, 5.8° | 0.177, 16.6° | 11% | 50% | 87% |
| noanchor_winpx8 | bull | 0.063, 6.6° | 0.091, 20.9° | 34% | 53% | 76% |
| noanchor_winpx8 | kerry | 0.016, 1.4° | 0.020, 5.0° | 37% | 50% | 69% |
| noanchor_winpx8 | dino | 0.012, 1.5° | 0.018, 3.8° | 31% | 44% | 67% |
| noanchor_winpx8 | seattle | 0.056, 5.8° | 0.121, 23.1° | 25% | 50% | 82% |
| gate2 base | bull | 0.063, 6.6° | 0.122, 18.7° | 15% | 48% | 70% |
| gate2 base | kerry | 0.016, 1.4° | 0.024, 12.0° | 4% | 41% | 69% |
| gate2 base | dino | 0.012, 1.5° | 0.013, 2.3° | 4% | 25% | 37% |
| gate2 base | seattle | 0.056, 5.8° | 0.110, 19.4° | 12% | 46% | 78% |
| gate2 winpx16 | bull | 0.063, 6.6° | 0.063, 8.4° | 6% | 16% | 16% |
| gate2 winpx16 | kerry | 0.016, 1.4° | 0.016, 1.5° | 1% | 10% | 13% |
| gate2 winpx16 | dino | 0.012, 1.5° | 0.012, 1.6° | 0% | 3% | 4% |
| gate2 winpx16 | seattle | 0.056, 5.8° | 0.068, 8.6° | 1% | 9% | 9% |
| base fit1 | bull | 0.058, 6.7° | 0.188, 24.6° | 16% | 43% | 77% |
| base fit1 | kerry | 0.014, 1.4° | 0.058, 19.9° | 6% | 35% | 75% |
| base fit1 | dino | 0.011, 1.5° | 0.028, 9.3° | 9% | 39% | 73% |
| base fit1 | seattle | 0.047, 5.4° | 0.187, 15.9° | 12% | 48% | 88% |
| base alt1 | bull | 0.052, 7.6° | 0.174, 28.5° | 18% | 45% | 76% |
| base alt1 | kerry | 0.014, 1.5° | 0.062, 20.2° | 7% | 34% | 74% |
| base alt1 | dino | 0.011, 1.5° | 0.028, 9.4° | 9% | 39% | 73% |
| base alt1 | seattle | 0.049, 5.7° | 0.172, 16.1° | 10% | 50% | 87% |
| base alt3 | bull | 0.055, 7.7° | 0.191, 24.7° | 16% | 43% | 76% |
| base alt3 | kerry | 0.014, 1.4° | 0.055, 20.6° | 7% | 37% | 77% |
| base alt3 | dino | 0.011, 1.5° | 0.028, 9.2° | 9% | 39% | 73% |
| base alt3 | seattle | 0.047, 5.7° | 0.184, 16.2° | 10% | 50% | 88% |
| winpx16 alt3 | bull | 0.055, 7.7° | 0.073, 12.8° | 43% | 51% | 68% |
| winpx16 alt3 | kerry | 0.014, 1.4° | 0.016, 1.9° | 43% | 55% | 72% |
| winpx16 alt3 | dino | 0.011, 1.5° | 0.014, 2.3° | 38% | 47% | 62% |
| winpx16 alt3 | seattle | 0.047, 5.7° | 0.088, 15.6° | 31% | 57% | 76% |
| base alt2 | bull | 0.058, 7.3° | 0.188, 27.1° | 16% | 43% | 76% |
| base alt2 | kerry | 0.015, 1.5° | 0.058, 22.0° | 6% | 35% | 74% |
| base alt2 | dino | 0.011, 1.5° | 0.028, 9.1° | 8% | 39% | 73% |
| base alt2 | seattle | 0.049, 5.1° | 0.182, 16.4° | 11% | 49% | 88% |

The variants:

- **base**: the reading as it is, `3 × 3` window, each view re-anchored on
  its keypoint, search `±1` in steps of `0.05`.
- **winpx8** and **winpx16**: the window widened, per point, until it spans
  at least 8 or 16 photograph pixels in the median view, measured by the
  flat patch frame's Jacobian at the centre.
- **noanchor**: every view rendered through the patch itself rather than
  re-anchored on its keypoint, alone and with winpx8.
- **gate2**: an offset applied only where it at least halves the residual
  at the stored height, on base and on winpx16.
- **fit**, **alternated** (after one, two and three rounds): base and winpx16
  on the refit and alternated copies, whose stored heights are their own.

What they decided:

- **No variant makes the stored heights plus the offsets beat the stored
  heights on overlap.** On base, 7–15% of pairs come closer and the median
  plane angle grows two- to fifteenfold. Wider windows bring the offsets
  closer to the stored heights (winpx16: 32–46% of pairs closer) without
  passing them, and gating leaves most texels at the stored heights.
- **The held-out view agrees better at the offsets in at most 61% of cases**
  (seattle, winpx16), and in 37–50% on base, while adding the offsets beats
  subtracting them in 74–87% on base. The search sees which way the views
  pull, but the size of its offsets is mostly noise.
- **Keypoint anchoring is not the cause.** Reading without it changes no
  figure by more than a few points.
- **Fitting the keypoints to the surface first does not change this,** and
  neither do three rounds of Fit alternated with the masked-plane normal: the
  keypoints move by hundredths of a pixel, and both checks stay where they
  were on base.
- **The alternation itself brings overlapping stored surfaces a little
  closer.** The median distance falls from 0.063 to 0.052–0.058 half-extents
  on bull, 0.056 to 0.047–0.049 on seattle, 0.016 to 0.014–0.015 on kerry and 0.012
  to 0.011 on dino, most of it in the first Fit. The plane angle moves by under 1° except on
  bull, where it grows from 6.6° to 7.3–7.7° once the masked-plane normal
  has run again.

So the reading's product is the agreement at the heights given, and the
search's offsets are reported as a diagnostic only. The offsets' NCC against
the reference view rises when they are applied (on bull, from a median of
0.930 to 0.958 over 120 points, at commit 69c65b6d), but that is measured on the photographs the
offsets were fitted to, so it is in-sample and shows nothing by itself.
