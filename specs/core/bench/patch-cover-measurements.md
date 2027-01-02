# Patch cover: measurements

The measurements behind [`patch-cover.md`](patch-cover.md), the operation that
builds a reconstruction of few, large patches that cover the photographs. They
say how much of the photographs a cover reaches with how many patches, whether
the patches lie where other evidence puts the surface, what the move at the end
changes, and what a run costs.

Each run is `build_patch_cover` at its defaults (2027-01-01, on a machine with 32
logical processors). Three inputs are the solve files under `test-data`, which
are an unrefined solve each: normals set to the mean viewing direction, tracks of
two views and points off the surface among them. The fourth is a converged solve
of the photographs of `dino_dog_toy`, with refined normals and expanded tracks,
which is not checked in.

The figures come from three sets of runs. The patches, covers, observations,
starts, step runs and shares on the surface are those of the operation as it
stands, run again after its last change, which left every patch of the four
covers as it was. The times of the first table are of the runs before that
change, with less other work on the machine; the last runs took 23, 40, 132 and
138 s beside other work. The sections "Where the time goes" and "The batch size"
are of the earlier runs too and were not run again.

## Patches, cover and time

| Input | Points | Their cover | Cover patches | Cover share | Observations | Starts measured | Step runs | Time, s |
|---|---|---|---|---|---|---|---|---|
| `seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr` | 623 | 25% | 62 | 22.4% | 273 | 249 | 472 | 25 |
| `seattle_backyard_colmap_g_solve_subset_v01.sfmr` | 966 | 34% | 68 | 40.3% | 549 | 175 | 525 | 36 |
| `dino_dog_toy_colmap_i_solve_subset_v01.sfmr` | 6,626 | 26% | 260 | 39.1% | 6,732 | 444 | 1,656 | 113 |
| the converged solve | 16,423 | 34% | 225 | 45.1% | 6,423 | 436 | 1,637 | 117 to 131 |

*Their cover* is the share of the photographs the input's own patches lie on, and
a *step run* is one size measured by the masked-plane normal step.

## Whether the patches lie on the surface

**The measure.** The tracks of the dataset's ground truth, or of a second solve
for the converged one, are triangulated through the input's own cameras, so that
they say where the surface is to these cameras. A patch is judged where five or
more of those points lie on its kept part and are seen by two of its
photographs. It is right when the median distance of those points from its
surface is at most 2.5% of its side, or at most twice how far they scatter about
the planes of their own neighbours.

| Input | Judged | Right | Right without the move at the end |
|---|---|---|---|
| seoul_bull | 29 | 90% | 58% (of 26) |
| seattle_backyard | 29 | 69% | 52% (of 29) |
| dino_dog_toy | 109 | 94% | 86% (of 106) |
| the converged solve | 175 | 97% | 86% (of 172) |

**Foliage counts against a patch here.** seattle_backyard is mostly plants. A
coarse patch over them gives their rough shape, and points on leaves in front of
and behind it are not within a fortieth of its side. So the figure for that
scene says more about the scene than about the patches, and no rule of the
operation is set by it.

## The move at the end

The last column above is the same run with `recentre` off. The move raises the
share on all four, and the cover changes by 1.4 points or less in either
direction. The runs differ in which starts they take after the first batches,
since what a patch covers decides the next starts.

A patch is often at a slightly wrong depth without it because its centre is
triangulated once, before the square has grown, from the few photographs placed
at the first size. Each photograph's match may then move its keypoint by a few
pixels, so the photographs agree on the patch at the wrong depth. On the
converged solve the median distance of the points from a patch's surface falls
from 0.38% of its side to 0.26%.

## Where the time goes

On the converged solve the starts took 1,061 s of their threads' time together,
in 137 s, with the processor at the speed it gives a process in the background:

| Part | Share |
|---|---|
| the masked-plane normal step | 80% |
| finding keypoints and scoring texels | 15% |
| reading the reference photograph's samples | 4% |

Choosing the starts, which is not parallel, took 6 s. A batch of 16 kept 7.7
starts going on average, because it waits for its slowest.

## The batch size

On the converged solve, with the processor at full speed:

| Batch | Starts measured | Time, s | Time a start, s | Cover share |
|---|---|---|---|---|
| 8 | 394 | 147 | 0.37 | 44.7% |
| 16 | 436 | 117 | 0.27 | 45.1% |
| 32 | 305 | 68 | 0.22 | 41.9% |

One start at a time, the same solve stopped at 40.5% after 274 starts.

The spread of the cover is the stop rule's and not the batches'. The curves of
cover against starts lie within two points of one another up to where each
run stops, and a run stops when 40 measured starts together add under 0.5%, which the
later part of every run comes near several times. A caller who wants the last
few percent sets `stop_share` to 0.

On a small file the order of the starts matters too, since a start that gives
nothing also settles the points near it: on seattle_backyard's solve, other batch
sizes and another way of ordering the starts gave covers of 35% to 45%.

16 is kept because past it little time a start is saved, and on a small file a
larger batch measures more starts whose place another in the batch takes: on
seattle_backyard's solve 189 at 32, and 175 at 16.
