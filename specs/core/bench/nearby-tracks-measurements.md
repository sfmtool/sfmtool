# Nearby Tracks Measurements

These are the measurements behind the operation that finds the nearby tracks:
for a pixel in one photograph, it finds the 3D points near it that other
photographs see, groups them into depth layers and builds a track for each one
to put on the bench, where an item is held and judged before it is committed.
The measurements justify four things in that operation's design. The
operation is `find_nearby_tracks`, and its design is in
[nearby-tracks.md](nearby-tracks.md). The four things that spec states are:
that the track-at-pixel harness can call the operation in core in place of its
own Python loop over the pieces' bindings, that a caller that only reads the
layers turns the building of tracks off, that the built tracks are compared
so a duplicate is kept off the bench, and how much of the progress bar each
stage is given.

The first three were taken with the track-at-pixel harness
([`scripts/track_at_pixel/harness.py`](../../../scripts/track_at_pixel/harness.py))
on two ground truths:

- **seoul_bull**: `seoul_bull_sculpture_ground_truth_v01.sfmr`, then named
  `seoul_bull_sculpture_ground_truth.sfmr`: 17 images, 280 points (14 at
  infinity), 1277 queries per pass.
- **Kerry Park**: the ground-truth candidate `tk113`, a file that was never
  checked in: 48 fisheye images from a two-lens rig, 370 points (12 at
  infinity), 3903 queries per pass. The checked-in
  `kerry_park_ground_truth_v01.sfmr`, added after these measurements as
  `kerry_park_ground_truth.sfmr` (PR #710), is another reconstruction of the
  same 48 images, with 391 points (9 at infinity) and 3767 queries; the 3767
  other specs cite is that file's.

The harness removes a ground-truth point and queries each pixel the point was
observed at. It runs each query in two passes: the **full** pass removes only
the point under test, and the **empty** pass removes every point, so a query
has the cameras, the photographs, the descriptors and the clusters and no
reconstructed point. The machine was not recorded.

## Parity with the harness

**Question.** Does `find_nearby_tracks` return what the harness's own loop
(`find_anchors` with `finder_impl="python"`) returns, so that the harness can
call core by default?

**Method.** Measured with the code of PR #641. The harness was run with
`finder_impl=rust` and `finder_impl=python` over both ground truths
(seoul_bull's 1277 queries and the Kerry Park candidate's 3903), full and
empty passes, with every source and with the default stopping rule, and the two runs' anchors,
layers and summaries were compared.

**Result.** The two return the same anchors with the same sources, sightings,
classes and support, the same layers with the same members, ranks, evidence,
scores, keys and confidences, and identical summaries. The one difference is in
the last bits of a candidate's distance along its pixel's ray, which the Python
loop computes with its own camera and core with its own, and so of the range
ends found from it: at most 3e-14 relative, too small to move a class, a layer
or a reading. The two take the same time within the run-to-run noise, since the
Python loop calls the same core pieces: with the default stopping rule, about
20 ms a query in seoul_bull's full pass and 80 in Kerry Park's.

**Decision.** The harness calls core by default (`finder_impl="rust"`), and
keeps its Python loop as the reference.

## Cost of finding and building

**Question.** What does building the bench tracks cost next to finding the
candidates, and so should a caller that does not put tracks on the bench be
able to skip it?

**Method.** Measured with the code of PR #641 on seoul_bull with the default
stopping rule: once with one thread a query, and once with sixteen threads for
one query, as the viewer runs it.

**Result.** With one thread a query, finding takes about 20 ms a query in the
full pass and 5 in the empty one, and building the tracks another 57 and 75.
With sixteen threads for one query, the building takes 3 to 9 ms.

**Decision.** Building costs more than finding, so it is an option
(`tracks.build`), and a caller that only reads the layers, like the harness's
scoring, turns it off. The builds are independent and run side by side.

## How often the built tracks repeat

**Question.** How often do two candidates of one query come out as the same
track, and so would putting every built track on the bench commit duplicate
points?

**Method.** Measured with the code of PR #642 by running the harness over both
ground truths with the tracks built, once with the default stopping rule and
once with every source run, and counting the queries with a duplicate.

**Result.** With the default stopping rule, 9% of seoul_bull's queries and 8% of
Kerry Park's have one, most of them a cluster repeating another cluster; with
every source run, 62% and 34%, most of them a cluster and a guided match on the
same features. Two guided matches repeat each other when the queried image has
two keypoints at one place, which SIFT gives a feature with two orientations.
The far-field sweep's own check dropped no reading in either ground truth.

**Decision.** Duplicates are common enough that the built tracks are compared
and a duplicate is left off the bench order, as
[nearby-tracks.md](nearby-tracks.md#how-the-pieces-combine) specifies under
**Duplicates**.

## How a query's time divides

**Question.** What share of the progress bar should each stage of a query have?

**Method.** Measured on 2026-12-23, on Windows with 32 hardware threads, with
the code of PR #1849, on the `_v01` ground truths of the four `test-data`
datasets, each copied to a workspace with a `.sift` file per image, a SIFT
index and a cluster-patches file. Six points drawn at random were held out of
each, one at a time, and the query was made at the first observation of each
with every source run (`stop` at `never`) through the Python binding, with the
photographs' pyramids in memory. The stage times are the report's, the fastest
of three runs, averaged over the six queries. Each run had a new
`NearbyTrackSources`, so guided matching built every image's keypoint rays, as
it does in every run of the viewer.

**Result.** The milliseconds of each stage, and each stage's share of its
dataset's total averaged over the four datasets:

| Stage | seoul_bull (17 images) | dino_dog_toy (85) | kerry_park (48) | seattle_backyard (26) | Mean share |
|-------|------|------|------|------|------|
| points | 0.1 | 0.7 | 0.7 | 0.3 | 0.3% |
| clusters | 0.0 | 0.1 | 0.2 | 0.4 | 0.1% |
| guided | 4.9 | 337 | 43.6 | 112 | 40.3% |
| constellation | 11.0 | 34.9 | 27.0 | 16.9 | 16.0% |
| far-field sweep | 0.8 | 26.8 | 22.4 | 14.1 | 7.4% |
| depth layers | 9.4 | 101 | 37.1 | 11.9 | 19.1% |
| bench tracks | 9.4 | 49.6 | 15.0 | 42.4 | 16.8% |

The sweep ran in 18 of the 24 queries and counts as 0 ms in the others. Most of
guided matching's time is the building of the rays: with one set of rays kept
across the runs it takes 2.5, 4.4, 5.9 and 3.4 ms. Without `.sift` files, index or
clusters, only the points, the sweep and the layers have work, and the layers
take from about as long as the sweep (seattle_backyard) to seven times as long
(seoul_bull).

**Decision.** The weights are the mean shares, rounded, with the points and the
clusters at 0.5 each: 40, 16, 7, 19 and 17 for the others. The datasets differ
from one another by more than the rounding, so on any one of them the bar moves
unevenly, as it is allowed to
([operation-progress.md](../../gui/operation-progress.md#what-the-weights-are-and-are-not)).
Guided matching keeps the weight it has with no rays cached, because the viewer,
which draws the bar, never has them cached.
