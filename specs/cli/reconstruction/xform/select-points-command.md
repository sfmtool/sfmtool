# `sfm xform --select-points`

`sfm xform --select-points COUNT` keeps at most COUNT of a reconstruction's
points, with their observations, and drops the rest, so that a large solve can
be cut down to a file small enough to commit or share. It takes the points in a
seeded random order by default, in which no point is favoured for its error or
its track. It can also cap each image's observations, and it tops up an image
left with fewer than 20 by default. Those top-up points lean toward long
tracks, so when they are a large share of the subset its track lengths and
reprojection errors move away from the whole's; with `min_per_image=0` there is
no top-up and a random subset keeps the whole's distribution, so a cut-down
solve shows its errors as they are. It keeps every image and moves nothing.
The selection is the core operation in
[core/reconstruction/point-subset.md](../../../core/reconstruction/point-subset.md).

## Command syntax

```
sfm xform <input.sfmr> [<output.sfmr>] --select-points COUNT[,per_image=N][,min_per_image=M][,order=random|spread][,seed=S] [...]
```

- `COUNT`: the most points the selection takes in its main pass. Required.
- `per_image=N`: the most observations kept in one image. No cap by default.
- `min_per_image=M`: the fewest observations an image is left with where it
  has that many; an image under it after the main pass takes further points it
  observes, even past `COUNT`. Default 20, or `per_image` where that is
  lower; `0` turns the top-up off. The top-up takes the points an image
  observes, so a point seen in many images is a candidate of many images and
  is taken more often than its place in the order would give it: the top-up favours long tracks, and with them errors
  that may be higher or lower than the whole's, depending on the scene. When
  it takes 5% or more of the kept points the step warns. Pass
  `min_per_image=0` when the subset's distribution matters more than each
  image's coverage.
- `order=random|spread`: the order points are taken in. `random` (the default)
  is a random order, in which every point is equally likely at every place, so
  the points the main pass takes keep the distribution of every per-point
  quantity in expectation. `spread` takes one point from each part of the
  space the points occupy before a second from any part, coarse to fine,
  which keeps sparse regions in a small subset but gives them a larger share
  than they hold.
- `seed=S`: the seed of either order. Default 0. The same input, options and
  seed give the same subset on every run and platform.

`COUNT` and `per_image` are at least 1 and `min_per_image` and `seed` at least
0; any other value is a usage error before the reconstruction is loaded:

```
Error: --select-points COUNT must be >= 1, got -5
```

A point is kept only with at least two of its observations; a point that
cannot keep two within the per-image cap is passed over. Points at infinity are
selected like finite ones, and the step prints how many of each were kept.

The step is `SelectPointsFilter` in
[_select_points.py](../../../../src/sfmtool/xform/_select_points.py),
registered in `_TRANSFORM_OPTIONS` in
[_arg_parser.py](../../../../src/sfmtool/xform/_arg_parser.py), whose
`_parse_select_points` reads `COUNT` and the `key=value` pairs, and declared as
the `--select-points` Click option in
[xform.py](../../../../src/sfmtool/_commands/xform.py). It calls
`SfmrReconstruction.select_point_subset` and then
`SfmrReconstruction.filter_observations_by_mask` with the masks it returns
([sfmtool-py reconstruction/point_subset.rs](../../../../crates/sfmtool-py/src/reconstruction/point_subset.rs)),
and prints the counts; it chooses nothing itself.

A `COUNT` or value that is not an integer or is below its least value, a key
other than the four above and an order other than `random` and `spread` are
usage errors before the reconstruction is loaded. The binding's third order, a
caller's rank, needs one number per point, which a command line cannot give.
Without `min_per_image` the floor is 20 or `per_image`, whichever is lower, so
`--select-points 5000,per_image=10` tops images up to 10 where they have that
many. A `min_per_image` given above `per_image` fails when the step runs, with the binding's message:

```
Error: the minimum of 30 observations per image is above the cap of 10
```

```bash
# A 5000-point copy of a solve, in a random order
sfm xform solve.sfmr solve-small.sfmr --select-points 5000

# At most 300 observations in any image, spread over the scene
sfm xform solve.sfmr solve-small.sfmr --select-points 5000,per_image=300,order=spread

# Drop the heavy columns too, for a file that travels
sfm xform solve.sfmr solve-small.sfmr --select-points 5000 --minimal
```

## Output

The step prints what it kept. On a copy of the `dino_dog_toy` ground truth
with perturbed poses (85 images, 1243 points) and `--select-points
300,per_image=60`:

```
  [1/1] Select 300 points in random order (seed 0), at most 60 observations per image
  Kept 321 of 1243 eligible points (21 for image coverage, 0 of 1 at infinity) and 4500 of 23432 observations
```

While taking the selection out runs longer than 5 s, the step then prints, after
the lines on this page, every 5 s how many images it has read or points it has
scored again, as `    12/85 images (14%)`.

The first line names `min_per_image` too when it is given, as `, at least M
per image` after the cap, or after the seed where there is no cap.

When the top-up takes 5% or more of the kept points, the step warns. On the
`dino_dog_toy` ground truth with `--select-points 124`, where the top-up takes
39% of the kept points:

```
  [1/1] Select 124 points in random order (seed 0)
  Kept 202 of 1243 eligible points (78 for image coverage, 0 of 0 at infinity) and 4366 of 23432 observations
  Warning: 78 of the 202 kept points (39%) were taken to give images their minimum observations. Those points lean toward long tracks, which can shift the subset's track lengths and reprojection errors away from the whole's; pass min_per_image=0 where the distribution matters.
```

When images have fewer observations of eligible points than `min_per_image`
to give, the step names them, up to five. On a copy of the `seoul_bull_sculpture`
ground truth with perturbed poses (17 images, 275 points) and
`--select-points 50,min_per_image=70`:

```
  9 images have fewer observations than the per-image minimum to give: seoul_bull_sculpture_08.jpg, seoul_bull_sculpture_09.jpg, seoul_bull_sculpture_10.jpg, seoul_bull_sculpture_11.jpg, seoul_bull_sculpture_12.jpg and 4 more
```

The 5% share comes from the measurement in
[point-subset.md § How a selection runs](../../../core/reconstruction/point-subset.md#how-a-selection-runs),
over 40 seeds of random subsets of the `test-data` ground truths. The kept
points' mean place in the sorted errors, 0.50 for no bias, was 0.53 to 0.55
(0.49 on `seattle_backyard`) at a top-up share of about a third, 0.496 to
0.512 at a share of 6 to 8 percent, and 0.500 at 2 percent.

## Relation to `--include-by-distribution`

[`--include-by-distribution`](select-by-distribution-command.md) chooses
**images**: it keeps COUNT cameras spread over the point cloud and drops every
observation in the others. `--select-points` chooses **points**: it keeps every
image and drops points and observations. The two compose: images first, then
points, cuts a capture down on both axes.

```bash
sfm xform big.sfmr sample.sfmr \
  --include-by-distribution 16 --remove-short-tracks 1 \
  --select-points 3000,per_image=400
```

## What the output holds

The kept points keep every column: position, colour, normal, patch frame,
bitmap and surface. The kept observations keep theirs. A point that lost an
observation has its RMS reprojection error scored again over the observations
it keeps, and the depth statistics are computed again; no point, camera or
pose moves. See
[point-subset.md § What the filtered value holds](../../../core/reconstruction/point-subset.md#what-the-filtered-value-holds).

## Testing

[tests/xform/test_select_points.py](../../../../tests/xform/test_select_points.py)
checks that every key reaches the step and the defaults hold, that each bad
value, a value below its least value included, is a usage error, that the
command writes the subset the binding describes with the caps and the floor
held and names both in its first line, that `per_image=10` alone runs and
tops images up to the cap, that a floor above the cap fails with the binding's
message and writes nothing, and that a large top-up share warns and no floor does not.
