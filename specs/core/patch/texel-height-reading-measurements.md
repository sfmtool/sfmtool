# Texel Height Reading: Measurements

These measurements support [texel-height-reading.md](texel-height-reading.md),
the reading that finds, for each texel of a point's measured patch surface,
the height at which the photographs agree best. They bear on three choices:
the default search of `±1` half-extent (against `±0.3`), what the reading
costs, and whether its offsets are good enough to give a texel a height of
its own.

All runs used the four checked-in ground truths, copied out of `test-data`
first: `seoul_bull_sculpture_ground_truth_v02`, `kerry_park_ground_truth_v02`,
`dino_dog_toy_ground_truth_v01` and `seattle_backyard_ground_truth_v01`. Each
copy was given measured surfaces with
`sfm xform IN OUT --add-patch-bitmaps --to-patch-surfaces --refine-normals method=masked_plane`,
which leaves every finite point measured at `R = 24`. The machine has 32
hardware threads; times are wall time of one `read_texel_heights` call over
every measured point, with the photographs already read.

## Cost

The question is what the default search costs, next to the conversion that
measures the surfaces and next to a search of `±0.3`.

| Dataset | Points | Views per point | `±1` (41 offsets) | `±0.3` (13 offsets) | Masked-plane conversion |
|---------|--------|-----------------|-------------------|---------------------|-------------------------|
| seoul_bull v02 | 245 | 4.6 | 0.43 s (1.7 ms a point) | 0.15 s | 5.2 s |
| kerry_park v02 | 354 | 9.1 | 1.06 s (3.0 ms) | 0.36 s | 11.0 s |
| dino_dog_toy v01 | 1,239 | 18.9 | 10.7 s (8.6 ms) | 3.95 s | 95.6 s |
| seattle_backyard v01 | 278 | 8.5 | 0.89 s (3.2 ms) | 0.34 s | 11.3 s |

The cost follows the number of offsets times the number of views: `±1`
costs about 2.8 times `±0.3`, and about a tenth of the conversion that
measures the surfaces. So the wider search is affordable as a default.

## Offsets at the stored heights

The question is whether, on texels the masked-plane surface includes, the
best offset sits near the stored height, as it should where the stored
surface is right. Shares are of included texels the reading read, at `±1`.

| Dataset | Median `\|δ\|` | `\|δ\| < 0.05` | `\|δ\| < 0.1` | At the end of the search |
|---------|----------------|----------------|---------------|---------------------------|
| seoul_bull v02 | 0.166 | 25% | 39% | 3.9% |
| kerry_park v02 | 0.097 | 39% | 51% | 3.9% |
| dino_dog_toy v01 | 0.018 | 76% | 87% | 0.5% |
| seattle_backyard v01 | 0.221 | 19% | 31% | 4.0% |

How far the offsets wander depends on the views' parallax. Taking each
point's views' line-of-sight slopes across the patch, `tan θ` along the
patch's axes, the largest difference between two views (call it the spread)
is how far a unit of height moves two views apart, in half-extents. The share
of included texels within `0.05` of the stored height, by the point's
spread:

| Dataset | spread < 0.5 | 0.5 to 1 | ≥ 1 |
|---------|--------------|----------|-----|
| seoul_bull v02 | 8% (105 points) | 31% (32) | 38% (108) |
| kerry_park v02 | 13% (60) | 21% (55) | 48% (239) |
| dino_dog_toy v01 | 26% (60) | 55% (142) | 82% (1,037) |
| seattle_backyard v01 | 12% (187) | 25% (33) | 38% (58) |

Where the views have parallax and the photographs resolve the patch (dino's
2040 × 1536 photographs), the offsets sit at the stored heights. Where the
parallax is small, both the stored heights and the reading are poorly held,
and the two disagree by tenths of a half-extent. Moving every included
texel of 120 points to its stored height plus its offset raises the median
NCC of the views against the reference over the included texels, from 0.930
to 0.958 on seoul_bull (85% of points rise) and from 0.905 to 0.934 on
seattle_backyard (67% rise). Some of that rise is the reading fitting one
offset per texel to the same photographs it is scored on, so it does not
show by itself that the offsets are right where the parallax is small.

The reported `σ` does not follow that disagreement: its median is 0.007 to
0.022 half-extents, at most three times larger at small spread than at large,
while the disagreement with the stored heights is five to eight times larger,
because the residual is small wherever the views barely differ. It is a weight to
compare texels within a point by, as the spec says, not a calibrated error.

## Heights for texels a membership rule brings back

The question is whether the best offset gives a texel that a membership rule
brings back into a surface a better height than a fill from its neighbours,
and whether the wider search helps. The points are the 51 points, on
hand-corrected copies of the same four ground truths, where a candidate
membership rule regains texels. For each, the regained texels take either the
neighbour fill, or the fill plus the best offset found around the fill; every
other texel keeps its stored height; and the score is the median, over the
views other than the reference, of each view's NCC against the reference
over the rule's texels.

| Heights on regained texels | Median ΔNCC against the stored surface | 10th percentile |
|----------------------------|-----------------------------------------|-----------------|
| Neighbour fill | −0.0011 | −0.0363 |
| Fill + offset from 13 separate renders at `±0.3` (an earlier prototype) | +0.0002 | −0.0065 |
| Fill + this reading's offset at `±0.3`, on the prototype's texels | +0.0003 | −0.0076 |
| Fill + this reading's offset at `±0.3`, every regained texel | +0.0006 | −0.0076 |
| Fill + this reading's offset at `±1`, every regained texel | +0.0012 | −0.0048 |

The reading reproduces the prototype: on the median point 87% of the texels
both offsets cover lie within 0.05 of each other. The `±1` search does better
than `±0.3` on 19 points and worse on 7. Some cases (stored / fill / `±0.3`
prototype / `±1` reading):

| Point | Stored | Fill | Prototype | `±1` reading |
|-------|--------|------|-----------|--------------|
| dino 3, a tablecloth edge | 0.901 | 0.810 | 0.908 | 0.915 |
| kerry 54, ground and a sign | 0.894 | 0.845 | 0.895 | 0.892 |
| kerry 127, a house corner | 0.938 | 0.902 | 0.911 | 0.933 |
| bull 69 | 0.771 | 0.756 | 0.850 | 0.964 |
| bull 217 | 0.777 | 0.789 | 0.913 | 0.935 |
| kerry 101, mixed ground | 0.760 | 0.853 | 0.857 | 0.827 |
| kerry 362, terrain | 0.868 | 0.882 | 0.885 | 0.851 |

The house corner, whose faces need heights past `±0.3`, recovers with `±1`,
which is the case the wider default is for. Kerry 101 and 362 lose to the
narrower search: a wider search also offers more offsets at which a weakly
textured texel matches by chance, which is what the curvature and the
residual are reported for.
