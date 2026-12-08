# `sfm xform --prune-covered-observations`

`sfm xform --prune-covered-observations` retires every observation that a
finer observation of another point covers in the same image, and drops the
points left with fewer than two observations. A reconstruction solved from
features at many scales holds, in one patch of one photograph, a wide feature
and a narrow one describing the same surface; the wide one averages over the
detail under it, and where that detail lies at more than one depth its point's
depth is a blend of them. The step keeps the finer evidence and lets the
coarse go. It moves no point, camera or lens and adds nothing: a surviving
point keeps its position, patch frame, bitmap and colour, and only its track is
shorter. It is the same operation as the viewer's
[Prune Covered Observations](../../../gui/edits/prune-covered-observations.md)
edit and the MCP tool `prune_covered_observations`, with the same defaults.
The operation and its rule are in
[core/reconstruction/prune-covered-observations.md](../../../core/reconstruction/prune-covered-observations.md).

## Command syntax

```
sfm xform <input.sfmr> [<output.sfmr>] --prune-covered-observations[=KEY=VALUE,...] [...]
```

The value is optional; with none the step takes every default.

| Key | Default | Meaning |
|---|---|---|
| `footprint_fraction` | `1.0` | The share of an observation's projected patch radius within which another observation counts as covered by it. Finite and above 0. The default, the whole projected patch, retires a coarse patch whenever a finer feature lies anywhere inside it. |
| `ratio` | `2.0` | How many times finer the covering observation's projected radius must be. |
| `min_fine_radius_px` | `1.0` | A covering observation whose projected radius is below this, in pixels, covers nothing: a patch that projects to a fraction of a pixel is a collapsed measurement. |
| `min_observations` | `2` | The fewest observations a point keeps and stays; a point left with fewer is dropped with its observations. At least 1. |

The projected radius is read off the point's patch frame, so the step needs
patch frames. Run it on an `embedded_patches` reconstruction, or after
`--to-embedded-patches` in the same chain; a `sift_files` reconstruction
without them is refused with the operation's own sentence. The
`footprint_fraction` default of 1 asks containment over the whole projected
patch, because a coarse patch averages over every finer structure inside it.
A smaller value retires less: on a file embedded at the default size of 15,
`footprint_fraction=0.333` asks only within the support a keypoint is stated
at
([why the fraction defaults to one](../../../core/reconstruction/prune-covered-observations.md#why-the-fraction-defaults-to-one)).

A key other than the four, a malformed token, a repeated key, a value that does
not parse and a negative `min_observations` are usage errors before the
reconstruction is loaded. A value the operation refuses, a `footprint_fraction`
that is not finite and above 0 or a `min_observations` of 0, fails when the
step runs, with the operation's message, and writes nothing:

```
Error: the footprint fraction must be finite and above zero, and 0 is not
Error: the minimum observations a point keeps must be at least 1, and 0 would keep points with no observation
```

A point the reconstruction ranges or holds keeps every observation, and still
covers other points' observations.

The step is `PruneCoveredObservationsTransform` in
[_prune_covered_observations.py](../../../../src/sfmtool/xform/_prune_covered_observations.py),
registered in `_TRANSFORM_OPTIONS` in
[_arg_parser.py](../../../../src/sfmtool/xform/_arg_parser.py), whose
`parse_prune_covered_params` reads the keys, and declared as the
`--prune-covered-observations` Click option in
[xform.py](../../../../src/sfmtool/_commands/xform.py). It calls
`EditedReconstruction.prune_covered_observations` and takes the plain
reconstruction of the version it returns; it decides nothing itself.

```bash
# Prune with the defaults
sfm xform in.sfmr out.sfmr --prune-covered-observations

# Convert a solve first, and ask only within each keypoint's support (patch size 15)
sfm xform solve.sfmr out.sfmr --to-embedded-patches \
  --prune-covered-observations footprint_fraction=0.333
```

## Output

The step prints what it retired. On the `seoul_bull_sculpture` ground truth,
with `footprint_fraction=2,ratio=1.5`:

```
  [1/1] Prune covered observations (footprint_fraction=2.0, ratio=1.5)
  Retired 219 of 1277 observations and dropped 32 of 280 points
```

The line adds, in parentheses, how many observations of ranged or held points
were spared and how many observations had no usable footprint, when either is
non-zero. A prune that retires nothing writes the reconstruction unchanged.

## Testing

[tests/xform/test_prune_covered_observations.py](../../../../tests/xform/test_prune_covered_observations.py)
checks that every key reaches the step and that a bare option takes the
defaults, that each bad value is a usage error, that the command writes the
reconstruction the binding gives for the same options, that a refused
`footprint_fraction` and a `min_observations` of 0 each fail with the
operation's message and write nothing, and that a
reconstruction without patch frames is refused.
