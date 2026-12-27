# `sfm xform --fill-surface-gaps`

`sfm xform --fill-surface-gaps` makes a reconstruction's patches denser. A
reconstruction whose points carry patches, small oriented squares of surface
each measured from the photographs that see it, often has neighbouring
patches that look like parts of one surface with a strip between them that no
patch describes. The step finds those pairs, places a new patch between each
pair, measures it from the workspace's photographs, and adds the ones that
pass as new points after the reconstruction's own. It then prints how many it
added and how many of them agree with both of the patches they went between.
It moves and removes nothing: every point, observation, camera and pose of
the input is in the output as it was. The operation, its rule and its report
are `bench::fill_surface_gaps`, in
[core/bench/fill-surface-gaps.md](../../../core/bench/fill-surface-gaps.md),
whose words this spec uses: the new patch is a **fill-in**, the pair it goes
between is its **site**, and the two patches of the pair are its
**neighbours**.

## Command syntax

```
sfm xform <input.sfmr> [<output.sfmr>] --fill-surface-gaps[=KEY=VALUE,...] [...]
```

The value is optional; with none the step takes every default and writes no
report.

| Key | Default | Meaning |
|---|---|---|
| `keypoint_sigma_px` | `0.1` | Standard deviation of a keypoint's localization, per axis, in source-image pixels. The noise bar that decides whether two surfaces meet is stated in it. |
| `noise_bar_sigmas` | `3` | Standard deviations at which two readings disagree: the bar for a depth edge and for a crease, and the bar of the summary's agreement count. |
| `max_size_ratio` | `1.5` | Largest ratio of the two neighbours' half-extents. |
| `min_separation` | `1.5` | Smallest distance between the neighbours' centres across the pair's normal, in their mean half-extents; a closer pair overlaps enough to be compared directly. |
| `max_separation` | `3` | Largest distance between the neighbours' centres, in their mean half-extents. |
| `min_shared_share` | `0.5` | Share of the images of the neighbour with fewer of them that must observe both. |
| `max_slope_difference` | `0.39` | Largest bend between the two surfaces that is not a crease. |
| `min_views` | `3` | Observations a fill-in needs to be written, or its site's shared images where those are fewer. |
| `min_included_share` | `0.5` | Share of its texels a fill-in's measured surface must include. |
| `settled_half_extents` | `0.05` | How far one fit may move a fill-in's centre for it to count as settled, in half-extents. |
| `max_fits` | `8` | Most fits of a fill-in after its normal is measured. |
| `colour_reading` | `off` | A boolean (`on`, `off`, `true`, `false`, `yes`, `no`, `1` or `0`). The masked-plane normal's colour reading, as `--refine-normals` takes it: on, a fill-in whose every view is of an image the colour model calibrates is read by colour, and a view the colour test flags over the limit is left out of its fit ([masked-plane-normal.md § The colour reading](../../../core/bench/masked-plane-normal.md#the-colour-reading)). |
| `report` | none | A path. The step writes the run's report there as JSON (§ "The report file"). |

The twelve keys other than `report` are the keywords of
`sfmtool.bench.fill_surface_gaps`, which owns their defaults, their meaning
and their ranges
([fill-surface-gaps.md](../../../core/bench/fill-surface-gaps.md)
§ "Parameters"). The steps that measure a fill-in run at their own defaults,
and none of their settings is exposed here but `colour_reading`.

A key other than the thirteen, a malformed token, a repeated key, a value that
does not parse, a negative `min_views` or `max_fits` and a `report` with no
path are usage errors before the reconstruction is loaded. A value the
operation refuses fails when the step runs, with the operation's sentence
after `--fill-surface-gaps:`, and the command writes nothing:

```
Error: --fill-surface-gaps: max_separation is 1, and it must be min_separation or more
```

A `min_views` or `max_fits` too large for the binding's integer fails at the
same point, with the conversion's message after the same prefix.

A `report` path is the text up to the next comma, so a path that contains a
comma cannot be given.

The step is `FillSurfaceGapsTransform` in
[_fill_surface_gaps.py](../../../../src/sfmtool/xform/_fill_surface_gaps.py),
registered in `_TRANSFORM_OPTIONS` in
[_arg_parser.py](../../../../src/sfmtool/xform/_arg_parser.py), whose
`parse_fill_surface_gaps_params` reads the keys, and declared as the
`--fill-surface-gaps` Click option in
[xform.py](../../../../src/sfmtool/_commands/xform.py). It calls the binding
once and returns the reconstruction the binding gives; it decides nothing
itself.

```bash
# Measure every patch's surface, then fill the gaps between them
sfm xform in.sfmr out.sfmr --to-patch-surfaces --refine-normals --fill-surface-gaps

# A capture whose keypoints are known to be sharper, with the report kept
sfm xform in.sfmr out.sfmr --fill-surface-gaps keypoint_sigma_px=0.05,report=fill-ins.json
```

## One pass, and repeating it

The step runs the operation once. A second pass over the first one's answer
fills no gap the first filled, and it is not empty: a fill-in is a patch like
any other, so it and a neighbour, or two fill-ins, can be a site of the next
pass ([fill-surface-gaps.md](../../../core/bench/fill-surface-gaps.md)
§ "A second run"). A sparse reconstruction is filled further by giving the
option again. `sfm xform` applies its transform options in command-line
order and takes any of them more than once
([xform-command.md](xform-command.md#architecture)), so each
`--fill-surface-gaps` is one pass over what the steps before it left, with
its own settings and its own `report`:

```bash
sfm xform in.sfmr out.sfmr --fill-surface-gaps --fill-surface-gaps report=second.json
```

The step does not repeat itself until a pass adds nothing. Two passes that
name the same `report` path leave the later pass's report there.

## What it requires

- **An `embedded_patches` reconstruction.** `FillSurfaceGapsTransform` sets
  `required_feature_source = "embedded_patches"`, so `xform/_apply.py`
  refuses a `sift_files` reconstruction at that step with a usage error
  naming `sfm xform --to-embedded-patches`.
- **Patch surfaces.** A reconstruction that holds none is refused before any
  photograph is read, and the command writes nothing:

  ```
  Error: --fill-surface-gaps: the reconstruction holds no patch surface; run `sfm xform --to-patch-surfaces --refine-normals` first, which converts it to patch surfaces and measures them
  ```

  `--to-patch-surfaces` gives every point an unmeasured patch surface, and
  `--refine-normals`, at its default masked-plane normal, measures them
  ([xform-command.md](xform-command.md#--to-patch-surfaces),
  [refine-normals-command.md](refine-normals-command.md)). Only a measured
  patch is a neighbour of a site, so a reconstruction converted and not
  refined passes this check and gets no fill-in; the summary counts its
  points as having no measured patch surface.
- **The photographs**, one per image, `workspace_dir / image_name`, read by
  `ImagePyramidSet.read(recon, cache=…)` through the run's photograph cache
  ([xform-command.md § "Photographs"](xform-command.md#photographs)). A
  missing image or an unresolvable workspace is a `FileNotFoundError`.

Any other refusal `sfmtool.bench.fill_surface_gaps` makes of the run as a
whole (no posed image, for one) is raised as a `ValueError` whose message
starts with `--fill-surface-gaps:` and gives the refusal's sentence.

## What it writes

The input's points keep their indexes and every column. Each fill-in is a new
point after them, in the order the report lists the sites, written as a point
made on the bench by hand is: a free point with its position, patch frame,
measured patch surface, keypoints and readings, and its bitmap where the
reconstruction stores bitmaps. A fill-in carries no mark in the file that
says it is one; which points a pass added is in its report
([fill-surface-gaps.md](../../../core/bench/fill-surface-gaps.md)
§ "Fill-ins are ordinary points"). Points at infinity are skipped and left as
they were.

## Console output

The step prints the run's three stages as they start and end, each stage's
closing note, and then the summary. On the `seoul_bull_sculpture` ground
truth after `--to-patch-surfaces --refine-normals`, with
`report=fill-ins.json`:

```
  [3/3] Fill surface gaps
  find sites...
    ...done (0.0s)
  30 sites of 555 pairs
  measure fill-ins...
    ...done (0.7s)
  30 sites
  write back...
    ...done (0.0s)
  26 fill-ins written at 30 sites of 555 pairs; 19 agree with both neighbours within 3 sigma
  Pairs refused: 135 dissimilar size, 128 too close, 33 too few shared images, 6 too few edge texels, 85 depth edge, 71 crease, 57 covered, 10 next to site
  Sites dropped: 1 not converged, 2 too few views, 1 mask too small
  Points that are no neighbour: 14 at infinity, 27 with no measured patch surface
  Report of 30 sites written to: fill-ins.json
```

- **The stage lines and their notes** are the run's own, reported through the
  `sfmtool.progress.Progress` the step hands the binding and printed by
  `_StageEcho` (in [_progress.py](../../../../src/sfmtool/_progress.py), the
  handler `sfm embed-patches` prints its stages with).
- **The first summary line** is the message the run ends with: the fill-ins
  written, the sites, the candidate pairs, and how many fill-ins overlap both
  neighbours and are within `noise_bar_sigmas` of each. The run reports it
  before its last stage ends; the step prints it after the stages.
- **`Pairs refused`** counts the candidate pairs that are no site, under the
  first test each failed, and **`Sites dropped`** the sites whose fill-in was
  measured and not written, by reason. The names are the report's `refusals`
  and `drops` keys with spaces for underscores, in the report's order, and a
  reason with a count of zero is left out
  ([fill-surface-gaps.md](../../../core/bench/fill-surface-gaps.md)
  § "Sites" and § "Python binding"). The sites are the fill-ins written plus
  the sites dropped, and the candidate pairs are the pairs refused plus the
  sites.
- **`Points that are no neighbour`** counts the points at infinity and the
  finite points with no measured patch surface.
- A line whose counts are all zero is not printed, and the `Report` line is
  printed only with `report=`.

## The report file

`report=PATH` writes the dict `sfmtool.bench.fill_surface_gaps` returns as
JSON, indented by two spaces, in UTF-8, after the pass has run. A path that no
file can be written at is a usage error before the command loads anything, as it
is for the output path. Its keys and
those of each site are the binding's
([fill-surface-gaps.md](../../../core/bench/fill-surface-gaps.md) § "Python
binding"): the counts, and `sites`, one entry per site with its two
`neighbours`, where the fill-in was placed, its `outcome` and, for a fill-in
that was written, its `point` index in the output, its `agreement` with each
neighbour and `worst_abs_z`. A list of the accepted sites sorted by
`worst_abs_z`, largest first, shows the fill-ins that agree worst with a
neighbour first. A relative path is taken from the directory the command runs
in, missing parent directories are made, and a file already at the path is
replaced without a question, as the output `.sfmr` is. The file is written
when its pass ends, before the later steps and the save of the output, so a
command that fails after the pass leaves the report and no output; a pass
that is refused or interrupted writes no report.

Over a reconstruction whose colour model calibrates an image and stores
no colour test, a fourth stage, `colour test`, is printed between `find
sites` and `measure fill-ins`, with `read noise floors` and `read null
views` under it: the masked-plane normal reads the colour test of the
reconstruction there, once. Where the model stores the test its
calibration read, the run takes it from there and prints no such stage
([core/bench/masked-plane-normal.md § The colour rule](../../../core/bench/masked-plane-normal.md#the-colour-rule)).

## Progress and Ctrl-C

While a stage runs, `_StageEcho` prints every 5 s how far its count has got,
in the stage's own unit, the candidate pairs in `find sites` and the sites in
`measure fill-ins`, as a line of this form:

```
    412/992 sites (41%)
```

A stage shorter than 5 s prints no such line. Ctrl-C stops the run: the
binding runs Python's signal handlers every 50 ms while it waits
([fill-surface-gaps.md](../../../core/bench/fill-surface-gaps.md) § "Python
binding"), the `KeyboardInterrupt` they raise ends the step, and `sfm xform`
prints `Aborted!`, exits with status 1 and writes neither the output nor the
report.

On the dino ground truth a run at `max_fits` 3 took 170 s for its 992 sites on
8 threads, at most 1.4 core-seconds per site, of which the site search was
0.1 s
([fill-surface-gaps-measurements.md](../../../core/bench/fill-surface-gaps-measurements.md)
§ "The dino ground truth").

## Testing

[tests/xform/test_fill_surface_gaps.py](../../../../tests/xform/test_fill_surface_gaps.py)
runs on a copy of the seoul_bull ground truth under a temporary directory,
its patches' flat squares marked measured. It checks that every key reaches
the step and that a bare option takes the defaults and writes no report; that
each bad value is a usage error; the summary lines for given counts; that a
command giving the option twice runs two passes, each adding its fill-ins
after the points before it, the second filling no gap the first filled and
having a fill-in of the first among its sites' neighbours; that each pass
prints its stages and then the summary its report gives; the report file's
shape; that a setting reaches the run; that `colour_reading` is a boolean of
its own and, over the ground truth calibrated, has the fill-ins measured
other than by default; that a reconstruction without patch
surfaces, a setting the operation refuses, a count too large for the binding
and a `sift_files` reconstruction
are each refused with nothing written; and that an interrupt during a stage
ends the command with nothing written and the count's thread stopped.
[tests/test_progress.py](../../../../tests/test_progress.py) checks the count
line in a stage's own unit.
