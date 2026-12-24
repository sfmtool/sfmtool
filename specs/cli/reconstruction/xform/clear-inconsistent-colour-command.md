# `sfm xform --clear-inconsistent-colour`

`sfm xform --clear-inconsistent-colour` finds, in a reconstruction's own
photographs, the places where one view of a point shows a different colour
from what the point's other views agree on, and removes the observations of
the views that differ over too much of their patch. Once the colour model
has taken out each photograph's exposure, white balance, vignetting and
response, a surface that scatters light evenly has one colour in every view
of it, so a view that differs is not showing the surface: something stands
in front of it, a highlight or sheen lies on it, or a shadow moved. The
step compares each view with the point's other views texel by texel, and
where it differs by more than two nearly identical views of the same
reconstruction differ, the view is flagged there, and its observation is
retired where too much of its patch differs. It writes no visibility bit.
The step, its statistic, its rule and the words this spec uses
(**judged**, **not judged**, **flagged**, **flagged share**, **clean**,
**kept whole**, **retired**, **flat point**, **near-identical pair**,
**null view**, **bar**, **minimum region**) are specified in
[core/reconstruction/clear-inconsistent-colour.md](../../../core/reconstruction/clear-inconsistent-colour.md).

## Command syntax

```
sfm xform <input.sfmr> [<output.sfmr>] --clear-inconsistent-colour[=KEY=VALUE,...] [...]
```

The value is optional. Its keys are the keyword arguments of
`SfmrReconstruction.clear_inconsistent_colour`
([python-bindings.md § "Clearing inconsistent colour"](../../../python-bindings.md#clearing-inconsistent-colour)),
the fields of `ClearInconsistentColourOptions`; a key not given takes the
step's default:

| Key | Default | Meaning |
|---|---|---|
| `texel_quantile` | 0.9973 | The quantile of `q` over the null views' read texels the bar is. In `(0, 1)`. |
| `view_quantile` | 0.99 | The quantile, over the null views, of the largest region over the bar that the minimum region is one texel more than. In `(0, 1)`. |
| `max_flagged_share_surface` | 0.33 | The flagged share over which a view of a point with a measured patch surface is retired. In `[0, 1]`. |
| `max_flagged_share_flat` | 0.5 | The flagged share over which a view of a flat point is retired. In `[0, 1]`. |
| `min_null_pairs` | 100 | The fewest near-identical pairs the bars are read from; with fewer, they are read from every view against its consensus. |
| `pair_max_angle_deg` | 5 | The widest angle between the viewing directions of a near-identical pair. In `(0, 180]`. |
| `pair_max_scale_ratio` | 1.15 | The largest ratio of the scales of a near-identical pair. Finite, at least 1. |
| `sampler` | `per_view` | The sampler the views are rendered with: `per_view`, `bilinear`, `bilinear_mip` or `anisotropic`. |
| `view_direction_term` | `true` | Whether a view of a point the colour model stores a [view-direction term](../../../core/reconstruction/clear-inconsistent-colour.md#the-view-direction-term) for is compared through one. It changes nothing where the model stores none. `true` or `false`. |

An unknown key, a malformed token, a repeated key, a value that is not a
number of its key's kind (for `view_direction_term`, not a boolean) and a
negative `min_null_pairs` are usage errors before the reconstruction is
loaded:

```
Error: Unknown --clear-inconsistent-colour key 'bar' (expected one of: max_flagged_share_flat, max_flagged_share_surface, min_null_pairs, pair_max_angle_deg, pair_max_scale_ratio, sampler, texel_quantile, view_direction_term, view_quantile)
```

A value out of its range, and a sampler that is not one of the four, reach
the binding, which refuses them before any photograph is read; the error is
the binding's message, which for a range starts with the step's name, and the
command writes nothing:

```
Error: clear inconsistent colour: texel_quantile must be in (0, 1), got 1.5
```

The step is `ClearInconsistentColourTransform` in
[_inconsistent_colour.py](../../../../src/sfmtool/xform/_inconsistent_colour.py),
registered in `_TRANSFORM_OPTIONS` in
[_arg_parser.py](../../../../src/sfmtool/xform/_arg_parser.py), whose
`parse_clear_inconsistent_colour_params` reads the keys, and declared as the
`--clear-inconsistent-colour` Click option in
[xform.py](../../../../src/sfmtool/_commands/xform.py). It calls
`SfmrReconstruction.clear_inconsistent_colour`, returns the reconstruction
the binding gives and prints the binding's report; it decides nothing
itself.

```bash
# Calibrate the colour model, then clear inconsistent colour
sfm xform in.sfmr out.sfmr --calibrate-colour-model --clear-inconsistent-colour

# Retire a view of a measured point only over half its patch
sfm xform in.sfmr out.sfmr --clear-inconsistent-colour max_flagged_share_surface=0.5
```

## What it requires

- **An `embedded_patches` reconstruction.** A view is rendered at its stored
  keypoint on the point's patch, so `ClearInconsistentColourTransform` sets
  `required_feature_source = "embedded_patches"`, and `xform/_apply.py`
  refuses a `sift_files` reconstruction at that step, before any photograph
  is read:

  ```
  Error: Clear inconsistent colour requires an embedded_patches reconstruction (this one is sift_files); run `sfm xform --to-embedded-patches` (or `sfm embed-patches`) first.
  ```

- **A colour model that calibrates an image.** The views are compared
  through the colour model, and a view of an image the model does not
  calibrate is not judged, so a model with no calibrated image would judge
  nothing. It is refused before any photograph is read, with the sentence
  the binding's `clear_inconsistent_colour_refusal` gives, which is the
  refusal of the step itself; `--calibrate-colour-model` earlier in the same
  run, or in an earlier run, calibrates the model:

  ```
  Error: clear inconsistent colour: the colour model has no calibrated image; calibrate the colour model first
  ```

- **The photographs**, one per image, `workspace_dir / image_name`, read by
  `ImagePyramidSet.read(recon, cache=…)` through the run's photograph cache
  ([xform-command.md § "Photographs"](xform-command.md#photographs)). A
  missing photograph or an unresolvable workspace is a `FileNotFoundError`,
  and a photograph not its camera's size a `ValueError`.

Any other refusal of the binding (patch frames that do not agree with the
points, for one) is raised as the binding's `ValueError`, whose message starts
with `clear inconsistent colour:`, and the command writes nothing.

## What it writes

The output holds the reconstruction the step leaves
([clear-inconsistent-colour.md § "What is written"](../../../core/reconstruction/clear-inconsistent-colour.md#what-is-written)):
each retired view's observation removed, and each point left with fewer than
two observations dropped; a point whose reference view had a flagged texel
with its reference view chosen again; and the stored bitmap, colour and
observation readings of each point whose reference changed rendered and read
again. Every observation it keeps holds the visibility bits it held: the
step writes none. The output does not record that the step ran.

## Console output

The step prints the step's stages as they start and end, each stage's
closing note, and then the summary. Where the colour model stores the
colour test its calibration read at the settings the step runs at, the
step judges by it and prints no `read noise floors` or `read null views`;
the settings below are not the defaults the calibration read it at, so the
step reads its own. On the demo scene
(`DemoScene.render().write_workspace(dir)`), calibrated by
`--calibrate-colour-model` and then run with
`pair_max_angle_deg=180,pair_max_scale_ratio=1e6,min_null_pairs=1`, so that
its five cameras, which are far apart, give near-identical pairs:

```
  [1/1] Clear inconsistent colour
  read noise floors...
    ...done (0.0s)
  500076 texel rows
  read null views...
    ...done (0.0s)
  1079 near-identical pairs, bars from near_identical_pairs
  judge views...
    ...done (0.1s)
  bar 1558.157, minimum region 45 texels
  choose references...
    ...done (0.0s)
  write back...
    ...done (0.0s)
  19 of 1712 judged views flagged: 19 kept whole, 0 retired; 0 not judged; 0 points dropped
  Bar 1558.16, minimum region 45 texels, read from 1079 null views of 1079 near-identical pairs; noise floors fitted
  View-direction term at no point
  Judged 1712 of 1712 views: 1693 clean, 19 kept whole, 0 retired
  Flagged 19 views: 11 brighter, 8 darker, 0 mostly chroma
  Reference view flagged: 2 points (replaced by a view with no flagged texel 2)
```

At the default settings the demo scene has no near-identical pair, and the first line reads `Bar 1597.81, minimum region
72 texels, read from 1712 views against their consensus, with 0
near-identical pairs, too few to read them from; noise floors fitted`.

- **The stage lines and their notes** are the step's own, reported through
  the `sfmtool.progress.Progress` the step hands the binding and printed by
  `_StageEcho` (in [_progress.py](../../../../src/sfmtool/_progress.py)).
- **`Bar`** gives the bar on `q` (two decimals), the minimum region in
  texels, and what they were read from: `read from N null views of P
  near-identical pairs`, or, where the reconstruction has fewer than
  `min_null_pairs` null views from pairs, `read from N views against their
  consensus, with P near-identical pairs, too few to read them from`. It
  ends with `noise floors fitted`, or `noise floors not fitted, too few
  compared texels` where the step took its fallback floors.
- **`View-direction term`**, not printed with `view_direction_term=false`,
  gives the points compared through a term, the spread of a coefficient
  between points and the common leftover their views were judged with, which
  is what the terms leave of the calibration's view spread, not of the
  held-out leftover it reports:
  `View-direction term at 1020 points: coefficients spread by 0.40 stops,
  common leftover 0.074 stops`. Where no view was compared through one, as
  in a reconstruction whose colour model stores no term, it reads
  `View-direction term at no point`.
- **`Judged`** gives the views judged of the reconstruction's views, and the
  judged views that are clean, kept whole and retired. A kept-whole view is
  flagged and keeps its observation, so the line tells it from a clean one.
- **`Flagged`**, printed only where some view is flagged, gives the flagged
  views and how many of them are brighter, darker and mostly chroma.
- **`Not judged`**, printed only where some view is not judged, gives the
  views not judged and, for each reason with a view, its count: `image not
  calibrated`, `no photograph`, `no patch frame`, `point held or ranged`,
  `too few calibrated views` and `no texel read`, the report's
  `not_judged_reason_names` in that order.
- **`Reference view flagged`**, printed only where some point's reference
  view had a flagged texel, gives those points and, for each outcome with a
  point, its count: `replaced by a view with no flagged texel`, `replaced by
  the least flagged view`, `replaced by a view not judged`, `kept` and `left
  with no reference`.
- **`Dropped`**, printed only where some point was dropped, gives the points
  left with fewer than two observations.
- **`Stored bitmaps dropped`**, printed only where an image had no
  photograph to render again from the points given another reference view,
  says that the bitmap column was dropped and those points' readings
  cleared.
- **`Nothing changed`** is printed where the result is the input.

Each count reads for one and for many: `1 view`, `1 point`, `1 texel`
beside `5 views`, `3 points`, `7 texels`. The step formats the report and
works out none of it.

## Progress and Ctrl-C

While a stage runs, `_StageEcho` prints every 5 s how far its count of
points has got. Ctrl-C stops the run: the binding runs Python's signal
handlers every 50 ms while it waits, the `KeyboardInterrupt` they raise ends
the step, and `sfm xform` prints `Aborted!`, exits with status 1 and writes
no output.

## Testing

[tests/xform/test_inconsistent_colour.py](../../../../tests/xform/test_inconsistent_colour.py)
runs on the demo scene written as a workspace under a temporary directory,
its colour model calibrated once by `--calibrate-colour-model`. It checks the
option's keys and its usage errors; that a run writes a file whose
observations and points are the input's less those the report retires and
drops, and prints the summary of the binding's report of the same run; the
summary's lines for given reports, each optional line among them, and each
count for one and for many; that a model with no calibrated image is refused
with the binding's sentence, also where the photographs are gone, and a
setting out of range with the binding's message, with nothing written; and that `--help` lists the step.
