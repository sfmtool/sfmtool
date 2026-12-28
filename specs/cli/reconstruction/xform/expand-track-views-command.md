# `sfm xform --expand-track-views`

In a reconstruction that stores patches, each point carries a patch, a small
square of surface centred on it, and a track, the list of images that observe
it. A solve builds a track from feature matches, so a track often leaves out
images that see the same piece of surface. `sfm xform --expand-track-views`
adds to each point's track an observation in every such image that the
track's thresholds take in. Two sources propose the images: the
reconstruction's geometry says which images see the patch from its front and
show what the track's own views show, and the reconstruction's SIFT index,
where the input has one, says in which images the keypoints around the
track's reference observation are found again. Each proposed image is scored
against the point's stored bitmap. It is the op Expand All
Track Views ([ops.md](../../../ops.md)) run from the command line, through
`sfmtool.ops.run`
([expand-track-views.md](../../../core/bench/expand-track-views.md)). It
removes and moves no observation, moves no point, no patch and no camera, and
reads the workspace's photographs and, where its source is on, the workspace's
SIFT index of the reconstruction's images.

## Command syntax

```
sfm xform <input.sfmr> [<output.sfmr>] --expand-track-views [KEY=VALUE][,KEY=VALUE]... [...]
sfm xform --op-help expand_all_track_views
```

The operation is an `OpTransform` in
[_op.py](../../../../src/sfmtool/xform/_op.py), which holds the id
`expand_all_track_views` and the settings,
parsed from a row of `_TRANSFORM_OPTIONS` in
[_arg_parser.py](../../../../src/sfmtool/xform/_arg_parser.py) and declared as
the `--expand-track-views` Click option in
[xform.py](../../../../src/sfmtool/_commands/xform.py). The op is
`ExpandAllTrackViews` in
[sfmtool-ops expand.rs](../../../../crates/sfmtool-ops/src/expand.rs).

**The value is the op's settings**, in the text form of a settings value
([params.md § "The text form"](../../../params.md#the-text-form)). The op's
params hold one group of settings per source of views, a way of finding the
images that may see a patch, so a key is a group's name, a dot and a
setting's name. The sources are `geometry` and `sift_index`:

| `KEY` | What it sets |
|---|---|
| `geometry.enabled` | whether the geometry is asked for views, `on` by default |
| `geometry.min_relative_zncc` | the fraction of a track's own self-agreement that an image's ZNCC to the track's reference appearance has to reach to be a candidate, in `0` to `1`, 0.7 by default |
| `geometry.min_relative_zncc_long_move` | the fraction it has to reach as well where the patch was found further than half the distance searched, 3 of 6 texels, from its projection, in `0` to `1`, 0.85 by default |
| `sift_index.enabled` | whether the SIFT index is asked for views, `on` by default |
| `sift_index.constellation_target` | how many of the image's keypoints around the reference observation the index is queried with, from 1, 50 by default |
| `sift_index.min_inliers` | the fewest of those keypoints whose matches in an image have to agree on one affine warp for the image to be a candidate, from 3 |

```
--expand-track-views
--expand-track-views geometry.min_relative_zncc=0.5
--expand-track-views sift_index.enabled=off
```

A setting left out keeps its default, and a bare `--expand-track-views` runs
the op at its defaults. `sfm xform --op-help expand_all_track_views` prints
what the op does, then every key with its default, what it takes, its range
and what it is, and exits; it needs no paths. The text is the op's, through
`sfmtool.ops.op_help`, and the names, types and ranges are the op's
schema, so neither the parser nor the help holds a list of keys in Python.
`--op-help` with a name that is no op says so and lists the ops.

The option is declared with an optional value (`is_flag=False,
flag_value=""`), as the other `xform` options with `key=value` strings are.
`sfmtool.ops.parse_op_text` reads the value, and the parser raises each refusal
as a `click.UsageError`, before the reconstruction is loaded. The message names
the key and points to `--op-help expand_all_track_views`:

- a key the op does not have, with the keys at its level
  (`` `geometry.radius`: unknown key; the keys here are `enabled`,
  `min_relative_zncc`, `min_relative_zncc_long_move` ``);
- a value of another type or outside the setting's range;
- a repeated key, and a key with no `=`;
- every source switched off, `geometry.enabled=off,sift_index.enabled=off`,
  since there is then nothing to ask for views; the message names
  `geometry.enabled`.

Blank comma segments are tolerated. A bare `--expand-track-views` followed by
another option leaves that option alone.

## What it requires

- **An `embedded_patches` reconstruction with patch frames.** The op refuses
  one with no inline keypoints or no patch frames before any image is read, and
  for a `sift_files` reconstruction the message adds that `sfm xform
  --to-embedded-patches` converts it. An added
  observation is a keypoint and not a feature of a `.sift` file, and only an
  embedded-patches reconstruction stores keypoints.
- **The photographs**, `workspace_dir / image_name`, read by the run through
  the run's workspace cache
  ([xform-command.md § "Photographs"](xform-command.md#photographs)), one
  per image. A missing image is a `FileNotFoundError`.

**The step builds the SIFT index it needs.** An index is a file of the workspace,
`.sfm-sift-indexes/<key>.kdf`, named by the images it is of and the content of
their `.sift` files ([sift-index.md](../../../gui/sift-index.md)). With
`sift_index.enabled` on, the step looks for the one of the reconstruction's images as the
step receives them, from the `.sift` files on disk now. Where images have no `.sift` file
it extracts them, with the settings the reconstruction records, and where there is no
index it builds it, as after an earlier step of the chain that removed images. Both stay
in the workspace, and the next run finds them. The first run in a workspace without
features can so take much longer than the step itself.

`sift_index.enabled=off` builds nothing and opens no index file, for a workspace that
must stay as it is.

**Features that another tool than `sfmtool` extracts are not extracted.** For an input that
records such a tool, `colmap` or `opencv` for example, the step uses the `.sift` files the
tool made. An input with none of them fails the step, status 1, with a message that
names the tool and says how to get the features. For `colmap` and `opencv` that is with that
tool, as `sfm sift --extract` does in a workspace that names it; for `sfmtool-undistort`, by
running `sfm undistort` again; for any other tool it names no command. For each of them it
also names SfM Explorer's *Switch SIFT Extraction to sfmtool*.
With `sift_index.enabled=off` the step needs none and runs. Where only some images have a
file, the step prints a warning and uses those.

Where there is no index to be had for another reason, as when the workspace cannot be
written, the step asks the
geometry alone and its outcome line says why the index was not asked. With
`geometry.enabled=off` as well, it then asks no source and adds nothing.

A reconstruction the op refuses, as one with no posed image is too, is a usage
error with the refusal's sentence: `sfm xform` exits with status 2 and writes
nothing. A photograph that is missing or not its camera's size is a failure of
the step, status 1.

## What it writes

Every point keeps its index, position, patch frame and constraint, and every
observation the input has is in the output at the keypoint it had. A point
that gains an observation is rewritten as a commit of its track writes it
([expand-track-views.md](../../../core/bench/expand-track-views.md) § "What
one point's expansion is"):

- its track, with an observation in each image taken in, in image order,
  whose keypoint is the place where the search found the patch, up to 6 patch
  texels from its centre's projection into that image, for an
  image the geometry proposed, and for an image the index proposed the place
  where a search around the pixel the index's affine warp carries the reference
  observation to finds the patch, or that pixel where it finds nothing; for an
  image both proposed, whichever of the two places the evaluation scored
  better;
- the readings of each of its observations, the added ones and the ones it
  had, as the evaluation read them. A reconstruction with no readings column
  gains one, in which only the rewritten points' observations are measured;
- its reference observation, where the point stored none (`-1`): the
  reference-view rule's pick, with the bitmap rendered from it where the
  reconstruction stores bitmaps. A stored bitmap that names its reference
  observation is kept;
- its colour and its stored reprojection error, which every commit writes
  from its last evaluation, the error now over the longer track;
- its normal, written again from the patch frame, which agrees with the
  stored one to rounding.

Every other point keeps every column it had: one whose search admits no new
image or whose candidates the thresholds leave out, and one that is skipped
(no observation, no patch frame, a step's refusal, or an observation it
already had that the evaluation turned out). A point at infinity is searched
like any other.

The output's metadata lists the step among `tool_options.transforms`, as
`Expand all track views`, or with the settings the value gave, `Expand all track
views (geometry.min_relative_zncc=0.5)`.

## Console output

The step prints a line as it starts to build each thing that is missing, and then the
op's outcome, one line:

```
  build SIFT features...
  build SIFT index...
```

```
  added 5 observations to 4 of 6 points (8 candidates), all from the geometry; the SIFT index was not asked: no image has a .sift file; geometry search: 4 moved up to 1.4 texels, 8 refused at the edge of the search
```

`added N observations to E of S points` is the report's `added`, `expanded`
(the points that gained an observation) and `searched` (the points the
sources were asked about), and `candidates` counts the images the sources
admitted that the tracks did not observe, over every point. Then come the
sources asked: `, all from the geometry` or `, all from the SIFT index` for
one source; for both, `: G from the geometry, I from the SIFT index and B
from both, which disagreed on D candidates`, the observations added in images
only the geometry proposed or the two placed apart, in images only the index
proposed and in images the two agreed on, and the images the two placed
further apart than the track's largest reprojection error; and for an index
that is switched on and was not asked, `; the SIFT index was not asked: no image has a
.sift file` or `it cannot be written in the workspace`. Then comes
what the geometry search did in placing the patches, where there is any: `; geometry search: 2 moved up to
4.2 texels, 1 refused at the edge of the search`, the observations added at least
half a texel from the projection with the longest of those moves, and the
candidates refused because their best match was at the edge of the search. Then
comes what the descriptor search moved, where it moved any: `; descriptor search:
1 moved 3.1 texels`, the observations added at the index's places at least half
a texel from the pixel its warp gives. Where
points were skipped, the line goes on with the count for each reason that has
one, as `; skipped: 2 no patch frame, 1 observation turned out`. A run that adds no
observation writes the reconstruction as it came. The example is the six
points of the seoul_bull ground truth that the tests run on, with one
observation taken out of three of the tracks.

## Progress and Ctrl-C

While the run goes, it prints every 5 s how many of the photographs it has read
and then how many of the points it has counted, as `--refine-normals` does. A
run shorter than 5 s prints no such line. Ctrl-C stops the run: the binding runs
Python's signal handlers every 50 ms while it waits for the points, the
`KeyboardInterrupt` cancels the run, and `sfm xform` prints `Aborted!`, exits
with status 1 and writes nothing.

## Ordering and interactions

`--expand-track-views` runs at its place in the command line, like every
`xform` operation.

- **The points are not triangulated again.** An added observation's keypoint
  is where the geometry search found the patch, or where the index's warp puts
  the reference observation, which is not localized in the photograph.
  `--refine-keypoints` after it aligns each observation to the point's
  reference render.
- **The patches are trusted.** The search projects each patch as it is
  stored and the evaluation scores the candidates on it, so a step that
  turns or moves the patches, such as `--refine-normals`, changes what a
  later `--expand-track-views` finds.
- **Repeating it** searches again from the longer tracks, whose reference
  appearance is fused from more views, so a second run can admit an image
  the first did not.
- **`--prune-covered-observations`** removes observations; this step adds
  them and removes none.

## Testing

[`tests/xform/test_expand_track_views.py`](../../../../tests/xform/test_expand_track_views.py)
checks the option's value: bare is the defaults, a setting reaches the transform
and its description, the option is read bare, separated and joined on the command
line, and every source switched off, an unknown key, a value of the wrong type or
range, a repeated key and a key with no value are usage errors that name the key,
refused on the command line before the reconstruction is loaded; what `--op-help
expand_all_track_views` prints and what the command's help says; on six points of
the seoul_bull ground truth with one observation taken out of three of the tracks,
that the transform adds observations and prints their count, that the output's
observation count is the input's plus the count printed, and that every
observation the input had is in the output at its keypoint; that a setting given
to the transform reaches the run, which adds nothing at a bar of 1; that the
command writes that output with the step in its metadata, builds the `.sift` files and
the index that are missing and says so, and builds nothing when run again; that over a
workspace with `.sift` files and no index it builds the index alone, and a file beside the
input named `<stem>-sift-index.kdf` is not opened; that with no features of
another tool there the step fails, status 1, and writes nothing, and runs with
`sift_index.enabled=off`; that a file at the index's own path that is no `.kdf` fails the step,
status 1, and is not opened with `sift_index.enabled=off`; a bare option before another; and the refusal of a `sift_files` input. The
op's tests from Python are in
[`tests/rust_bindings/ops/test_expand_all_track_views_rust_bindings.py`](../../../../tests/rust_bindings/ops/test_expand_all_track_views_rust_bindings.py)
([expand-track-views.md](../../../core/bench/expand-track-views.md#testing)).

## Non-goals

- **A subset of points.** The run takes every point.
- **A report file.** `sfmtool.ops.run` gives the per-point statuses as the
  run's values; the command prints only the totals.
- **Moving a keypoint or a point.** Localizing the added keypoints is
  `--refine-keypoints`.
