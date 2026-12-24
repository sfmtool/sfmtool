# `sfm xform --expand-track-views`

In a reconstruction that stores patches, each point carries a patch, a small
square of surface centred on it, and a track, the list of images that observe
it. A solve builds a track from feature matches, so a track often leaves out
images that see the same piece of surface. `sfm xform --expand-track-views`
adds to each point's track an observation in every such image that the
track's thresholds take in: the reconstruction's geometry says which images
see the patch from its front and show what the track's own views show, and
each is scored against the point's stored bitmap. It is the op Expand All
Track Views ([ops.md](../../../ops.md)) run from the command line, through
`sfmtool.bench.expand_track_views`
([expand-track-views.md](../../../core/bench/expand-track-views.md)). It
removes and moves no observation, moves no point, no patch and no camera, and
reads the workspace's photographs.

## Command syntax

```
sfm xform <input.sfmr> [<output.sfmr>] --expand-track-views [KEY=VALUE][,KEY=VALUE]... [...]
sfm xform --op-help expand_all_track_views
```

The operation is `ExpandTrackViewsTransform` in
[_expand_track_views.py](../../../../src/sfmtool/xform/_expand_track_views.py),
parsed by `parse_expand_track_views_params` in
[_arg_parser.py](../../../../src/sfmtool/xform/_arg_parser.py) and declared as
the `--expand-track-views` Click option in
[xform.py](../../../../src/sfmtool/_commands/xform.py). The op is
`ExpandAllTrackViews` in
[sfmtool-ops expand.rs](../../../../crates/sfmtool-ops/src/expand.rs), reached
through its binding in
[sfmtool-py bench/expand_track_views.rs](../../../../crates/sfmtool-py/src/bench/expand_track_views.rs).

**The value is the op's settings**, in the text form of a settings value
([params.md § "The text form"](../../../params.md#the-text-form)). The op's
params hold one group of settings per source of views, a way of finding the
images that may see a patch, so a key is a group's name, a dot and a
setting's name. The one source is `geometry`:

| `KEY` | What it sets |
|---|---|
| `geometry.enabled` | whether the geometry is asked for views, `on` by default |
| `geometry.min_relative_zncc` | the fraction of a track's own self-agreement that an image's ZNCC to the track's reference appearance has to reach to be a candidate, in `0` to `1`, 0.7 by default |

```
--expand-track-views
--expand-track-views geometry.min_relative_zncc=0.5
```

A setting left out keeps its default, and a bare `--expand-track-views` runs
the op at its defaults. `sfm xform --op-help expand_all_track_views` prints
what the op does, then every key with its default, what it takes, its range
and what it is, and exits; it needs no paths. The text is the op's, through
`expand_track_views_help`, and the names, types and ranges are the op's
schema, so neither the parser nor the help holds a list of keys in Python.
`--op-help` with a name that is no op says so, lists the normal ops and names
`expand_all_track_views`.

The option is declared with an optional value (`is_flag=False,
flag_value=""`), as the other `xform` options with `key=value` strings are.
`parse_expand_track_views_params` hands the value to the binding's
`parse_expand_track_views_text`, and raises each refusal as a
`click.UsageError`, before the reconstruction is loaded. The message names
the key and points to `--op-help expand_all_track_views`:

- a key the op does not have, with the keys at its level
  (`` `geometry.radius`: unknown key; the keys here are `enabled`,
  `min_relative_zncc` ``);
- a value of another type or outside the setting's range;
- a repeated key, and a key with no `=`;
- every source switched off, `geometry.enabled=off`, since there is then
  nothing to ask for views; the message names `geometry.enabled`.

Blank comma segments are tolerated. A bare `--expand-track-views` followed by
another option leaves that option alone.

## What it requires

- **An `embedded_patches` reconstruction.** `ExpandTrackViewsTransform` sets
  `required_feature_source = "embedded_patches"`, so `xform/_apply.py` checks
  the reconstruction as it stands at that step and refuses `sift_files` with
  a `click.UsageError` naming `sfm xform --to-embedded-patches`. An added
  observation is a keypoint and not a feature of a `.sift` file, and only an
  embedded-patches reconstruction stores keypoints.
- **Patch frames.** A reconstruction with no patch frames is refused with a
  `ValueError` naming `--to-embedded-patches` before any image is read.
- **The photographs**, one per image, `workspace_dir / image_name`, read by
  `ImagePyramidSet.read(recon, cache=…)` through the run's photograph cache
  ([xform-command.md § "Photographs"](xform-command.md#photographs)). A
  missing image or an unresolvable workspace is a `FileNotFoundError`.

Any refusal `sfmtool.bench.expand_track_views` makes of the run as a whole
(no posed image, for one) is raised as a `ValueError` whose message starts
with `--expand-track-views:` and gives the refusal's sentence; `sfm xform`
reports it as an error and writes nothing.

## What it writes

Every point keeps its index, position, patch frame and constraint, and every
observation the input has is in the output at the keypoint it had. A point
that gains an observation is rewritten as a commit of its track writes it
([expand-track-views.md](../../../core/bench/expand-track-views.md) § "What
one point's expansion is"):

- its track, with an observation in each image taken in, in image order,
  whose keypoint is the patch centre's projection into that image;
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
`Expand track views`, or with the settings the value gave, `Expand track
views (geometry.min_relative_zncc=0.5)`.

## Console output

Before the run it prints the point and image counts, and after it one line
built from the report:

```
  Expanding the track views of 6 points across 17 images...
  Added 3 observations to 3 of 6 points (7 candidates)
```

`Added N observations to E of S points` is the report's `added`, `expanded`
(the points that gained an observation) and `searched` (the points the
sources were asked about), and `candidates` counts the images the sources
admitted that the tracks did not observe, over every point. Where points were
skipped, the line goes on with the count for each reason that has one, as `;
skipped: 2 no patch frame, 1 observation turned out`. The example is the six
points of the seoul_bull ground truth that the tests run on, with one
observation taken out of three of the tracks.

## Progress and Ctrl-C

While the run goes, `_poll_count` (in
[_progress.py](../../../../src/sfmtool/_progress.py)) reads the newest count
of `points` the `sfmtool.progress.Progress` the transform hands the binding
has collected every 5 s and prints how many of the points it has counted, as
`--refine-normals` does. A run shorter than 5 s prints no such line. Ctrl-C
stops the run: the binding runs Python's signal handlers every 50 ms while it
waits for the points, the `KeyboardInterrupt` cancels the run, and `sfm
xform` prints `Aborted!`, exits with status 1 and writes nothing.

## Ordering and interactions

`--expand-track-views` runs at its place in the command line, like every
`xform` operation.

- **The added keypoints are projections.** An added observation's keypoint is
  where the patch centre projects, not a keypoint localized in the
  photograph, and the point is not triangulated again. `--refine-keypoints`
  after it aligns each observation to the point's reference render.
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
checks the option's value: bare is the defaults, a setting reaches the
transform and its description, the option is read bare, separated and joined
on the command line, and every source switched off, an unknown key, a value
of the wrong type or range, a repeated key and a key with no value are usage
errors that name the key, refused on the command line before the
reconstruction is loaded; what `--op-help expand_all_track_views` prints and
what the command's help says; the summary line, with and without skipped
points; on six points of the seoul_bull ground truth with one observation
taken out of three of the tracks, that the transform adds observations and
prints their count, that the output's observation count is the input's plus
the count printed, and that every observation the input had is in the output
at its keypoint; that a setting given to the transform reaches the run, which
adds nothing at a bar of 1; that the command writes that output with the step in its
metadata; a bare option before another; and the refusal of a `sift_files`
input. The binding's tests are in
[`tests/rust_bindings/bench/test_expand_track_views_rust_bindings.py`](../../../../tests/rust_bindings/bench/test_expand_track_views_rust_bindings.py)
([expand-track-views.md](../../../core/bench/expand-track-views.md#testing)).

## Non-goals

- **A subset of points.** The run takes every point.
- **A report file.** The per-point statuses are the binding's report; the
  command prints only the totals.
- **Moving a keypoint or a point.** Localizing the added keypoints is
  `--refine-keypoints`.
