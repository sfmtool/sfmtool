# `sfm xform --refine-normals`

`sfm xform --refine-normals` turns the patch of each finite point of an
embedded-patches reconstruction to the normal that a normal op finds, the
masked-plane normal by default: the grown-plane
normal, one plane fitted, view by view, to the photographs the point is seen
in, followed by the plane fitted to only the parts of a square three patch
widths across that lie on it
([masked-plane-normal.md](../../../core/bench/masked-plane-normal.md)); a
point that already holds a measured patch surface skips the grown-plane normal
and continues from its own frame, whatever produced that surface. The value
names another op and sets any of its settings, as in `--refine-normals
grown_plane_normal,resolution=32`. It is
the viewer's *Refine All Normals* run from
the command line, the op Refine All Normals ([ops.md](../../../ops.md)) through
`sfmtool.ops.run`
([refine-normals.md](../../../core/bench/refine-normals.md)). It moves no
point, no camera and no keypoint, removes
no point and no observation, and reads the workspace's photographs.

## Command syntax

```
sfm xform <input.sfmr> [<output.sfmr>] --refine-normals [OP][,KEY=VALUE]... [...]
sfm xform --op-help OP
```

The operation is an `OpTransform` in
[_op.py](../../../../src/sfmtool/xform/_op.py), which holds the id
`refine_all_normals` and the op's setting `normal`, parsed from a row of
`_TRANSFORM_OPTIONS` in
[_arg_parser.py](../../../../src/sfmtool/xform/_arg_parser.py) and declared as
the `--refine-normals` Click option in
[xform.py](../../../../src/sfmtool/_commands/xform.py). The refinement is
`bench::refine_normals_by` in
[bench/refine_normals.rs](../../../../crates/sfmtool-core/src/bench/refine_normals.rs).

**The value is an op and its settings**, in the text form of a settings value
([params.md § "The text form"](../../../params.md#the-text-form)). `OP` is a
member of the `track_normal` family ([ops.md](../../../ops.md)):

| `OP` | What it fits | Cost per point |
|---|---|---|
| `masked_plane_normal` (the default) | the grown-plane normal, then the plane of the parts of a wider square that lie on it ([masked-plane-normal.md](../../../core/bench/masked-plane-normal.md)) | a few tenths of a second |
| `grown_plane_normal` | one plane, straight to the photographs ([grown-plane-normal.md](../../../core/bench/grown-plane-normal.md)) | tens of milliseconds |
| `pairwise_flow_normal` | the optical flow between pairs of the point's views ([pairwise-flow-normal.md](../../../core/bench/pairwise-flow-normal.md)) | seconds |

With no `OP`, the settings are the default op's, so `--refine-normals
colour_reading=on` and `--refine-normals
masked_plane_normal,colour_reading=on` are one run. A setting left out keeps
its default, which is what the viewer's entries run at.

`KEY` is the name of any setting of the op:

```
--refine-normals grown_plane_normal,resolution=32
--refine-normals start=given,read_half_extents=2,cell_side=6
--refine-normals pairwise_flow_normal,resolution=32
```

| `KEY` | Ops | What it sets |
|---|---|---|
| `resolution` | all three | samples along one side of the patch where the reconstruction stores no patch bitmaps, 24 by default; the masked-plane normal also reads its square at no more than twice this many samples a patch width, whatever bitmaps are stored |
| `start` | `masked_plane_normal` | `grown_plane`, the default, runs the grown-plane normal first, and `given` starts from the patch as it is |
| `read_half_extents` | `masked_plane_normal` | half the side of the square it reads, in patch half-extents, 3 by default |
| `cell_side` | `masked_plane_normal` | the side of a cell of that square, in samples, 8 by default |
| `colour_reading` | `masked_plane_normal` | below, off by default |

The help of `--refine-normals` lists the ops with what each is good for, and
no settings; an op's settings are given on request
([params.md § "Alternatives are listed, and their settings given on
request"](../../../params.md#alternatives-are-listed-and-their-settings-given-on-request)).
`sfm xform --op-help OP` prints what an op does and is good for, then every key
of it with its default, what it takes, its unit, its range and what it is, and
exits; it needs no paths. The op texts are the registry's, through
`sfmtool.ops.op_help`, and the names, types, units and ranges are the op's
schema, so neither the parser nor the help holds a list of keys in Python.

`colour_reading`, a setting of `masked_plane_normal`, is off by default: on, a
point whose every view is of an
image the colour model calibrates is read by colour, and a view the colour
test flags over the limit is left out of its fit
([masked-plane-normal.md § The colour reading](../../../core/bench/masked-plane-normal.md#the-colour-reading)).
It is off by default because, measured on four calibrated inputs, it
measured 6% to 20% fewer surfaces and took 1.8 to 3 times as long. That was
measured with a pixel at `0` clipped; without that it measures 3% to 19%
fewer on four ground truths.

On the seoul_bull ground truth the masked-plane normal takes about four
times as long as `grown_plane_normal` (§ "Console output"), and
`pairwise_flow_normal` about a minute
([refine-normals.md](../../../core/bench/refine-normals.md) § "Choosing the
step").

The option is declared with an optional value (`is_flag=False,
flag_value=""`), as the other `xform` options with `key=value` strings are, so
a value given to it reaches the parser rather than being read as the output
path. `sfmtool.ops.parse_op_text` reads the value, and the parser raises each
refusal as a `click.UsageError`, before
the reconstruction is loaded. The message names the key and points to
`--op-help`:

- an op that is not a member, with the ops there are. The names of the
  option's old `method` key, `grown_plane` among them, are no ops;
- a key the op does not have, with the keys at its level
  (`` `size`: unknown key; the keys here are `resolution` ``);
- a value of another type or outside the setting's range;
- a repeated key, and a key with no `=`;
- a value in range that the step refuses, an odd `cell_side`.

Blank comma segments are tolerated. A bare `--refine-normals` followed by
another option leaves that option alone: `--refine-normals --bundle-adjust`
refines and then bundle-adjusts.

## What it requires

- **An `embedded_patches` reconstruction with patch frames.** The op refuses
  one with no inline keypoints or no patch frames before any image is read, and
  for a `sift_files` reconstruction the message adds that `sfm xform
  --to-embedded-patches` converts it. A
  `--to-embedded-patches --refine-normals` chain converts first and passes.
  Only an embedded-patches reconstruction stores the keypoint of each
  observation and the patch frame of each point, which the step reads.
- **The photographs**, `workspace_dir / image_name`, read by the run through
  the run's photograph cache
  ([xform-command.md § "Photographs"](xform-command.md#photographs)): those of
  the images that a point observes. In core their pixels are those
  `read_image_rgb` decodes
  ([reading-and-writing-images.md](../../../core/camera/reading-and-writing-images.md)).
  A missing image is a `FileNotFoundError`. The file of an image that no point
  observes need not exist.

A reconstruction the op refuses, as one with no posed image is too, is a usage
error with the refusal's sentence: `sfm xform` exits with status 2 and writes
nothing. So are settings at which one point would need too much memory,
whether the op finds that before it reads the photographs or, since the memory
grows with their channels, after. A photograph that is missing or not its
camera's size is a failure of the step, status 1.

## What it writes

Every point keeps its index, position, constraint and keypoints, and every
track keeps its images, so the point and observation counts are the input's.
For each finite point the run does what the bench does when the point is put on
it with every observation `in`, the op's step is run on it and *Commit* is
pressed ([refine-normals.md](../../../core/bench/refine-normals.md) § "What one
point's refinement is"). A point the step turns, whose record differs from the
stored one, is rewritten:

- its normal and patch frame, turned about its centre;
- its bitmap, rendered again at the turned frame from its reference
  observation, **only where the reconstruction stores bitmaps**. The run adds
  no bitmap column, so a reconstruction without bitmaps comes out without
  them; `--add-patch-bitmaps` renders them at the stored frames;
- its reference observation, where the reconstruction has that column: the
  stored one, or the reference-view rule's pick for a point stored at `-1`;
- its colour, the colour at the centre of the bitmap rendered for it; where
  that texel carries no colour (alpha `0`: for a point whose patch surface is
  measured, a texel its reference observation does not see or that is
  excluded), the colour the point had;
- the readings and the blur-matched score of each of its observations, read
  again on the turned patch. A reconstruction with no readings column gains
  one, in which only the rewritten points' observations are measured;
- with the masked-plane normal, in a reconstruction that holds patch surfaces,
  its patch surface: the surface the step measured, the point turned to that
  surface's normal at its centre where the surface's slope there is
  significant against its noise and otherwise kept at the masked fit's answer
  with that slope taken out of the surface, its bitmap and readings following
  the surface; or, where it measured none, the point unmeasured with the default
  rows ([masked-plane-normal.md](../../../core/bench/masked-plane-normal.md)
  § "The measured patch surface"). A reconstruction that holds no patch
  surface is given none, and each point is turned to the masked-plane
  normal's answer; `--to-patch-surfaces` earlier in the chain converts it
  ([xform-command.md](xform-command.md#--to-patch-surfaces)). In a reconstruction that stores no bitmaps, such as a
  minimal file, the readings carry no scores, since there is no stored bitmap
  to score against;
- with any other op, which measures no surface, in a reconstruction that holds patch surfaces, a measured point's patch
  surface is discarded: the point is written unmeasured with the default
  rows, its patch the flat square of its turned frame, and its bitmap and
  readings are rendered and read again on that square. An unmeasured point
  stays unmeasured.

Every other point keeps every column it had: a point at infinity, which is
skipped; a point whose normal the step leaves unchanged (for the grown plane,
one no view joined or whose turn would be large on weak evidence; for the
pairwise-flow normal, one whose normal is undetermined or unstable; for the
masked-plane normal, one for which neither of its stages found a plane); a point
the step refused (fewer than two observations, for one); and a turned point
whose record agrees with the stored one. Such a point's bitmap
and readings are the ones it came with, and they describe its stored normal.
The one exception is a measured point whose normal another op than
`masked_plane_normal` leaves unchanged: its surface is discarded as above,
in the frame it had, since the step answered which way the patch faces.

A run that rewrites no point hands the reconstruction it was given to the next
step, and prints its line as any other run does.

The normals the run writes survive the save: `.sfmr` write keeps every stored
normal and computes only the missing ones, the zero vector
(`merge_preserving_normals` in
[write.rs](../../../../crates/sfmtool-sfmr-format/src/write.rs)).

## Console output

The step prints the op's outcome, one line: how many of the finite points it
asked the step about were turned, with what the step says of them, then the
points whose normal it left unchanged and why, those left as they were (a
refusal, or no bitmap to render), the points at infinity it skipped, and the
median turn. A count of zero is left out. The masked-plane normal, the default,
says how many of the turned points have the Grown Plane stage's answer, since
their masked fit took no step, and how many points neither stage found a plane
for:

```
  265 of 266 finite points turned, 17 of them by Grown Plane alone, 1 point left its normal unchanged (1 with no plane found), 14 points at infinity skipped, median turn 14.3°
```

`grown_plane_normal` says how many it turned with low confidence:

```
  264 of 266 finite points turned, 172 of them with low confidence, 2 points left their normal unchanged (1 with no view joined, 1 with a large turn on weak evidence), 14 points at infinity skipped, median turn 16.9°
```

`pairwise_flow_normal` says how many it turned from a **single pair**, and which
normals are **undetermined** or **unstable** (the glossary's words):

```
  180 of 266 finite points turned, 10 of them from a single pair, 86 points left their normal unchanged (79 undetermined, 7 unstable), 14 points at infinity skipped, median turn 12.9°
```

In a reconstruction that holds patch surfaces, the line also counts the points
that the masked-plane normal gave a measured patch surface, or the measured
patch surfaces that another op discarded. The report behind the line, with the
mean agreement of the turned points and which were read by colour, is the
`values` of `sfmtool.ops.run`
([refine-normals.md](../../../core/bench/refine-normals.md#python-binding)).

The three lines are the seoul_bull
ground truth's. Through the binding on a 32-thread machine, the run on that
file took 5.8 s with the masked-plane normal and 1.4 s with the grown plane,
each the median of three runs, and on one thread, over every eighth point,
0.17 s and 0.045 s per finite point
([refine-normals.md](../../../core/bench/refine-normals.md) § "Run time");
with the pairwise-flow normal it takes about 57 s on that file on the same
machine.

## Progress and Ctrl-C

While the run goes, `_poll_counts` (in
[_progress.py](../../../../src/sfmtool/_progress.py)) reads the newest count
the `sfmtool.progress.Progress` the step hands the run has
collected every 5 s, and prints how many of the photographs it has read, and
then how many of the points it has counted, those at infinity included:

```
    12/17 images (70%)
    50/280 points (17%)
```

A run shorter than 5 s prints no such line. Ctrl-C stops the run: the binding
runs Python's signal handlers every 50 ms while it waits for the points
([refine-normals.md](../../../core/bench/refine-normals.md) § "Python
binding"), the `KeyboardInterrupt` cancels the run within a part of one
point's step per worker, and `sfm xform` prints `Aborted!`, exits with status
1 and writes nothing. On the seoul_bull ground truth with the pairwise-flow
normal, a SIGINT raised 12 s into the run ended the process 0.2 s later.

## Ordering and interactions

`--refine-normals` runs at its place in the command line, like every `xform`
operation.

- **After `--bundle-adjust`** it turns the patches against the adjusted poses
  and points; bundle adjustment does not turn them afterward. Both orders are
  allowed.
- **A global similarity** (`--rotate`, `--translate`, `--scale`) moves points
  and poses together, so the photographs agree on the same planes and the order
  does not change the result.
- **Repeating it** is not idempotent: a second `--refine-normals` starts each
  point from the normal the first wrote. It starts from the same keypoints,
  since neither run moves one.
- **The keypoints are trusted.** Every op reads the stored keypoints as
  they are, so on a reconstruction whose keypoints may be off,
  `--refine-keypoints` or `--localize-keypoints` comes first.
- **Bitmaps.** To refine and end with bitmaps on a reconstruction that has
  none, follow it with `--add-patch-bitmaps`, or put `--add-patch-bitmaps`
  before it so that the turned points' bitmaps are rendered again by the run.

## Testing

[`tests/xform/test_refine_normals.py`](../../../../tests/xform/test_refine_normals.py)
checks the option's value: bare is the masked plane, an op is named with and
without settings, written separated or joined on the command line, a key with
no op is the default op's, a setting reaches the step, and an old method name, an
unknown key, a value of the wrong type or range, a repeated key and a key with
no value are usage errors that name the key, refused on the command line
before the reconstruction is loaded; what `--op-help` prints; on two points of
the seoul_bull ground truth, one of them at infinity, that the pairwise-flow
normal turns the finite normal to a normal other than the grown plane's, moves
no point, skips the point at infinity and prints the op's outcome; that the
transform's progress counter reaches every point; that a SIGINT raised once a
pairwise-flow run over the ground truth has counted a point aborts the command
with nothing written; on every eighth point of the seoul_bull ground truth with
`grown_plane_normal`, that the finite points' normals turn while no position,
keypoint or track moves, that the points at infinity keep their normals and
colours, and that the run prints the op's outcome; on the same points with the
colour model calibrated, that the masked-plane normal reads them by colour with
`colour_reading=on` alone, which finds other normals; on two points at infinity,
that the step returns the reconstruction it was given and prints its line; on an
embedded-patches
conversion of the seoul_bull workspace, that a reconstruction without bitmaps
gets none and one with bitmaps has the rewritten points' bitmaps rendered again
and the others kept; a missing image; the `--to-embedded-patches
--refine-normals` chain, which runs the masked-plane normal and prints the
outcome; a bare option before another; and the refusals of a `sift_files` input
and of the wrong chain order.
[`tests/xform/test_observation_readings_writers.py`](../../../../tests/xform/test_observation_readings_writers.py)
checks that only the rewritten points' observations are measured, and
[`tests/xform/test_stored_references.py`](../../../../tests/xform/test_stored_references.py)
that a stored reference observation is kept, that a point the run does not
rewrite keeps its bitmap, and that dropping and adding the bitmaps gives the
rewritten points the same bitmaps.
The text form over every setting of an op is checked in Rust, against the
JSON form, on a test op with settings of every field type
([text_form_round_trip.rs](../../../../crates/sfmtool-params/tests/text_form_round_trip.rs)),
and its reading to the three steps in
[normal_text_form.rs](../../../../crates/sfmtool-ops/tests/normal_text_form.rs).

## Non-goals

- **A subset of points.** The run refines every finite point; the binding's
  `point_indexes` is not exposed.
- **Moving a keypoint or a point.** Relocalizing the keypoints against the
  turned patches is `--refine-keypoints`, or the viewer's *Refit All Points*.
