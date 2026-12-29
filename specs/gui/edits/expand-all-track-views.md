# Expand All Track Views

An action on a reconstruction's row in the Scene Graph of SfM Explorer, sfmtool's
desktop viewer, that makes the tracks of the reconstruction longer. Each point of
a reconstruction that stores patches has a track, the list of images that observe
the point, and a solve often leaves out images that see the same piece of surface.
The action adds to every point an observation in each image that sees the point's
patch and that the track's thresholds take in, as Track View's *Geometry Search*
and descriptor search followed by *Commit* do for one track with every observation
kept. The images come from two sources, each with a switch: the reconstruction's
geometry, and its SIFT index ([../sift-index.md](../sift-index.md)), which the run
builds where the workspace has none. No observation a point has is removed or moved, and no point, patch
or camera moves. It opens a dialog of the run's settings, runs on a worker thread,
can be cancelled, and installs the answer as the node's next **version**, which an
undo steps back out of.

Related specs:
[../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
(the run underneath: what one point's expansion is, the points that are
skipped, the write), [../../ops.md](../../ops.md) (the op Expand All Track
Views, whose params the dialog and the wire's tool read),
[refine-all-normals.md](refine-all-normals.md) (the other entry whose op reads
photographs), [../scene-graph.md](../scene-graph.md) (the reconstruction row's menu),
[../background-tasks.md](../background-tasks.md) (the worker),
[../track-view.md](../track-view.md) (the bench's *Geometry Search* and
*Commit*, for one track), [../mcp-server.md](../mcp-server.md) §
"`expand_all_track_views`" (the wire),
[../property-sheet.md](../property-sheet.md) (the form the dialog draws),
[README.md](README.md) (the other edit families).

---

## Purpose

Track View's *Geometry Search* finds, for one track, the images that see its
patch and that the track does not observe, and the evaluation that follows
takes in the ones that clear the track's thresholds, but it costs several
gestures per point. This entry does it for every point at once.

---

## Invocation

Right-click a reconstruction's row in the Scene Graph and choose `Expand All
Track Views...`, which opens [the settings dialog](#the-settings-dialog); the
dialog's `Run` starts the run. The whole-reconstruction entries read `Bundle
Adjust...`, `Retriangulate All Points ▸`, `Refit All Points`, `Refine All
Normals ▸`, `Fill Surface Gaps`, `Expand All Track Views...`, `Prune Covered
Observations...`. It sits directly under `Fill Surface Gaps` and above `Prune
Covered Observations...`: the first adds points, this adds observations to the
points there are, and the prune retires observations. The right-click is G3
of [../interaction-rules.md](../interaction-rules.md): the entry acts on the
node the menu was opened on, not on the selection, so the panel reports it, as
the entry of any op, as `SceneGraphResponse::open_op_settings`, the node with the
op, and `dock.rs` answers with `AppState::open_op_settings`. Its hover text is the
op's doc and how every op runs:

> For each point, find the images that see its patch and that its track does
> not observe, and add an observation in each one that the track's thresholds
> take in. The images come from the geometry, from the workspace's SIFT index,
> or from both. No observation a point has is removed or moved. A run that adds
> none leaves the reconstruction unchanged. Opens its settings first. Runs on a
> worker thread, as one version, and can be cancelled; Undo (Ctrl+Z) takes the
> version back.

When the run cannot start, the entry is greyed, with the reason as hover
text, by the function that every op's entry asks, `state::edits::op_refusal`
([`run_op.rs`](../../../crates/sfm-explorer/src/state/edits/run_op.rs)),
which the dialog, the wire's tool and the start of the run ask too. The reasons
after the first two are the op's own (`DynOp::check`), the run's refusals
of a reconstruction
([../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
§ "The run"):

1. an operation is already running on the node (the busy sentence);
2. a camera model proposal is open on the node (*"Apply or cancel the camera
   model proposal first."*), which the menu passes in with the busy one;
3. the observations carry no inline keypoint (a `sift_files` reconstruction):
   *"Expanding the track views needs an embedded_patches reconstruction; this
   one's observations are .sift features, so convert it to embedded patches
   first."*;
4. the points carry no patch frame: *"The points carry no patch frame to project
   into the images."*;
5. no image carries a pose.

Whether every photograph can be read is not asked by the gate, which runs
every frame the menu is open; the operation refuses it on the worker, as a
failed entry.

Over MCP the same action is `expand_all_track_views`, whose arguments beside
the node's label are the op's params. It defers to the worker and comes back
with the version.

### The settings dialog

The entry opens a dialog, *Expand All Track Views*, in which the reviewer
changes any setting of the run before it starts. It is a settings dialog
([../property-sheet.md](../property-sheet.md#the-settings-dialog)), whose
window, height, buttons and keys are the same in every such dialog, and it is
the one that every op has
([../property-sheet.md](../property-sheet.md#the-dialog-of-an-op)), so its words
and the check of its settings are the op's. From the top it holds the first
sentence of the op's doc and a line that names the node, the
[property sheet](../property-sheet.md) of the op's params
(`ExpandTrackViewsOptions`), and `Run` and `Cancel`.

The params are one group of settings per source of views, and the sheet
draws a group as a section that is closed until it is opened. There are two
sources, so the sheet holds two sections: *Geometry*, with the source's
switch, *Enabled*, and, while the switch is on, its two bars, *Min relative
zncc* and *Min relative zncc long move*; and *SIFT index*, with its switch,
*Enabled*, and, while the switch is on, *Constellation target* and *Min
inliers*, the descriptor search's settings. The dialog is as high as its
settings need, by the rule of every settings dialog: 620 points wide, with
room for the text at the top, the section's label, three spare lines and the
buttons while the section is closed, and higher by its settings once it is
opened. Where the window is too small for them the settings scroll, and the
buttons stay in sight below them.

**`Run` sends the params the sheet holds.** Its answer is the op with those
settings, and it goes to `AppState::start_op`, which the wire's tool also calls,
so what follows, the job, the version and the Action Log entry, is the same. A
Move Camera lock held on the node is ended first
([move-camera.md](move-camera.md)), so the run reads the pose the hand left.

**`Run` is greyed while something is wrong**, and the line above the buttons
says what, first the gate's sentence, the one that greys the menu entry, and
then the first setting at fault. The settings are checked against their
schema and by the op's own check (`ExpandAllTrackViews::check_params`), which
reads nothing of the reconstruction, so what the worker would refuse is
refused here. With both sources switched off no source of views is on, and
the line reads *"Cannot run. geometry.enabled: no source of views is switched
on, so there is nothing to ask for views; switch one on"*. A typed value
that a setting cannot hold is not taken, as in every settings dialog.

**The settings are kept for the session**, after `Run` or `Cancel`, one set
for every reconstruction. They are not written to disk, as the other dialogs'
are not.

Enter runs and Escape cancels, as in the other dialogs, except while a box is
being typed into: there they end the typing. The dialog closes when its node
is closed. There is one dialog: the entry of another node, chosen while it is
up, moves it to that node. No MCP tool opens it, as none opens the Bundle Adjust dialog:
`expand_all_track_views` takes the same settings.

---

## Mechanism

The operation is `Operation::EXPAND_ALL_TRACK_VIEWS` (`Expand all track
views`, cancellable, `Kind::Edit`, on the slow queue, locking the node),
started by `AppState::start_op`, as every op that edits a reconstruction is
([../../ops.md](../../ops.md) § "The surfaces").
It is on the slow queue for the reason Refit All Points and Refine All
Normals are: a run renders every point's patch in every image that could see
it, which on a reconstruction of real size takes far longer than a person
waits for a bench step. On the GUI thread the start asks the gate, clones the value
at the cursor and takes a handle of the node's workspace cache. On the worker the job
runs the op, `ExpandAllTrackViews::run` ([../../ops.md](../../ops.md)), with that cache
and the params, and the op

1. **asks the cache for the SIFT index** where the params switch it on, in a `find the
   SIFT index` phase, and the cache builds what is missing of it;
2. **asks it for the photographs** of **every image** of the node, since a point's
   search renders its patch in each image that could see it, not only in the images
   its track observes. They are decoded in a `decode images` phase, and a photograph
   that cannot be read **fails the run** with *"Cannot read <image>."*,
   pushing no version;
3. folds the overlay in where it is not empty, in a `materialise` phase, and expands the
   tracks, in the stages `expand track views`, which counts the points, and `write
   back`. A `read regions` phase after them notes how the run's
   reads reached their pixels ([../bench.md](../bench.md) § "The two steps
   that read photographs").

**The SIFT index is the one the workspace has of the node's images**, asked for on the
worker as the run runs
([../sift-index.md](../sift-index.md#when-it-is-looked-for-again)), so a run that waited
behind a build of that index asks it. The images that have no `.sift` file are extracted
first, in the phase `build SIFT features`, and an index that is not there is built, in the
phase `build SIFT index`
([../../core/workspace/workspace-cache.md](../../core/workspace/workspace-cache.md#the-sift-index)).
While one of the two is open the queue's line names it in place of the operation
([../background-tasks.md](../background-tasks.md#running)). Both write files in the
workspace and no version, so an undo of the run leaves them. A `.sift` file or an index
file that cannot be read, or a photograph missing for an extraction, fails the run. So does
a node that records another feature tool than `sfmtool` and has none of its `.sift` files,
in the sentence of
[../index-files.md § "Naming the first missing step"](../index-files.md#naming-the-first-missing-step).
Where there is still no index the cache answers with the reason (`SiftIndexAbsent`):
`NoFeatures`, as where the record holds version 1 settings, or `NotWritable`. This is not a
refusal, the run asks the geometry alone, and the sentence says the index was not
asked and why. With the geometry switched off as well, such a run asks no source
and changes nothing. With the index's source switched off the run does not look for
one, builds nothing and reads no keypoints.

A build has the first three quarters of the bar. What is left, all of it where nothing
is built, splits 1 : 9 between the decode and the rest. The job answers with
`Finished::RanOp`, made from the op's output, a `Replaced<EditedReconstruction>`:
`Next`, with the value and the fold's map, since the run itself moves no index, or
`Unchanged`, which the op gives for a run that added no observation. The op's
`OpError::Cancelled` is answered with `Finished::Cancelled`.

The cancel flag is read in front of the decode, between the photographs,
after the decode, and by the core function in front of each stage and of each
point and inside the point's steps
([../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
§ "The run"). A cancelled run pushes no version.

The run time on the checked-in reconstructions is not measured
([../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
§ "The run").

---

## The version

| | Every point |
|---|---|
| Version label | `Expanded the track views of seoul_bull` |
| Entry | that label, then the op's sentence of the counts, then the serials |

One version, a bulk edit with a new base and an empty overlay, pushed by the
frame that polls the finished task, as for Refine All Normals: the run moves
no index, so the selection stays on its point, and what the panels cached
about each point's observations is dropped off `Polled::installed`. The bench
is not touched.

**Undo** (Ctrl+Z) steps back to the version before, which holds every track
as it was; Redo steps forward again.

**The label and the entry's sentence are the op's**, from
`ExpandAllTrackViews::text` ([../../ops.md](../../ops.md) § "Why it is shaped
this way"): the viewer puts the node's name in the label, joins the two with
a colon and writes no word of either. The sentence says what the run did,
each count one of the op's values (`ExpandTrackViewsReport`):

```text
Expanded the track views of seoul_bull: added 3 observations to 2 of 4 points
(6 candidates): 1 from the geometry, 1 from the SIFT index and 1 from both,
which disagreed on 0 candidates; geometry search: 1 moved 2.4 texels, 2 refused
at the edge of the search; skipped: 1 no observations, 2 no patch
frame, 1 search refused, 1 evaluation refused, 1 observation turned out,
1 no bitmap, 1 commit refused (v3 → v4)
```

In order: the observations added (`added`); the points that gained one
(`expanded`) out of the points the sources were asked about (`searched`); the
candidate images the sources admitted (`candidates`), of which the
evaluation took in the ones added; the sources asked, which with both is the
observations added in images only the geometry proposed or the two placed
apart, in images only the index proposed and in images the two agreed on,
and the images the two placed apart, with one is
`, all from the geometry` or `, all from the SIFT index`, and for an index
that is switched on and absent ends `; the SIFT index was not asked: no image has a
.sift file` or `it cannot be written in the workspace`; what the geometry search's
placement of the candidates did (`added_moved`, `largest_move_px` and
`refused_at_edge`), in the words of *Geometry Search*'s own sentence, left out
where nothing moved and nothing was refused; how many of the index's added
observations moved from the pixels its warps give and how far
(`added_sift_index_moved` and `largest_sift_index_move_px`), as `; descriptor
search: 1 moved 3.1 texels`, left out where none did; and the points skipped
(`skipped`), by reason, a reason with no point left out, and the whole
clause left out where no point was skipped. The reasons are those of
[../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
§ "Points that are skipped". The sentence does not name the settings of the
run.

A run that **adds no observation** pushes a version too, so that one Undo takes
back one run whatever it found. The version shares the reconstruction of the
version before it, and its label is the whole sentence, which then begins `added 0
observations to 0 of …`, so the Edit History panel says that nothing was added.
Pending point edits stay pending, the selection stays, and a node that was clean
stays clean. Whether a run added none is the op's to say, by an `Unchanged`
output. A **cancelled** run pushes no version and writes one
failed entry, `Expand all track views of seoul_bull cancelled`. A
**refusal**, from the gate or on the worker, pushes no
version and writes one failed entry beginning `Expand all track views of
seoul_bull refused:`. Settings the op does not take never reach a run: the dialog
greys `Run`, and the wire's tool refuses them in its parse.

What became of each point is kept with the version, and the wire's
`get_op_values` reads it ([../mcp-server.md](../mcp-server.md) §
"`get_op_values`").

---

## Testing

The core function's tests are
[../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
§ "Testing" and the op's are [../../ops.md](../../ops.md) § "Testing"; what is
tested here is the wrapping, in
[`run_op/tests/expand_all_track_views.rs`](../../../crates/sfm-explorer/src/state/edits/run_op/tests/expand_all_track_views.rs),
over the op's tests' input: six points of the seoul_bull ground truth with
one observation taken out of three of the tracks, read in place with its
photographs and never written: the test gives the workspace a cache that builds nothing.

- **The run pushes one version with a new base**, an empty overlay, the same
  point count, the label `Expanded the track views of <node>`, a selection
  that did not have to move, and an entry whose counts are the value's: every
  observation the input had is in the output, the output holds as many more
  as the entry says were added, to as many points as it says, and a shortened
  track gained back its image. **A second run adds nothing**, pushes a version
  with the same base and says so in an entry that is not a failure. **Undo** of
  each returns the base the node had.
- **The values are kept with the version**: the totals, the count of the points'
  statuses, and each point's status, which for a shortened track names the image
  given back.
- **The setting reaches the run**: at a bar of 1 the entry counts fewer
  candidates than at a bar of 0.
- **A pending point edit is folded in**, and the selection follows the fold,
  by the map in the op's output.
- **What a run loads**: the look for the index, the decode, the merge of a pending
  edit, the two stages and `read regions` are the phases of the job, in that order, and
  the version and the sentence are what core's expansion gives on the merged value with
  the photographs decoded beforehand. An index that is missing is built in a phase
  between the look and the decode.
- **A cancel inside the op**, set as the run enters `expand track views`,
  ends the job as `Finished::Cancelled`.
- **A photograph that cannot be read** fails the run and names the image,
  also one no track observes.
- **A node with no inline keypoints** is refused in the sentence the greyed
  entry carries.
- **A node of another feature tool with no `.sift` file** fails, naming the tool, and
  pushes no version, and with the index's source switched off it runs on the geometry.
- **A node with a SIFT index**, the SIFT index's own fixture in a temporary
  directory, gives the run its index: with the index the one source on, the run
  has candidates. After a `.sift` file is extracted again, and after the index file is
  deleted, the run builds the index and the node's row has it. With a `.sift` file that cannot be read, a run that asks the index fails
  and names the file, a run with that source switched off reads no keypoints and
  finishes, and a cancel as the look starts ends the run before a photograph is decoded.
  What the op does
  with each is tested with the op ([../../ops.md](../../ops.md) § "Testing").
- **A node with photographs and no features** has its `.sift` files and its index once a
  run has ended, here a run that failed, and the panels read its files again
  ([`sift_files/tests.rs`](../../../crates/sfm-explorer/src/sift_files/tests.rs)).
- **The label and the sentence** are tested with the op, in
  [`run_contract.rs`](../../../crates/sfmtool-ops/tests/run_contract.rs)
  ([../../ops.md](../../ops.md) § "Testing").
- **The Scene tree entry**
  ([`scene_graph/tests.rs`](../../../crates/sfm-explorer/src/scene_graph/tests.rs))
  is live on an embedded_patches node with frames, drawn directly under `Fill
  Surface Gaps` and above `Prune Covered Observations...`; it reports the node
  the menu was opened on while another is selected, the dialog opens on that
  node, and nothing starts. It is drawn and dead, with the gate's sentence,
  on a `sift_files` node, a node with no frames and a busy node.
- **The dialog**
  ([`op_settings_prompt/tests/expand_all_track_views.rs`](../../../crates/sfm-explorer/src/op_settings_prompt/tests/expand_all_track_views.rs)):
  it starts at the op's defaults with the geometry's section closed until it is
  opened, and is higher while it is open; the SIFT index's section holds its
  switch and its two settings; a setting made is kept after `Cancel`;
  `Run` starts the op on a node with its photographs, which lands as a version;
  it runs with one source switched off, and `Run` is refused with both switched
  off, with the first switch's path in the line above the buttons and the bar off
  the form; and in a small window
  the buttons keep their place inside the window. What the dialog of every op
  does is tested on Prune Covered Observations ([../../ops.md](../../ops.md) §
  "Testing").
- **The operation is cancellable**, held to its claim by the test that
  cancels every operation declaring so
  ([`background/tests.rs`](../../../crates/sfm-explorer/src/background/tests.rs)).
- **The wire**: `expand_all_track_views` defers to the worker under the
  operation's name and comes back with the version, whose report gives the
  observations the value gained and whose values count them and the points'
  statuses, and a second call answers with a version of the same reconstruction
  and `changed: false`; its settings parse to the op's
  params, with a setting left out at its default, and a setting the op does
  not take, a key it does not have and every source switched off are refused
  at the parse by the setting's path; it is refused at once on a node with no
  patch frames; and its schema is the op's params' own
  ([`mcp/tests/edit.rs`](../../../crates/sfm-explorer/src/mcp/tests/edit.rs),
  [`mcp/tests/catalog.rs`](../../../crates/sfm-explorer/src/mcp/tests/catalog.rs)).

---

## Non-goals

- **Building the cluster patches.** The run reads none. The steps that read them
  make them ([../index-files.md](../index-files.md)).
- **Extracting features of another tool than `sfmtool`.** A run with the index's source on
  fails where a node records such a tool and has none of its `.sift` files, and *Switch SIFT
  Extraction to sfmtool* is an edit of its own
  ([../index-files.md](../index-files.md#switching-the-sift-extraction)).
- **Fitting the added keypoints.** An added observation's keypoint is the
  projection of the patch centre or the pixel the index's match gives, and the
  point is not triangulated again. A
  reviewer who wants the added keypoints localized and the points solved with
  them runs `Refit All Points` afterwards.
- **Removing an observation.** An observation the track's thresholds would
  turn out is kept; removing observations is `Prune Covered Observations...`
  and the bench.
- **Expanding the selection or a list of points.** The run is over every
  point; one point is *Geometry Search* and *Commit* on the bench.
- **Going ahead without a photograph.** A photograph that cannot be read
  fails the run.
