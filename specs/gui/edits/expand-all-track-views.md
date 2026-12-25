# Expand All Track Views

An action on a reconstruction's row in the Scene Graph of SfM Explorer,
sfmtool's desktop viewer, that makes the tracks of the reconstruction longer.
Each point of a reconstruction that stores patches has a track, the list of
images that observe the point, and a solve often leaves out images that see
the same piece of surface. The action adds to every point an observation in
each image that sees the point's patch and that the track's thresholds take
in, as Track View's *Geometry Search* and descriptor search followed by
*Commit* do for one track with every observation kept. The images come from
two sources, each with a switch: the reconstruction's geometry, and its SIFT
index ([../sift-index.md](../sift-index.md)) where the node has a current
one. No observation a point has is removed or moved,
and no point, patch or camera moves. It opens a dialog of the run's settings,
runs on a worker thread, can be cancelled, and installs the answer as the
node's next **version**, which an undo steps back out of.

Related specs:
[../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
(the run underneath: what one point's expansion is, the points that are
skipped, the write), [../../ops.md](../../ops.md) (the op Expand All Track
Views, whose params the dialog and the wire's tool read),
[refine-all-normals.md](refine-all-normals.md) (the entry this one is built
as), [../scene-graph.md](../scene-graph.md) (the reconstruction row's menu),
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
node the menu was opened on, not on the selection, so the panel reports it as
`SceneGraphResponse::expand_all_track_views`, and `dock.rs` answers with
`AppState::open_expand_all_track_views`. Its hover text:

> Add to every point an observation in each image that sees its patch and
> that its track's thresholds take in, as Track View's Geometry Search and
> descriptor search do with every observation kept, as one version. Opens the
> run's settings first. Removes and moves no observation, and moves no point
> and no camera. Reads the photograph of every image, and asks the node's SIFT
> index where it has a current one. Runs on a worker thread and can be
> cancelled; Undo (Ctrl+Z) removes the added observations.

When the run cannot start, the entry is greyed, with the reason as hover
text, by one function, `state::edits::expand_refusal`
([`expand_all_track_views.rs`](../../../crates/sfm-explorer/src/state/edits/expand_all_track_views.rs)),
which the menu entry, the dialog, the wire's tool and the operation itself
all ask. Its reasons and their order are Refit All Points'
([refit-all-points.md](refit-all-points.md) § "Invocation"), asked through
the gate the two share (`whole_value_bench_refusal` in
[`refit_all_points.rs`](../../../crates/sfm-explorer/src/state/edits/refit_all_points.rs)),
with sentences that name this entry's work. They are the run's own refusals
of a reconstruction
([../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
§ "The run"):

1. an operation is already running on the node (the busy sentence);
2. a camera model proposal is open on the node (*"Apply or cancel the camera
   model proposal first."*), which the menu passes in with the busy one;
3. the observations carry no inline keypoint (a `sift_files` reconstruction):
   *"This reconstruction's observations are .sift feature indexes with no
   inline keypoints, and an added observation is a keypoint at the projection
   of its point's patch. Convert to Embedded Patches first."*;
4. the points carry no patch frame: *"This reconstruction's points carry no
   patch frame to project into the images."*;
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
window, height, buttons and keys are the same in every such dialog; its own
part, its words and the check of the params, is
[`expand_all_track_views_prompt.rs`](../../../crates/sfm-explorer/src/expand_all_track_views_prompt.rs).
It is opened by `AppState::open_expand_all_track_views` on the node the menu
was opened on, and drawn each frame by
`AppState::show_expand_all_track_views`, which also starts the run it answers
with. From the top it holds a line that names the node, the
[property sheet](../property-sheet.md) of the op's params
(`ExpandTrackViewsOptions`), and `Run` and `Cancel`. No setting is named in
the dialog's code: the sheet draws each from the params' schema.

The params are one group of settings per source of views, and the sheet
draws a group as a section that is closed until it is opened. There are two
sources, so the sheet holds two sections: *Geometry*, with the source's
switch, *Enabled*, and, while the switch is on, its bar, *Min relative zncc*;
and *SIFT index*, with its switch, *Enabled*, and, while the switch is on,
*Constellation target* and *Min inliers*, the descriptor search's settings.
The dialog is as high as its settings need, by the rule of every settings
dialog: 620 points wide, with room for the node's line, the section's label,
three spare lines and the buttons while the section is closed, and higher by
the two settings once it is opened. Where the window is too small for them the
settings scroll, and the buttons stay in sight below them.

**`Run` sends the params the sheet holds.** Its answer is an
`ExpandTrackViewsOptions`, and it goes to
`AppState::start_expand_all_track_views`, which the wire's tool also calls,
so what follows, the job, the version and the Action Log entry, is the same.

**`Run` is greyed while something is wrong**, and the line above the buttons
says what, first the gate's sentence, the one that greys the menu entry, and
then the first setting at fault. The settings are checked against their
schema and by the op's own check (`ExpandAllTrackViews::check_params`), which
reads nothing of the reconstruction, so what the worker would refuse is
refused here. With both sources switched off no source of views is on, and
the line reads *"Cannot run. geometry.enabled: No source of views is switched
on, so there is nothing to ask for views. Switch one on."*. A typed value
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
started by `AppState::start_expand_all_track_views` with the job
`AppState::expand_all_track_views_job`, both in
[`expand_all_track_views.rs`](../../../crates/sfm-explorer/src/state/edits/expand_all_track_views.rs).
It is on the slow queue for the reason Refit All Points and Refine All
Normals are: a run renders every point's patch in every image that could see
it, which on a reconstruction of real size takes far longer than a person
waits for a bench step. The job is Refine All Normals' with the core call
swapped for the op ([refine-all-normals.md](refine-all-normals.md) §
"Mechanism"): on the GUI thread it asks the gate, checks the params with the
op's own check, clones the value at the cursor and builds a `ViewSources`
naming **every image** of the node, since a point's search renders its patch
in each image that could see it, not only in the images its track observes;
on the worker it

1. **decodes the photographs** in a `decode images` phase, and a photograph
   that cannot be read **fails the run** with *"Cannot read <image>."*,
   pushing no version;
2. runs the op, `ExpandAllTrackViews::run`
   ([../../ops.md](../../ops.md)), on the value at the cursor with the params
   and with the op's resources: every photograph (`AllPhotographs`) and,
   where the params switch the SIFT index on, the index. The op
   folds the overlay in where it is not empty, in a `materialise` phase, and
   its stages (`expand track views`, which counts the points, and `write
   back`) nest under the operation's. The job runs the op with a region pool
   it makes for the call; a `read regions` phase after it notes how the run's
   reads reached their pixels ([../bench.md](../bench.md) § "The two steps
   that read photographs").

**The SIFT index is the one the node holds open**
([../sift-index.md](../sift-index.md)), as it stands when the job is made.
A node with a current index gives the run its forest, and the worker reads
every image's `.sift` keypoints for it (`read_sift_index_keypoints`), where
a file that cannot be read fails the run. A node with no index, or with a
stale one, gives the run the reason (`SiftIndex::Absent`, `NoFile` or
`Stale`): this is not a refusal, the run asks the geometry alone, and the
sentence says the index was not asked and why. With the geometry switched
off as well, such a run asks no source and pushes no version. The job builds
no index and opens no file; with the index's source switched off it does not
look at the node's index.

The bar splits 1 : 9 between the decode and the rest. What the job answers
with follows the op's output (`ReconstructionOutput`), and the job has no
rule of its own for it. `Next` is answered with `Finished::Produced`, whose
value is the output's reconstruction and whose `map` is the output's: the
fold's, since the run itself moves no index. `Unchanged`, which the op gives
for a run that added no observation, is answered with `Finished::NoChange`
and the sentence. The op's `OpError::Cancelled` is answered with
`Finished::Cancelled`.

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
which disagreed on 0 candidates; skipped: 1 no observations, 2 no patch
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
that is switched on and absent ends `; the SIFT index was not asked: there
is no index file` or `the index file is stale`; and the points skipped
(`skipped`), by reason, a reason with no point left out, and the whole
clause left out where no point was skipped. The reasons are those of
[../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
§ "Points that are skipped". The sentence does not name the settings of the
run.

A run that **adds no observation** pushes no version and writes the same
sentence, which then begins `added 0 observations to 0 of …`, as an entry
that is not a failure; a version for it could not be told from one that
changed the value. Whether a run added none is the op's to say: the job
pushes no version where the op's output is `Unchanged`. A **cancelled** run pushes no version and writes one
failed entry, `Expand all track views of seoul_bull cancelled`. A
**refusal**, from the gate, of the settings or on the worker, pushes no
version and writes one failed entry beginning `Expand all track views of
seoul_bull refused:`; a refusal of the settings names the setting by its
path, as *"`geometry.enabled`: no source of views is switched on, so there is
nothing to ask for views; switch one on"*.

---

## Testing

The core function's tests are
[../../core/bench/expand-track-views.md](../../core/bench/expand-track-views.md)
§ "Testing" and the op's are [../../ops.md](../../ops.md) § "Testing"; what is
tested here is the wrapping, in
[`expand_all_track_views/tests.rs`](../../../crates/sfm-explorer/src/state/edits/expand_all_track_views/tests.rs),
over the op's tests' input: six points of the seoul_bull ground truth with
one observation taken out of three of the tracks, read in place with its
photographs and never written.

- **The run pushes one version with a new base**, an empty overlay, the same
  point count, the label `Expanded the track views of <node>`, a selection
  that did not have to move, and an entry whose counts are the value's: every
  observation the input had is in the output, the output holds as many more
  as the entry says were added, to as many points as it says, and a shortened
  track gained back its image. **A second run adds nothing**, pushes no
  version and says so in an entry that is not a failure. **Undo** returns the
  base the node had.
- **The setting reaches the run**: at a bar of 1 the entry counts fewer
  candidates than at a bar of 0.
- **A pending point edit is folded in**, and the selection follows the fold,
  by the map in the op's output.
- **A cancel inside the op**, set as the run enters `expand track views`,
  ends the job as `Finished::Cancelled`.
- **A photograph that cannot be read** fails the run and names the image,
  also one no track observes.
- **A node with no inline keypoints** is refused in the sentence the greyed
  entry carries.
- **Every source switched off** is refused before anything starts, by the
  path of the first switch, as a failed entry.
- **A node with no SIFT index** runs on the geometry, and its entry says the
  index was not asked because there is no index file.
- **A node with a current SIFT index**, the SIFT index's own fixture in a
  temporary directory, gives the run its index: with the index the one
  source on, the run has candidates. After a `.sift` file is extracted again
  the node's index is stale, and the run says so, asks no source and pushes
  no version. What the op does with each is tested with the op
  ([../../ops.md](../../ops.md) § "Testing").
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
  ([`expand_all_track_views_prompt/tests.rs`](../../../crates/sfm-explorer/src/expand_all_track_views_prompt/tests.rs)):
  the geometry's section is closed until it is opened, and the dialog is
  higher while it is open; the SIFT index's section holds its switch and its
  two settings; `Run` with nothing set
  gives the op's default params; after an edit it gives the setting made,
  also after `Cancel`, and Enter runs; it runs with one source switched off
  and is refused, by its button and by
  Enter, with both switched off, with the first switch's path in the line
  above the buttons and the bar off the form, and in the gate's sentence
  while the node is busy and on a node with no inline keypoints; Enter and
  Escape in a box leave the dialog up; it closes with its node; the entry of
  another node moves it there with the settings made; and in a small window
  the buttons keep their place inside the window.
- **The operation is cancellable**, held to its claim by the test that
  cancels every operation declaring so
  ([`background/tests.rs`](../../../crates/sfm-explorer/src/background/tests.rs)).
- **The wire**: `expand_all_track_views` defers to the worker under the
  operation's name and comes back with the version, whose report gives the
  observations the value gained, and a second call answers with the version
  the node stands at and `changed: false`; its settings parse to the op's
  params, with a setting left out at its default, and a setting the op does
  not take, a key it does not have and every source switched off are refused
  at the parse by the setting's path; it is refused at once on a node with no
  patch frames; and its schema is the op's params' own
  ([`mcp/tests/edit.rs`](../../../crates/sfm-explorer/src/mcp/tests/edit.rs),
  [`mcp/tests/catalog.rs`](../../../crates/sfm-explorer/src/mcp/tests/catalog.rs)).

---

## Non-goals

- **Building or opening an index for the run.** The run asks the index the
  node holds, and says so where there is none or it is stale. *Build Index
  Files* builds one ([../index-files.md](../index-files.md)).
- **Fitting the added keypoints.** An added observation's keypoint is the
  projection of the patch centre, and the point is not triangulated again. A
  reviewer who wants the added keypoints localized and the points solved with
  them runs `Refit All Points` afterwards.
- **Removing an observation.** An observation the track's thresholds would
  turn out is kept; removing observations is `Prune Covered Observations...`
  and the bench.
- **Expanding the selection or a list of points.** The run is over every
  point; one point is *Geometry Search* and *Commit* on the bench.
- **Going ahead without a photograph.** A photograph that cannot be read
  fails the run.
