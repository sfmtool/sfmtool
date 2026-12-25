# Refine All Normals

An action on a reconstruction's row in the Scene Graph that turns the patch of
every finite point of the reconstruction to face along the surface the
photographs show, as Track View's *Grown Plane Normal*, *Pairwise Flow
Normal* or *Masked Plane Normal* followed by *Commit* does for one track with every observation kept: a
plane is fitted to the photographs each point is seen in, by the step the
reviewer chose, the patch is turned to it about its centre, its stored bitmap
is rendered again, and each observation's readings are taken again. No point's
centre moves, no keypoint moves, and points at infinity are skipped. It runs on
a worker thread, can be cancelled, and installs the answer as the node's next **version**, which an undo steps back
out of. No camera and no lens moves.

Related specs:
[../../core/bench/refine-normals.md](../../core/bench/refine-normals.md) (the
operation underneath: the per-point steps, the rule for points at infinity and
for held and ranged points, the write and its measured run time),
[refit-all-points.md](refit-all-points.md) (the entry above it, which this one
is built as), [../scene-graph.md](../scene-graph.md) (the reconstruction row's
menu), [../background-tasks.md](../background-tasks.md) (the worker),
[../track-view.md](../track-view.md) (the bench's *Grown Plane Normal*,
*Pairwise Flow Normal*, *Masked Plane Normal* and *Commit*, for one track),
[../mcp-server.md](../mcp-server.md) § "`refine_all_normals`" (the wire), [../property-sheet.md](../property-sheet.md) (the form the settings dialog
draws), [README.md](README.md) (the other edit families).

---

## Purpose

A reconstruction's patches can face the wrong way: a solve may store each patch
facing its cameras rather than along the surface it lies on, and a patch that
faces the wrong way renders tiles that do not line up across the photographs.
Track View's *Grown Plane Normal*, *Pairwise Flow Normal* and *Masked Plane
Normal* each turn one patch to the plane its views agree on, but cost one
gesture per point. This entry does any of them for every point at once.

---

## Invocation

Right-click a reconstruction's row in the Scene Graph and open `Refine All
Normals ▸`, a submenu of three entries, one per normal step, and below a
separator a fourth, `With Settings...`, which opens
[the settings dialog](#the-settings-dialog):

| Entry | Step | Op |
|---|---|---|
| `Grown Plane` | the grown-plane normal, as Track View's *Grown Plane Normal* runs it | `grown_plane_normal` |
| `Pairwise Flow` | the pairwise-flow normal, as Track View's *Pairwise Flow Normal* runs it | `pairwise_flow_normal` |
| `Masked Plane` | the masked-plane normal, as Track View's *Masked Plane Normal* runs it, each point with no per-cell state | `masked_plane_normal` (the wire's default) |

Each step's entry is named as Track View names its step, less the *Normal* the
submenu already says, and runs that step at its default options, the ones
Track View's entry runs. The whole-reconstruction entries read `Bundle
Adjust...`, `Retriangulate All Points ▸`, `Refit All Points`, `Refine All
Normals ▸`, `Fill Surface Gaps`, `Expand All Track Views...`, `Prune Covered
Observations...`. It sits directly under `Refit All
Points` because it is the same kind of run over the bench's steps: the refit
moves each point and keeps the way it faces, this turns each patch and keeps
its centre. It acts on the node the menu was opened on, not on the selection,
so the panel reports the step chosen as
`SceneGraphResponse::refine_all_normals`, the node with the
`NormalStep` (an op id with its params, [`normal_step.rs`](../../../crates/sfm-explorer/src/normal_step.rs)) the entry names, and `dock.rs` answers with
`AppState::start_refine_all_normals`. Opening the submenu runs nothing. The
hover text of `Grown Plane`:

> Turn every finite point's patch to its grown-plane normal, as Track View's
> Grown Plane Normal does with every observation kept, and render each patch
> bitmap again, as one version. Moves no camera, no point's centre and no
> keypoint, and skips points at infinity. Reads every photograph the points
> observe. Runs on a worker thread and can be cancelled; Undo (Ctrl+Z) puts the
> points back.

That of `Pairwise Flow` names the pairwise-flow normal and Track View's
Pairwise Flow Normal in the same sentences, and ends:

> It reads the optical flow between pairs of each point's views, so it takes
> far longer than Grown Plane.

That of `Masked Plane` names the masked-plane normal and Track View's Masked
Plane Normal, and ends:

> It runs Grown Plane, then fits a plane to only the parts of a square three
> patch widths across that lie on it, so it takes several times longer
> than Grown Plane. Where the reconstruction holds patch surfaces, it also
> stores the surface it measures there with each point.

The masked-plane run passes no per-cell state from one point to the next, nor
the states Track View keeps for bench tracks: a state belongs to the patch it
was read on ([../../core/bench/refine-normals.md](../../core/bench/refine-normals.md)
§ "Choosing the step"). In a reconstruction that holds patch surfaces it also
measures each turned point's patch surface and turns the patch to that
surface's normal at its centre where the surface's slope there is significant
against its noise, which Track View's entry does not: the
version holds each surface measured, the point's bitmap following it, with no
colour at its excluded texels and at the texels its reference observation
does not see, and a point it measured none of is unmeasured
([../../core/bench/masked-plane-normal.md](../../core/bench/masked-plane-normal.md)
§ "The measured patch surface"). In one that holds none it measures none and
adds none, turning each patch as Track View's entry does; the reconstruction
row's `Convert to Patch Surfaces` converts it ([../scene-graph.md](../scene-graph.md)).

`Grown Plane` and `Pairwise Flow` measure no surface. In a reconstruction
that holds patch surfaces, each measured point their step answers for, turned
or with its normal left unchanged, is written unmeasured, its patch the flat
square of its frame, with its bitmap and readings rendered and read again on
that square, as Track View's entries leave a measured track
([../../core/bench/refine-normals.md](../../core/bench/refine-normals.md)
§ "Writing the answers"). Undo brings the measured surfaces back with the
rest of the version.

When the refinement cannot run, `Refine All Normals` is drawn as a greyed entry
rather than a submenu, as `Align to` is, since a submenu that does not open
cannot say why. It is greyed, with the reason as hover text, by one function,
`state::edits::refine_refusal`
([`refine_all_normals.rs`](../../../crates/sfm-explorer/src/state/edits/refine_all_normals.rs)),
which the menu entry, the wire's tool and the operation itself all ask. Its
reasons and their order are Refit All Points'
([refit-all-points.md](refit-all-points.md) § "Invocation"), asked through the
gate the two share (`whole_value_bench_refusal` in
[`refit_all_points.rs`](../../../crates/sfm-explorer/src/state/edits/refit_all_points.rs)),
with sentences that name this entry's work:

1. an operation is already running on the node (the busy sentence);
2. a camera model proposal is open on the node (*"Apply or cancel the camera
   model proposal first."*), which the menu passes in with the busy one;
3. the observations carry no inline keypoint (a `sift_files` reconstruction):
   *"This reconstruction's observations are .sift feature indexes with no
   inline keypoints, and refining a normal writes each point's record,
   keypoints included, as a commit does. Convert to Embedded Patches first."*;
4. the points carry no patch frame: *"This reconstruction's points carry no
   patch frame for a normal step to turn."*;
5. no image carries a pose.

Whether every photograph can be read is not asked by the gate, which runs every
frame the menu is open; the operation refuses it on the worker, as a failed
entry. A reconstruction whose points are all at infinity is not refused: the
run skips every point and says so.

Over MCP the same action is `refine_all_normals`, whose `normal` names the
step by its op id, with any of its settings (the masked-plane normal at its
defaults without it). It defers to the worker
and comes back with the version.

### The settings dialog

`With Settings...` opens a dialog, *Refine All Normals*, in which the reviewer
chooses the step, reads what each step is good for, and changes any of its
settings before it runs. Track View's *Normal With Settings...* opens the same
dialog for one bench track, titled *Normal With Settings*
([../track-view.md](../track-view.md) § "The toolbar"); what is said here holds
for both, and [On a bench track](#on-a-bench-track) says what differs. It is a
settings dialog ([../property-sheet.md](../property-sheet.md#the-settings-dialog)),
whose window, height, buttons and keys are the same in every such dialog; its
own part, the two targets and the check of a step, is
[`normal_settings_prompt.rs`](../../../crates/sfm-explorer/src/normal_settings_prompt.rs).
It is opened by `AppState::open_refine_all_normals` on the node the menu was opened
on, and drawn each frame by `AppState::show_normal_settings`, which also starts
the step it answers with. From the top it holds a line that names the node, the
[property sheet](../property-sheet.md) of the op's `normal` param, and `Run`
and `Cancel`. The op's other param, `point_indexes`, is not on the form: the
dialog refines every point, as the other entries do.

The sheet's first row is the op choice, on *Masked Plane Normal* to start with,
with the chosen step's settings below it.

**The dialog is as high as the chosen step's settings need**, by the rule of
every settings dialog
([../property-sheet.md](../property-sheet.md#the-settings-dialog)): up to 680
points, 620 points wide, with the buttons in sight below settings that scroll
past that, and a height that counts no problem's text, so the buttons keep
their place when such text comes or goes. The height changes when another step
is chosen, or when a section of the form is opened or closed.

**`Run` sends only the settings that were set.** Its answer is a `NormalStep`
with the params the sheet's value holds, and it goes to
`AppState::start_refine_all_normals` as an entry's step does, so what follows,
the job, the version and the Action Log entry, is the same. With nothing set it
is the same step as the submenu's entry for that op. A setting set to its
default is sent too, and is one run with the setting left out.

**`Run` is greyed while something is wrong**, and the line above the buttons
says what, first the gate's sentence, the one that greys the submenu, and then
the first setting at fault: *"Cannot run. cell_side: …"*. The settings are
checked against their schema and by the step's own check
(`NormalStep::configured`), which reads no photograph, so what the worker would
refuse is refused here. A line above the buttons names a step's setting by
its key alone, without the `normal.params.` its path begins with. A typed
value that a setting cannot hold, such as a number at a limit that is not
itself allowed, is not taken, and is said at its row and in a line above the
buttons beginning *"Not set."*, as in every settings dialog.

**The settings are kept for the session**, each step's own while another is
chosen and all of them after `Run` or `Cancel`. There is one set for every
reconstruction and every bench track, so settings tried on one track in Track
View are the ones the dialog opens on for the whole reconstruction. They are not
written to disk, as the other dialogs' are not.

Enter runs and Escape cancels, as in the other dialogs, except while a box is
being typed into or a drop-down is open: there they end the typing or close the
list. The dialog closes when its node is closed. There is one dialog: an entry
that opens it while it is up on another node or track moves it there. No MCP
tool opens it, as none opens the Bundle Adjust dialog: `refine_all_normals` and
`fit_bench_track_normal` take the same settings.

#### On a bench track

Track View's entry opens the dialog on the focused track, by
`AppState::open_bench_normal_settings`. Its first line names the track. Its gate
is the one that greys Track View's normal entries (`bench::normal_refusal`:
the busy or view-only sentence, then `normal_preconditions`), asked of the
track as it is on each frame, so an edit of the track while the dialog is up
greys `Run` or makes it available again. `Run` goes to
`AppState::start_bench_normal` as the toolbar's buttons do, so the background
task, the version label and the Action Log row are theirs.

The dialog stays on the track it was opened on, as it stays on its node when
another is selected: focusing another item, or none, does not move it, and
`Run` turns the track the first line names. It holds the track by its item ID,
so a rename keeps it. It closes when the track leaves the bench, by a discard, a
clear, or an undo past its put, and when the node is closed.

---

## Mechanism

The operation is `Operation::REFINE_ALL_NORMALS` (`Refine all normals`,
cancellable, `Kind::Edit`, on the slow queue, locking the node), one operation
for every step, started by
`AppState::start_refine_all_normals` with the job
`AppState::refine_all_normals_job`, both in
[`refine_all_normals.rs`](../../../crates/sfm-explorer/src/state/edits/refine_all_normals.rs).
The job is Refit All Points' with the core call swapped
([refit-all-points.md](refit-all-points.md) § "Mechanism"): on the GUI thread
it asks the gate, clones the value at the cursor and builds a `ViewSources`
naming every image some live point observes; on the worker it

1. **decodes the photographs** in a `decode images` phase, and a photograph
   that cannot be read **fails the run** with *"Cannot read <image>."*, pushing
   no version;
2. **folds the overlay in** where it is not empty, in a `materialise` phase;
3. calls [`bench::refine_normals_by`](../../core/bench/refine-normals.md) on that
   value with the configured step of the `NormalStep`, which for a step's menu
   entry is the chosen step at its default options, the
   options Track View's *Grown Plane Normal*, *Pairwise Flow Normal* and
   *Masked Plane Normal* run, and whose stages (`refine normals` and
   `write back`, with `colour test` before them where the masked-plane
   normal runs over a value that holds patch surfaces and whose colour
   model calibrates an image and stores no colour test) nest under the
   operation's. The images the job decodes are those some point observes,
   which is what reading the colour test takes; where the model stores no
   test and one of them lacks its photograph, the run would decide
   every visibility bit by cell shift and its Action Log sentence would end
   `, visibility bits decided by cell shift, as the colour test was not
   read and needs the photograph of every image a point observes`. It calls
   the run with a region pool it makes for
   the call; a `read regions` phase after it notes how the run's reads
   reached their pixels ([../bench.md](../bench.md) § "The two steps that
   read photographs").

The bar splits 1 : 9 between the decode and the rest. A run that wrote a point
answers with `Finished::Produced`, whose `map` is the fold's `PointMap::Rows`
(where there was a fold) chained with the identity, since the refinement moves no
index. One that wrote none (`RefineNormalsReport::changed` is false, by which the
op too says that its input is unchanged) answers with `Finished::NoChange` and
the sentence.

The cancel flag is read in front of the decode, between the photographs, after
the decode, and by the core function in front of each stage and of each point's
step and inside the step ([refine-normals.md](../../core/bench/refine-normals.md)
§ "Cancellation"). A cancelled run pushes no version.

Readings are written as a commit writes them: a reconstruction with no
readings column gains one where a written point brings a measured reading, and
a bitmap column rendered for display keeps its display mark
([../../core/bench/refine-normals.md](../../core/bench/refine-normals.md) §
"Writing the answers").

### Run time

On the checked-in ground truths, in a release build on a 32-thread machine, the
grown-plane refinement takes 0.44 s for seoul_bull (280 points, 14 of them at
infinity, 1277 observations) and 2.0 s for kerry_park (391 points, 9 at infinity, 3767
observations). One thread spends about 6 to 8 ms per observation, so a capture
of 250 000 observations is expected to take a couple of minutes. The
measurement and its conditions are in
[../../core/bench/refine-normals.md](../../core/bench/refine-normals.md) §
"Run time".

The pairwise-flow refinement costs far more per point
([../../core/bench/refine-normals.md](../../core/bench/refine-normals.md) §
"Choosing the step"). Through the Python binding in a release build on the
same machine, it takes 90 s for seoul_bull's v01 ground truth (266 finite
points), where the grown plane took 0.6 s in the same run, and 106 s for its v02
ground truth (274 finite points). The masked-plane refinement costs several
times the grown plane's per point and about a tenth of the pairwise flow's.
The bar counts the points as they finish, and
the cancel flag is read inside each point's step, so a cancel is answered
within a point's step rather than at the end of the run.

---

## The version

| | Every point |
|---|---|
| Version label | `Refined the normals of seoul_bull with the grown-plane normal`, `… with the pairwise-flow normal` or `… with the masked-plane normal` |
| Entry | that label, then the counts, then the serials |

The label names the step that ran, in the glossary's words for it, so the
history and the Action Log tell the runs apart; the operation, `Refine all
normals`, is one for every step.

One version, a bulk edit with a new base and an empty overlay, pushed by the
frame that polls the finished task, as for Refit All Points: the refinement
moves no index, so the selection stays on its point, and what the panels cached
about each point's geometry, keypoints and bitmap is dropped off
`Polled::installed`. The bench is not touched.

**Undo** (Ctrl+Z) steps back to the version before, which holds every point's
frame, keypoints and bitmap as they were; Redo steps forward again.

**The entry** says what the run did, each count read off the core report's
statuses, a count of zero left out:

```text
Refined the normals of seoul_bull with the grown-plane normal: 3 of 8 finite
points turned, 1 of them as stored, 1 of them with low confidence, 3 points
left their normal unchanged (1 with no view joined, 2 with a large turn on weak
evidence), 2 points left as they were (1 with too few observations, 1 with no
bitmap to render), 2 points at infinity skipped, median turn 4.0° (v3 → v4)
```

```text
Refined the normals of seoul_bull with the pairwise-flow normal: 2 of 5 finite
points turned, 1 of them from a single pair, 2 measured patch surfaces
discarded, 3 points left their normal unchanged (2 undetermined, 1 unstable),
median turn 6.0° (v3 → v4)
```

```text
Refined the normals of seoul_bull with the masked-plane normal: 3 of 4 finite
points turned, 1 of them by Grown Plane alone, 2 of them with a measured patch
surface, 1 point left its normal unchanged (1 with no plane found), median
turn 4.0° (v3 → v4)
```

In order: the points turned out of the finite points; how many of them agree
with what was stored and were not rewritten (`as stored`); how many of them
were turned to a plane the grown-plane normal found with low confidence, which
the step turns to rather than rejecting; how many the pairwise-flow normal
read from a single pair, a point with two observations whose one pair had no
agreement to check; how many the masked-plane normal turned by its Grown
Plane stage alone, its masked fit having taken no step; how many it gave a
measured patch surface, which only a reconstruction that holds patch surfaces
has; how many measured patch surfaces the grown-plane or pairwise-flow normal
discarded, turned points and points whose normal it kept alike, which only a
reconstruction that holds patch surfaces with measured points has; the points whose
normal the step kept, with why (for the grown-plane normal, no view joined or
a large turn on weak evidence; for the pairwise-flow normal, undetermined or
unstable, in the glossary's words for those outcomes; for the masked-plane
normal, no plane found by either stage); the points the step refused or rendered no bitmap for, with
the reason for each group; the points at infinity skipped; and the median turn. The
words for each reason a point is left as it was come from one exhaustive match
over `NormalError`, so a refusal added to the normal steps does not compile
until the sentence has words for it. The label and the counts are the texts of
the op Refine All Normals ([ops.md](../../ops.md)), written in
[`refine/outcome.rs`](../../../crates/sfmtool-ops/src/refine/outcome.rs).

A **cancelled** run pushes no version and writes one failed entry, `Refine all
normals of seoul_bull cancelled`. A **refusal**, from the gate or on the
worker, pushes no version and writes one failed entry beginning `Refine all
normals of seoul_bull refused:`.

A run that **writes no point** pushes no version and writes the same sentence as
an entry that is not a failure, with no serials at its end. The
pending point edits stay pending and the selection stays on its point. That is a
run that turned no normal, or turned each only to what its point stores (`3 of 8
finite points turned, 3 of them as stored`), and discarded no measured patch
surface. A run that turned no normal and discarded a surface wrote those points,
so it pushes its version.

---

## Testing

The core function's tests are
[../../core/bench/refine-normals.md](../../core/bench/refine-normals.md) §
"Testing"; what is tested here is the wrapping, in
[`refine_all_normals/tests.rs`](../../../crates/sfm-explorer/src/state/edits/refine_all_normals/tests.rs),
over Refit All Points' fixture, and beside the other entries' tests.

- **The run pushes one version with a new base**, an empty overlay, the same
  point count, the label `Refined the normals of <node> with the grown-plane
  normal`, a selection that did not have to move, and an entry naming the
  counts and the points left for too few observations; **Undo** returns the
  base the node had.
- **A pairwise-flow run** pushes one version labelled `… with the
  pairwise-flow normal`, whose entry names the points left for too few
  observations and one of the outcomes only that step has (single pair,
  undetermined or unstable), and Undo returns the base.
- **A masked-plane run** pushes one version labelled `… with the
  masked-plane normal`, the entry the submenu runs being the masked-plane step
  with no per-cell state, and Undo returns the base.
- **A pending point edit is folded in**, and the selection follows the fold.
- **A run that turns nothing**, over the points with one observation that are left
  when the others are deleted, pushes no version: the deletions stay pending, the
  selection keeps its index, and the entry says that no point turned and is not a
  failed one.
- **A cancelled run**, of any step, pushes no version and writes the failed
  `cancelled` entry.
- **A photograph that cannot be read** fails the run and names the image.
- **A node with no inline keypoints** is refused in the sentence the greyed
  entry carries.
- **The entry's counts**, tested with the op in
  [`run_contract.rs`](../../../crates/sfmtool-ops/tests/run_contract.rs):
  over a report holding one point of each kind, the sentence names every
  count; over one holding the pairwise-flow normal's outcomes, it names the
  single pair, undetermined and unstable counts and the measured patch
  surfaces discarded; over one holding the masked-plane normal's, the Grown
  Plane alone, measured patch surface and no plane found counts; a run that
  turned nothing says so.
- **The Scene tree entry**
  ([`scene_graph/tests.rs`](../../../crates/sfm-explorer/src/scene_graph/tests.rs))
  is a live submenu on an embedded_patches node with frames, drawn directly
  under `Refit All Points` and above `Fill Surface Gaps`; opening it
  reports nothing, it holds `Grown Plane`, `Pairwise Flow` and `Masked
  Plane` in that order, and each
  reports the node the menu was opened on while another is selected, with its
  own step. It is drawn and dead, with the gate's sentence, on a `sift_files`
  node, a node with no frames and a busy node.
- **The settings entry** is the submenu's last, below the steps; it reports the
  node the menu was opened on, runs no step, and the dialog opens on that node.
- **The dialog**
  ([`normal_settings_prompt/tests.rs`](../../../crates/sfm-explorer/src/normal_settings_prompt/tests.rs)):
  `Run` with nothing set gives the submenu's masked-plane step with no param;
  after edits it gives only the params set, each step's own, also after another
  step was chosen and after `Cancel`; it is refused, by its button and by
  Enter, for a value the step's own check refuses, and while the node is busy, but not after an edit that
  was refused, which is explained above the buttons also while its row is out of
  sight, on a form of a test's own with a limit that is not itself allowed; a drag stays in its box, and Tab goes to the next one, when a
  problem's line appears above; Enter and Escape in a box
  leave the dialog up; it closes with its node; in a small window the
  settings scroll while the buttons keep their place inside the window; it is
  as high as the chosen step's settings need, its rows staying in place when
  another step is chosen; the buttons keep their place when a problem's text, a
  refused value's or the gate's comes or goes, also when the step was chosen
  while that text was there or it wraps onto more lines than are spare, in the
  first frame with the changed text as in the later ones, so that a press right
  after the node becomes free runs the step; and the
  height does not change while a pointer button is down.
- **The dialog on a bench track** (the same file): `Run` runs the step on the
  worker with the settings set, under the version label and the Action Log row
  of the toolbar's button; a masked-plane run continues from the cells of the
  run before it where that read them with the same settings, and does not where
  the settings differ, from the dialog or from the button; the dialog stays on
  its track through a rename and a change of focused item and closes when the
  track is discarded or its reconstruction is closed; `Run` is greyed while a
  task holds the reconstruction, and with `normal_preconditions`' sentence when
  the track goes to the cluster stage; and the settings are shared with the
  reconstruction's dialog, which takes the dialog's place.
- **The operation is cancellable**, held to its claim by the test that cancels
  every operation declaring so
  ([`background/tests.rs`](../../../crates/sfm-explorer/src/background/tests.rs)).
- **The wire**: `refine_all_normals` with no `normal` defers to the worker
  under the operation's name and comes back with the version labelled `… with
  the masked-plane normal`; a run that turns nothing answers with the version the
  node stands at and `changed: false`; it is refused at once on a node with
  no patch frames; its `normal` parses to the masked-plane step when absent and
  to each of the three steps by its op id, a setting reaches the step, and an
  old method name is refused at the parse with the three ops listed
  ([`mcp/tests/edit.rs`](../../../crates/sfm-explorer/src/mcp/tests/edit.rs)).

---

## Non-goals

- **Moving a point, a camera or a lens.** The centres, the poses and the
  cameras are the input; moving the points is `Refit All Points`.
- **Fitting the keypoints.** The step trusts the keypoints it is given and
  moves none of them, so a second run starts from the same keypoints. A
  reviewer whose keypoints may be off runs `Refit All Points` first, and one
  who wants them relocalized on the turned patches runs it after.
- **Changing which observations a point has.** Every observation is kept `in`.
- **Refining the selection or a list of points.** The run is over every point;
  one point is *Grown Plane Normal*, *Pairwise Flow Normal* or *Masked Plane
  Normal* and *Commit* on
  the bench.
- **Going ahead without a photograph.** A photograph that cannot be read fails
  the run.
