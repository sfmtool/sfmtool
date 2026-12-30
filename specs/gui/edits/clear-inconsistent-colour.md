# Clear Inconsistent Colour

An action on a reconstruction's row in the Scene Graph that runs the
**clear inconsistent colour** step: every view of every point is compared,
texel by texel and through the reconstruction's colour model, with what the
point's other views agree on; a view is **flagged** where its colour differs
by more than the reconstruction's own near-identical views differ, and a
view whose flagged share of its patch is over its point's limit is
**retired**, its observation removed. A point left with fewer than two
observations is dropped. The step writes no visibility bit. It runs on a
worker thread, can be cancelled, and installs its answer as the node's next
**version**, which an undo steps back out of. No point, camera or lens
moves.

Related specs:
[../../core/reconstruction/clear-inconsistent-colour.md](../../core/reconstruction/clear-inconsistent-colour.md)
(the step: what is judged, the statistic, the bar and the minimum region,
what is written),
[clear-inconsistent-colour-command.md](../../cli/reconstruction/xform/clear-inconsistent-colour-command.md)
(the same step from `sfm xform`),
[calibrate-colour-model.md](calibrate-colour-model.md) (the entries above it,
which fill in the colour model the step reads through),
[prune-covered-observations.md](prune-covered-observations.md) (the other
edit that retires observations),
[../scene-graph.md](../scene-graph.md) (the reconstruction row's menu),
[../background-tasks.md](../background-tasks.md) (the worker),
[../mcp-server.md](../mcp-server.md) § "`clear_inconsistent_colour`" (the
wire), [README.md](README.md) (the other edit families).

---

## Purpose

A photograph that shows something in front of a point's surface, a
highlight on it or a shadow that moved is not evidence of the point there,
and an observation that stands on it pulls the solve and the point's patch
toward what is not the surface. The step finds those views by colour once the
colour model has taken each photograph's exposure, colour balance,
vignetting and response out, and retires the ones that differ over too much
of their patch. Reading every photograph the points observe takes seconds, so
a person needs it as an action on the reconstruction they have open, right
after the calibration it depends on, and needs to see what it did: how many
views it judged, flagged, kept whole and retired, and what the bar it judged
them against was read from.

---

## Invocation

Right-click a reconstruction's row in the Scene Graph and choose `Clear
Inconsistent Colour`. It sits directly under `Drop Colour Model`, after the
entries that fill in and drop the colour model, since it reads through that
model. It acts on the node the menu was opened on, not on the selection, so
the panel reports it as `SceneGraphResponse::clear_inconsistent_colour`, and
`dock.rs` answers with `AppState::start_clear_inconsistent_colour`. The entry's
words are the constant `state::edits::CLEAR_INCONSISTENT_COLOUR`, and the
operation's `CLEAR_INCONSISTENT_COLOUR_OPERATION`, both in
[`inconsistent_colour.rs`](../../../crates/sfm-explorer/src/state/edits/inconsistent_colour.rs),
so a rename of the step is made there. The hover text, with the two limits
formatted from `MAX_FLAGGED_SHARE_SURFACE` and `MAX_FLAGGED_SHARE_FLAT`:

> Compare each view of each point, through the colour model, with what the
> point's other views agree on, and retire the views that differ in colour
> over more than 33% of their patch (50% on a flat patch), as one version.
> Writes no visibility bit. Reads every photograph the points observe. Runs
> on a worker thread and can be cancelled; Undo (Ctrl+Z) puts the views back.

The entry is greyed, with the reason as hover text, by
`state::edits::clear_inconsistent_colour_refusal`, which the menu entry, the
wire's tool and the operation itself all ask. Its reasons, in order:

1. an operation is already running on the node (the busy sentence);
2. a camera model proposal is open on the node (*"Apply or cancel the camera
   model proposal first."*);
3. the colour model calibrates no image, so no view can be judged by colour:
   *"The colour model of ‹label› calibrates no image, and clearing
   inconsistent colour compares the views of a point through it. Calibrate
   Colour Model first."*;
4. the observations carry no inline keypoint (a `sift_files` reconstruction):
   *"This reconstruction's observations are .sift feature indexes with no
   inline keypoints, and clearing inconsistent colour renders each view at
   its keypoint. Convert to Embedded Patches first."*.

Reasons 3 and 4 are the core step's own refusals before it reads anything,
`can_clear_inconsistent_colour`, asked in that order and put in sentences that
name the entry that mends each. A node whose points carry no patch frame is
not refused: the step judges none of their views and the entry says why (`no
patch frame`), as `sfm xform` does. Whether every photograph can be
read is not asked by the gate: that reads files, and the gate runs every frame
the menu is open. The operation refuses it on the worker, as a failed entry.

Over MCP the same action is `clear_inconsistent_colour`, which defers to the
worker and comes back with the version.

---

## Mechanism

The operation is `Operation::CLEAR_INCONSISTENT_COLOUR` (`Clear inconsistent
colour`), cancellable, `Kind::Edit`, in the slow queue and locking its node.
It is started by `AppState::start_clear_inconsistent_colour` with the job
`AppState::clear_inconsistent_colour_job`, in
[`inconsistent_colour.rs`](../../../crates/sfm-explorer/src/state/edits/inconsistent_colour.rs).
On the GUI thread the job asks the gate, clones the value at the cursor, and
builds a `ViewSources` naming every image some live point observes, as
Calibrate Images Not Calibrated does. Nothing is read there. On the worker it:

1. **decodes the photographs** through `ViewSources::decode`, in a `decode
   images` phase. A photograph that cannot be read **fails the run** with
   *"Cannot read <image>."*, as one that is not its camera's size does with the
   two sizes, and no version is pushed, as the calibration does:
   a run with one photograph left out would leave its views not judged for a
   reason the entry does not give;
2. **folds the overlay in** where it is not empty, in a `materialise` phase;
3. calls `clear_inconsistent_colour_at_views` on that value with
   `ClearInconsistentColourOptions::default()`, the views and a region pool
   made for the call. Every image is given a view (`ReadViews::views`): an
   image no point observes holds the decode's one-pixel placeholder, which
   nothing samples, since it has no view to judge. A slot of `None` there would
   make the step drop the stored bitmaps of the points whose reference view it
   changes, as it does where an image has no photograph. The step's phases
   (`read noise floors` and `read null views` where the colour model stores
   no colour test, then `judge views`, `choose references`, `write back`)
   nest under the operation's, and a `read regions`
   phase after them notes how the reads reached their pixels.

The bar splits evenly between the decode and the step (`DECODE_AND_STEP`).
The cancel flag is read in front of the decode, between the photographs,
after the decode, and by the step between the points it reads. A cancelled
run pushes no version.

It answers with `Finished::Produced`, whose `value` is the step's result and
whose `map` is the fold of the overlay, where there was one, followed by
`RowMap::by_removal` over the report's `dropped_points`: the step drops points
and moves none, and its report names which, so the map is stated rather than
read back off the two values, as the prune's is. **A run that changes
nothing**, one that retires no view and chooses no reference again (the
report's `changed` is false), answers with `Finished::NoChange`: it pushes no
version, and its entry says so.

---

## The version

| | |
|---|---|
| Version label | `Cleared inconsistent colour in dino: 364 of 23432 judged views retired` |
| Entry | that label, then the bar and the minimum region and what they were read from, the points with a view-direction term, the views judged and decided, the directions of the flagged views, the views not judged with their reasons, the points whose reference view was flagged, the points dropped, then the serials |

One version, a bulk edit with a new base and an empty overlay, pushed by the
frame that polls the finished task. Where the step drops a point the
surviving points after it are renumbered, so the selection follows the map
and a selected point that was dropped is let go; where it drops none, every
point keeps its index. The bench is carried along.

**The label** carries how many of the judged views the run retired, so the
Edit History panel says what each run did; a run that retired no view but
chose a reference again reads `…: 0 of 23432 judged views retired`. **The
entry** gives what `sfm xform --clear-inconsistent-colour`'s summary gives
([clear-inconsistent-colour-command.md](../../cli/reconstruction/xform/clear-inconsistent-colour-command.md)),
in its words, as one sentence, each clause after a semicolon and starting
with a lower-case letter, each clause with nothing to count left out:

- `bar 8.01, minimum region 14 texels, read from 5006 null views of 5006
  near-identical pairs; noise floors fitted`. Where the reconstruction has
  fewer near-identical pairs than the step needs, the bars are read from every
  view, as on the demo scene, whose five cameras form no such pair: `read
  from 1712 views against their consensus, with 0 near-identical pairs, too
  few to read them from`. Where no null view could
  be read the bar is infinite and nothing was flagged: `no bar, since no null
  view could be read, so no texel was flagged`. Where the floors could not be
  fitted: `noise floors not fitted, too few compared texels`;
- `view-direction term at 1186 points: coefficients spread by 0.40 stops,
  common leftover 0.074 stops`, the points whose views were compared through
  a [view-direction term](../../core/reconstruction/clear-inconsistent-colour.md#the-view-direction-term),
  the spread of the coefficients between points and what the terms leave of
  the spread of a view's brightness. Where there is no such point, as where
  the colour model stores no term: `view-direction term at no point`;
- `judged 23432 of 23432 views: 21791 clean, 1277 kept whole, 364
  retired`, the views of the input's observations;
- `flagged 1641 views: 566 brighter, 365 darker, 710 mostly chroma`, where
  any view is flagged;
- `not judged: 341 views (too few calibrated views 300, no texel read 41)`,
  where any view is not judged, with each reason that has a count, in the
  order of `NotJudgedReason::ALL` and in the summary's words: `image not
  calibrated`, `no photograph`, `no patch frame`, `point held or ranged`,
  `too few calibrated views`, `no texel read`;
- `reference view flagged: 69 points (replaced by a view with no flagged
  texel 69)`, where a point's reference view was flagged, with each
  outcome that has a count: `replaced by a view with no flagged texel`,
  `replaced by the least flagged view`, `replaced by a view not judged`,
  `kept`, `left with no reference`;
- `dropped 2 points left with fewer than two observations`, where any point
  was dropped;
- `stored bitmaps dropped, and the readings of the points given another
  reference view cleared: an image has no photograph`, where the step could
  not render those points again.

The reasons, the outcomes and the remade bitmaps are each read by one match
over every case, so a case added to the core does not compile until the
entry has words for it. On a copy of `dino_dog_toy`'s ground truth opened as
`dino`, after `Calibrate Colour Model`, the run takes about three seconds and
writes the counts `sfm xform --clear-inconsistent-colour` prints for the same
file:

```text
Cleared inconsistent colour in dino: 364 of 23432 judged views retired; bar
8.01, minimum region 14 texels, read from 5006 null views of 5006
near-identical pairs; noise floors fitted; view-direction term at 1186
points: coefficients spread by 0.40 stops, common leftover 0.074 stops; judged
23432 of 23432 views: 21791 clean, 1277 kept whole, 364 retired; flagged 1641
views: 566 brighter, 365 darker, 710 mostly chroma; reference view flagged: 70
points (replaced by a view with no flagged texel 70) (v1 → v2)
```

A run that changes nothing writes the same sentence with *"nothing changed"*
in place of the count: *"Cleared inconsistent colour in dino: nothing
changed; bar …"*. Every count reads correctly for one and for many (`1
view`, `2 views`, `1 point`, `1 texel`, `1 near-identical pair`).

**Undo** (Ctrl+Z) steps back to the version before, which holds every
observation, keypoint, reference, bitmap and reading as it was; Redo steps
forward again.

A **cancelled** run pushes no version and writes one failed entry, `Clear
inconsistent colour of dino cancelled`. A **refusal**, from the gate or on
the worker, pushes no version and writes one failed entry beginning `Clear
inconsistent colour of dino refused:`.

---

## Testing

The core step's tests are
[../../core/reconstruction/clear-inconsistent-colour.md](../../core/reconstruction/clear-inconsistent-colour.md)'s;
what is tested here is the wrapping, in
[`inconsistent_colour/tests.rs`](../../../crates/sfm-explorer/src/state/edits/inconsistent_colour/tests.rs),
on the demo scene with its colour model calibrated by the calibration edit's
own fixture
([`colour_model/tests.rs`](../../../crates/sfm-explorer/src/state/edits/colour_model/tests.rs)).

- **A run that retires views**: with a grey square painted over the patch of
  some of photograph 0's views, a run pushes one version whose label counts
  the views retired and whose entry carries the bar, the decisions and the
  serials; only image 0 loses observations, as many as the label says; undo
  gives back every observation and keypoint bit for bit, and redo the cleared
  value.
- **A dropped point**: with both views of some points seen only in
  photographs 0 and 1 painted over, a run drops one point; a selected point
  after it follows it down by one through the run, back through undo and down
  again through redo, one before it keeps its index, and a selected point
  that was dropped is let go.
- **An image no point observes**: with every observation of image 4 removed,
  a run that chooses a reference again keeps the stored bitmaps rather than
  dropping them, which it would do with no view for that image.
- **A run that changes nothing**: with one image calibrated no point has two
  calibrated views, so no view is judged; the run pushes no version, and its
  entry says nothing changed, that no bar could be read, and why no view was
  judged.
- **The refusals**: on the identity model and on a node with no inline
  keypoints, each in its sentence; a refused start logs a failure and pushes
  nothing; a calibrated model is not refused.
- **A photograph that cannot be read** fails the run, naming the image, and
  pushes no version.
- **The words**, over reports made without a run: the label and the entry
  for one and for many, every clause, each not-judged reason and each
  reference outcome in its words and its order, the bars read from every
  view, the floors not fitted, the stored bitmaps dropped, a run that changed
  nothing and a run that changed a reference but retired no view.
- **The Scene tree entry**
  ([`scene_graph/tests.rs`](../../../crates/sfm-explorer/src/scene_graph/tests.rs))
  is drawn directly under `Drop Colour Model`, dead with the gate's sentence
  as its hover text on the identity model and live on a calibrated one,
  reporting the node it was opened on.
- **The operation is cancellable**, held to the claim by the test that
  cancels every operation declaring so
  ([`background/tests.rs`](../../../crates/sfm-explorer/src/background/tests.rs)),
  which also holds its queue and lock to
  [../background-tasks.md](../background-tasks.md)'s table.
- **The wire**
  ([`mcp/tests/edit.rs`](../../../crates/sfm-explorer/src/mcp/tests/edit.rs)):
  the tool defers to the worker and comes back with the version, its label
  and its report, and is refused at once in the greyed entry's sentence on
  the identity model; it requires its `reconstruction_label`.
- **`ui_basic`** lists the entry in the reconstruction row's menu, greyed on
  the demo scene, which holds the identity colour model.

---

## Non-goals

- **Settings.** The edit runs at `ClearInconsistentColourOptions::default()`,
  as `sfm xform --clear-inconsistent-colour` does without keys, and the wire's
  tool takes none.
- **Going ahead without a photograph.** A photograph that cannot be read
  fails the run rather than leaving its views not judged.
- **Visibility bits.** The step writes none; the masked-plane normal is their
  writer ([../../core/bench/masked-plane-normal.md](../../core/bench/masked-plane-normal.md)).
- **A panel of the per-view decisions.** The report's per-observation and
  per-image decisions are in the binding's report; the viewer shows the
  counts in the entry.
