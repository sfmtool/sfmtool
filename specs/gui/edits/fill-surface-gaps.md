# Fill Surface Gaps

An action on a reconstruction's row in the Scene tree that makes the
reconstruction's patches denser. A reconstruction whose points carry patches,
small oriented squares of surface each measured from the photographs that see
it, often has neighbouring patches that look like parts of one surface with a
strip between them that no patch describes. The action finds those pairs,
places a new patch between each pair, measures it from the photographs, and
adds the ones that pass as new points after the reconstruction's own. It moves
and removes nothing. It runs on a worker thread, can be cancelled, and installs
the answer as the node's next **version**, which an undo steps back out of.
The run's report stays with that version for as long as the node is loaded,
and lists the added points with how each agrees with the two patches it went
between, so the ones that agree worst can be looked at first.

The new patch is a **fill-in**, the pair it goes between is its **site**, and
the two patches of the pair are its **neighbours**, the words of the operation
underneath.

Related specs:
[../../core/bench/fill-surface-gaps.md](../../core/bench/fill-surface-gaps.md)
(the operation underneath: which pairs are sites, how a fill-in is measured
and accepted, its agreement with its neighbours, the report and the
settings),
[../../cli/reconstruction/xform/fill-surface-gaps-command.md](../../cli/reconstruction/xform/fill-surface-gaps-command.md)
(the same operation as an `sfm xform` step),
[refine-all-normals.md](refine-all-normals.md) (the entry above it, whose
*Masked Plane* measures the patch surfaces this one reads), [../scene-graph.md](../scene-graph.md) (the reconstruction row's
menu), [../background-tasks.md](../background-tasks.md) (the worker),
[../mcp-server.md](../mcp-server.md) § "`fill_surface_gaps`" and
§ "`get_fill_surface_gaps_report`" (the wire), [README.md](README.md) (the
other edit families).

---

## Purpose

The operation is used in two ways
([../../core/bench/fill-surface-gaps.md](../../core/bench/fill-surface-gaps.md)).
It makes a sparse set of patches denser, which the `sfm xform` step does with
nobody watching. And it supports checking a reconstruction: a fill-in overlaps
both of its neighbours, so its agreement with each says whether the three
describe one surface, and a fill-in that agrees with one neighbour and not the
other says which of two patches is off the surface the photographs show. That
check is made by a person or an agent looking at the fill-ins that disagree,
in the viewer, where the points they name can be selected and seen.

---

## Invocation

Right-click a reconstruction's row in the Scene tree and choose `Fill Surface
Gaps...` (G3 of [../interaction-rules.md](../interaction-rules.md) opens the menu;
the entry is a control, G10), which opens [the settings
dialog](#the-settings-dialog); the dialog's `Run` starts the run. The
whole-reconstruction entries read `Bundle
Adjust...`, `Retriangulate All Points ▸`, `Refit All Points`, `Refine All
Normals ▸`, `Fill Surface Gaps...`, `Expand All Track Views...`, `Prune Covered
Observations...`. It sits
directly under `Refine All Normals` because it is the same kind of run over
the bench's steps, and reads the patch surfaces that entry's *Masked Plane*
measures. It acts on the node the menu was opened on, not on the selection, so
the panel reports that node with the op `fill_surface_gaps`
([../../ops.md](../../ops.md#the-ops)), as the entry of any op, as
`SceneGraphResponse::open_op_settings`, and `dock.rs` answers with
`AppState::open_op_settings`. Its hover text is the op's doc and how every op
runs:

> Add a patch between each pair of neighbouring measured patch surfaces that
> look like one surface and overlap little, measured from the photographs. The
> new patches are ordinary points after the points there were, none of which is
> moved or removed. Points at infinity are skipped. A run that adds none leaves
> the reconstruction unchanged. Opens its settings first. Runs on a worker
> thread, as one version, and can be cancelled; Undo (Ctrl+Z) takes the version
> back.

The entry is greyed, with the reason as hover text, by `state::edits::op_refusal`
([../../ops.md](../../ops.md#the-surfaces)), which the menu entry, the dialog, the
wire's tool and the start of the run all ask. After the reasons every op has, the op's
check is core's `fill_surface_gaps_preconditions`, whose first reasons and their
order are Refit All Points'
([refit-all-points.md](refit-all-points.md) § "Invocation") and whose last is
this operation's own. The sentences after the first two are core's
(`FillSurfaceGapsError`), which a Python caller reads too:

1. an operation is already running on the node (the busy sentence);
2. a camera model proposal is open on the node (*"Apply or cancel the camera
   model proposal first."*), which the menu passes in with the busy one;
3. the observations are `.sift` feature indexes (a `sift_files` reconstruction):
   *"Filling surface gaps needs an embedded_patches reconstruction; this one's
   observations are .sift features, so convert it to embedded patches first."*;
4. the points carry no patch frame: *"The points carry no patch frame, so there
   is no patch to fill between."*;
5. no image carries a pose;
6. the reconstruction holds no patch surfaces: *"The reconstruction holds no
   patch surface; convert it to patch surfaces and refine its normals with the
   masked-plane normal first."*

Whether every photograph can be read is not asked by the gate, which runs
every frame the menu is open; the operation refuses it on the worker, as a
failed entry. A reconstruction that holds patch surfaces none of which is
measured is not refused: only a measured patch is a neighbour, so the run
finds no pair, changes nothing and says how many points have no measured
patch surface.

Over MCP the same action is `fill_surface_gaps`, which defers to the worker
and comes back with the version and the run's counts.

### The settings dialog

The dialog is the one that every op `AppState::start_op` runs has
([../property-sheet.md](../property-sheet.md#the-dialog-of-an-op)): what the op
does and to which reconstruction, the property sheet of its params, and `Run` and
`Cancel`. It first opens at the defaults, so pressing `Run` at once is the run at
the defaults, and keeps its settings for the session. `Run` ends a camera held in
hand on the node first.

Its rows are the eleven settings of the operation's own
([../../core/bench/fill-surface-gaps.md](../../core/bench/fill-surface-gaps.md)
§ "Parameters"), in core's order, each with its label, its default and unit in its
box, and its doc, range and wire name as hover text:

| Row | Setting | Default |
|---|---|---|
| Keypoint sigma | `keypoint_sigma_px` | 0.1 px |
| Noise bar | `noise_bar_sigmas` | 3 sigma |
| Max size ratio | `max_size_ratio` | 1.5 |
| Min separation | `min_separation` | 1.5 half-extents |
| Max separation | `max_separation` | 3 half-extents |
| Min shared share | `min_shared_share` | 0.5 |
| Max slope difference | `max_slope_difference` | 0.39 |
| Min views | `min_views` | 3 |
| Min included share | `min_included_share` | 0.5 |
| Settled move | `settled_half_extents` | 0.05 half-extents |
| Max fits | `max_fits` | 8 |

A setting the op refuses though it is in its range, such as a largest separation
under the smallest, is named above the buttons and refuses `Run`. The wire's tool
takes the same eleven. The masked-plane normal's `colour_reading`, which the
`sfm xform` step also takes, is on neither.

---

## Mechanism

The operation is the op `FillSurfaceGaps`
([`fill_surface_gaps.rs`](../../../crates/sfmtool-ops/src/fill_surface_gaps.rs)),
which `AppState::start_op` runs as the background task `Fill surface gaps`
(cancellable, an edit, on the slow queue, locking the node). On the GUI thread
the start asks the gate and clones the value at the cursor; the settings were
checked when the `ConfiguredOp` was made, so one the run does not take is
refused before a photograph is read. On the worker the op

1. **decodes the photographs** that some live point observes, through the
   workspace's cache, in a `decode images` phase, and a photograph
   that cannot be read **fails the run** with *"Cannot read <image>."*, pushing
   no version;
2. **folds the overlay in** where it is not empty, in a `materialise` phase;
3. calls
   [`bench::fill_surface_gaps`](../../core/bench/fill-surface-gaps.md) on that
   value, whose stages (`find sites`, which counts the candidate pairs,
   `colour test` over a value whose colour model calibrates an image and
   stores no colour test,
   `measure fill-ins`, which counts the sites and sets the bar's fraction, and
   `write back`) nest under the operation's. The images the op decodes
   are those some point observes, which is what reading the colour test
   takes; where the model stores no test and one of them lacks its
   photograph, the run would decide every fill-in's
   visibility bits by cell shift and its Action Log sentence would end
   `, visibility bits decided by cell shift, as the colour test was not
   read and needs the photograph of every image a point observes`. It calls
   the run with a region pool it makes for
   the call; a `read regions` phase after it notes how the run's reads reached
   their pixels ([../bench.md](../bench.md) § "The two steps that read
   photographs").

The bar splits 1 : 9 between the decode and the rest. With detailed timing on,
the Action Log's entry carries those phases and the frame's `push version`.

The run lands as `Finished::RanOp`, as every op's does. Its map is the fold's
`PointMap::Rows` (where there was a fold) chained with `PointMap::Created` of
the fill-ins' indexes: every point of the folded value keeps its index and the
fill-ins follow them, so the step only creates. Its values are the core report.

The cancel flag is read in front of the decode, between the photographs, after
the decode, and by the core function in front of each stage and of each site's
fill-in and inside the steps that measure one
([../../core/bench/fill-surface-gaps.md](../../core/bench/fill-surface-gaps.md)
§ "The run"). A cancelled run pushes no version.

### Run time

The site search reads no photograph and is a fraction of a second. Each site's
fill-in is a track measured on the bench: at most 1.4 seconds of one core on
the dino ground truth, whose 992 sites took 170 s on 8 threads at `max_fits` 3
([../../core/bench/fill-surface-gaps-measurements.md](../../core/bench/fill-surface-gaps-measurements.md)
§ "The dino ground truth"). In the viewer, in a release build on a 32-thread
machine, the run over the seoul_bull `_v02` ground truth, 54 sites, took 0.9
s, all but a few milliseconds of it in `measure fill-ins`. The bar counts the
sites as they finish, and the cancel flag is read inside each site's steps, so
a cancel is answered within one site's measurement.

---

## The version

| | A run that writes a fill-in | A run that writes none |
|---|---|---|
| Version label | `Filled the surface gaps of seoul_bull` | the whole sentence |
| Entry | that label, then the counts, then the serials | the sentence, then the serials |

One version, a bulk edit with a new base and an empty overlay, pushed by the
frame that polls the finished task, as for Refine All Normals. The value is
what the core function returns: the input's points at their indexes with
every column, and each fill-in after them as a free point with its position,
patch frame, measured patch surface, keypoints and readings, and its bitmap
where the reconstruction stores bitmaps. A fill-in carries no mark that says
it is one. What the panels cached about the node is dropped off
`Polled::installed`. The bench is not touched.

**The selection is left where it is.** No index of the input moves, so a
selected point stays selected, apart from the fold of a pending point edit,
which the selection follows as it does for every bulk edit. The run selects
none of the points it adds.

**Undo** (Ctrl+Z) steps back to the version before, which holds none of the
fill-ins; Redo steps forward again. A selection that is on a fill-in is
dropped by the undo, since the point has no index in the version before.

**A run that writes no fill-in also pushes a version**, as every run of an op
that finishes does ([../../ops.md](../../ops.md#the-surfaces)). On a node with no
pending point edit it shares the reconstruction of the version before it, so a
node that was clean stays clean. On one with pending edits it holds them
merged, and its label and its entry end in `; pending edits merged`. The label
is the whole sentence, which says what the run found: `Filled the surface gaps
of seoul_bull: 0 fill-ins written at 0 sites of 641 pairs, …`. A second run over
the first one's answer is the usual case, where it finds each filled pair
covered by its own fill-in.

**The entry** says what the run did, a count of zero left out. On the
seoul_bull `_v02` ground truth after `Convert to Patch Surfaces` and `Refine
All Normals ▸ Masked Plane`:

```text
Filled the surface gaps of seoul_bull: 45 fill-ins written at 54 sites of 596
pairs, 39 of them agreeing with both neighbours within 3 sigma, 9 sites
dropped (1 not converged, 7 too few views, 1 mask too small), 542 pairs
refused (129 dissimilar size, 128 too close, 35 too few shared images, 4 too
few edge texels, 78 depth edge, 75 crease, 80 covered, 13 next to site), 1
point at infinity skipped, 29 points with no measured patch surface, worst
agreement: point 302 at 19.7 sigma, point 285 at 9.2 sigma, point 311 at 6.4
sigma (v2 → v3)
```

In order: the counts of the core run's closing message (the fill-ins written,
the sites, the candidate pairs, and the fill-ins that overlap both neighbours
and are within the run's `noise_bar_sigmas` of each, which is left out where
no fill-in was written); the sites whose fill-in was measured and not written,
by reason; the candidate pairs that are no site, under the first test each
failed; the points at infinity, which are skipped; the finite points with no
measured patch surface, which are no neighbour; and the three fill-ins that
agree worst with a neighbour, by point index and `FillIn::worst_abs_z`, the
first entries of the review list below. The reasons' names are the report's,
the keys of the Python binding's `drops` and `refusals` dicts with spaces for
underscores, in the report's order, as the `sfm xform` step prints them. The
sentence is the op's (`Op::text`), so `sfmtool.ops.run` gives the same one, and
it reads the names through `SiteRefusals::named` and `FillInDropCounts::named`,
which name every field, so a reason added to the core run is counted in it.

A **cancelled** run pushes no version and writes one failed entry, `Fill
surface gaps of seoul_bull cancelled`. A **refusal**, from the gate or on the
worker, pushes no version and writes one failed entry beginning `Fill surface
gaps of seoul_bull refused:`. A camera model proposal open on the node greys the
entry, and a call over MCP applies it first ([../mcp-server.md](../mcp-server.md)
§ "The editing family"). A setting the op does not take is refused as the call is parsed
([../mcp-server.md](../mcp-server.md) § "`fill_surface_gaps`").

---

## Reviewing what was added

**The report stays with the version the run made**, as the values of every op's
run do (`OpRun`, [../../ops.md](../../ops.md#the-surfaces)): the counts, and apart
from them the list of the sites. It is session state,
as the version list is: it is not saved with the reconstruction, and since a
fill-in carries no mark in the file, a reopened file cannot say which of its
points a run added.

**The report that applies is the one behind the cursor.** The wire's
`get_fill_surface_gaps_report`
([`mcp/fill_surface_gaps.rs`](../../../crates/sfm-explorer/src/mcp/fill_surface_gaps.rs))
takes the latest run that wrote a fill-in and whose version is the
one at the cursor or a version it descends from. So after later edits the
report is still found; after an undo back past the run there is none; and
after a second run that also wrote fill-ins, the second run's is the one
returned, and the first run's again once the second is undone. A run that wrote
none is passed over; its counts are read with `get_op_values` at its version.

**The review list is worst first.** Core's `FillSurfaceGapsReport::worst_first`
orders a report's fill-ins by `FillIn::worst_abs_z`, the larger `|z|` of the two
agreements, descending, then by point index. A fill-in with no agreement on
either side, which overlaps neither neighbour enough to be compared, has
nothing to be judged by and comes after every one that has. The Action Log's
sentence and the wire read the same order.

**Indexes are followed to the cursor.** The report's point indexes are those
of the version the run made. A reader at another version follows each one
there through the node's version graph (`History::follow`,
[../document-model.md](../document-model.md)), so a fill-in or a neighbour
deleted since does not resolve and is left out or shown as absent, and an
index moved by a later bulk edit is given as it is now.

**Where the list is read:**

- **The Action Log's entry** names the three fill-ins that agree worst, by
  point index. `Go ▸ Go to Point…` (Ctrl+G, [../goto-point.md](../goto-point.md))
  takes each index and selects the point.
- **The Track Table** ([../track-table.md](../track-table.md)) in point order
  lists the fill-ins as its last rows, since they are the points after the
  input's; a click on one selects it (G1; double-click: G2).
- **MCP `get_fill_surface_gaps_report`** returns the run's counts and the
  fill-ins worst first, a page at a time, each with its point index and point
  ID, its two neighbours, and its agreement with each
  ([../mcp-server.md](../mcp-server.md) § "`get_fill_surface_gaps_report`").
  `select_point` takes either form.

**Rejecting a fill-in** is deleting its point, the edit the viewer already
has ([../document-model.md](../document-model.md) § "Two kinds of edit"); the
report then lists the ones that remain.

The viewer has no panel that lists the fill-ins with their agreement, and the
Track Table has no column for it; a list in the viewer is proposed in
[../../drafts/fill-surface-gaps-amendment.md](../../drafts/fill-surface-gaps-amendment.md).

---

## Testing

The core function's tests are
[../../core/bench/fill-surface-gaps.md](../../core/bench/fill-surface-gaps.md)
§ "Testing", and the op's are
[../../ops.md](../../ops.md#testing). What is tested here is the wrapping, in
[`run_op/tests/fill_surface_gaps.rs`](../../../crates/sfm-explorer/src/state/edits/run_op/tests/fill_surface_gaps.rs),
over the scene of the op's tests: a textured plane seen by eight pinholes with
three measured patches on it, two of them a site.

- **The run pushes one version with a new base**, an empty overlay, the
  input's three points as they were and the fill-in after them on the plane,
  the label `Filled the surface gaps of <node>`, a selection that did not
  move, and an entry naming the counts and the worst fill-in. The run's values
  are kept with that version. **Undo** returns the base the node had, and redo
  the version.
- **Undo drops a selection that is on a fill-in.**
- **A second run writes no fill-in** and pushes a version that shares the
  reconstruction of the first one's, whose label is the sentence and says the
  pair is covered.
- **A reconstruction whose surfaces are all unmeasured** passes the gate, and a
  run on it with a point deletion pending makes a version with the deletion
  merged, whose label counts the points with no measured patch surface and ends
  in `; pending edits merged`.
- **A pending point edit is folded in** before a run that writes a fill-in: the
  fill-in's index is the one after the surviving points, the selection follows
  the fold, the phases are the decode, the fold and the core run's, and the
  value is what core gives.
- **A cancelled run** pushes no version and writes the failed `cancelled`
  entry.
- **A photograph that cannot be read** fails the run and names the image.
- **A node with no patch surfaces, no patch frames, no inline keypoints or no
  posed image** is refused at the start, in the gate's sentence, with a failed
  entry and no task.
- **The worst-first order**, over a report of four fill-ins, one with no
  agreement, is tested with the core report
  ([`fill_surface_gaps/tests.rs`](../../../crates/sfmtool-core/src/bench/fill_surface_gaps/tests.rs)),
  and **the entry's counts** over the same report with the op.
- **The Scene tree entry**
  ([`scene_graph/tests.rs`](../../../crates/sfm-explorer/src/scene_graph/tests.rs))
  is live on a node that holds patch surfaces, drawn directly under `Refine
  All Normals` and above `Expand All Track Views...`; it reports the node
  the menu was opened on while another is selected, the dialog opens on that
  node, and nothing starts. It is drawn and dead, with
  the gate's sentence, on a node with no patch surfaces, a `sift_files` node,
  a node with no frames and a busy node.
- **The operation is cancellable**, held to its claim by the test that cancels
  every operation declaring so, and its queue, lock and quiet value are the
  table's
  ([`background/tests.rs`](../../../crates/sfm-explorer/src/background/tests.rs)).
- **The wire**
  ([`mcp/tests/fill_surface_gaps.rs`](../../../crates/sfm-explorer/src/mcp/tests/fill_surface_gaps.rs)):
  what `fill_surface_gaps` parses to and refuses, the reply of a run that
  wrote a fill-in and of one that wrote none, the refusals at the start, and
  `get_fill_surface_gaps_report` before a run, after one, after a neighbour
  and the fill-in are deleted, after the run is undone and redone, after a
  later bulk edit renumbers the points, and a page at a time
  over a report of several fill-ins and dropped sites.
- **The dialog**
  ([`op_settings_prompt/tests/fill_surface_gaps.rs`](../../../crates/sfm-explorer/src/op_settings_prompt/tests/fill_surface_gaps.rs)):
  a row for each of the eleven settings and no other number, with its default and
  unit; a typed number held to its range; `Run` at an edited smallest separation
  that the gap is under, which fills nothing, and at the default again, which
  fills it; and a largest separation under the smallest, which refuses `Run`.
- **The window's menu** (`ui_basic`) lists `Fill Surface Gaps...` after `Refine
  All Normals`, greyed on the demo scene, which holds no patch surfaces.

---

## Non-goals

- **A rule of its own.** Which pairs are sites, how a fill-in is measured and
  whether it is written are the core function's; the viewer calls it once.
- **Marking the fill-ins.** A fill-in is an ordinary point, and which points a
  run added is in its report, which lasts for the session.
- **Moving or removing anything.** A pair that disagrees is reported, not
  corrected, and a fill-in is rejected by deleting it.
- **Filling the selection's neighbourhood only.** The run is over the whole
  reconstruction; the core function takes no list of points to examine.
- **Repeating itself.** One run is one pass. A second pass can
  add fill-ins beside the first one's
  ([../../core/bench/fill-surface-gaps.md](../../core/bench/fill-surface-gaps.md)
  § "A second run").
- **Going ahead without a photograph.** A photograph that cannot be read fails
  the run.
