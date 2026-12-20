# Retriangulate Point

Two actions that re-solve structure at a geometry somebody else decided: one
point, from its dot's context menu in the 3D viewport, and every point of a
reconstruction, from that reconstruction's row in the Scene Graph. Each reads a
point's observations by one of two fits, every observation or those a majority
of its track agree on, and installs the answer as the node's next **version**,
which an undo steps back out of.

Nothing about the capture moves. No camera is re-posed, no lens is re-solved,
and no observation is added, removed or walked. What each point's own pixels
support, at the poses and the lenses the value already holds, is the whole of
what either action decides.

Related specs:
[../../core/reconstruction/triangulation-rules.md](../../core/reconstruction/triangulation-rules.md)
(the operation underneath, and the per-track rules it reads),
[../viewport-navigation.md](../viewport-navigation.md) (the point menu and how a
right click is told from a right drag),
[../scene-graph.md](../scene-graph.md) (the reconstruction row's menu),
[refit-all-points.md](refit-all-points.md) (the entry under it, which reads
the keypoints again from the photographs before re-triangulating),
[../background-tasks.md](../background-tasks.md) (the worker the whole-value
action runs on), [../track-view.md](../track-view.md) (the bench the point
menu's other entry stages onto), [README.md](README.md) (the other edit
families).

---

## Purpose

A reconstruction's points and its cameras were fit together, so a point always
agrees with the poses it was fit against -- including the poses that have since
been replaced. Every edit that moves a camera by hand leaves the points it
observes standing where the *old* pose put them unless something re-reads them:
the camera move settles the tracks of the one image it touched
([move-camera.md](move-camera.md)), and the resection settles the tracks of the
image it re-posed ([resect-image.md](resect-image.md)), but a point seen by
images neither of those touched is left describing a geometry that has moved
underneath it.

Retriangulation is that re-reading, asked for deliberately. On one point it is
the question "where do this point's own pixels put it now?", asked of a point a
reviewer is looking at and suspicious of, and answered in one sentence that
names the verdict rather than merely moving the dot. On the whole value it is
the same question asked of everything, which is what a reviewer wants after a
run of camera moves, and it is slow enough to belong on a worker.

It is deliberately **not** an adjustment. A bundle adjustment moves the poses
and the points together toward a joint optimum, which is a different claim about
the capture; this moves the points alone, and leaves a reader able to say which
of the two produced what they are looking at.

---

## Invocation

**One point.** Right-click a point in the 3D viewport -- its dot or its patch,
which the GPU pick decodes to the same point -- or its row in the Track Table,
and choose `Retriangulate Point ▸` (G3 of the interaction rules,
[../interaction-rules.md](../interaction-rules.md)). A right
*drag* is the viewport's zoom and opens nothing;
[../viewport-navigation.md](../viewport-navigation.md) § "The point context
menu" carries that distinction and the menu's other entries.

**Every point.** Right-click a reconstruction row in the Scene Graph tree and
choose `Retriangulate All Points ▸`.

Each is a submenu of the two fits, as `Refine All Normals ▸` is of its steps
([refine-all-normals.md](refine-all-normals.md)), under the same two names in
both menus:

- **`All Observations`** reads every usable observation of a point, as the
  core operation does by default.
- **`Consensus`** reads the observations a strict majority of the point's track
  agree on, keeps every observation in the track, and selects one that
  disagrees (§ "The consensus fit").

Both are greyed, with the reason as hover text, when the node cannot be
retriangulated: its observations carry no pixel to cast a ray through, no image
carries a pose, or an operation is already running on it. How many cameras the
posed images are taken through is not a reason: each observation is solved
through its own image's camera, so a rig with one camera per sensor is
retriangulated like any other value. One function answers that question --
`state::edits::retriangulate_refusal` -- and the menu entry, the wire's two
tools and the operations themselves all ask it, so the greyed entry and a call
that asks anyway give one answer. A greyed entry is a plain item rather than a
submenu, since a greyed submenu would not show why.

Over MCP the same two actions are `retriangulate_point` and
`retriangulate_all_points`, whose `fit` is `"all_observations"` (the default)
or `"consensus"`, with an optional `consensus_px` for the consensus fit's bound
([../mcp-server.md](../mcp-server.md)).

---

## Mechanism

Everything below lives in `sfmtool-core` as one function,
`reconstruction::retriangulate_points` in
[retriangulate.rs](../../../crates/sfmtool-core/src/reconstruction/triangulation/retriangulate.rs).
The viewer wraps it twice, in
[edits.rs](../../../crates/sfm-explorer/src/state/edits.rs): once synchronously
for the point, and once as a background job for the value. Both wrappers pass
the core's default options with one field set, the fit the entry names
(`RetriangulateOptions::fit`, from the viewer's `RetriangulateFit` in
[retriangulate_fit.rs](../../../crates/sfm-explorer/src/state/edits/retriangulate_fit.rs)),
so the two entries cannot disagree about what a retriangulation is.

The core function gathers each named point's pixels, the poses and the value's
own constraint columns, runs the batch operation once, and writes each answer
back. **Which points** it was asked for also decides the shape of the edit:

- **One point** is an overlay edit. The point's whole record is re-added with
  its new geometry and the old index is deleted, so the base is the same `Arc`
  the node goes on drawing and every other index still means what it meant. The
  point itself takes a **new index**, and the version's map is a
  `PointMap::Replaced` that carries the selection, a copied point id and every
  panel's prepared state onto it. A point whose answer is the geometry it
  already has is not rewritten and keeps its index; the version is still
  pushed, and its entry says `unchanged`.
- **Every point** is a bulk edit. The overlay is folded in, the whole point list
  is rewritten, and the next version's base is a new value with an empty
  overlay. It deletes no point and creates none, so no index moves and no panel
  cache has to be dropped for a renumbering; what is dropped is what the panels
  cached *about* the geometry, which the frame does off `Polled::installed` when
  the version lands.

What each point comes back as is the core operation's to say, and this is where
the two layers meet:

- a point whose rays still cross comes back **finite**, at the place they cross;
- a point a minority of its own observations see behind them is solved on the
  majority, which the report calls out;
- a point every ray of which passes behind a camera that sees it, or whose rays
  no longer cross at all, comes back as the **direction** they agree on -- the
  honest statement of what is left;
- a point the value carries as a direction is read as one and stays one;
- a point the value **holds** at a coordinate is never read: it is not in the
  solve and not in the answer, and asking for that point alone is refused by
  name;
- a point the value **ranges** keeps its distance, and only its direction is
  re-read, from its reference image's camera centre at these poses; a ranged
  point whose reference image has no pose is solved free, and where that makes
  it a direction its constraint is **released**, written free, because the
  format allows no direction at a finite distance;
- a point fewer than two of whose observations state a usable ray keeps the
  geometry it had, because the operation has nothing to say about it and saying
  nothing is not the same as saying it is nowhere;
- under the consensus fit, a point no strict majority of whose observations
  agree on a place keeps the geometry it had too, and every other point is
  solved on the observations that agree (§ "The consensus fit").

The patch frame of a point that moved is rescaled so the patch keeps the angular
size it had, by the same ratio the adjustment and the camera move resize theirs
by. A point that moved stores the RMS of its reprojection errors at its new
geometry, measured from the inline keypoints; a `sift_files` value without that
column keeps the error it had.

### On a worker

The whole-value action is a background operation, `Retriangulate all points`
under `All Observations` and `Retriangulate all points with the consensus fit`
under `Consensus` ([../background-tasks.md](../background-tasks.md)), so the
Background Tasks panel says which fit is running. It reports the core
function's three stages -- gathering the arrays, the solve, writing the answer
back -- into the Background panel, and it is **cancellable**: the flag is read at
each of those boundaries, and a cancelled run pushes no version and writes a
failed entry carrying how far it got. The array solve runs to its end once
entered, so a cancel lands between stages rather than inside one. The
consensus run at its default bound adds a `consensus bound` stage, which
measures the base's median noise where it has not been measured, and nests
each round's three stages, with the `median noise` it measures on the round's
answer, under a `round` of its own; the flag is also read before each round,
and inside each measurement of the median noise. The `consensus bound` stage
has a share of the bar of its own, one round's, ahead of the rounds', so the
count it reports does not fill the bar before the first round starts.

The single-point action is synchronous, because one track's rays are a
microsecond of arithmetic whatever the reconstruction's size. Under the
consensus fit at its default bound, the first run on a base also measures that
base's median noise, in a `consensus bound` stage of its own, on the same
thread, through the edit's own progress. That measurement is bounded by the
value's size and reads no file: the gate admits only a value with inline
keypoints, so it is one projection per observation and a median, measured at
about 0.1 µs per observation in a release build (4 ms over the dino solve
subset's 29,961 observations, 77 ms over 800,000), so it stays under a second
up to about ten million observations, and it is taken once per base: every
later run on a version of that base reads the value kept. A measurement that is
cancelled or fails keeps nothing, so a whole-value run cancelled in its
`consensus bound` stage leaves the next run to measure again.

---

## The consensus fit

`Consensus` runs the core operation's consensus fit (`PointFit::Consensus`,
[../../core/reconstruction/triangulation-rules.md](../../core/reconstruction/triangulation-rules.md)
§ "The consensus fit"): each point's observations are first narrowed to those a
strict majority of its usable observations, at least two, agree on within a
pixel bound, and every rule reads the narrowed track. An observation the fit
leaves out is **disagreeing**, and a point no such majority agrees on has **no
consensus**.

**It keeps every observation.** A disagreeing observation stays in its track
and in the value: the run removes no observation, marks none, and removes no
point. Its point is solved without it, so it shows as a large reprojection
error, in Track View and in the Track Table's *Max. error (px)* column
([../track-table.md](../track-table.md)), where a reviewer can see it and judge
it. A point with no consensus keeps the geometry it had. Taking an observation
out of its track is the bench's work ([../track-view.md](../track-view.md)),
reached from the point menu's `Edit on Bench`.

**The default bound** is the adjustment in passes' `set_aside_sigmas`, 5,
times the reconstruction's **median noise**: the capture's σ the passes read
off their residuals, `median_noise`, measured over every observation of the
value as it stands (`SfmrReconstruction::median_noise_px`,
[../../core/geometry/bundle-adjustment.md](../../core/geometry/bundle-adjustment.md)
§ "The noise estimate"). That is the bound at which the passes' mismatch test
sets an observation aside, so a run names as disagreeing what the adjustment
would call a mismatch at the noise level the reconstruction's own residuals
measure. The noise is the base's
(`EditedReconstruction::base_median_noise_px`), measured once per base and kept
for every version that shares it, for the reason the bench's point-or-bearing
test reads the base's reprojection noise: a version differs from its base by
point edits, while the measure is over every observation. The menus' entries
always read the default bound; the wire's `consensus_px` gives another, which a
run reads as given, in one call.

**The whole-value run reads the default bound in rounds.** Round 1 reads 5
times the base's median noise. Each later round reads 5 times the median noise
of the answer the round before gave, and solves the version at the cursor
again: the consensus fit samples its places from the observations alone, so a
round's answer depends on its bound and not on where the round before left the
points. A later round is kept only where its answer's median noise is lower
than the noise its bound was stated in, and another round follows only while
that noise fell by more than the passes' `settled_sigma_fall`, a tenth, up to
four rounds (`CONSENSUS_ROUNDS`). The answer kept is the last round kept, and
its sentence names the round where it is not the first. This is
`state::edits::retriangulate_fit::retriangulate_every_point`.

The rounds are there because one bound does not work on a reconstruction whose
points were placed through mismatched observations. Its residuals are measured
at points those mismatches pulled away, so its median noise reads far above the
keypoints' own and the bound names only the worst of them. Measured on the test
data, with 5 times the median noise as the bound, from the files as they are
and from the ground truths with a share of their keypoints moved to random
pixels in their images and every point then placed through every observation,
measured with a throwaway test over the core's `retriangulate_points`:

| Reconstruction | Keypoints moved | Median noise | Round 1: named, of them moved | Rounds | Kept round: named, of them moved |
|---|---|---|---|---|---|
| seoul_bull ground truth v02 | none | 0.086 px | 39 | 1 | 39 |
| seoul_bull solve subset | none | 0.256 px | 43 | 1 | 43 |
| dino ground truth | none | 0.095 px | 397 | 1 | 397 |
| dino solve subset | none | 0.826 px | 217 | 1 | 217 |
| seattle_backyard ground truth | none | 0.048 px | 58 | 1 | 58 |
| seattle_backyard solve subset | none | 0.191 px | 116 | 1 | 116 |
| kerry_park ground truth v02 | none | 0.127 px | 78 | 1 | 78 |
| seoul_bull ground truth v02 | 251 of 1,220 | 24.9 px | 128, 121 | 3 | 152, 141 |
| dino ground truth | 4,654 of 23,432 | 146 px | 2,535, 2,433 | 4 | 4,576, 4,467 |
| seattle_backyard ground truth | 463 of 2,377 | 28.3 px | 350, 319 | 3 | 396, 339 |
| seoul_bull ground truth v02 | 364 of 1,220 | 55.6 px | 47, 37 | 2 | 63, 54 |
| dino ground truth | 6,974 of 23,432 | 259 px | 1,451, 1,095 | 4 | 3,791, 3,647 |

On every file as it is, round 1 changes the noise by under a tenth and is the
only round. With a fifth of the keypoints moved, the rounds bring the bound
down from 124, 731 and 141 px to 0.61, 0.59 and 37 px and name most of the
moved observations; they leave 56, 72 and 37 points with no consensus, whose
observations they do not name. With three tenths moved, the
noise falls by little each round, and the run names a fraction of them. A
caller that knows the keypoints' noise states the bound instead: at 2 px the
same thirty-percent dino run names 6,316, all of them moved. On the seoul_bull
ground truth v02 as it is, the default bound names 39 observations and leaves
3 points with no consensus.

**The one-point run reads one bound**, 5 times the base's median noise: the
rounds measure the noise of a whole value's answer, and a run that solves one
point produces none.

**What it selects.** The viewer's selection holds one point and, with it, one
image, which together name one observation; it holds no set of points or of
observations. So a run selects one thing, after the row that pushed its version
and as whoever asked for the run
(`AppState::select_consensus_found`): the first disagreeing observation of the
point with the most of them, the lowest index among points with as many, as a
Track View row click selects an observation -- the point, then its image, with
the observation's keypoint brought into view in Image Detail. Where no
observation disagrees it selects the first point with no consensus, and no
image; where there is neither, the selection is left as it is. The rest are
counted in the run's Action Log row and listed in the wire's reply
([../mcp-server.md](../mcp-server.md) § "`retriangulate_point` /
`retriangulate_all_points`").

---

## The version

| | One point | Every point |
|---|---|---|
| Version label | `Retriangulated point 1207 in seoul_bull` | `Retriangulated seoul_bull` |
| Under `Consensus` | `Retriangulated point 1207 in seoul_bull with the consensus fit` | `Retriangulated seoul_bull with the consensus fit` |
| Entry | that label, under `Consensus` the bound, then `: finite, now point 5310`, then the serials | that label, under `Consensus` the bound, then the counts, then the serials |

Under `Consensus` the label names the fit, so the Edit History panel tells the
two runs apart, and the entry gives the bound after it: `at 0.428 px (5 ×
median noise 0.086 px)` for the default bound, with `, in round 3` before the
closing parenthesis where a later round was kept, and `at 2.000 px` for a bound
the wire gave.

The point entry's tail is the core operation's **status** for that point
(`RetriangulateReport::point`), in the words its outcome displays, which are
held once in `sfmtool-core` for the Action Log and the wire. First the verdict,
in the words `PointVerdict::label` holds: `finite`, `finite, on the observations
that agree`, `at infinity`, `at its held distance`, `too thin to place, so at
infinity`, `no depth in its rays at the noise level, so at infinity`, `behind a
camera that sees it, so at infinity`, `past the reprojection bar, so at
infinity`, `too few observations to place, so left where it was`, `no place
most of its observations agree on, so left where it was`. A point solved on the observations that agree then says how many it
left out -- `(1 observation that sees it behind was left out)` -- and a point
whose answer is the geometry it already had says `unchanged`. Under the
consensus fit, a point the fit found disagreeing observations of then says how
many, `1 disagreeing observation kept`. Then, where the
point was rewritten, the index it took: `now point 5310`. A point that was not
rewritten keeps its index and the tail names none. Last, where the call
released the point's constraint, `its constraint released`. That tail is the
answer the gesture was asked for: a point that did not move because one photograph is all
that sees it says so, rather than reporting silent success, and an agent reading
the entry learns where to find the point next.

```text
Retriangulated point 1207 in seoul_bull with the consensus fit at 0.428 px
(5 × median noise 0.086 px): finite, 1 disagreeing observation kept, now point
5310 (v3 → v4)
```

The whole-value entry's tail is what the run did, in the same shape every other
bulk edit reports, each count read off the per-point statuses: how many of how
many points moved, how many crossed to or from infinity, how many of those
were released from their constraint, how many each rule
turned into a direction (`too thin to place`, `with no depth in their rays at
the noise level`, `behind a camera that sees them`, `past the reprojection
bar`), how many were placed on the observations that agree, how many were left
where they were for too few observations, how many were left where they were
with no consensus, how many disagreeing observations were kept, how many were
held, and the median distance a point that stayed finite travelled. A count of
zero is left out, so the two consensus counts appear only under the consensus
fit:

```text
Retriangulated seoul_bull: 6 of 9 points moved, 4 crossed to or from infinity,
1 released from their constraint, 1 too thin to place, 2 with no depth in their
rays at the noise level, 1 behind a camera that sees them, 1 placed on the
observations that agree, 1 left where they were for too few observations,
1 left where they were with no consensus, 2 disagreeing observations kept,
1 held, median shift 1.0000 (v3 → v4)
```

The words for each rule that makes a direction come from one exhaustive match
over `PointVerdict` in `edits.rs`, so a verdict added to the core does not
compile until the sentence has words for it. Both entries run the operation at
its defaults but for the fit, where the angular floor, the likelihood rule and
the reprojection bar are off, so of those rules only cheirality turns points
into directions here; the sentence still names every rule, for the day an entry
passes others.

A refusal pushes no version and writes one failed entry, in the state's own
words, which are the words the greyed menu entry carries. Under the consensus
fit, a bound the wire gave that is not a finite, positive number of pixels is
refused in the core's words, and a default bound that cannot be measured, as
on a value none of whose observations has a valid residual, is refused with
the reason.

---

## Testing

The core function's own tests are
[triangulation-rules.md](../../core/reconstruction/triangulation-rules.md) § "Testing";
what is tested here is the wrapping.

- **The point edit leaves the base alone.** The node's base is the same `Arc`
  afterwards, the point count is unchanged, the nudged point has come back
  toward the place its own pixels state, and the point beside it has not moved.
- **It takes a new index the selection follows.** The selected point is live
  afterwards and is not the index it was.
- **The entry names the version, the verdict and the new index**, carries the
  two stages a point edit has, and is timed from the work rather than from the
  row.
- **A point the answer leaves as it was says so**: retriangulating a settled
  point again reads `finite, unchanged` and names no new index.
- **The whole-value entry counts each kind of status**: over a report holding
  one point of each kind, two of them made directions by the likelihood rule,
  and two disagreeing observations, the sentence names every count and leaves
  out none.
- **Undo puts the point back**, byte for byte.
- **The bulk edit pushes one version with a new base**, the same point count,
  the label `Retriangulated <node>`, a point pulled back toward its truth, a
  selection that did not have to move, and an entry naming the counts.
- **A cancelled run pushes no version**, leaves the geometry where it was, and
  writes one failed entry saying it was cancelled.
- **A node with no pixel per observation is refused** in the sentence the greyed
  entry carries, and the refusal quotes it.
- **A node whose images are taken through two cameras is retriangulated**, from
  the state and over the wire.
- **The menu's requests are carried out**: `Retriangulate Point ▸ All
  Observations` selects and pushes its version;
  `Edit on Bench` stages the track and raises Track View, which is
  asserted against a dock the test closes that panel out of first.
- **The viewport menu itself**, headless: a right click on a point opens it,
  names the point and selects nothing, a right click on nothing opens nothing, a right drag past
  egui's threshold opens nothing, each entry reports the point the menu was
  opened on, each of `Retriangulate Point ▸`'s two entries with its own fit, a
  busy node draws both entries and lets neither be chosen nor the submenu open,
  and on a node with no pixel per observation `Retriangulate Point` is a greyed
  item that opens no submenu.
- **The Scene tree entry** is a submenu on a node with inline keypoints that
  runs nothing when opened, holds `All Observations` above `Consensus`, and
  reports each entry's own fit for the node it was opened on; it is drawn and
  dead without inline keypoints, and drawn and dead while an operation runs on
  the node.
- **The wire**: `retriangulate_point` pushes a version whose report names the
  verdict and either the new index or that the point was unchanged, and `retriangulate_all_points` defers to the worker and comes back
  with the version.

The consensus fit's tests are in
[retriangulate_fit/tests.rs](../../../crates/sfm-explorer/src/state/edits/retriangulate_fit/tests.rs),
over the resectable node with one observation of a long track moved 30 px and
half the observations of an even track moved, each its own way:

- **The point edit moves the contaminated point and keeps its observations**:
  it lands within a thousandth of the distance the fit over every observation
  leaves it from the place its clean pixels state, its track lists the same
  images in the same order, the moved observation is the one disagreeing
  observation reported, the default bound is 5 times the median noise, the
  point and the moved observation's image are selected with its keypoint asked
  into view, and the label and entry name the fit, the bound and the count.
- **The whole-value run moves, counts and selects**: one version labelled
  `Retriangulated <node> with the consensus fit`, run as the operation of that
  name, with the observation and point counts unchanged; the contaminated point
  on its truth; the split point exactly where it was and reported as the one
  with no consensus; the disagreeing observation reported and selected; an
  entry giving the bound and both consensus counts; and undo putting every
  point back byte for byte.
- **A cancelled consensus run pushes no version** and writes its operation's
  cancelled entry.
- **A cancel while the default bound is measured** ends the whole-value run
  and the bound's resolution as cancelled, and a later call measures the
  noise, since nothing was kept.
- **The default bound is measured in a range ahead of the rounds**: its
  stages nest inside `consensus bound`, and the bar is past its start and
  short of its middle when the first round starts.
- **A bound given is read as given**, with no median noise and in one round,
  and a negative one is refused in the core's words and pushes nothing.
- **The selection rule**: the point with the most disagreeing observations,
  the lowest index among equals, and its first; with none, the first point
  with no consensus and no image; with neither, nothing.
- **The rounds**: on the resectable node with every fifth observation moved by
  up to 25 px and every point placed through them, the default bound keeps a
  round after the first, at a tighter bound than round 1's, and it names more
  of the moved observations than one run at round 1's bound.

Over the wire ([mcp/tests/edit.rs](../../../crates/sfm-explorer/src/mcp/tests/edit.rs)):
both tools read `fit` and `consensus_px` and refuse a bound that is not a
finite, positive number, a bound with the fit over every observation, an
unknown fit and a bound that is not a number, each in a sentence;
`retriangulate_point` with the consensus fit replies with its `consensus`
object, and without it with none; and `retriangulate_all_points` with the
consensus fit at a bound given runs as its own operation and comes back with
the bound, the counts and what it selected.

---

## Non-goals

- **Moving a camera.** The poses are the input, not the output. An answer that
  moved them would be an adjustment, and there is one of those already
  ([bundle-adjust.md](bundle-adjust.md)).
- **Adding, removing or walking an observation.** The track is read as it
  stands, under the consensus fit too, which reports the observations that
  disagree and keeps them. Deciding which sightings a track should have is the
  bench's work ([../track-view.md](../track-view.md)), and the point menu's
  `Edit on Bench` is how a reviewer gets there from the same gesture. The edit that reads every
  point's keypoints again from the photographs and moves them, as the bench's
  *Fit* does for one track, is [refit-all-points.md](refit-all-points.md).
- **Deleting a point the observations cannot place.** A point too few
  observations place, or with no consensus, keeps what it had and is counted, because a retriangulation asked for by hand
  should not quietly cost a reviewer their structure. Deleting is its own
  gesture.
- **A per-point choice of rules.** The options exist on the core function, and
  both entries pass its defaults but for the fit, and for the consensus fit's
  bound only over the wire. A dialog for the angular floor, the
  likelihood rule's noise level and the reprojection bar is a thing to add when
  somebody wants one, not before.
