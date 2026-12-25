# Flood filling a surface with patches

**Status:** Draft. Nothing here is built and nothing is decided. The draft
takes as given how the work is done by hand in SfM Explorer today (§ "The hand
process"), and proposes an operation that does the same from one patch. Not
decided: the spacing of the patches, the test that says a surface has ended
and its thresholds, what is done about thinly observed patches, whether the
run deletes the points it supersedes, and the operation's names. See
[Open questions](#open-questions).

Extends [surface-co-solve.md](surface-co-solve.md) §
"[Use 2: flood filling a surface](surface-co-solve.md#use-2-flood-filling-a-surface)",
which links here; § "[What it keeps of the earlier proposal](#what-it-keeps-of-the-earlier-proposal)"
says which of that section's proposals stand and which change. It would add an
op to [ops.md](../ops.md) and an edit to
[gui/edits/](../gui/edits/README.md), and it automates the hand workflow of
[gui/track-view.md](../gui/track-view.md#surface-tiling-mode) § "Surface
Tiling Mode". The size of the patches is not decided here: it is the subject
of [patch-footprint-selection.md](patch-footprint-selection.md) and
[surface-footprint-analysis.md](surface-footprint-analysis.md).

## Purpose

A reconstruction that stores patches describes each point by a small oriented
square of surface, measured from the photographs that see it. When the points
come from feature matches, the patches on one surface have the sizes and
orientations of the features that were detected there: they overlap in some
places, leave gaps in others, and face in slightly different directions. This
draft proposes an operation that, given one patch on a surface, covers that
surface with patches of one size laid side by side, each measured from the
photographs, until the surface ends, and that removes the feature-derived
points the new patches replace. The result is a surface described by uniform
patches that follow it, where there was a scatter of patches that only sample
it.

By hand, this takes a person 3 to 4 seconds per patch and several hours per
capture. Most of that time is the person: the steps the viewer runs for each
patch take a fraction of a second. What the person contributes, beyond
pressing the keys, is one judgement: where the surface ends. The operation is
therefore mostly a question of how an algorithm makes that judgement, and
§ "[Stopping](#stopping)" is the centre of this draft.

## Words

- The **start patch** is the one patch the run is given.
- The **sheet** is the set of patches a run lays, the start patch included.
  A **sheet patch** is one of them.
- A **candidate** is a copy of a sheet patch placed beside it and not yet
  accepted or refused. Its **parent** is the sheet patch it was copied from.
- The **frontier** is the set of places beside the sheet where no candidate
  has been tried.

The glossary keeps *tile* for one view's render of a patch and *seed* for the
pixel an observation starts from ([GLOSSARY.md](../GLOSSARY.md) § "The
bench"), so a sheet patch is not called a tile and the start patch is not
called a seed. *Surface tiling* stays the name of the hand workflow.

## The hand process

The operation is drawn from how a sheet is laid by hand with Track View's
Surface Tiling Mode.

- **The aim is to replace the feature-derived patches of a surface.** Those
  patches vary in size and orientation. The person finds a patch size that
  suits the texture of the surface, lays patches that roughly fill the bounds
  of the surface wherever there is enough detail to resolve a patch with its
  normal, and deletes the points that were there before.
- **The patch's own frame gives the direction and the distance of each
  step.** A patch's neighbours are the places one patch width along its two
  frame axes, so neighbouring patches meet edge to edge.
- **The boundary of the surface is where the laying stops.** A person sees
  the boundary in the photographs and does not step past it. The stops are
  chosen by eye before the step is made.

For each patch the person presses *Duplicate* and moves the copy one patch
width along a frame axis. The mode then runs the tiling sequence on the copy:
*Fit*, *Masked Plane Normal*, *Fit*, *Find matches by geometry*, *Masked Plane
Normal*, *Fit*, *Commit*
([gui/track-view.md](../gui/track-view.md#surface-tiling-mode)). The copy
carries its parent's patch frame, size, observations and thresholds
([core/bench/editable-track.md](../core/bench/editable-track.md#duplicating)).

### One recorded session

These figures are read from the edit history of one hand session of about
five hours, on a 143-image indoor capture taken with one camera. They are
observations of one session, not measurements of the method.

- The history holds 6,693 versions. Late in the session the tiling sequence
  completes in about 0.3 s, and a patch takes the person 3 to 4 s.
- There are 696 commits: 510 create a point and 186 replace one. In the mode,
  a commit replaces a point when a copy that was already committed is moved
  again.
- 2,532 points are deleted, in 32 bulk deletions. The point count goes from
  4,155 to 2,048 while sheet patches are added.
- Of 667 geometry searches, 314 find no new image. The last stretch of sheet
  patches are two-view tracks: a copy inherits its parent's views and often
  keeps only those.
- *Expand All Track Views* is run once before the laying, and takes the
  median track from 3 to 9 views.
- Between stretches of laying, six rounds of bundle adjustment, a refit and
  *Refine All Normals* are run.
- The result is a floor covered by a continuous sheet, two long strips
  covered along their length, and wall pictures each covered by a few large
  patches.

Because the stops were chosen by eye before stepping, the history shows where
each sheet ended and holds no failed attempt. It gives examples of accepted
neighbours and none of a step that should have been refused.

## Where it sits

The run reads a reconstruction that stores patch frames and inline keypoints,
with posed images. In the recorded session it came after the track views were
expanded, so that the start patch and its neighbourhood were observed from
many images, and it alternated with joint solves: a stretch of laying, then a
bundle adjustment, a refit and a normal refinement over the whole
reconstruction, then more laying. The operation is one such stretch on one
surface. It moves no camera and runs no joint solve. A caller runs it once per
surface, from a start patch on each, and runs the whole-reconstruction steps
between runs as the hand process does.

## What it keeps of the earlier proposal

| [surface-co-solve.md](surface-co-solve.md) § "Use 2" proposes | Here |
|---|---|
| From one patch, grow a sheet until the surface ends | Kept. |
| New patches are copies of edge patches, shifted in their plane and fitted | Kept. The copy and the shift are the bench's `duplicate` and `translate_patch`. |
| The shift is half a diameter, so neighbours overlap by half | Changed to one patch width, edge to edge, as the hand process does. The choice is argued in § "[Spacing](#spacing)" and left open. |
| Each new patch takes its first normal from the accepted patches beside it | Kept in a narrower form: from its parent alone, through the copy. |
| The repeated step runs on a band a ring or two behind the frontier | Not kept. A sheet patch is measured once, by the tiling sequence's steps, and is not revisited by the run. Whole-reconstruction refinement between runs takes that place. |
| Refuse a candidate whose fit fails or whose ZNCC is under a bar, or that too few views see | Kept (§ "[Stops the measurement reports](#stops-the-measurement-reports)"). |
| Refuse a candidate whose normal turns more than a set angle from its neighbours' | Kept as one of four candidate tests, none chosen (§ "[The continuity test](#the-continuity-test)"). |
| Refuse a candidate that lands on or beside an existing point | Changed. An existing sheet patch stops the frontier. Any other existing point is superseded (§ "[Superseding existing points](#superseding-existing-points)"). |
| A candidate that loses a view to an occluder is tried smaller or shifted | Not kept. A sheet has one patch size, and the masked-plane normal's patch surface already leaves out the part of a square an occluder hides. |
| A context-menu entry on a patch, run as a background task with progress and cancel | Kept. |
| The new patches arrive on the bench to be reviewed, trimmed and committed | Changed. The run writes one version of the reconstruction with a report, as Fill Surface Gaps does, and is reviewed from the report. |

## The start patch and the size

The start patch is a finite point of the reconstruction with a patch frame
and at least two observations. A point at infinity is refused: it is a
direction and has no surface to step along.

**Every patch of a sheet has the start patch's half-extent.** The size is
chosen for the surface, not for each patch, which is what
[surface-footprint-analysis.md](surface-footprint-analysis.md) decides for
patches in general and what the hand process does. This draft does not choose
the size. The run takes it from the start patch as the caller prepared it, or
from a setting that states it. A caller that wants a size chosen by a rule
applies that rule to the start patch first: the anchor floor of
[patch-footprint-selection.md](patch-footprint-selection.md) is the smallest
size at which the patch resolves a normal, and the factor above it is that
draft's open question. Whether the size is one length in scene units or one
footprint in each patch's reference-view pixels is the "Units" question of
[surface-footprint-analysis.md](surface-footprint-analysis.md) and matters
for a sheet that recedes from the cameras.

The start patch is put through the same steps as a candidate before any
candidate is placed, at the sheet's size, so that the sheet does not start
from a feature-derived normal. Whether it then replaces the point it came
from, as a commit of a track with an origin does, is part of
§ "[Superseding existing points](#superseding-existing-points)".

## The frontier

### Neighbours

Each sheet patch has four neighbours: the places one step along `+u`, `−u`,
`+v` and `−v` of its own patch coordinate system. A candidate is a copy of its
parent moved by `translate_patch` with a `by` of one step on that axis and
nothing along the normal
([core/bench/editable-track.md](../core/bench/editable-track.md#placing-sizing-and-turning-by-hand)).
The run gives every sheet patch a cell `(i, j)` on an integer grid, `(0, 0)`
for the start patch, and a neighbour's cell differs by one in `i` or in `j`.
A cell is the unit the frontier and the report are stated in: each cell is
tried at most once, and a cell with an accepted patch is never a candidate
again. The grid is bookkeeping, not geometry. On a curved surface the patches
of a ring of cells do not close exactly, so two cells that are neighbours on
the grid can hold patches that overlap or leave a gap; how much, on the
surfaces the operation is meant for, is not measured.

### Spacing

One step is one patch width, two half-extents, in the hand process. With that
step the squares of neighbouring patches meet edge to edge and a surface is
covered once. [surface-co-solve.md](surface-co-solve.md) proposes half that,
so that each patch overlaps its neighbour by half. The two differ in three
ways:

- **Cost.** Half the step is four times the patches for the same area.
- **What overlaps.** A stored patch surface covers only its patch's own
  square ([core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md#which-cells-are-the-surface)).
  At one patch width the stored surfaces of two neighbours share no texel, so
  the agreement Fill Surface Gaps computes between two stored surfaces
  ([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#agreement))
  has nothing to compare. At half a width they share half their texels. The
  masked-plane normal's read square is three patch widths across at its
  default, so at either step a candidate's reading covers its parent's whole
  square, but that reading is held only while the step runs.
- **What a later step finds.** Edge-to-edge patches are closer than Fill
  Surface Gaps' `min_separation`, so that operation adds nothing to a sheet.
  A sheet at half a width gives every pair an overlap to compare after the
  run, by any reader of the file.

The draft proposes one patch width as the default, because it is what the
hand process uses and the only spacing with a recorded result, and a setting
for the step in patch widths. The choice stays open until the continuity test
is chosen, since that test decides whether the overlap is needed.

### What a candidate inherits

A candidate takes from its parent what `duplicate` copies: the patch frame
(so its size, its normal and its in-plane orientation), every observation
with its keypoint, and the thresholds. It has no origin, so its commit creates
a point. Before the move, the copy's verdicts are handed back to the
thresholds and its `out` observations are dropped, as Surface Tiling Mode
does: an observation refused for the parent's ground is not a refusal about
the candidate's
([core/bench/editable-track.md](../core/bench/editable-track.md#dropping-the-out-observations)).
The move carries every kept observation's keypoint by the displacement, and
turns `out` any that leaves its photograph.

It does not take its parent's measured patch surface as its own. The surface
is stated against the parent's square, and the candidate's is measured by its
own normal step.

### Measuring a candidate

The steps are the tiling sequence's, called as core functions: fit,
masked-plane normal, fit, geometry search with the evaluation that judges
what it proposes, masked-plane normal, fit. The first normal step comes
before the search so that the search projects a patch that already faces the
way its views agree on; the second comes after it, with the views the search
added. The last fit is repeated until it moves the centre by less than a
settled distance, with a cap on the count, as Fill Surface Gaps repeats it
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#acceptance)).
Over a reconstruction that holds patch surfaces, the normal step measures the
candidate's patch surface. An accepted candidate is written with the record a
commit of its track writes.

A candidate differs from a fill-in of Fill Surface Gaps in where it starts. A
fill-in starts from pixels, with the mean viewing direction as its normal, and
takes no frame from its neighbours, so that its agreement with them shows the
measurement repeats. A candidate starts from its parent's frame and
observations, because that start is what lets a sheet follow a slope with few
views. Its agreement with its parent is therefore weaker evidence than a
fill-in's, which § "[The continuity test](#the-continuity-test)" has to allow
for.

### Order

The sheet grows in rings: the candidates of ring `r + 1` are the untried
neighbour cells of the patches accepted in ring `r`. Within a ring the
candidates do not read one another, so they can be measured in parallel, and
the run's answer does not depend on the thread count. Where a cell has
accepted neighbours on more than one side, it is tried once, from one parent,
chosen by a stated rule (the parent with the most `in` observations, then the
lower cell). A cell refused from that parent is not tried from another in the
proposal; whether it should be is open, since a refusal can be the parent's
fault. The hand order was the person's and is not a model: a recorded session
shows the order one person chose, not that the order matters.

### Following a slope or a bend

A candidate is placed in its parent's plane and starts with its parent's
normal. Where the surface slopes away from that plane, the fit moves the
candidate's centre onto the surface the views agree on and the normal step
turns it, and the next candidate starts from the turned frame. The sheet
follows a curve one step at a time, by as much per step as the fit and the
normal step can correct from a start one patch width away. How large a bend
per step that is has not been measured. A candidate could instead be placed
at the height its parent's measured surface predicts at the step, extended as
Fill Surface Gaps extends a surface from the third of a square that faces a
site ([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#sites));
that is an option, not part of the proposal.

## Stopping

The sheet ends where candidates are refused. A person sees the boundary of a
surface and does not step past it. An algorithm steps past it, and then one of
two things happens: the measurement of the candidate reports that it failed,
or it succeeds on something that does not continue the surface. The first is
handled by tests the bench already has. The second needs a test this draft
has to design.

A refused candidate writes nothing, and its cell is not a parent. A sheet
grows around a refused cell where other cells reach past it, so a refusal at a
small occluder leaves a hole and a run of refusals along an edge ends the
sheet there.

### Stops the measurement reports

These are the drops of Fill Surface Gaps, read on a candidate in the same
order ([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#acceptance)):

| Stop | What happened |
|------|---------------|
| A step refused the track | a fit, a normal step or an evaluation refused it; the report keeps the step's name and its sentence |
| No finite position | the fit resolved the track to a direction |
| Not converged | the last fit still moved the centre by more than the settled distance |
| Too few views | fewer `in` observations than the minimum; an observation whose score is under the track's thresholds is `out`, so a low score ends here |
| Not localizable | the median ZNCC self-similarity radius of the `in` observations is over the track's bar: the content does not say where it is |
| No measured surface | over a reconstruction that holds patch surfaces, the normal step measured none or included too small a share of the texels |

A normal step that finds no plane is not a failed step: it leaves the normal
as it was ([gui/track-view.md](../gui/track-view.md#surface-tiling-mode)). The
candidate then carries its parent's normal unchanged, which the last row
catches only where patch surfaces are held. A geometry search that cannot run
adds no image and drops nothing.

These stops cover a textureless region in most forms: nothing localizes, so
the observations turn `out` or the self-similarity radius is over the bar.

### The continuity test

The remaining case is a candidate that passes every test above on something
that is not the parent's surface. Four cases have to be told from a surface
that continues, and from a surface that continues with a slope or a curve:

- **A parallel surface at another depth**: a step in a floor, a framed
  picture's glass in front of its wall, a table top beside the floor.
- **A crease**: a wall meeting the floor, a kerb.
- **An occluder in front**: a chair leg over the floor, a railing.
- **A textureless region** that the stops above did not refuse, because a few
  of its views found something to localize on.

Four tests are candidates. None is chosen, and they are not exclusive.

**A. The candidate's plane against its parent's.** Two readings: the offset
of the candidate's fitted centre from the parent's surface along the parent's
normal, and the turn between the two normals. The offset is stated as
parallax in pixels through the parallax rate of Fill Surface Gaps and compared
with its noise bar; the turn is judged as that operation judges a crease, both
significant against its own noise and large, so that a smooth curve passes
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#the-noise-bar)).
It reads only the two frames, so it needs no patch surfaces. It cannot detect
a depth step whose parallax is under the noise, which with two views on a
narrow baseline can be a large step. Its turn is the turn of a normal that
started at the parent's, so a normal step that found no plane reads as no
turn.

**B. Agreement where the read squares overlap.** The candidate's normal step
reads a square three patch widths across and gives each cell of it a height
above the candidate's plane, including the cells that are not members of that
plane ([core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md#the-read-square-and-its-cells)).
Those cells cover the parent's square. The test compares the candidate's
heights there with the parent's measured surface, texel by texel, as the
agreement of Fill Surface Gaps compares a fill-in with a neighbour: a median
offset as parallax, the same in units of its noise, and the count of texels
compared. It measures a depth step directly, with its sign, and a crease as a
slope across the parent's square. It needs a reconstruction that holds patch
surfaces, a measured parent, and the per-cell heights kept from the normal
step, which the step reports and no file stores. Where the parent's side of
the read square has no texture it compares too few texels and says nothing.
The two readings come from the same photographs through the same poses, and
the candidate started from the parent's frame, so agreement shows less than
it does for a fill-in
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#what-agreement-shows)).

**C. Photometric continuity across the shared edge.** A square that straddles
the edge, half on the parent and half on the candidate, is rendered on their
common plane in the views both have, and its views are compared. While the
square lies on one surface its views agree; where the far half is at another
depth or on an occluder, that half moves differently between views and the
agreement drops. This is the size curve of
[surface-co-solve.md](surface-co-solve.md#patch-size-and-where-a-surface-ends)
read at one size in one direction. It reads the photographs directly and
needs no patch surface. It shows nothing in views with little parallax, and
nothing where the far half has no texture. It is not a comparison of the two
patches' appearance: a change of material on one plane, such as a rug's
border, is not the end of a surface, and a test that asked the two patches to
look alike would stop there.

**D. The candidate moved off the place it was put.** The distance between
where the candidate was placed and where its fits left it, in half-extents,
split into the part along the parent's normal and the part across it. The
part along the normal is test A's offset. The part across it says the
sightings were pulled sideways to content that localizes better: the edge of a
textureless region, or the border of an occluder. Fill Surface Gaps has this
test as its last acceptance rule, against the site's gap. It costs nothing
beyond the fit. It cannot detect a candidate that settles where it was put on
another surface.

What each test separates from a surface that continues:

| | Parallel surface at another depth | Crease | Occluder in front | Textureless region |
|---|---|---|---|---|
| **A. Planes** | yes, where the step's parallax is over the noise | yes, where the candidate's centre is past the crease and its normal step found the new plane; a candidate that straddles the crease turns part of the way | as a depth step toward the cameras, where the candidate settled on the occluder | no |
| **B. Read squares** | yes, with the sign of the step | yes, as a slope over the parent's square | yes, with the sign that says the candidate is in front | no reading; the test is silent |
| **C. Shared edge** | yes, in views with parallax | only where the bend is large enough to change the views | yes, in views with parallax | no reading; the test is silent |
| **D. Moved** | only as its part along the normal | no | where the sightings moved onto the occluder's border | where the sightings moved to the region's edge |

No one test covers the four cases. A and D read values the run has anyway.
B is the most direct and has the most preconditions. C is the only one that
reads the photographs across the edge.

**A silent test is not a pass.** Where B and C have no reading, the candidate
is judged by A, D and the stops above. Whether a candidate with no reading
from B or C may be accepted, or may be accepted and not used as a parent, is
open.

**Thresholds are not chosen here.** To choose them, these have to be measured:

- each test's reading over neighbouring pairs that a person accepted, which a
  hand-laid sheet supplies;
- each test's reading at edges of the four kinds, labelled by a person, which
  no recorded session supplies, since a session holds no refused step;
- the keypoint noise of the capture, which the noise bar is stated in
  ([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#the-keypoint-noise));
- how each reading behaves on a candidate with two views, which is where a
  sheet's outer patches are in the recorded session.

## Views

A candidate starts with its parent's views, less the ones the thresholds turn
`out`, and gains only what its own geometry search admits. Far from a
well-observed start patch a sheet patch is thinly observed: in the recorded
session 314 of 667 searches found no new image, and the last sheet patches
laid have two views. A two-view patch fixes its depth poorly, and every test
of § "[The continuity test](#the-continuity-test)" that is stated in parallax
is weakest on it. What the operation does about this is open. The options,
which can be combined:

- **Search per candidate**, as the tiling sequence does. It is in the
  proposal. It finds views only where the candidate's own views already agree
  well enough to be searched from.
- **Start each candidate from more than its parent's views.** A candidate
  could be given a sighting in every image that observes any sheet patch
  within a few cells of it, at its centre's projection, and let the
  thresholds judge them, as Fill Surface Gaps seeds a fill-in from the images
  of both neighbours. Views lost along one line of parents then come back
  from another.
- **Expand the views of the sheet afterwards.** *Expand All Track Views* is
  the existing step and runs over every point
  ([core/bench/expand-track-views.md](../core/bench/expand-track-views.md));
  a pass over the sheet's points only would need a list of points, which that
  op does not take. It adds observations and does not move a patch, so a
  patch placed from two views stays where they put it until a refit.
- **A minimum to accept.** Fill Surface Gaps asks for three `in`
  observations, or all the images its site shares where there are fewer. A
  commit asks for two. A higher minimum ends a sheet earlier where the
  capture is thin, which may be the right place to end it.
- **A minimum to be a parent.** A candidate under some count of views could
  be written and not expanded from, so that thin patches form the sheet's
  edge and not its interior.

## Superseding existing points

A sheet replaces the points that were on its surface. The proposal for which
points those are: a finite point with a patch frame, not laid by this run,
whose centre lies within a sheet patch's square across that patch's normal
and within a stated distance along it. The form is the "in the gap" rule of
Fill Surface Gaps
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#covered)),
which reads centres only. The distance along the normal is what keeps a point
on another surface in front of or behind the sheet; its value is not chosen.
A point at infinity is never superseded. A point under a refused cell is not
superseded, since nothing replaced it.

Three things are open.

- **Delete or report.** The hand process deletes: 2,532 points in the
  recorded session. The run can delete the superseded points in the version
  it writes, or leave them and list them. Deleting in the same version keeps
  the edit whole, and one undo restores every point. Reporting leaves the
  decision to the person, at the cost of a second edit. The proposal is a
  setting, with deletion as its default.
- **What a deletion loses.** A superseded point can hold observations in
  images that no sheet patch near it observes. Deleting it removes those
  observations from a later joint solve. Whether the run keeps a superseded
  point that observes an image its sheet patch does not, tries that image as
  a sighting of the sheet patch first, or deletes regardless, is open, and
  bears on § "[Views](#views)".
- **Patches of an earlier sheet.** A sheet patch is an ordinary point and
  carries no mark in the file, as a fill-in carries none. A second run that
  reaches an earlier sheet cannot tell its patches from feature-derived
  points, and by the rule above would lay over them and supersede them.
  Whether a point that already has the sheet's size and a measured surface
  stops the frontier is open.

**Review.** The report lists each superseded point under the sheet patch that
supersedes it, by the index it had in the input. Because the run writes one
version, the version before it still holds those points, and stepping back
shows them. Where the run reports and does not delete, the superseded points
are what the viewer selects when the run ends, so that the person sees them
in the 3D view and the Track Table and deletes them with the edit the viewer
already has.

## Shape as an operation

The proposal is one op in `sfmtool-ops`, built as Expand All Track Views and
Prune Covered Observations are ([ops.md](../ops.md)), with every surface
derived from it as [operations.md](operations.md) proposes. The names below
are placeholders.

- **One run, one start patch.** The op `flood_fill_surface`, titled *Flood
  Fill Surface*, reads one reconstruction and writes the next version of it:
  the input port `reconstruction` and an output that replaces it.
- **The start patch is a param that names a point** of the input, as Refine
  All Normals' `point_indexes` name points. A point the input does not hold
  is refused as `OpError::NoSuchPoint`.
- **Settings in groups.** `size`: the half-extent, from the start patch or
  stated. `step`: the spacing in patch widths. `measure`: the masked-plane
  normal's options, the geometry search's, the settled distance and the cap
  on fits. `stop`: the keypoint noise, the bar in standard deviations, and
  one group per continuity test with a switch, so that tests can be compared
  on one capture. `views`: the minimum to accept and the minimum to be a
  parent. `supersede`: delete or report, and the distance along the normal.
  `limit`: the most sheet patches a run lays, so that a run on a surface
  with no boundary in the capture ends.
- **Checks.** The settings are checked alone. The input is refused where its
  observations carry no inline keypoint, its points carry no patch frame, no
  image is posed, or the start patch is at infinity, has no patch frame or
  has fewer than two observations. Whether a reconstruction that holds no
  patch surfaces is refused depends on the continuity test chosen: test B
  needs them.
- **Resources.** The photographs of every image, since the geometry search
  considers images that no patch of the surface observes yet. It reads no
  SIFT index.
- **Values.** One entry per cell tried, in the order of § "[Order](#order)":
  the cell, the parent's cell, where the candidate was placed, and its
  outcome. An accepted entry holds its point's index in the output, its
  views and how many the search added, the share of its texels its surface
  includes, how far it moved from where it was placed, each continuity
  test's reading against its parent, and the points it supersedes. A refused
  entry holds the stop's name, its sentence and the readings taken before
  it. Beside the entries: the counts of accepted and refused cells by stop,
  the superseded points, and whether the run ended at its limit.
- **The outcome sentence** is built from the values, as every op's is. Its
  form: the sheet patches written from the start point, the cells refused
  by stop, the points superseded and whether they were deleted, the least
  and the median count of views over the sheet, and the limit where the run
  ended at it. The version's label names the reconstruction, such as
  `Flood filled a surface of <name>`.
- **One version, one undo.** The output is a bulk edit: the sheet patches
  added and, where the setting says so, the superseded points deleted. The
  output's point map leads from each input point to its index in the output
  or to nothing. A run that accepts no candidate says its input is
  unchanged. A cancelled run writes nothing; whether it should keep the
  sheet laid so far is open.
- **Determinism.** The same answer for every thread count, by the ring order
  and the parent rule of § "[Order](#order)", as Fill Surface Gaps promises
  for its sites.

**In SfM Explorer** the entry would be on a point's context menu in the 3D
viewport, where *Retriangulate Point* is
([gui/edits/retriangulate-point.md](../gui/edits/retriangulate-point.md)),
since the run starts from a point and not from the reconstruction as a whole.
It would open a dialog of the op's settings, as *Expand All Track Views...*
does, run on the background worker with progress and cancel, and push the
node's next version. The report would stay with that version for the
session, as the report of Fill Surface Gaps does
([gui/edits/fill-surface-gaps.md](../gui/edits/fill-surface-gaps.md)).
Surface Tiling Mode stays as it is, for laying patches by hand and for
correcting a sheet. **Over MCP** the same run would be a tool named for the
op, taking the point and the settings, with a second tool that returns the
report a page at a time. From Python it would be `sfmtool.ops.run` with the
op's id, and from the command line an `sfm xform` option, as for the ops
that exist.

## Evaluating it before building

A script over the bench's Python bindings can run the proposal as written,
slowly, before any Rust is. [surface-co-solve.md](surface-co-solve.md) lists
such a script as its prototype 7.

**Against a hand-laid sheet.** Start a fill from one patch of a region a
person covered, with the other hand-laid patches of that region removed, and
compare its extent with the person's. The hand extent is a lower bound on the
surface, not its boundary: the person laid patches where there was enough
detail and stopped by eye, so a fill that goes further than the person is not
shown to be wrong by that, and one that stops short is short of at least
that much. So the comparison gives the share of the hand-laid patches' area
the fill covers, and a list of the sheet patches outside the hand extent for
a person to look at. It gives no count of false acceptances. The hand-laid
neighbours also supply each continuity test's readings on accepted pairs.

**Cases to try**, each chosen for a stop it exercises:

- a flat textured floor, where the sheet should run to the walls and the
  furniture, and where the views thin out with distance from the start patch;
- a curved strip, for following a bend and for the drift of the cell grid;
- a wall with framed pictures, for a parallel surface at a small depth step
  and a change of texture at the frame;
- a facade with repeated windows, where a candidate one period along matches
  as well as the right one and recesses are parallel surfaces behind the
  wall;
- a small textured object, where the surface curves within a few patch
  widths and its edge is an occlusion boundary against the background.

For each: where the sheet ended against where a person says the surface
ends, which stop ended it, and each continuity test's reading at the cells
on both sides of that edge.

## Open questions

- **The spacing.** One patch width or half of one
  (§ "[Spacing](#spacing)"). It follows from whether the continuity test
  needs stored surfaces that overlap.
- **The continuity test.** Which of A to D, in what combination, and their
  thresholds, from the measurements listed under
  § "[The continuity test](#the-continuity-test)". Also whether a candidate
  for which B and C are silent is accepted.
- **Patch surfaces.** Whether the run requires a reconstruction that holds
  patch surfaces, as Fill Surface Gaps does.
- **Thin patches.** Which of the options of § "[Views](#views)" the run
  takes, and the minimum number of views to accept and to be a parent.
- **Superseded points.** Deleted or reported, the distance along the normal,
  what happens to observations only a superseded point holds, and whether an
  earlier sheet stops the frontier
  (§ "[Superseding existing points](#superseding-existing-points)").
- **The start patch.** Whether it replaces the point it came from, and
  whether a run may start from a track on the bench in place of a point.
- **A second parent.** Whether a cell refused from one parent is tried from
  another, and whether a candidate with several accepted neighbours starts
  from one of them or from a frame fitted to all.
- **Revisiting.** Whether sheet patches are measured again once their
  neighbours exist, as the band behind the frontier in
  [surface-co-solve.md](surface-co-solve.md) would, or whether the
  whole-reconstruction refit and normal refinement between runs are enough.
- **Curved surfaces.** How far the cell grid drifts on a curved surface, and
  what the run does where two cells' patches overlap or leave a gap.
- **A cancelled run.** Whether it writes the sheet laid so far.
- **Size within a sheet.** Whether one length in scene units holds over a
  surface that recedes from the cameras, the "Units" question of
  [surface-footprint-analysis.md](surface-footprint-analysis.md).
- **Names.** The op's id and title, the report's field names, and whether
  *sheet patch*, *candidate* and *parent* go into the glossary.
