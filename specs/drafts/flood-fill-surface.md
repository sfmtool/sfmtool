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

By hand this takes a person 3 to 4 seconds per patch, and the steps the
viewer runs for each patch take a fraction of a second. What the person adds
is one judgement: where the surface ends. How an algorithm makes that
judgement is the main subject of this draft (§ "[Stopping](#stopping)").

## Words

- The **start patch** is the one patch the run is given.
- The **sheet** is the set of patches a run lays, the start patch included.
  A **sheet patch** is one of them.
- A **candidate** is a copy of a sheet patch placed beside it and not yet
  accepted or refused. Its **parent** is the sheet patch it was copied from.
- The **frontier** is the set of places beside the sheet where no candidate
  has been tried.
- A **patch width** is the side of a patch's square, two half-extents.

The glossary keeps *tile* for one view's render of a patch
([GLOSSARY.md](../GLOSSARY.md) § "Rendering a view's tile"), and the bench
uses *seed* for the pixel an observation starts from
([core/bench/editable-track.md](../core/bench/editable-track.md)), so a
sheet patch is not called a tile and the start patch is not called a seed.
*Surface tiling* stays the name of the hand workflow.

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
- There are 696 commits: 510 create a point and 186 replace one. A commit
  replaces a point when its track has an origin: a point put back on the
  bench, or in the mode a copy that was already committed and is moved
  again. The figures do not say which the 186 were, or why a copy was moved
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
- The result is a sheet over a floor, two long strips, and wall pictures
  covered by a few large patches.

Because the stops were chosen by eye before stepping, the history shows where
each sheet ended and marks no step as one past the surface. Where a sheet
ended is a lower bound on its surface, not the surface's boundary. The
history gives examples of accepted neighbours and no labelled example of a
step that should have been refused.

## Where it sits

The run reads a reconstruction that stores patch frames and inline keypoints,
with posed images. In the recorded session the laying came after the track
views were expanded, and it alternated with joint solves: a stretch of
laying, then a bundle adjustment, a refit and a normal refinement over the
whole reconstruction, then more laying. The operation is one such stretch on
one surface. It moves no camera and runs no joint solve. A caller runs it
once per surface, from a start patch on each, and runs the
whole-reconstruction steps between runs as the hand process does.

## What it keeps of the earlier proposal

| [surface-co-solve.md](surface-co-solve.md) § "Use 2" proposes | Here |
|---|---|
| From one patch, grow a sheet until the surface ends | Kept. |
| New patches are copies of edge patches, shifted in their plane and fitted | Kept. The copy and the shift are the bench's `duplicate` and `translate_patch`. |
| The shift is half a diameter, so neighbours overlap by half | Changed to one patch width, edge to edge, as the hand process does. § "[Spacing](#spacing)" compares the two and leaves the choice open. |
| Each new patch takes its first normal from the accepted patches beside it | Kept in a narrower form: from its parent alone, through the copy. |
| The repeated step runs on a band a ring or two behind the frontier | Not kept. A sheet patch is measured once, by the tiling sequence's steps, and is not revisited by the run. Whole-reconstruction refinement between runs takes that place. |
| Refuse a candidate whose fit fails or whose ZNCC is under a bar, or that too few views see | Kept (§ "[Stops the measurement reports](#stops-the-measurement-reports)"). |
| Refuse a candidate whose normal turns more than a set angle from its neighbours' | Kept as one of four candidate tests, none chosen (§ "[The continuity test](#the-continuity-test)"). |
| Refuse a candidate that lands on or beside an existing point | Changed. Only a patch of the run's own sheet closes a cell. An existing point is superseded and is no reason to refuse (§ "[Superseding existing points](#superseding-existing-points)"). |
| A candidate that loses a view to an occluder is tried smaller or shifted | Not kept. A sheet has one patch size, and where patch surfaces are held the masked-plane normal already leaves out the part of a square an occluder hides. |
| A context-menu entry on a patch, run as a background task with progress and cancel | Kept. |
| The new patches arrive on the bench to be reviewed, trimmed and committed | Changed. The run writes one version of the reconstruction with a report, as Fill Surface Gaps does, and is reviewed from the report. |

## The start patch and the size

The start patch is a finite point of the reconstruction with a patch frame
and at least two observations. A point at infinity is refused: it is a
direction and has no surface to step along.

**Every patch of a sheet has one half-extent**, taken from the start patch or
stated by a setting. The size is chosen for the surface and not for each
patch, as the hand process does and as
[surface-footprint-analysis.md](surface-footprint-analysis.md) decides for
patches in general. This draft does not choose it. A caller that wants the
size set by a rule applies the rule to the start patch first; the anchor
floor of [patch-footprint-selection.md](patch-footprint-selection.md) is the
smallest size at which a patch resolves a normal, and what sets the factor
above it is open in surface-footprint-analysis.md.

The start patch is put through a candidate's steps at the sheet's size before
any candidate is placed, so that the sheet does not start from a
feature-derived normal.

## The frontier

### Neighbours

A sheet patch has four neighbours: the places one step along `+u`, `−u`, `+v`
and `−v` of its own patch coordinate system. A candidate is a copy of its
parent moved by `translate_patch`, with a `by` of one step on one axis and
nothing along the normal
([core/bench/editable-track.md](../core/bench/editable-track.md#placing-sizing-and-turning-by-hand)).
The run numbers the places as cells `(i, j)` of an integer grid, `(0, 0)` for
the start patch. Each cell is tried at most once, and the frontier and the
report are stated in cells. The grid records which patch came from which; it
does not say where the patches are. On a curved surface the patches around a
ring of cells do not close exactly, so two patches in neighbouring cells can
overlap or leave a gap. How much, on the surfaces the operation is meant
for, is not measured.

### Spacing

In the hand process one step is one patch width, so neighbouring squares
meet edge to edge and the surface is covered once.
[surface-co-solve.md](surface-co-solve.md) proposes half that, so each patch
overlaps its neighbour by half. The two differ in cost and in what overlaps:

- **Cost.** Half the step lays four times the patches over the same area.
- **What overlaps.** A stored patch surface covers only its patch's own
  square
  ([core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md#which-cells-are-the-surface)).
  At one patch width two neighbours' stored surfaces share no texel, so the
  agreement Fill Surface Gaps computes between a fill-in's stored surface
  and a neighbour's
  ([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#agreement))
  has nothing to compare between them. At half a width they share half
  their texels.
- **What stands in for the overlap at one width.** The masked-plane normal's
  read square is three patch widths across at its default, so a candidate's
  reading covers its parent's whole square while the step runs (test B
  below). And two patches that touch are 2 half-extents apart, within the
  1.5 to 3 that Fill Surface Gaps takes as a site at its defaults
  ([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#sites)):
  over a finished sheet whose patches hold measured surfaces, a run of that
  operation would place a fill-in on the shared edge of each pair that
  passes its site tests, overlapping both patches by half, and report its
  agreement with each.

The proposal is one patch width as the default, since it is what the hand
process uses and the only spacing with a result to look at, with the step as
a setting in patch widths. The choice stays open until the continuity test is
chosen, since that test decides whether stored surfaces have to overlap.

### What a candidate inherits

A candidate takes from its parent what `duplicate` copies
([core/bench/editable-track.md](../core/bench/editable-track.md#duplicating)):
the patch frame, so its size, its normal and its in-plane orientation; every
observation with its keypoint; and the thresholds. It has no origin, so
writing it creates a point. Before the move its verdicts are handed back to
the thresholds and its `out` observations are dropped, as Surface Tiling Mode
does, since an observation refused for the parent's ground is not a refusal
about the candidate's. The move carries each kept observation's keypoint by
the displacement and turns `out` any that leaves its photograph.

The copy also carries its parent's patch surface, stated against the
parent's frame, and a moved patch reads it from its own frame
([core/bench/editable-track.md](../core/bench/editable-track.md#the-patch-surface)).
One patch width away the two squares share no texel, so the candidate
starts unmeasured and its normal step measures its own surface. At a shorter
step part of the parent's surface lies in the candidate's square, and
whether the candidate starts from it or from none is for the run to state.

### Measuring a candidate

The steps are the tiling sequence's, called as core functions: fit,
masked-plane normal, fit, geometry search and the evaluation that judges what
it proposes, masked-plane normal, fit. The last fit is repeated until it
moves the centre by less than a settled distance, up to a cap, as Fill
Surface Gaps repeats it
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#acceptance)).
Over a reconstruction that holds patch surfaces the normal step measures the
candidate's. An accepted candidate is written with the record a commit of its
track writes.

A candidate differs from a fill-in of Fill Surface Gaps in where it starts. A
fill-in starts from pixels, with the mean viewing direction as its normal,
and takes no frame from its neighbours, so its agreement with them shows that
the measurement repeats, though not that the poses are right
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#what-agreement-shows)).
A candidate starts from its parent's frame and observations, so its
agreement with its parent shows less than a fill-in's does.

### Order

The sheet grows in rings: the candidates of ring `r + 1` are the untried
cells beside the patches accepted in ring `r`. The candidates of one ring do
not read one another, so they are measured in parallel and the answer does
not depend on the thread count. A cell with accepted neighbours on several
sides is tried once, from the parent a stated rule picks (the most `in`
observations, then the lower cell). The order a person chose in the recorded
session is not taken as a model.

### Following a slope or a bend

A candidate is placed in its parent's plane with its parent's normal. Where
the surface leaves that plane, the fit moves the centre to where the views
agree and the normal step turns the patch, and the next candidate starts from
the turned frame. The sheet follows a curve one step at a time. How large a
bend per step the fit and the normal step correct, from a start one patch
width away, is not measured.

## Stopping

The sheet ends where candidates are refused, and the stop that is wanted is
the boundary of the surface. A run finds it only by stepping past it. Then
either the candidate's measurement reports that it failed, or it succeeds on
something that does not continue the surface. The bench's existing tests
handle the first. The second needs a test that does not exist yet, the
continuity test.

A refused candidate writes nothing and is no parent. The sheet grows around
a refused cell where other cells reach past it, so a small occluder leaves a
hole, and a line of refusals ends the sheet.

### Stops the measurement reports

These are the drops of Fill Surface Gaps but its last, which is test D
below, tested in its order
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#acceptance)):

| Stop | What happened |
|------|---------------|
| A step refused the track | a fit, a normal step or an evaluation refused it; the report keeps the step's name and its sentence |
| No finite position | the fit resolved the track to a direction |
| Not converged | the last fit still moved the centre by more than the settled distance |
| Too few views | fewer `in` observations than the minimum; an observation that scores under the track's thresholds is `out`, so a low score ends here |
| Not localizable | the median ZNCC self-similarity radius of the `in` observations is over the track's bar |
| No measured surface | over a reconstruction that holds patch surfaces, the normal step measured none, or one that includes too small a share of its texels |

A normal step that finds no plane is not a failed step: it leaves the normal
as it was ([gui/track-view.md](../gui/track-view.md#surface-tiling-mode)), and
the candidate keeps its parent's normal. Only the last row catches that, and
only where patch surfaces are held. A textureless region is expected to end
at these stops, as too few views or as not localizable; how often it does
is not measured.

### The continuity test

What is left is a candidate that passes every stop above on something that is
not its parent's surface. Four cases have to be told from a surface that
continues, flat, sloped or curved:

- **a parallel surface at another depth**: a step in a floor, a framed
  picture's glass in front of its wall;
- **a crease**: a wall meeting the floor, a kerb;
- **an occluder in front**: a chair leg over the floor;
- **a textureless region** the stops did not refuse, because a few views
  found something to localize on.

Four tests are set out. None is chosen, and they can be combined.

**A. The candidate's plane against its parent's.** Two readings: the offset
of the candidate's centre from the parent's surface along the parent's
normal, and the turn between the two normals. The offset is stated as
parallax in pixels, through the parallax rate of Fill Surface Gaps, and
compared with its noise bar
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#the-noise-bar)).
The turn is judged as that operation judges a crease: refused only when it is
both significant against its noise and large, so that a curve passes. That
operation takes the noise from planes fitted to two measured surfaces; what
stands for it between two patch frames is open. The test reads two patch
frames and needs no patch surface. A depth step whose
parallax is under the noise passes it, and between two views on a short
baseline that can be a large step.

**B. Agreement where the read squares overlap.** The candidate's normal step
reads a square three patch widths across, which covers the parent's square,
and gives a height above the candidate's plane to each cell it can measure,
members of that plane or not
([core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md#one-height-per-cell)).
The test compares those heights with the parent's measured surface as Fill
Surface Gaps compares a fill-in with a neighbour: the median offset as
parallax, the same in units of its noise, and the count compared. It needs a
reconstruction that holds patch surfaces, a measured parent, and the
per-cell heights, which the step reports and no file stores.

**C. Photometric continuity across the shared edge.** A square half on the
parent and half on the candidate is rendered on the parent's plane in the
views both have, and the renders are compared. On one surface they agree.
Where the far half is at another depth or on an occluder, it moves
differently between views and the agreement drops. This is the size curve of
[surface-co-solve.md](surface-co-solve.md#patch-size-and-where-a-surface-ends)
read at one size in one direction. It needs no patch surface. It does not
compare how the two patches look: a change of material on one plane, such as
the border of a rug, is not the end of a surface.

**D. The candidate moved off the place it was put.** The distance from where
the candidate was placed to where its fits left it, in half-extents, split
into the part along the parent's normal, which is test A's offset, and the
part across it. A move across says the sightings were drawn to content that
localizes better, such as the edge of a textureless region or the outline of
an occluder. The last acceptance rule of Fill Surface Gaps is a test of
this kind, on the centre alone. It costs nothing beyond the fit.

What each test separates from a surface that continues:

| | Parallel surface at another depth | Crease | Occluder in front | Textureless region |
|---|---|---|---|---|
| **A. Planes** | yes, where the step's parallax is over the noise | yes, where the centre is past the crease and the normal step found the new plane; a candidate across the crease turns part of the way | as a depth step toward the cameras, where the candidate settled on the occluder | no |
| **B. Read squares** | yes, with the sign of the step | yes, as a slope over the parent's square | yes, with a sign that says the candidate is in front | only where the candidate settled off the parent's surface; the cells of its own square have no height |
| **C. Shared edge** | yes, in views with parallax | only where the bend moves the far half between the views by more than their noise | yes, in views with parallax | no reading from the far half, which has no texture to compare |
| **D. Moved** | only by its part along the normal | no | where the sightings moved to the occluder's outline | where the sightings moved to the region's edge |

No one test covers the four cases. A and D read values the run has anyway;
in A, a normal step that found no plane reads as no turn. B is the most
direct and needs the most. C is the only one that reads the photographs
across the edge. **A test with no reading is not a pass**, and
whether a candidate for which B or C has none is accepted is open.

**No threshold is chosen here.** Choosing them takes four measurements:

- each test's reading over neighbouring pairs a person accepted, which a
  hand-laid sheet supplies;
- each test's reading at edges of the four kinds, marked by a person, which
  the recorded session does not supply;
- the keypoint noise of the capture, which the noise bar is stated in
  ([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#the-keypoint-noise));
- each reading on candidates with two views, which is what the last patches
  laid in the recorded session have.

## Views

A candidate starts with its parent's views, less those the thresholds turn
`out`, and gains only what its own geometry search admits. Far from a
well-observed start patch a sheet patch is thinly observed, as the recorded
session's last patches are. Two views fix a depth poorly, and every
continuity reading stated as parallax is weakest there. What the run does
about it is open. The options, which can be combined:

- **Search per candidate**, as the tiling sequence does and as proposed
  above. It finds views only from a candidate whose own views already agree.
- **Start a candidate from more than its parent's views**: a sighting, at the
  centre's projection, in every image that observes a sheet patch within a
  few cells, judged by the thresholds, as Fill Surface Gaps starts a fill-in
  from the images that observe both of its neighbours. Views lost along one
  line of parents come back from another.
- **Expand the sheet's views afterwards.** *Expand All Track Views* runs over
  every point and takes no list of points
  ([core/bench/expand-track-views.md](../core/bench/expand-track-views.md)).
  It adds observations and moves no patch, so a patch placed from two views
  stays where they put it until a refit.
- **A minimum to accept.** A commit needs two `in` observations. Fill Surface
  Gaps asks for three, or for every image its site shares where there are
  fewer.
- **A minimum to be a parent**, above the minimum to accept, so that thin
  patches are the sheet's edge and not its interior.

## Superseding existing points

A sheet replaces the points that were on its surface. The proposed rule for
which: a finite point with a patch frame, not laid by this run, whose centre
is within a sheet patch's square across that patch's normal and within a
stated distance along it. This is the form of Fill Surface Gaps' "in the gap"
rule, which reads centres only
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#covered)).
The distance along the normal keeps a point on another surface in front of
or behind the sheet; its value is not chosen. A point at infinity is never
superseded, and neither is a point under a refused cell. The start patch's
own point is superseded by the start patch as laid.

- **Delete or report.** The hand process deletes: 2,532 points in the
  recorded session. The run can delete the superseded points in the version
  it writes, where one undo restores them, or leave them and list them. The
  proposal is a setting whose default deletes.
- **What a deletion loses.** A superseded point can hold observations in
  images that no sheet patch near it observes, and deleting it takes those
  out of a later joint solve. Whether such a point is kept, or its images
  are first tried as sightings of the sheet patch, is open.
- **An earlier sheet.** A sheet patch is an ordinary point with no mark in
  the file, as a fill-in is. A later run that reaches an earlier sheet
  cannot tell its patches from feature-derived points and by the rule above
  would lay over them. Whether a point that already has the sheet's size
  stops the frontier is open.
- **Review.** The report lists each superseded point under the sheet patch
  that supersedes it, by its index in the input. The version before the run
  still holds every point. Where the run reports and does not delete, it
  ends with the superseded points selected, so that they show in the 3D view
  and the Track Table and can be deleted with the edit the viewer has.

## Shape as an operation

One op in `sfmtool-ops`, built as Expand All Track Views is
([ops.md](../ops.md)), with each surface derived from it as
[operations.md](operations.md) proposes. The names are placeholders.

- **Ports.** `flood_fill_surface`, titled *Flood Fill Surface*, reads one
  reconstruction and writes the next version of it. One run lays one sheet
  from one start patch.
- **Params.** `point` names the start patch, a point of the input, refused as
  `OpError::NoSuchPoint` where the input holds none there. Groups of
  settings: `size` (from the start patch, or stated), `step` (in patch
  widths), `measure` (the masked-plane normal's and the geometry search's
  options, the settled distance, the cap on fits), `stop` (the keypoint
  noise, the bar in standard deviations, and a group per continuity test with
  a switch, so tests can be compared on one capture), `views` (the minimum to
  accept and to be a parent), `supersede` (delete or report, and the distance
  along the normal) and `limit` (the most patches a run lays, so that a run
  ends on a surface the capture shows no boundary of).
- **Checks.** The input is refused where its observations carry no inline
  keypoint, its points carry no patch frame, no image is posed, or the start
  patch is at infinity, has no patch frame or has under two observations.
- **Resources.** The photographs of every image, since the geometry search
  considers images that no sheet patch observes yet. No SIFT index.
- **Values.** One entry per cell tried, in ring order: the cell, its
  parent's cell, where the candidate was placed and its outcome. An accepted
  entry holds its point's index in the output, its views and how many the
  search added, the share of texels its surface includes, how far it moved,
  each continuity test's reading against its parent, and the points it
  supersedes. A refused entry holds the stop's name and sentence and the
  readings taken before it. Beside the entries: counts by outcome and stop,
  and whether the run ended at its limit.
- **The outcome sentence** is built from the values: the patches written,
  the cells refused by stop, the points superseded and whether they were
  deleted, the least and the median number of views over the sheet, and the
  limit where it ended the run. The version's label names the
  reconstruction.
- **One version, one undo.** The output is one bulk edit, the sheet patches
  added and, where the setting says so, the superseded points deleted, with
  a point map from each input point to its index in the output or to
  nothing. A run that accepts no candidate says its input is unchanged. A
  cancelled run writes nothing.

**In SfM Explorer** the entry would be on a point's context menu in the 3D
viewport, beside *Retriangulate Point*
([gui/edits/retriangulate-point.md](../gui/edits/retriangulate-point.md)),
since a run starts from a point. It would open a dialog of the op's settings
as *Expand All Track Views...* does, run on the background worker with
progress and cancel, and push the node's next version. The report would stay
with that version for the session, as the report of Fill Surface Gaps does
([gui/edits/fill-surface-gaps.md](../gui/edits/fill-surface-gaps.md)).
Surface Tiling Mode stays, for laying by hand and for correcting a sheet.
**Over MCP** the run would be a tool named for the op, taking the point and
the settings, and a second tool would return the report a page at a time.
Python would run it through `sfmtool.ops.run`, and the command line through
an `sfm xform` option.

## Evaluating it before building

A script over the bench's Python bindings can run the proposal as written,
before any Rust is. [surface-co-solve.md](surface-co-solve.md) lists such a
script as its prototype 7.

**Against a hand-laid sheet.** Remove the hand-laid patches of one region but
one, start a run from that one, and compare its sheet's extent with the
person's. The hand extent is a lower bound on the surface, not its boundary:
the person laid patches where there was enough detail and stopped by eye. A
sheet that goes further is not shown wrong by that, and one that stops short
is short by at least that much. The comparison therefore gives the share of
the hand-laid area the sheet covers, and a list of the sheet patches outside it
for a person to look at. It gives no count of wrong acceptances.

**Cases to try**, each for a stop it exercises: a flat textured floor, where
the sheet should run to the walls and the furniture and the views thin out
with distance; a curved strip, for following a bend and for the drift of the
cell grid; a wall with framed pictures, for a parallel surface at a small
depth step; a facade with repeated windows, where a candidate one period
along matches as well as the right one and the recesses are parallel
surfaces behind the wall; and a small textured object, whose surface curves
within a few patch widths and ends at an occlusion boundary. For each: where
the sheet ended against where a person says the surface ends, which stop
ended it, and each continuity test's reading on both sides of that edge.

## Open questions

- **The spacing**: one patch width or half of one. It follows from whether
  the continuity test needs stored surfaces that overlap.
- **The continuity test**: which of A to D, in what combination, at what
  thresholds, and whether a candidate with no reading from B or C is
  accepted.
- **Patch surfaces**: whether the run requires a reconstruction that holds
  them, as Fill Surface Gaps does. Test B needs them.
- **Thin patches**: which options of § "[Views](#views)" the run takes, and
  the minimum number of views to accept and to be a parent.
- **Superseded points**: deleted or reported, the distance along the normal,
  the observations only a superseded point holds, and an earlier sheet.
- **A second parent**: whether a cell refused from one parent is tried from
  another, since a refusal can be the parent's fault, and whether a
  candidate with several accepted neighbours starts from a frame fitted to
  all of them.
- **Placement**: whether a candidate is placed in its parent's plane or at
  the height its parent's measured surface predicts there, extended as Fill
  Surface Gaps extends a surface toward a site.
- **Revisiting**: whether sheet patches are measured again once their
  neighbours exist, as the band behind the frontier of
  [surface-co-solve.md](surface-co-solve.md) would, or whether the refit and
  normal refinement between runs are enough.
- **Curved surfaces**: how far the cell grid drifts, and what the run does
  where two cells' patches overlap or leave a gap.
- **A cancelled run**: whether it should write the sheet laid so far.
- **The start**: whether a run may start from a track on the bench.
- **Size**: whether one length in scene units holds over a surface that
  recedes from the cameras, the "Units" question of
  [surface-footprint-analysis.md](surface-footprint-analysis.md).
- **Names**: the op's id and title, given that the glossary's *fill* is Fill
  Surface Gaps' word; the report's fields; and whether *sheet patch*,
  *candidate* and *parent* go into the glossary.
