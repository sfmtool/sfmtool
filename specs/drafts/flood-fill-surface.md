# Flood filling a surface with patches

**Status:** Draft. Nothing here is built and nothing is decided. The draft
takes as given how the work is done by hand in SfM Explorer today (§ "The hand
process"), read from one recorded session's edit history and from the sheets
that session's saved files hold, and proposes an operation that does the same
from one patch. Not decided: the spacing of the patches, though the saved
sheets are spaced one patch width apart or slightly under; the test that
says a surface has ended and its thresholds, given that a hand-laid sheet
goes on across a roll where neighbouring patches turn up to 30° from each
other; what is done about thinly observed patches; whether the run deletes
the points it supersedes; and the operation's names. See [Open questions](#open-questions).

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
- Read from the history, the result is a sheet over a floor, two long
  strips, and wall pictures covered by a few large patches. That is not all
  the saved files hold: § "[What the saved files
  hold](#what-the-saved-files-hold)" lists a sheet over a curved surface, a
  couch throw, that this description does not mention.

Because the stops were chosen by eye before stepping, the history shows where
each sheet ended and marks no step as one past the surface. Where a sheet
ended is a lower bound on its surface, not the surface's boundary. The
history gives examples of accepted neighbours and no labelled example of a
step that should have been refused.

### What the saved files hold

The edit history says what was done. What the laying left behind is in the
reconstruction files saved from the recorded session: six files, the saved
versions 4 to 9 of the scene's reconstruction file, called file 4 to file 9
here. They are not the versions the edit history counts. The scene is the
session's, 143 photographs of a living room. A survey of the six files
grouped their patches and measured each group. The figures in this
subsection are the survey's.

**The grouping rule is the survey's own**, not the person's account of which
patches belong together. Two points are neighbours when their centres are 0.8
to 1.25 of their mean patch width apart, their half-extents agree within 15%
and their normals are within 30° of each other. A **group** is a connected
set of 8 or more points under that rule.

**A group is not yet a sheet.** The rule compares half-extents pair by pair,
so along a chain of neighbours the patch width can drift without limit, and
a group can hold patches of very different sizes. Measured per group, the
widest patch is 10.5, 7.1 and 2.3 times the narrowest in three large groups
of the earlier files, and 2.7, 3.3 and 5.1 times in three groups of the last
file, which one photograph each shows on a round ornament, a picture on a
wall and a flat ceramic ornament. Such a group is a set of neighbouring
patches of mixed sizes. The hand process deletes patches of varying size and
lays patches of one chosen size (§ "[The hand process](#the-hand-process)"),
and a mixed group fits the first kind, so nothing about it is taken here to
describe hand laying. A **saved sheet** is a group whose widest patch is at
most 1.1 times its narrowest, and only saved sheets are used below.

What follows from the rule and from that criterion, and is not a finding:

- **One width per saved sheet** is the criterion that selects it.
- **No two neighbours of a saved sheet turn more than 30°** from each
  other. A hand-laid pair that turns more is not joined and is not counted.
- **Patches closer than 0.8 widths or further than 1.25 are not joined**, so
  the survey finds no sheet laid at half a width, if a file holds one.
- **The survey cannot say who or what made a patch.** It says which groups
  have one width. That a saved sheet was laid by hand rests on the person's
  account of the hand process, which ends in patches of one size.

The **turn** is the angle between the normals of two neighbouring patches.
The **step** is the height of one neighbour's centre off the other's plane,
in patch widths: it is how far along the normal a candidate placed in its
parent's plane would be from where the saved patch is. The **spacing** is
the distance between neighbouring centres over the sheet's median patch
width. The **extent** is the span of the centres along the sheet's two
longest principal directions, in patch widths. The **normal spread** is the
largest angle between any one patch's normal and the sheet's mean normal. It
is not the angle between two ends of the sheet. A surface was named from one
photograph, and seven of the ten were not looked at.

File 9, the last, holds 2,048 points, the count the session's history ends
at. It has 25 groups, and 10 of them are saved sheets, holding 689 patches:

| Surface | Patches | Patch width (scene units) | Widest / narrowest | Spacing, median (widths) | Turn, median / 90th percentile / largest | Views, median / least | Normal spread |
|---|---|---|---|---|---|---|---|
| Carpet | 247 | 0.273 | 1.06 | 0.94 | 0.7° / 1.7° / 3.6° | 5 / 2 | 2.3° |
| A textured white surround, laid as a band that follows a rounded corner | 159 | 0.0445 | 1.00 | 0.94 | 0.3° / 0.7° / 1.1° | 3 / 2 | 1.0° |
| A quilted throw on a couch seat, which rolls over the seat's front edge | 118 | 0.206 | 1.03 | 0.93 | 3.5° / 18.6° / 29.9° | 4 / 2 | 52.7° |
| Not looked at | 54 | 0.271 | 1.01 | 0.94 | 0.1° / 0.7° / 1.2° | 5 / 2 | 1.4° |
| Not looked at; curved | 30 | 0.0831 | 1.01 | 0.92 | 5.8° / 16.3° / 25.5° | 6 / 3 | 39.0° |
| Not looked at; curved | 29 | 0.135 | 1.07 | 0.92 | 3.8° / 10.0° / 12.0° | 14 / 7 | 11.9° |
| Not looked at | 18 | 0.324 | 1.00 | 0.92 | 0.1° / 0.1° / 0.1° | 8 / 5 | 0.1° |
| Not looked at | 14 | 0.106 | 1.00 | 0.99 | 0.2° / 0.4° / 0.4° | 5 / 3 | 0.4° |
| Not looked at | 11 | 0.0758 | 1.00 | 1.06 | 0.3° / 0.6° / 0.7° | 10 / 3 | 0.4° |
| Not looked at | 9 | 0.432 | 1.03 | 1.01 | 0.2° / 1.0° / 1.1° | 4 / 3 | 0.9° |

For the three named sheets the survey also has the extent, the step, and how
far the centres are from a plane and from a quadratic fitted to them. It has
none of these for the other seven.

| Surface | Extent (widths) | Step, 90th percentile / largest (widths) | Centres off a fitted plane, rms (widths) | Centres off a fitted quadratic, rms (widths) |
|---|---|---|---|---|
| Carpet | 24 × 16 | 0.02 / 0.13 | 0.03 | 0.01 |
| Surround | 31 × 13 | 0.01 / 0.02 | 0.01 | 0.01 |
| Couch throw | 14 × 6 | 0.17 / 0.38 | 0.17 | 0.10 |

What the survey saw:

1. **A curved surface is laid across its curvature.** On the couch throw the
   neighbours turn 3.5° at the median, 18.6° at the 90th percentile and
   29.9° at most, and step up to 0.38 patch widths. The sheet's normal
   spread is 52.7°: the normal of one of its patches is that far from the
   sheet's mean normal. On the photograph, the large turns are a band along
   the front edge, where the throw rolls over the seat, and the flat top of
   the seat has small turns. All of it was kept as one sheet. 41 of the 118
   patches, about a third, have a neighbour turned more than 15°. The
   largest turn, 29.9°, is at the grouping rule's bound of 30°, so the file
   may hold neighbours on the roll that turn more and were not joined. Two
   more saved sheets are curved: one of 30 patches with turns up to 25.5°
   and a normal spread of 39.0°, and one of 29 patches with turns up to
   12.0°. What surfaces they are on was not looked at.
2. **The couch throw's curvature is concentrated.** Its centres are 0.17
   widths rms off a plane and still 0.10 off one quadratic: it is flat and
   then rolls, and one low-order surface over the whole sheet does not
   follow that.
3. **Saved sheets are not filled rectangles.** The surround's is a band
   three to five patches wide that follows a rounded corner and ends in a
   single row one patch wide. The carpet is laid in strips with rows left
   out, along two sides of a table that stands on it. The survey does not
   say why rows were left out or why a band has the width it has.
4. **The spacing is about one patch width, slightly under on the larger
   sheets, and not half.** On the
   seven saved sheets of 18 or more patches the median spacing is 0.92 to
   0.94 widths. On the three smallest it is 0.99, 1.01 and 1.06. The rule
   joins nothing closer than 0.8 widths, so this is a statement about the
   689 patches in saved sheets and not about the other 1,359 points of the
   file.
5. **The patch width differs from surface to surface.** It runs from 0.0445
   to 0.432 scene units across the ten saved sheets, a factor of about 10
   within this one scene.
6. **Sheets are kept with few views.** The median number of views is 3 to
   14 across the ten. The least is 2 on four of them (the carpet, the
   surround, the couch throw and the 54-patch sheet) and 3 or more on the
   rest. These are the views a patch has in the file, which need not be the
   views it had when it was laid or when a copy was made of it.
7. **Across the files, saved sheets are added and mixed groups are absent
   from the last.** The carpet's saved sheet is in every file, with 209
   patches in file 4 and 247 from file 5. The couch throw's first appears
   in file 7, with 118 patches, and is unchanged after. The surround's
   appears in file 9. File 7 has 8 saved sheets holding 460 patches, and
   file 9 has 10 holding 689.
   Three large groups of mixed-width patches in the earlier files are
   absent from the last: one of 790 patches in files 4 and 5, one of 444 in
   files 4 to 7, and one of 296 in files 4 to 8 (294 in file 4). That fits
   the hand process's deletion of the patches of varying size. What
   surfaces those groups were on was not looked at.

The limits of the survey: it is one scene; three of the ten saved sheets
were named, each from one photograph; the grouping and the criterion for a
saved sheet are the survey's, with the consequences listed above; and it
does not say which saved sheets the recorded session's commits laid. It
describes what was left in the files and says nothing about why a sheet
stopped where it did. As with the history, a saved sheet gives neighbours
that were kept, and no example of a step that was refused.

What follows for the design is taken up where it applies: the size (§ "[The
start patch and the size](#the-start-patch-and-the-size)"), the spacing and
the shapes a sheet takes (§ "[The frontier](#the-frontier)"), the bend per
step (§ "[Following a slope or a bend](#following-a-slope-or-a-bend)"), the
continuity test (§ "[The continuity test](#the-continuity-test)"), the views
(§ "[Views](#views)") and the mixed groups that are absent from the last
file (§ "[Superseding existing points](#superseding-existing-points)").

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
| The shift is half a diameter, so neighbours overlap by half | Changed to one patch width, edge to edge, as the hand process does and as the saved sheets are spaced. § "[Spacing](#spacing)" compares the two, and leaves open whether a finer step is used to search. |
| Each new patch takes its first normal from the accepted patches beside it | Kept in a narrower form: from its parent alone, through the copy. |
| The repeated step runs on a band a ring or two behind the frontier | Not kept. A sheet patch is measured once, by the tiling sequence's steps, and is not revisited by the run. Whole-reconstruction refinement between runs takes that place. |
| Refuse a candidate whose fit fails or whose ZNCC is under a bar, or that too few views see | Kept (§ "[Stops the measurement reports](#stops-the-measurement-reports)"). |
| Refuse a candidate whose normal turns more than a set angle from its neighbours' | Changed. Neighbours of one hand-laid sheet turn up to 30° from each other where the surface rolls, so a set angle stops where the hand-laid sheet goes on. The turn is kept as a reading of one of four candidate tests, none chosen (§ "[The continuity test](#the-continuity-test)"). |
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

The saved sheets differ in size from surface to surface (§ "[What the saved
files hold](#what-the-saved-files-hold)"). Their patch widths run from 0.0445
to 0.432 scene units, a factor of about 10 within one scene, so no one size,
and no one size relative to the scene, serves as a default for every run:
the size comes from the start patch or from the setting, per surface. That
each saved sheet has one width is not a finding. It is how the survey picks
a saved sheet out of its groups, so the survey does not show that a person
never changes the size within a surface.

The size also sets how much the sheet bends per step. A surface with a
radius of curvature `R` turns its normal by about `w / R` radians over a
patch width `w`, which is geometry and not a measurement. A smaller patch on
the same surface turns less from its neighbour, and that is one more thing
the choice of size decides (§ "[Following a slope or a
bend](#following-a-slope-or-a-bend)").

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
for, is not measured. The saved sheets say how curved such a surface can be:
the couch throw's sheet is 14 by 6 patch widths, and the normal of one of its
patches is 52.7° from the sheet's mean normal. They do not say how far a
grid of cells drifts on it, since a person lays each patch where it fits and
keeps no grid. The couch throw's median spacing of 0.93 widths is what the
hand-laid sheet ended with there.

### Spacing

In the hand process one step is one patch width, so neighbouring squares
meet edge to edge and the surface is covered once. The saved files hold the
same or slightly less: the median spacing is 0.92 to 0.94 patch widths on
the seven saved sheets of 18 or more patches and 0.99 to 1.06 on the three
smallest, and no saved sheet overlaps its neighbours by half (§ "[What the
saved files hold](#what-the-saved-files-hold)"; the survey's rule joins
nothing closer than 0.8 widths, so this says how the 689 patches in saved
sheets are spaced and nothing about the file's other 1,359 points).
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

**What the run writes and how it searches are two questions.** The first is
the spacing of the sheet patches in the version the run writes. The proposal
is one patch width, since it is what the hand process uses and what the
saved sheets hold, with the step as a setting in patch widths. A sheet
written at half a width would hold four times the patches of any saved sheet
of its surface, overlapped as none of them is. The second is whether the run
measures candidates at a finer step than it writes: for example a candidate
half a width out, measured so that its surface overlaps its parent's for the
continuity test, and not written. That costs measurements and changes
nothing in what the run leaves behind. Whether the run does it stays open
until the continuity test is chosen, since that test decides whether
surfaces have to overlap while the run decides.

The saved medians of 0.92 to 0.94 on the larger sheets are under one width,
on the flat carpet as on the couch throw. Why is not known. The figure is
where the patches are in the file, after their fits and any moves by hand,
and not the step a copy was placed at. Whether the run's default step is one
width, or a shorter one so that its sheets end spaced as the saved ones are,
is part of the spacing question.

### What a candidate inherits

A candidate takes from its parent what `duplicate` copies
([core/bench/editable-track.md](../core/bench/editable-track.md#duplicating)):
the patch frame, so its size, its normal and its in-plane orientation; every
observation with its keypoint; and the thresholds. It has no origin, so
writing it creates a point. Before the move its verdicts are handed back to
the thresholds and its `out` observations are dropped, as Surface Tiling Mode
does, since an observation refused for the parent's ground is not a refusal
about the candidate's.

The move gives the candidate its keypoints, and they come from the parent's
masked-plane fit where that fit has an answer and from the displacement
otherwise. The parent's last masked-plane normal reads a square three patch
widths across and reports where each of its views' photographs shows each
cell of it
([core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md#the-cells-positions-in-the-photographs)),
and a candidate one patch width away is inside that square. `translate_patch`
given those positions
([core/bench/editable-track.md](../core/bench/editable-track.md#placing-sizing-and-turning-by-hand))
carries the keypoint of the observation in the fit's reference's image, or
of another view of the fit where that one cannot name the place, by
the displacement, which names a place in that photograph, and puts each
other observation in an image of the fit where its own photograph shows
that place. Those keypoints are measured on the
surface as it is, so they hold where the surface has left the parent's
plane within one step and where the poses are wrong, which is where a
keypoint carried by the displacement is off. An observation in no image
of the fit, and one with too few matched cells about the place, is
carried by the displacement, as every observation is where the parent has no
usable fit. Either way a keypoint that leaves its photograph is turned
`out`. The move's report counts the keypoints placed from the fit, and the
run reports the count per candidate.

Three things follow for the run:

- **The parent's last masked-plane normal reports cell positions**
  (`MaskedPlaneNormalOptions::report_cell_positions`), and the run keeps that
  fit's positions with the accepted patch until every cell beside it has
  been tried. The start patch has no such fit when the run begins, so the
  run makes one of it first.
- **The positions are read by image, so the copy needs no restating of
  them.** Each row of the positions records its image, and the move gives
  a row to the copy's observation in that image. Dropping the copy's `out`
  observations renumbers the ones kept, and a dropped view's row is then of
  no observation; neither changes which photograph a row is read for. The
  step that follows the parent's last masked-plane normal is a fit, which
  localizes every `in` keypoint but the track's reference's again, by
  thousandths to hundredths of a pixel on a settled track and by more on
  one that is not. That does not make the positions stale either: a
  position is a place in a photograph, and the move reads no keypoint of
  the fit's but the one that names the place, taken as the copy has it.
- **The observation in the image of the masked-plane fit's reference need
  not be kept.** That reference is the view nearest the mean viewing
  direction, which need not be the track's reference, and its photograph
  names the place where the copy has an `in` observation there with a
  keypoint. Only an `in` observation names it, and the placed keypoints are
  only as right as that observation's carried keypoint. Where the copy
  dropped it as `out`, the move names the place through another view of the
  fit, chosen among the copy's `in` observations in images of the fit as
  the fit chooses its reference
  ([editable-track.md](../core/bench/editable-track.md#placing-sizing-and-turning-by-hand)),
  and its report says which observation named it. That view's row has only
  the cells the view matched, so the place can have no answer through it
  where the reference's row would have had one, and every keypoint is then
  carried. Where no `in` observation of the copy with a keypoint is in an
  image of the fit, the move ignores the positions, says so in its report,
  and carries every keypoint. The run counts those candidates.

The centre is moved by the displacement on the parent's plane, and the
sequence's first fit triangulates it from the keypoints. Whether the centre
should start at the height the parent's fit gives the cells at that place
is the "Placement" question of § "[Open questions](#open-questions)".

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

### The shapes a sheet takes

The saved sheets are bands, single rows and regions with rows left out, not
filled rectangles (§ "[What the saved files
hold](#what-the-saved-files-hold)"): the surround's is three to five patches
wide, follows a rounded corner and ends in a row one patch wide, and the
carpet's goes along two sides of a table. The frontier as written produces
such shapes and assumes no filled or convex region. A cell is tried when one
cell beside it is accepted, so a row one patch wide grows for as long as its
one next cell is accepted, and a refused cell is a hole that the sheet grows
around where it can. A ring is the set of cells one more step from the start
patch through accepted cells; it need not close around the sheet.

Two things do depend on the shape:

- **In a row one patch wide every patch is a parent.** A rule that keeps
  some accepted patches from being parents, such as the minimum of
  § "[Views](#views)", ends such a row at the first patch it applies to,
  where a wide sheet would grow around it.
- **A cell is reached only through accepted cells.** A part of the surface
  joined to the rest by cells that are all refused is not laid from this
  start patch. It takes a run of its own.

The files do not say why the carpet's rows were left out. If there was too
little detail there, the stops of § "[Stopping](#stopping)" are expected to
leave them out as well. If they were left out for another reason, a run
lays patches where the person laid none, which the comparison of
§ "[Evaluating it before building](#evaluating-it-before-building)" lists
for a person to look at.

### Following a slope or a bend

A candidate is placed in its parent's plane with its parent's normal, with
its keypoints where the parent's fit shows the place of the surface
(§ "[What a candidate inherits](#what-a-candidate-inherits)"). Where
the surface leaves that plane, the keypoints placed from the fit are already
sightings of the surface and not of the plane, the fit moves the centre to
where the views agree and the normal step turns the patch, and the next
candidate starts from
the turned frame. The sheet follows a curve one step at a time. How large a
bend per step the fit and the normal step correct, from a start one patch
width away, is not measured.

The saved sheets say how large a bend per step the hand process ended with
(§ "[What the saved files hold](#what-the-saved-files-hold)"). On the couch
throw the turn is 3.5° at the median, 18.6° at the 90th percentile and 29.9°
at most, and the step is up to 0.38 patch widths. Two more saved sheets, on
surfaces that were not looked at, turn up to 25.5° and up to 12.0° between
neighbours; the survey has no step for them. The step is the distance along
the normal between a candidate as placed and the patch the person kept, so
on the throw's roll a candidate starts up to 0.38 widths and 30° from where
it has to end. The run's steps are the tiling sequence's, which is what the
person ran, so these are poses that sequence reached, with whatever moves by
hand went with it: the files do not say how much of a turn the sequence made
and how much the person did. Whether the run's steps alone get there from
the parent's plane is the measurement this section lacks, and the couch
throw is the case to make it on.

The bend is not spread evenly. The couch throw is flat over the seat and
turns in a band along its front edge, so its sheet is 0.10 widths rms off
the best quadratic through its centres. Nothing in the run may assume that
the sheet as a whole lies near a plane or near one low-order surface, and
where a candidate's start is predicted from the patches behind it (the
"Placement" and "A second parent" questions of § "[Open
questions](#open-questions)"), the prediction is right on the flat part and
wrong by the roll where the roll begins.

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

#### What a surface that continues reads as

The saved sheets give two readings between neighbours that a person kept:
the turn between their normals and the step of one centre off the other's
plane (§ "[What the saved files hold](#what-the-saved-files-hold)"). On the
carpet and the surround both are small: a turn of at most 3.6° and 1.1°, a
step of at most 0.13 and 0.02 patch widths. On the couch throw, which rolls
over the front edge of the seat, the turn is 18.6° at the 90th percentile
and 29.9° at most, the step is 0.38 widths at most, and 41 of the 118
patches have a neighbour turned more than 15°. All of it was kept as one
sheet. Three things follow for the test:

- **A bar on the turn or on the step between a candidate and one neighbour,
  its parent or another, is not the test.** A bar under the couch throw's
  values stops where the hand-laid sheet goes on. A bar over them rests on
  nothing measured: the survey's largest turn is at its own rule's bound of
  30°, and no file marks a crease with the turn across it.
  [geometric-annotations.md](geometric-annotations.md) proposes a way to
  mark an edge in the photographs, which would say where one is and on
  which sides of it there is a surface, and would store neither a type
  that names it a crease nor the turn across it.
- **A reading taken on a flat sheet sets no bar for a curved one.** By
  geometry the turn goes with the patch width against the surface's radius
  of curvature, so one surface gives different turns at different patch
  widths, and the carpet's 3.6° says nothing about the throw.
- **A surface fitted over the sheet is not a reference to test a candidate
  against.** The couch throw's centres are 0.10 widths rms off the best
  quadratic through them, because its curvature is in a band. A candidate
  on the roll is off any plane or low-order surface fitted to the patches
  behind it.

Two more saved sheets are curved, with largest turns of 25.5° and 12.0°, so
the couch throw is not the only saved sheet with neighbours turned more than
20° from each other. What surfaces those two are on was not looked at.

#### A roll against a crease

A roll of one surface, like the throw over the seat's edge, and a crease
between two both turn the normal by tens of degrees within a patch width or
two. What could tell them apart is set out here as reasoning. None of it is
measured, and the survey holds no reading across a crease.

- **Whether the surfaces meet.** Across a roll the surface is continuous,
  and so it is across a crease. At a parallel surface at another depth, and
  at an occluder, it is not. A reading of whether the candidate's surface
  and its parent's meet where their squares meet therefore passes a roll
  whatever its turn, and separates it from the first and third of the four
  cases, but not from a crease.
- **How sharply the surface turns, against the patch width.** A roll with a
  radius of several patch widths spreads its turn over several steps, and
  the surface is curved inside each patch's square. A crease puts the whole
  turn on a line. Where the patches hold measured surfaces, the two
  neighbours' surfaces can be extended to their shared edge as Fill Surface
  Gaps extends two surfaces toward a site, each from the third of its
  square nearest the other
  ([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#sites)).
  On a roll the two extended surfaces are expected to have nearly the same
  slope at the edge, though the two frames' normals differ, and at a crease
  to differ by the whole turn. Whether the couch throw reads that way is not
  known: the survey read frames and centres, not measured surfaces. A roll
  tighter than a patch width would read as a crease by this, and so would
  any roll over a reconstruction that holds no patch surfaces.
- **Whether the texture continues.** A throw's texture is expected to go on
  over its roll, and what a wall and a floor show usually differs. Nothing
  in the draft reads this yet; test C below reads the geometry across an
  edge and not how the two sides look. It would be evidence in one
  direction only: texture that continues supports one surface, and texture
  that changes does not show two, as the border of a rug on a floor changes
  texture on one plane.
- **It may not be decidable from the patches.** The stops were chosen by
  eye. Whether the person would lay a sheet across a shallow crease, and
  whether the couch's roll was kept because it is one object, the survey
  does not say. A crease that turns no more than the throw's roll, over the
  same distance, gives the same turn and step.

#### The four tests

Four tests are set out. None is chosen, and they can be combined. Each is
followed by how it reads the couch throw's roll, which it has to pass.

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

*On the roll:* as a refusal on either reading, test A does not pass it. The
offset from the parent's plane is the survey's step, up to 0.38 widths on
the throw, and it grows with the surface's curvature as it does with a
depth step, so it cannot tell the two apart. The survey does not state the
step as parallax, so it does not say how many of the throw's neighbours are
over the noise bar. The turn between two frames reaches 29.9°. Fill Surface
Gaps' bar for a large bend is 21° at its default, between two extended
surfaces and not between two frames, so the two numbers are not the same
reading; a bar of that size on the frames' turn would refuse neighbours the
person kept. Test A stands as two readings the report keeps, and in a form
that needs patch surfaces: the gap and the bend between the two measured
surfaces extended to the shared edge, as "How sharply the surface turns"
above describes. In that form the gap reads whether the surfaces meet, and
the bend reads a crease, if a roll's surfaces do join smoothly.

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

*On the roll:* by reasoning, test B passes it. The cells of the parent's
square that the candidate measures and the parent's measured surface are
the same surface, read twice, so their offset is small however far the two
frames turn from each other, provided each height is compared as a point in
space, as Fill Surface Gaps compares them
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#agreement)).
What is not known is how much of the parent's square a candidate turned 30°
from it still measures. The parent's surface is steep to the candidate's
read plane there, and a face steep to the read plane reads biased toward
zero height when it is read against an oblique view
([core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md#the-reading)).
Test B may have few cells to compare on a roll, or none, and a test with no
reading is not a pass.

**C. Photometric continuity across the shared edge.** A square half on the
parent and half on the candidate is rendered on the parent's plane in the
views both have, and the renders are compared. On one surface they agree.
Where the far half is at another depth or on an occluder, it moves
differently between views and the agreement drops. This is the size curve of
[surface-co-solve.md](surface-co-solve.md#patch-size-and-where-a-surface-ends)
read at one size in one direction. It needs no patch surface. It does not
compare how the two patches look: a change of material on one plane, such as
the border of a rug, is not the end of a surface.

*On the roll:* as written, test C does not pass it. On the throw's roll the
far half is up to 0.38 widths off the parent's plane at the candidate's
centre, so rendered on that plane it moves between views as a depth step
does. Rendering each half on its own patch's plane would pass a roll, and
would then also pass a candidate that sits correctly on a parallel surface
at another depth, since each half is then rendered where it is. What is left
for test C to read in that form is whether the two planes meet at the edge,
which test A's gap reads without a render. Whether test C has a form that
passes a roll and still reads a depth step is open.

**D. The candidate moved off the place it was put.** The distance from where
the candidate was placed to where its fits left it, in half-extents, split
into the part along the parent's normal, which is test A's offset, and the
part across it. A move across says the sightings were drawn to content that
localizes better, such as the edge of a textureless region or the outline of
an occluder. The last acceptance rule of Fill Surface Gaps is a test of
this kind, on the centre alone. It costs nothing beyond the fit.

*On the roll:* the part along the normal is test A's offset and does not
pass as a refusal: a candidate placed in its parent's plane has to move up
to 0.38 widths, 0.76 half-extents, along the normal to be where the
hand-laid patch is. The part across the normal is not in the survey, which
has no record of where a copy was placed before it was fitted. Nothing says
a roll moves a candidate across; nothing measured says it does not.

What each test reads on a roll of one surface, which has to pass, and what
it separates from a surface that continues. The roll's column and the
crease's are reasoning against the couch throw's figures; none of the table
is a measurement of the tests.

| | A roll of one surface (must pass) | Parallel surface at another depth | Crease | Occluder in front | Textureless region |
|---|---|---|---|---|---|
| **A. Planes** | refused, by a bar on the offset or on the frames' turn; passes only as the gap and bend between measured surfaces at the shared edge, if a roll's surfaces join smoothly | yes, where the step's parallax is over the noise | by the frames' turn, no more than a roll of the same turn; by the bend between measured surfaces at the shared edge, yes, where the centre is past the crease and the normal step found the new plane; a candidate across the crease turns part of the way | as a depth step toward the cameras, where the candidate settled on the occluder | no |
| **B. Read squares** | passes where it has a reading; how many cells it has on a roll is not known | yes, with the sign of the step | no by the offset, since the two surfaces meet; the heights over the parent's square slope away from the candidate's plane, as they do on a roll | yes, with a sign that says the candidate is in front | only where the candidate settled off the parent's surface; the cells of its own square have no height |
| **C. Shared edge** | refused as written, since the far half is off the parent's plane | yes, in views with parallax | only where the bend moves the far half between the views by more than their noise, which a roll does as well | yes, in views with parallax | no reading from the far half, which has no texture to compare |
| **D. Moved** | refused by its part along the normal; its part across is not known | only by its part along the normal | no | where the sightings moved to the occluder's outline | where the sightings moved to the region's edge |

No one test covers the four cases, and as written only B passes the roll,
where it has a reading. A and D read values the run has anyway; in A, a
normal step that found no plane reads as no turn. B is the most direct and
needs the most. C is the only one that reads the photographs across the
edge. On this reasoning a depth step and an occluder can be told from a roll
by whether the surfaces meet, and a crease can be told from a roll only by
the bend between measured surfaces at the shared edge, if at all. **A test
with no reading is not a pass**, and whether a candidate for which B or C
has none is accepted is open.

**No threshold is chosen here.** Choosing them takes five measurements:

- each test's reading over neighbouring pairs a person accepted. The survey
  supplies two of them, the turn between frames for the ten saved sheets
  and the step in patch widths for three, and those already rule out a bar
  on either. The step as parallax, the gap and bend between measured
  surfaces, and the readings of B, C and D on those pairs are not taken;
- the same readings on the couch throw's roll in particular, with how many
  cells test B has there;
- each test's reading at edges of the four kinds, marked by a person, which
  neither the recorded session nor its saved files supply. A crease that a
  person says is the end of a surface, beside a roll that a person kept, is
  the pair of examples the roll-against-crease question needs;
- the keypoint noise of the capture, which the noise bar is stated in
  ([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md#the-keypoint-noise));
- each reading on candidates with two views, which is what the last patches
  laid in the recorded session have and the least on four of the ten
  saved sheets.

## Views

A candidate starts with its parent's views, less those the thresholds turn
`out`, and gains only what its own geometry search admits. Far from a
well-observed start patch a sheet patch is thinly observed, as the recorded
session's last patches are. Two views fix a depth poorly, and every
continuity reading stated as parallax is weakest there.

The saved files show that thin sheets were kept (§ "[What the saved files
hold](#what-the-saved-files-hold)"). The median number of views is 3 on the
surround, 4 on the couch throw and 5 on the carpet, and 3 to 14 across the
ten saved sheets. The least is 2 on four of the ten and 3 or more on the
other six. So at least half of the surround's 159 patches have three views
or fewer. These are the views a patch has in the file. The files do not say
how many it had when it was laid, or when a copy was made of it.

What the run does about thin patches is open. The options, which can be
combined:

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
  fewer. Four of the ten saved sheets hold a patch with two views,
  so a minimum of three refuses patches that a person kept, if those patches
  had two views when they were laid. How many patches of each sheet have
  two, the survey does not say.
- **A minimum to be a parent**, above the minimum to accept, so that thin
  patches are the sheet's edge and not its interior. The saved sheets set
  two things against it. A minimum of four would keep at least half of the
  surround's patches from being parents, on the views they have in the
  file. And the surround's sheet is a band three to five patches wide that
  ends in a row one patch wide: in a row every patch is a parent, and in a
  narrow band most patches are at an edge, so thin patches cannot be kept to
  the edge of such a sheet (§ "[The shapes a sheet
  takes](#the-shapes-a-sheet-takes)").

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
- **Mixed groups are absent from the last file, and saved sheets are
  added.** Across the saved files the
  saved sheets grow in number, from 8 holding 460 patches in file 7 to 10
  holding 689 in file 9, and three large groups of neighbouring patches of
  mixed widths, of 790, 444 and 296 patches, are in earlier files and not
  in the last (§ "[What the saved files
  hold](#what-the-saved-files-hold)"). That fits the hand process as the
  person describes it: the patches of varying size are deleted and patches
  of one size are laid. It is consistent with superseding points of mixed
  sizes, which is what the rule above does. The survey did not look at what
  surfaces the mixed groups were on, so it does not show that a saved sheet
  now lies where a mixed group was. It is not evidence that one laid sheet
  is replaced by another, and the survey cannot say who or what made a
  patch. The survey shows no case of a sheet laid over an earlier one, so
  the point above stays open as it was.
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
- **What the run reads.** The photographs of every image, since the geometry search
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

The saved sheets of the recorded scene are the first such sheets to use,
each for what it has (§ "[What the saved files
hold](#what-the-saved-files-hold)"):

- **the couch throw**, for a roll: whether a run started on the flat of the
  seat lays over the front edge as the person did, how far the fit and the
  normal step move and turn each candidate there, and every continuity
  test's reading on the hand-laid neighbours of the roll;
- **the surround**, for a band that follows a corner and ends in a single
  row, with a median of three views;
- **the carpet**, for a large flat sheet with rows left out beside a table;
- **the two unnamed curved sheets**, of 30 and 29 patches, once someone has
  looked at what surfaces they are on.

The groups of mixed widths in the same file, on the ornaments and the wall
picture among others, are not hand-laid sheets by the survey's criterion and
are not cases here.

The run's sheet can be put through the survey's grouping rule and its turn,
step and spacing set beside the hand-laid sheet's. A run that follows the
surface as the person did gives similar figures; a different median spacing
or a larger step says where it does not.

**Cases to try**, each for a stop it exercises: a flat textured floor, where
the sheet should run to the walls and the furniture and the views thin out
with distance; a curved strip, for following a bend and for the drift of the
cell grid; a wall with framed pictures, for a parallel surface at a small
depth step; a facade with repeated windows, where a candidate one period
along matches as well as the right one and the recesses are parallel
surfaces behind the wall; a small textured object, whose surface curves
within a few patch widths and ends at an occlusion boundary; and a surface
that is flat and then rolls over an edge, beside a crease that a person says
ends a surface, for telling the two apart. For each: where
the sheet ended against where a person says the surface ends, which stop
ended it, and each continuity test's reading on both sides of that edge.

## Open questions

- **The spacing**: the saved sheets are spaced one patch width apart or
  slightly under, and one width is the proposal for what the run writes.
  Open: whether the default step is one width or a shorter one, given that
  the larger saved sheets end spaced 0.92 to 0.94 widths apart; whether the
  run measures candidates at a finer step than it writes, which follows from
  whether the continuity test needs surfaces that overlap; and whether
  sheets in other scenes are spaced the same.
- **The continuity test**: which of A to D, in what form and combination, at
  what thresholds, and whether a candidate with no reading from B or C is
  accepted. A bar on the turn or the step against one neighbour is ruled
  out by the couch throw's roll.
- **A roll against a crease**: whether anything read from the patches tells
  a roll of one surface from a crease between two; whether the two measured
  surfaces of neighbours on a roll join smoothly at their shared edge, which
  the reasoning of § "[A roll against a crease](#a-roll-against-a-crease)"
  rests on; whether the hand-laid neighbours on the couch throw's roll turn
  more than the 30° the survey's rule joins; and whether a person lays a
  sheet across a shallow crease.
- **Left-out rows**: why the carpet's sheet leaves rows out, and whether a
  run should lay there.
- **The mixed groups**: which surfaces the groups of mixed-width patches
  that are not in the last file were on, and whether the saved sheets now
  cover those surfaces. The survey shows no laid sheet replaced by another.
- **The unnamed sheets**: what surfaces seven of the ten saved sheets are
  on, two curved ones among them, and their step and fit figures.
- **One scene**: the survey is of one scene's files, with its own grouping
  rule and its own criterion for a saved sheet. Whether the figures hold
  elsewhere, and whether the saved sheets are the sheets the person laid,
  is not known.
- **Patch surfaces**: whether the run requires a reconstruction that holds
  them, as Fill Surface Gaps does. Test B needs them.
- **Thin patches**: which options of § "[Views](#views)" the run takes, and
  the minimum number of views to accept and to be a parent, given saved
  sheets with a median of three views and a least of two; and how many views
  the hand-laid patches had when they were laid.
- **Superseded points**: deleted or reported, the distance along the normal,
  the observations only a superseded point holds, and an earlier sheet.
- **A second parent**: whether a cell refused from one parent is tried from
  another, since a refusal can be the parent's fault, and whether a
  candidate with several accepted neighbours starts from a frame fitted to
  all of them. Where a surface begins to roll, a frame fitted to the
  patches behind the candidate is the flat part's and not the roll's.
- **Placement**: whether a candidate is placed in its parent's plane or at
  the height its parent's measured surface predicts there, extended as Fill
  Surface Gaps extends a surface toward a site. On the couch throw's roll
  the parent's plane is up to 0.38 patch widths from where the hand-laid
  neighbour is. The keypoints do not wait on this: they are placed from the
  parent's fit, and the sequence's first fit triangulates the centre from
  them.
- **Revisiting**: whether sheet patches are measured again once their
  neighbours exist, as the band behind the frontier of
  [surface-co-solve.md](surface-co-solve.md) would, or whether the refit and
  normal refinement between runs are enough.
- **Curved surfaces**: how far the cell grid drifts, what the run does
  where two cells' patches overlap or leave a gap, and whether the fit and
  the normal step, from a start in the parent's plane, reach a neighbour
  turned up to 30° and stepped up to 0.38 patch widths, as the hand-laid
  neighbours on the couch throw are.
- **A cancelled run**: whether it should write the sheet laid so far.
- **The start**: whether a run may start from a track on the bench.
- **Size**: whether one length in scene units holds over a surface that
  recedes from the cameras, the "Units" question of
  [surface-footprint-analysis.md](surface-footprint-analysis.md).
- **Names**: the op's id and title, given that the glossary's *fill* is Fill
  Surface Gaps' word; the report's fields; and whether *sheet patch*,
  *candidate* and *parent* go into the glossary.
