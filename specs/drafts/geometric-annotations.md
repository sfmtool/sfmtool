# Geometric annotations: edges drawn in the photographs

**Status:** Draft. Steps 1 to 4 of the [step plan](#step-plan) are built:
the `.sfmr` file has the `annotations/edge/` section, a reconstruction in
memory holds it, and every command that changes the images or rewrites a
reconstruction keeps the stored edges valid or says what it dropped
(step 1); Python reads the section from a reconstruction, `sfm inspect`
counts the edges, and `sfm merge` merges its inputs' edges (step 2); and an
edge is an item of core's bench, made, edited and committed from Rust and
Python (step 3); and SfM Explorer lists a reconstruction's stored edges in
its Scene tree, where one can be selected, and reads them over MCP (the
listing and reading part of step 4), and puts a stored edge on its bench,
starts an edge of one vertex, commits an item and deletes a stored edge,
from the Scene tree's rows and over MCP (the bench part of step 4), and
makes every editing step on an edge on its bench over MCP, so that an edge
of two or more vertices is built, edited and committed there from nothing
(the step tools part of step 4). Their
text is in
[formats/sfmr-file-format.md § "Annotations"](../formats/sfmr-file-format.md#10-annotations-optional-version-17),
[core/reconstruction/stored-annotations.md](../core/reconstruction/stored-annotations.md),
[core/reconstruction/point-correspondence.md § "Merging edges"](../core/reconstruction/point-correspondence.md#merging-edges-merge_edge_annotations),
[core/bench/editable-annotation.md](../core/bench/editable-annotation.md),
[gui/scene-graph.md § "Tree rows"](../gui/scene-graph.md#tree-rows),
[gui/bench.md § "Annotation items"](../gui/bench.md#annotation-items) and
[gui/mcp-server.md § "`list_annotations` / `get_annotation`"](../gui/mcp-server.md#list_annotations--get_annotation);
each step's entry under § "[The steps](#the-steps)" lists what it took for
each point this draft left open. Beside those steps, the one selection of a
stored annotation, a measurement or an edge, is built (panel step P1, below),
SfM Explorer's Measurement View panel is renamed Annotation View (panel
step P2), that panel shows an edge, stored or on the bench (panel step
P3), and its Auto-Commit and its **Label** field cover an edge on the bench
(panel step P4). Image Detail draws an edge on the photograph, the drawing half
of step 5
([gui/annotation-view.md § "Drawing edges"](../gui/annotation-view.md#drawing-edges)),
and there a person moves, turns, flags and removes the vertices of the focused
edge, the first part of the entering half, and starts an edge and adds vertices
to it in one photograph or several, the second part
([gui/annotation-view.md § "Adding vertices"](../gui/annotation-view.md#adding-vertices)).
Since step 9 gave a vertex a position, Image Detail also draws it where it projects
into the other photographs.
The rule that reads a measurement endpoint as a 3D position answers for a pixel
a little past the nearest flat square, by continuing that patch's plane (step 6,
[core/reconstruction/measurement-endpoint.md § "Past a square's border"](../core/reconstruction/measurement-endpoint.md#past-a-squares-border)),
and past the nearest measured patch surface, outside its square or over a hole
in it, by continuing the surface at its nearest texel's height (step 7,
[§ "Past a measured surface"](../core/reconstruction/measurement-endpoint.md#past-a-measured-surface)).
A vertex is read as a 3D position from the patches on the sides it flags (step 8,
[§ "An edge's vertex"](../core/reconstruction/measurement-endpoint.md#an-edges-vertex)),
in core, Python, Annotation View and the MCP tools.
The 3D view draws an edge at those positions, with each vertex's tangent and
flagged sides (step 9,
[gui/annotation-view.md § "Edges in the 3D view"](../gui/annotation-view.md#edges-in-the-3d-view)).
A vertex in an image that a command drops moves to a kept image that sees the same
place, and is dropped where there is none (step 10,
[core/reconstruction/measurement-endpoint.md § "Moving an edge's vertex to another image"](../core/reconstruction/measurement-endpoint.md#moving-an-edges-vertex-to-another-image)),
and a distance's endpoint moves by the same search.
Nothing else here is built: no tangent is offered from a neighbour in another image.
Decided by the maintainer since those parts were built, as a direction
under the words "I suspect": the Measurement View panel becomes the
Annotation View panel and shows annotations and measurements together, and
there is one selection, drawn from the union of the stored annotations and
the stored measurements
(§ "[Annotation View and the one selection](#9-annotation-view-and-the-one-selection)").
That section holds this draft's proposals for the panel, its rename, what
its Auto-Commit means for an edge and the selection, and the step plan has
the pull requests it adds
(§ "[The panel steps](#the-panel-steps)"). They change choices the built
parts of step 4 made: two separate selections, no panel for an edge, and an
edge committed only on request. The first of those pull requests, panel step
P1, is built: a stored measurement and a stored edge share one
selection, and the tool `select_annotation` selects an edge
([gui/annotation-view.md § "The selection"](../gui/annotation-view.md#the-selection),
[gui/mcp-server.md § "The six selection tools"](../gui/mcp-server.md#the-six-selection-tools)).
The second, panel step P2, is built too: the panel is renamed
([gui/annotation-view.md](../gui/annotation-view.md)). The third, panel step
P3, is built too: the panel shows a stored edge and an edge on the bench,
lists the edges with nothing selected, and is raised for one
([gui/annotation-view.md § "The edge"](../gui/annotation-view.md#the-edge)).
The fourth, panel step P4, is built too: each step on an edge item is
committed with it while the panel's Auto-Commit is ticked, and the panel sets
the edge's label
([gui/annotation-view.md § "Auto-Commit"](../gui/annotation-view.md#auto-commit)).
The maintainer has since answered the four questions that section asked
(§ "[The answers to questions 12 to 15](#the-answers-to-questions-12-to-15)"):
Annotation View is the panel's name, with a
better name for the panel welcome and none proposed; the panel's old wire
name `measurement_view` is refused, with no alias; one Auto-Commit setting
covers both kinds; and the order of the panel steps is left to whoever
builds them. The rest of that section stays this draft's proposal.
Decided by the maintainer on 2026-12-29, replacing the earlier rule that a
measurement is not spoken of as an annotation: a measurement is a type of
annotation, and the selected endpoint of a distance and the selected vertex of an
edge are one selected vertex of the selected annotation
(§ "[The word *annotation* in the viewer](#the-word-annotation-in-the-viewer)").
The viewer's state and the `selection` block are built that way (panel step P5),
and so are the Scene tree's one *Annotations* group, the MCP tools and the names
in the viewer's code (panel step P6), and the `.sfmr` format, which stores the
distances under `annotations/distance/` beside the edges, with core's and
Python's names for them (panel step P7). The text below on the steps before P6
has the tools under the names they had then, and that on the steps before P7
the file's section `measurements/` and the names that followed it.
Decided by the maintainer: the
edges are stored in a section of their own, `annotations/`, not as a
kind of measurement, and that section is made to hold several kinds of
geometric annotation, the edge first and a corner later
(§ "[Where it is stored](#1-where-it-is-stored-and-what-it-is-called)"); in
the first version an edge is marked by its polyline, with no type stored,
and each vertex carries two flags, whether there is a surface to the left of
the edge and whether there is one to the right; in an image, the direction
of an edge is that of increasing vertex index, and right is a driver's right
when driving along the edge on the image; at a vertex within the polyline
the direction is an approximation of the edge's tangent, probably the
bisector; and the count of the edges is named `annotation_edge_count`
(§ "[An edge is its polyline and side flags, with no type](#2-an-edge-is-its-polyline-and-side-flags-with-no-type)").
Also decided by the maintainer: an edge is a 3D shape that one photograph
may not show whole, so each vertex has its own image index, as a measurement
endpoint has, and the vertices of one edge may be in different images
(§ "[Each vertex has its own image](#3-each-vertex-has-its-own-image)"); and
each vertex stores the edge's tangent as a unit vector, in the direction the
polyline is parametrised, which the person enters or SfM Explorer works out
for them; the tangent is required at every vertex; a check that a stored
tangent agrees with the order of the vertices is wanted and postponed until
there are real examples of data (§ "[The side flags](#the-side-flags)"); and
the tangent is entered in the image viewer by a handle at the vertex, edges
are also shown in the 3D viewer, an option shows or hides edges as
measurements are shown or hidden, and a second option, on by default, shows
or hides each vertex's tangent as a small arrow and its flagged sides
(§ "[Editing](#6-editing)"). The sentences on the direction and the bisector
were said while this draft had one image for a whole edge and computed the
direction from the stored pixels. They stand as quoted, and § 2 gives this
draft's reading of how they sit with the stored tangent: the stored tangent
is the direction at a vertex, and the bisector is a way the viewer can work
one out. The maintainer said earlier that two kinds of edge should be
distinguished, one where the photograph shows both of the surfaces that meet
at the edge, and one where a surface ends and a different surface is seen
behind it. That is kept as the reason a type may be added later, and the
type is a possible future addition. Also decided by the maintainer, each
under the word "likely" and so tentatively
(§ "[Four answers to open points](#four-answers-to-open-points)"): when the
image of a vertex is dropped, the vertex is switched to a different image
that shows the same place, and dropped if none is available
(§ "[Existing commands and files](#7-existing-commands-and-files)"); past a
measured surface the first version holds the nearest texel's height, and the
tangent plane is to be evaluated later
(§ "[How a measured surface is continued](#how-a-measured-surface-is-continued)");
the entry names `image_indexes`, `vertex_tangents_xy` and
`vertex_sides_left_right` stand (§ 1); and a vertex with both flags clear is
not allowed (§ "[The side flags](#the-side-flags)"). The maintainer has
merged the draft and asked for it to be implemented as stacked pull
requests; § "[Step plan](#step-plan)" proposes their order and names the
open questions each step waits on. Proposed and not decided: the other
names here, the section's and the kind's included, and how the tangents and
the flags are stored, set, drawn and read. Decided by the maintainer on 2026-12-31:
a vertex moves to an image where it reads the same place, also from another point,
with the side rule kept strict there for now. Settled when step 10 was built, and the
maintainer's to change: the rest of how a vertex is switched to another image, and
that a vertex with no other image is dropped by itself (§ "[What step 10
took](#what-step-10-took)"). Open: what a new edge's first vertex has for flags;
how a file says where there is no edge; what reads the edges in the first
version; the editing steps and the viewer's part; and the format version the
change takes. See each numbered section. Also decided by
the maintainer: a vertex's image and pixel are read as a 3D position by the
same rule as a measurement endpoint's, and that one rule is made more
liberal, for endpoints and vertices alike. The direction on what more
liberal means is that the rule looks at the nearest
keypoints in the image and extends their square or surface by a few texels
(§ "[A vertex's 3D position](#8-a-vertexs-3d-position)"). For a flat square
that is built, with a limit the maintainer set on 2026-12-30 as a fraction of
the patch's width. A measured
patch surface is continued past its included texels from its nearest point
as it projects into the image, which is built too. A vertex's flags restrict which
of that rule's candidates the vertex takes, built in step 8. The file still stores
no 3D position.

It added a section to
[formats/sfmr-file-format.md](../formats/sfmr-file-format.md#10-annotations-optional-version-17)
(step 1) and a third kind of item to core's bench
([core/bench/bench.md](../core/bench/bench.md),
[core/bench/editable-annotation.md](../core/bench/editable-annotation.md),
step 3), and would add it to the viewer's bench
([gui/bench.md](../gui/bench.md)), and it follows the editable measurement
([core/bench/editable-measurement.md](../core/bench/editable-measurement.md))
and Annotation View ([gui/annotation-view.md](../gui/annotation-view.md))
throughout. It has renamed that panel from Measurement View and given it the
edges to show (§ 9), which changed
[gui/annotation-view.md](../gui/annotation-view.md),
[gui/panel-layout.md](../gui/panel-layout.md),
[gui/interaction-rules.md](../gui/interaction-rules.md),
[gui/scene-graph.md](../gui/scene-graph.md) and
[gui/mcp-server.md](../gui/mcp-server.md). It would also change the rule
that reads a measurement endpoint as a 3D position
([core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)).

## Purpose

A reconstruction can store distance measurements: lengths between two
**endpoints**, each a pixel in one image and not a 3D point
([formats/sfmr-file-format.md § 10 "Annotations"](../formats/sfmr-file-format.md#10-annotations-optional-version-17)).
This draft proposes that it can also store **edges drawn in its
photographs**. An edge is a polyline in the scene, marked through the
photographs. Each of its vertices is a pixel in one image, stored as a
measurement's endpoint is, and the vertices of one edge may be in different
images, since an edge can curve around an object so that no one photograph
shows all of it (§ 3). A person places each vertex by eye in a photograph,
where a surface has a crease or where a surface ends. The file stores no
type that says which of the two an edge is. It stores, for each vertex, the
edge's tangent in that vertex's image, and whether there is a surface to the
left of the edge and whether there is one to the right (§ 2).

The maintainer's question that started it: "I wonder if crease/edge data works
similar to measurements? Could we store it in the sfmr file in a similar
fashion, e.g. an edge might be a polyline with its vertices stored the same as
measurement endpoints?"

### What sfmtool wants it for

A mark made in a photograph names an image and pixels. It does not name a
point, a pose or a patch, so it stays true while the reconstruction is solved
again, as a measurement's endpoints do. It is a stated answer about where a
surface's boundary is, and several steps have to respect such a boundary and
have nothing stated to be checked against:

- **The masked-plane normal's cells.** The step cuts a read square around a
  patch into cells and gives each a class (`unseen`, `unknown`, `no height`,
  `off`, `member`) and a height above the plane
  ([core/bench/masked-plane-normal.md § "The classes and the mask"](../core/bench/masked-plane-normal.md#the-classes-and-the-mask)).
  The mask is the member cells connected to the centre of the patch's square
  and the unknown cells they enclose; a member cut off from the centre is,
  in that spec's words, "another surface at the plane's height". Nothing
  stated by a person says where the mask should end.
- **Placing a moved patch's keypoints beside a crease.** A translation of a
  patch reads the fit's cell positions at a place through a straight-line fit
  of the cells around it. That spec says that where a crease of the surface
  crosses the block of cells the straight fit rounds it, and gives the error
  on a fold of 8 degrees
  ([core/bench/masked-plane-normal.md § "Reading the positions at a place"](../core/bench/masked-plane-normal.md#reading-the-positions-at-a-place));
  the test "Beside the crease" in
  [core/bench/editable-track.md](../core/bench/editable-track.md) holds those
  figures, on a synthetic fold. A crease marked in real photographs would say
  where this case occurs in a capture.
- **Flood filling a surface.**
  [flood-fill-surface.md](flood-fill-surface.md) says that a hand-laid sheet
  shows where the person stopped and marks no step as one past the surface,
  that "no file marks a crease with the turn across it", and that choosing
  its continuity test's thresholds needs each test's reading "at edges of
  the four kinds, marked by a person, which neither the recorded session nor
  its saved files supply": a crease that a person says is the end of a
  surface, beside a roll that a person kept
  (§ "[The four tests](flood-fill-surface.md#the-four-tests)"). Its open
  questions on the continuity test and on a roll against a crease wait on
  such examples
  (§ "[Open questions](flood-fill-surface.md#open-questions)"). An edge
  drawn in the photographs is part of such a mark. It says where the edge
  is, vertex by vertex in the photographs, and, at each vertex, on which
  sides of it there is a surface. The first version stores no type that
  names the kind of the edge (§ 2), and it does not state the turn across a
  crease.

This draft covers storing the marks, editing them and reading them back. It
designs no step that uses them (§ "[Not in this draft](#not-in-this-draft)").

## What exists

The draft builds on these, as they were before panel step P7 moved the
distances:

- **The `measurements/` section**
  ([formats/sfmr-file-format.md § 10](../formats/sfmr-file-format.md#10-annotations-optional-version-17)).
  One subdirectory per kind, each with its own `metadata.json.zst` and
  columns; `distance/` is the only kind. A kind is present if and only if
  its metadata is, and then has at least one row. Its count is a top-level
  key named for the kind, `distance_measurement_count`, repeated in the
  kind's own metadata. One section hash, `measurements_xxh128`, covers every
  kind's entries and is folded into `content_xxh128`. The unit of a row is a
  `uint8` code into a legend the kind's metadata holds (`unit_names`); a
  writer writes the canonical legend and a reader accepts any legend of
  defined names. The labels are a JSON array, one string per row, under the
  format's rule for [labels](../formats/sfmr-file-format.md#labels).
  An endpoint is an index into `images/` as `uint32` and an `(x, y)` pixel
  as `float32`, inside `[0, width) × [0, height)` of that image's camera; an
  absent endpoint is `0xFFFFFFFF` and `NaN`. The images are
  `image_indexes.{N}.2.uint32.zst` and the pixels
  `endpoints_xy.{N}.2.2.float32.zst`, element `[i, k]` of each being
  endpoint `k` of row `i`, and the two endpoints of a row may be in
  different images. In the format crate the section is `MeasurementsData`,
  with one `Option` field per kind.
- **The format's variable-length rows.** A point's observations are stored as
  flat per-observation columns of `M` rows, sorted by point, with the number
  of each point's observations in
  [`tracks/observation_counts.{N}.uint32.zst`](../formats/sfmr-file-format.md#tracksobservation_countsnuint32zst).
  The total `M` is a metadata count, so every entry's name is fixed by the
  metadata.
- **The format-version rule**
  ([formats/format-versions.md § "When a format's version changes"](../formats/format-versions.md#when-a-formats-version-changes)):
  a new optional entry changes the version, and so does a change to what a
  hash covers.
- **The editable measurement**
  ([core/bench/editable-measurement.md](../core/bench/editable-measurement.md)).
  `MeasurementKind` has one variant, `Distance`. `EditableMeasurement` holds
  an origin (a row at a version), the label and a body, and
  `MeasurementEndpoint { image, pixel }` is one endpoint. `start_measurement`
  starts an item from one pixel, `set_measurement_endpoint`,
  `set_measurement_label` and `set_stated_distance` are its steps, each from
  one item to the next, `commit_measurement` writes it as a row, replaced or
  appended, and `delete_measurement` removes a stored row directly.
- **Resolving an endpoint**
  ([core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)).
  A pixel becomes a 3D position through the square of an observation in its
  image that holds the pixel. Where several squares hold it, only the
  candidates nearest the camera, the front layer, are ranked
  (§ "[Occlusion at an edge](../core/reconstruction/measurement-endpoint.md#occlusion-at-an-edge)").
- **The viewer's half.** The Scene tree lists a reconstruction's stored
  measurements and its measurement items on the bench, Annotation View shows
  and edits one, Image Detail and the 3D view draw them, and the item's marks
  in Image Detail are handles that set an endpoint's pixel
  ([gui/annotation-view.md](../gui/annotation-view.md),
  [gui/bench.md § "Measurement items"](../gui/bench.md#measurement-items)).
  The MCP tools for them are listed in
  [gui/annotation-view.md § "MCP"](../gui/annotation-view.md#mcp) and
  specified in [gui/mcp-server.md](../gui/mcp-server.md#list_annotations--get_annotation).
- **What happens to measurements when the reconstruction changes.**
  `SfmrReconstruction::subset_by_image_indices` gives an endpoint in a kept
  image its image's new index, moves one in a dropped image to a kept image
  that sees the same place, and drops a row with an endpoint that has no such
  image; the viewer's image delete does the same to the stored rows
  ([gui/annotation-view.md § "The selection"](../gui/annotation-view.md#the-selection)).
  An item on the bench has an endpoint in the deleted image moved in the same
  way, or cleared where there is no such image, and is discarded when it is
  left with none
  ([core/bench/editable-measurement.md § "When an image is deleted"](../core/bench/editable-measurement.md#when-an-image-is-deleted)).
  Sorting the images gives each endpoint its image's new index
  ([core/reconstruction/sort-images.md](../core/reconstruction/sort-images.md)),
  adding images carries the measurements as they are
  ([core/reconstruction/add-images.md](../core/reconstruction/add-images.md)),
  and `sfm merge` combines the inputs' rows with `merge_measurements`
  ([cli/reconstruction/merge-command.md § "Distance measurements"](../cli/reconstruction/merge-command.md#distance-measurements)).
  `sfm xform --scale-to-median-measurement` reads the distance kind
  ([cli/reconstruction/xform/scale-to-median-measurement-command.md](../cli/reconstruction/xform/scale-to-median-measurement-command.md)).
  `sfm inspect` prints nothing about a file's measurements.

## Four answers to open points

The draft was merged with its open questions listed (pull request 1952), and
four of them were put to the maintainer as this list:

> 1. When an image is dropped, remove only its vertices and keep the rest of
>    the edge.
> 2. Extrapolate past a measured surface by holding the nearest texel's
>    height, with the tangent plane as the alternative.
> 3. The entry names `image_indexes`, `vertex_tangents_xy` and
>    `vertex_sides_left_right`.
> 4. Whether both flags clear is allowed, and what it means.

The maintainer:

> I merged 1952. Let's start implementing it as stacked PRs after the
> current one we're working on. For those questions, likely: 1. try to
> switch the endpoint to a different image (the panel gui shows the
> alternatives, the code for finding them is there), and drop if none
> available 2. Start with nearest texel's height, we can evaluate the
> tangent plane later. 3. Names are fine. 4. Disallow both flags being clear

The four answers stand under the one word "likely". Each is therefore
recorded as decided, tentatively, the form this draft already uses for the
maintainer's answer on a vertex where the polyline doubles back (§ 2). Each
is taken up where its subject is, and what the maintainer's words do not
reach is written there as this draft's proposal:

1. **A dropped image.** A vertex in it is switched to a different image, and
   dropped if none is available
   (§ "[Existing commands and files](#7-existing-commands-and-files)"). This
   replaces the draft's proposal, which removed the vertex without trying
   another image.
2. **Past a measured surface.** The first version holds the nearest texel's
   height. The tangent plane is evaluated later
   (§ "[How a measured surface is continued](#how-a-measured-surface-is-continued)",
   § "[Not in this draft](#not-in-this-draft)").
3. **The names.** `image_indexes`, `vertex_tangents_xy` and
   `vertex_sides_left_right` are the names of those three entries
   (§ "[The edge kind's entries](#the-edge-kinds-entries)"). The answer was
   to those three. The other names stay open.
4. **Both flags clear.** A vertex with neither flag set is not allowed
   (§ "[The side flags](#the-side-flags)").

The first two sentences of the answer are the reason for
§ "[Step plan](#step-plan)".

## 1. Where it is stored and what it is called

*Changed since* by the maintainer's decision of 2026-12-29: a distance is a kind
of annotation, stored under `annotations/distance/` from version 22, with the
count `annotation_distance_count` (panel step P7). What follows is the choice
as it was made before that.

**Decided:** a sibling section of `measurements/`, which holds geometric
annotations of several kinds. The maintainer: "Probably a sibling section.
Something where we'll put multiple geometric annotations like edge, corner,
etc." The alternative, a kind under `measurements/` beside `distance/`, was
not chosen. An annotation states no quantity: a measurement is "a real-world
quantity tied to places in the photographs", and an edge says only where
something is.

**Proposed, not decided: the names of the section, the kind and the code.**
The names of three of the edge kind's entries are decided since
("[The edge kind's entries](#the-edge-kinds-entries)" below). The section is
`annotations/`, with one
subdirectory per kind as `measurements/` has, and the first kind is `edge`,
under `annotations/edge/`. A corner would be `annotations/corner/`. The names
of the code follow the rule the glossary gives for the measurements
([GLOSSARY.md § "Measurements"](../GLOSSARY.md#measurements)): the section's
names are the section's and each kind is named by what it marks, so
`AnnotationsData` with one `Option` field per kind and `EdgeAnnotationsData`
for the edge kind's columns.

**Decided: the edge kind's count is `annotation_edge_count`.** The draft
first proposed `edge_annotation_count`, in the order of the measurements'
`distance_measurement_count`. The maintainer: "The name
edge_annotation_count should probably be annotation_edge_count? Otherwise it
sounds like it's the number of annotations in an edge". The maintainer named
the edge's count only; this draft proposes the same order for every kind,
`annotation_<kind>_count`. The two sections' counts are then built in
different orders, `<kind>_measurement_count` and `annotation_<kind>_count`.
This draft renames nothing in the measurements. The total number of
vertices keeps the proposed name `edge_vertex_count`, which is a key of the
kind's own metadata only; whether it follows the same order is part of the
names still to choose.

*Annotation* has one other use in the tree: the MCP tool catalog's
*annotations* of a tool ([GLOSSARY.md](../GLOSSARY.md), "tool catalog"). The
two do not meet in one type or one wire field today, but a tool that lists a
reconstruction's annotations would bring them into one catalog, so the
section's name is a choice to confirm. The glossary takes no entry from this
draft; the words go in when the section is built.

### What a kind holds in common

So that a second kind needs no second layout, every kind follows the rules a
measurement kind does and shares one vertex form:

- its own `annotations/<kind>/metadata.json.zst`, present if and only if the
  kind has at least one row;
- its count as `annotation_<kind>_count`, at the top level of
  `metadata.json.zst` and in the kind's own metadata, present if and only if
  the kind is;
- `labels.json.zst`, a JSON array of one string per row, under the format's
  rule for [labels](../formats/sfmr-file-format.md#labels);
- a **vertex**: an index into `images/` as `uint32` and an `(x, y)` pixel as
  `float32`, in the pixel convention of `tracks/keypoints_xy`, finite and
  inside `[0, width) × [0, height)` of the image's camera. This is a
  measurement endpoint's form and its validity rule, so one check in the
  format crate and one in core can serve both.

A corner, by these rules, is one vertex per row: `image_indexes.{N}.uint32`,
a pixel column of shape `(N, 2)`, and the labels. It is named here only to
show that the layout holds it; this draft does not propose it.

### The edge kind's entries

*Built in step 1.* The entries, their types and their rules are stated in
[formats/sfmr-file-format.md § "Edges"](../formats/sfmr-file-format.md#edges-annotationsedge)
and § "[Presence and validity of the annotations](../formats/sfmr-file-format.md#presence-and-validity-of-the-annotations)"
there, which is the text to read for what a file holds. What follows is kept
for the reasons behind each entry, the maintainer's words, and the choices
still open to change; where it says *proposed*, step 1 built the proposal.

An edge has a variable number of vertices. The format's one precedent is the
tracks: flat per-element columns and a per-row count. The edge kind follows
it, with `N` the number of edges and `V` the total number of vertices:

```
annotations/
└── edge/
    ├── metadata.json.zst
    ├── vertex_counts.{N}.uint32.zst     # vertices per edge
    ├── image_indexes.{V}.uint32.zst     # per vertex, the image its pixel is in
    ├── vertices_xy.{V}.2.float32.zst    # every edge's vertices, edge by edge, in the order the polyline is parametrised
    ├── vertex_tangents_xy.{V}.2.float32.zst     # per vertex, the edge's tangent in the vertex's image, a unit vector
    ├── vertex_sides_left_right.{V}.2.uint8.zst  # per vertex, 1 where there is a surface to the left, and to the right
    └── labels.json.zst
```

```json
{
  "annotation_edge_count": 2,
  "edge_vertex_count": 9
}
```

`sum(vertex_counts)` equals `edge_vertex_count`, as
`sum(observation_counts)` equals `observation_count`, and an edge's vertices
are the next `vertex_counts[i]` rows of `image_indexes`, `vertices_xy`,
`vertex_tangents_xy` and `vertex_sides_left_right`, row `j` of each being
the same vertex. Offsets in place of counts would let a reader find an edge
without a running sum, but the format has no offset column and a reader of
this size of data sums at no cost.

**Decided, tentatively: the names `image_indexes`, `vertex_tangents_xy` and
`vertex_sides_left_right`.** The draft put "The entry names `image_indexes`,
`vertex_tangents_xy` and `vertex_sides_left_right`" to the maintainer, who
answered, under "likely": "Names are fine."
(§ "[Four answers to open points](#four-answers-to-open-points)"). So those
three entries have those names. The answer was to those three names. Still
proposed and open: the section's name `annotations/`, the kind's name
`edge`, the metadata key `edge_vertex_count`, the hash's name
`annotations_xxh128`, the names of the Rust and Python types and
arguments, and the wire fields. `vertex_counts`, `vertices_xy` and `labels`
were not in the list put to the maintainer and stay proposed as well. Each
entry's element type, layout and rules are also still the draft's proposal,
except where its name states them, as the paragraphs below say.

**The vertices' images** (an image per vertex is decided, § 3, and the
entry's name since; its layout is proposed). `image_indexes.{V}.uint32.zst`
has shape
`(V,)` and type `uint32`, little-endian, and row `j` is the index into
`images/` of the image that row `j` of `vertices_xy` is a pixel of. It
follows how the distance kind stores an endpoint's image and pixel
(`measurements/distance/image_indexes.{N}.2.uint32.zst` beside
`endpoints_xy.{N}.2.2.float32.zst`): the same name, the same type, an index
into `images/`, and the same leading shape as the pixel column beside it,
which here is `(V,)` beside `vertices_xy`'s `(V, 2)`. It is also the name
and type of the tracks' per-observation column,
[`tracks/image_indexes.{M}.uint32.zst`](../formats/sfmr-file-format.md#tracksimage_indexesmuint32zst),
beside `tracks/keypoints_xy.{M}.2.float32.zst`. Two things differ from the
distance kind. The column is flat over the vertices of every edge, since an
edge has no fixed number of them. And it has no value for an absent vertex:
a distance row stores `0xFFFFFFFF` for an endpoint that is not placed, and
an edge has no absent vertex (below), so a reader and a verifier refuse
`0xFFFFFFFF` here as they refuse any other index that is not below
`image_count`. The rules a reader and a verifier check for vertex `j` are
then: `image_indexes[j] < image_count`, and `vertices_xy[j]` finite and
inside `[0, width) × [0, height)` of the camera of that vertex's own image.
The vertices of one edge may name different images, in any order and with an
image named again after another, and may all name one. The kind's metadata
takes no key for the column: its row count is `edge_vertex_count`. Not
chosen: a name that says *vertex*, `vertex_image_indexes`, which would
match `vertex_sides_left_right` and would differ from both columns the
format already has for the image of a pixel. One index per vertex in place
of one per edge is `4 · V` bytes before compression in place of `4 · N`, and
a run of vertices in one image is a run of one value.

**The tangents' entry** (a tangent stored with each vertex, as a unit
vector, is decided, § 2, and the entry's name since; its type and rules are
proposed).
`vertex_tangents_xy.{V}.2.float32.zst` has shape `(V, 2)` and type
`float32`, little-endian, row `j` for the vertex of row `j` of
`vertices_xy`. A row is `(tx, ty)`, the direction of the edge at that vertex
in the pixel axes of the vertex's own image, `x` to the right and `y`
downward
([formats/sfmr-file-format.md § "Pixel space"](../formats/sfmr-file-format.md#pixel-space)),
pointing the way the vertex index increases. The name ends with its
components in their order, as `vertices_xy` and `points3d/normals_xyz` do.
`float32` is the type of the pixel it is a direction at and of the format's
stored normals, which are unit vectors; it holds a direction to about
`10^-7` of a radian, far finer than a person sets one, and a `float16` row
would hold it to about `5 · 10^-4` of a radian, which is also finer. Whether
the smaller type is taken is open
([STANDARDS.md § "Numeric precision is the smallest the use justifies"](../STANDARDS.md#numeric-precision-is-the-smallest-the-use-justifies)).
Proposed rules, which a reader and a verifier check:

- both components are finite;
- the vector's Euclidean length differs from `1` by at most a tolerance. The
  format states such a rule for one entry today, a rig's sensor quaternions,
  `float64`: "every component is finite, and each quaternion's Euclidean
  norm differs from 1 by at most `1e-6`"
  ([`rigs/sensor_quaternions_wxyz`](../formats/sfmr-file-format.md#rigssensor_quaternions_wxyzs4float64zst)).
  A `float32` vector normalised in `float32` is within a few `10^-7` of unit
  length, so `1e-5` is suggested for this entry; the value is open.
- A row that breaks either rule is refused, by the reader at every version
  and by the verifier, as a rig's sensor quaternion that is not of unit
  length is: a vector of another length is something the entry gives no
  meaning
  ([format-versions.md § "Refusing a file that breaks a rule"](../formats/format-versions.md#refusing-a-file-that-breaks-a-rule)).
  A reader does not normalise it. In memory, a caller's tangent that is
  zero, not finite or not of unit length is an error and never a panic
  ([STANDARDS.md § "Caller input never panics"](../STANDARDS.md#caller-input-never-panics));
  the editing step that sets a tangent takes any finite direction that is
  not zero and stores it normalised (§ 6).

The tangent is required at every vertex (decided, § 2), so the entry has no
value for a tangent that is not stated. The zero vector, which
`points3d/normals_xyz` uses for a point with no normal ("The zero row is the
only marker of a missing normal"), is not of unit length and is refused here
by the second rule. The entry is required where the kind is present, and the
kind's metadata takes no key for it: its row count is `edge_vertex_count`.
No rule compares a tangent with the neighbouring vertices: that check is
postponed (§ 2), so a file whose tangent points against the order of its
vertices is valid in the first version.

**The side flags' entry** (the flags are decided, § 2, and the entry's name
since; its element type is proposed). `vertex_sides_left_right.{V}.2.uint8.zst`
has shape `(V, 2)` and type `uint8`, row `j` for the vertex of row `j` of
`vertices_xy`. Column `0` is `1` where there is a surface to the left of the
edge at that vertex and `0` where there is not, and column `1` is the same
for the right. A reader and a verifier refuse any other value. The entry is
required where the kind is present: an edge without its flags is not a valid
edge of the first version. The name ends with its columns in their order, as
`vertices_xy` does, and the layout is the one the format has for two
yes-or-no values per row,
[`tracks/zncc_self_similarity_ellipse_axes_is_at_least.{M}.2.uint8.zst`](../formats/sfmr-file-format.md#the-self-similarity-ellipse).
The name states two columns, the left and then the right, so this draft
reads the answer on the name as settling that layout too; that is the
draft's reading. Not taken with it: one `uint8` per vertex with bit 0 for
the left and bit 1 for the right, which the draft had named
`vertex_side_bits.{V}.uint8.zst`. It is half the size before
compression and leaves six bits for later flags; the format packs bits only
for the per-texel visibility, where there are many per row, and a column per
flag reads without a mask. The kind's metadata takes no key for the flags:
their row count is `edge_vertex_count`.

A row with both columns `0` is refused, since a vertex with neither flag set
is not allowed (decided, tentatively, § 2). Proposed: the reader refuses it
at every version and the verifier reports it, as each does a tangent that is
not of unit length, with an error that names the entry, the vertex and its
edge, for example `annotations/edge/vertex_sides_left_right: vertex 2 of
edge 0 (row 5) has neither side flag set; at least one of left and right
must be 1`. The wording is open. So a row holds one of three values:
`(1, 0)`, `(0, 1)` or `(1, 1)`.

Two rules are left open because they depend on the editing steps (§ 6):

- **The least number of vertices.** A distance row may be stored with an
  endpoint absent, "so a row can be stored while it is still being placed".
  The same reasoning allows an edge of one vertex, which draws no segment.
  The alternative is at least two, which keeps every stored edge drawable
  and means an edge with one vertex exists only on the bench. An edge has no
  absent vertex either way: a vertex not placed is not in the row. With a
  tangent stored at each vertex, an edge of one vertex still has a direction
  and sides at that vertex, so its flags are used as any vertex's are (§ 2).
  Two vertices in different images are a valid edge: its one segment is
  between two places of the scene and is a line in neither photograph.
  Whether two neighbouring vertices may be at the same pixel of the same
  image is open with it; neither vertex's sides depend on it. Two
  neighbouring vertices at equal coordinates in different images are two
  pixels, and nothing refuses them.
- **Whether a polyline may be closed.** Nothing in this draft needs it but
  one option of § 4. Every vertex of a closed polyline has its stored
  tangent, as every vertex has. Where all of its vertices are in one image,
  what is enclosed is to the right of one drawn clockwise as the photograph
  is displayed and to the left of one drawn the other way. That statement
  has a meaning only within one image: a closed polyline with vertices in
  several images, such as one that goes around an object, is a loop in no
  photograph, it is clockwise in none, and its flags state a side at each
  vertex only.

### What a new section costs

*Built in step 1*, at version 21 in place
([formats/sfmr-file-format.md § "Version 20 → Version 21"](../formats/sfmr-file-format.md#version-20--version-21)).

- **The hash.** A section hash of its own, `annotations_xxh128`, over the
  entries of every kind present in lexicographic path order, present if and
  only if a kind is, as `measurements_xxh128` is. It is folded into
  `content_xxh128`, after the measurements' hash: the annotations say what
  the file's author stated about the scene, as the measurements do. A
  consequence, which the measurements already have: drawing an edge changes
  `content_xxh128`, and with it the hash prefix of every Point ID of the
  file. The alternative, a section verified and kept out of `content_xxh128`
  as `derived/` is, does not fit, since an annotation is not derived from
  anything else in the file.
- **The format version.** A new optional section and a change to what
  `content_xxh128` covers each change the version
  ([format-versions.md](../formats/format-versions.md#when-a-formats-version-changes)).
  The change takes version 22, or joins version 21 in place if no release
  has written version 21 by then and no file under `test-data/` holds an
  annotation, which is the rule that spec gives for a version no release
  wrote. The vertices' images, tangents and side flags are entries of the
  section from its first version, so they take no version of their own and
  no file holds an edge without them. A reader of the older version, given a
  file with annotations, refuses it as newer, which is what stops it from
  dropping them on a re-save. A file of an older version has no annotations
  and reads as before; a file of the new version without the section is
  valid, and its hash and metadata carry no annotation key.
- **The parts of a version change**
  ([format-versions.md § "What a version change consists of"](../formats/format-versions.md#what-a-version-change-consists-of)):
  the constant, the writer, the reader, the verifier, the tests of each
  older version and the format spec's section, version subsection and
  history line. `sfm ws upgrade` rewrites a `.sfmr` by loading and saving,
  so it follows from the reader and the writer.
- **`MeasurementKind` and the editable measurement do not change.**
  `MeasurementKind` keeps its one variant, and every reader of the
  measurements (`resolve_distance_measurements`, the scale to median
  measurement, `merge_measurements`, Annotation View, the measurement
  tools) reads what it reads today. The cost is on the other side: the
  annotations need what the measurements have, a kind enum, an editable
  item, a place in `ImageSet` and in `EditedReconstruction`'s overlay beside
  the measurements of the value's own
  ([core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md#annotations-of-the-values-own)),
  a row map in the viewer's history, and a Scene tree group. Under
  `measurements/` they would have shared those, at the cost of every one of
  those readers meeting a kind with no quantity.
- **Every writer that builds a reconstruction** has to carry the section
  (§ 7).

## 2. An edge is its polyline and side flags, with no type

**Decided: the first version stores no type.** An earlier version of this
draft gave each edge a type, stored as a code per edge. The maintainer:
"Let's remove the
' ├── types.{N}.uint8.zst              # code per edge, indexing edge_type_names'
for now, noting it as a possible future addition. For now let's keep it
simpler and mark an edge with its polyline, without further specificity".

**Decided: each vertex carries two side flags**
("[The side flags](#the-side-flags)" below), which the maintainer first
raised as a possibility and then adopted for the first version, **and the
edge's tangent at the vertex**, which says which side is the left and which
the right.

So a stored edge is its vertices, each an image, a pixel, a tangent and two
flags, and its label (§ 1). It says that a person saw the edge pass through
each vertex's pixel in that vertex's photograph, and at each vertex whether
there is a surface to the left of the edge and whether there is one to the
right. It stores no name for the kind of edge. The label is free text and
can say more, but no reader may rely on it.

This draft still uses two words for the two cases a person draws an edge at.
They are words for the scene, and the file records neither:

- **A crease.** The photograph shows both of the surfaces that meet at the
  edge, and they are connected along it: a wall meeting the floor, a fold.
- **A cliff.** One surface ends at the edge, and what the photograph shows
  beside it is a different surface, behind it: a table's rim against the
  floor, a chair leg against a carpet.

**A vertex is a statement about its own photograph.** It says that the edge
is seen at that pixel of that image, running along its tangent there, and
its flags state sides in that image (§ 3). A crease is a line on the object:
every photograph that sees it shows the same line of the surface, so
vertices placed on it in different photographs are places on one curve of
the scene. A cliff is where a surface stops being seen from one camera.
Where the surface ends at a sharp rim, that is again one line on the object.
On a rounded object it is not: the outline seen from each photograph is a
different curve on the object, the places where that camera's rays graze the
surface. Vertices placed on such an outline in two photographs are then
places on two curves, and a polyline through them follows neither. The file
does not say which of these an edge is, and nothing in the format refuses
such an edge. An outline of a rounded object is true in one photograph only,
so marking one means placing all of that edge's vertices in that photograph,
which an image per vertex allows. The maintainer has said since that such an outline
is a good segmentation boundary and not an actual edge, so it is no use of this kind,
and a kind of its own may hold it
(§ "[Two further kinds of annotation](#two-further-kinds-of-annotation)"). Whether the viewer says anything to a
person who continues an edge into another photograph is part of the editing
(§ 6). For the same reason nothing may carry a vertex into another view
through the reconstruction's geometry and treat the result as a mark a
person made. A step that wants a vertex in another photograph needs one
placed there.

### The side flags

**Decided: the flags are stored in the first version, on each vertex, with
left and right as follows.** The maintainer raised them first as a
possibility: "Another possibility is to have flags for each edge vertex,
whether there is a surface to the right and/or to the left. That would help
resolve the endpoint values: if there is only a surface to the left or right,
only look for patches on that side of the edge. If there are both, we ideally
find patches on both sides, that share a point at the edge." And then
adopted them: "Let's add these flags now, I think they will be useful for
what we're doing. In an image, we use the increasing vertex indexes in the
edge as the direction it follows. Then to the right means a driver's right
side, if they're driving along the edge on the image".

So three things are decided:

- every vertex of an edge has two flags, *a surface to the left* and *a
  surface to the right*, stored with the edge;
- in an image, the direction of an edge is the direction of increasing
  vertex index, from the edge's first vertex toward its last, so the order
  of an edge's vertices carries meaning;
- right is the right-hand side of a driver who drives along the edge on the
  image in that direction, and left is the other side.

**Decided: the direction at a vertex within the polyline.** Two segments
meet there, and each has its own left and right. The maintainer: "At a
vertex within the polyline, we'd take an approximation of the tangent,
probably the bisector." So the direction at such a vertex is an
approximation of the edge's tangent there, and the bisector is the likely
one; which approximation is not final.

**Decided, tentatively: a vertex where the polyline doubles back is
detected and the edge is not refused for it.** The maintainer: "A
doubling-back vertex would be a problem. Probably something to detect, but
probably not fail on yet until we understand the possibility better?"

**Decided since: each vertex stores the edge's tangent.** The sentences
above were said while the draft had one image for a whole edge, and the
draft computed the direction at a vertex from the stored pixels of its
neighbours. With an image per vertex (§ 3) a neighbour's pixel may be in
another photograph, where it gives no direction in the vertex's own image.
The draft put three options to the maintainer: (a) the direction is taken in
the vertex's own image from its neighbours as they appear there, a neighbour
in another image by projecting its 3D position into this one; (b) the
direction is taken only from neighbours in the same image; (c) a direction
is stored with each vertex. The maintainer: "Let's do (c), store the edge
tangent as a unit vector, in the direction the polyline is parametrized.
This makes it simple and unambiguous to process, and we can make the UX be
so you enter it, or SfM Explorer figures it out for the user by projecting
the neighbors or similar".

So, as that sentence says:

- each vertex stores the edge's tangent at that vertex, as a unit vector;
- the vector points in the direction the polyline is parametrised;
- a person enters it, or SfM Explorer works it out for them, by projecting
  the neighbours or in a similar way.

The rest of this subsection is this draft's working-out of the maintainer's
sentences. It is proposed, not decided.

**How the stored tangent is read**, the draft's reading. The vector is in
the pixel axes of the vertex's own image, since that is where a person sees
the edge at the vertex and where the flags' candidates are (§ 8). The
direction the polyline is parametrised is the direction of increasing vertex
index, which the earlier sentence names. Left and right at a vertex are a
driver's left and right when driving along the stored tangent on the
vertex's image.

**How the earlier statements sit with this one.** This is the draft's
reading, not the maintainer's; each earlier sentence stays as quoted.

- *Increasing vertex index is the direction the edge follows.* It stands. It
  is the parametrisation the stored tangent has to point along, so the order
  of an edge's vertices still carries meaning, and a tangent that points
  against it is the subject of the postponed check below.
- *Right is a driver's right.* It stands, with the driver driving along the
  stored tangent at the vertex.
- *At a vertex within the polyline, an approximation of the tangent,
  probably the bisector.* This was how a reader would have computed the
  direction. The direction is now stored, so the bisector is no part of how
  a file is read. It becomes one of the ways the viewer works out a tangent
  to offer the person (§ 6), with the projection of the neighbours, which
  the new sentence names.
- *A doubling-back vertex is detected and not refused.* Under a computed
  direction such a vertex had no stable direction, and the draft proposed
  that its flags were then not used. A stored tangent is defined there as
  anywhere, so doubling back is no longer a condition of reading the flags.
  It is still a place where the viewer has no stable tangent to offer and
  where no tangent agrees well with both segments, so the detection belongs
  to the postponed check below.
- *A neighbour in another image*, which had no answer under a computed
  direction, is likewise no condition of reading the flags.

**Right, stated in pixel coordinates.** A vertex's pixel is in the format's
pixel space: the origin at the image's top-left, `x` increasing to the
right, `y` increasing downward, and the pixel in column `x` and row `y` with
its centre at `(x + 0.5, y + 0.5)`
([formats/sfmr-file-format.md § "Pixel space"](../formats/sfmr-file-format.md#pixel-space)),
which is the convention of `tracks/keypoints_xy` and of a measurement
endpoint. Let the stored tangent at a vertex be `(tx, ty)` in those
coordinates. Then:

- the right-hand side is the direction `(-ty, tx)`, and the left-hand side
  is `(ty, -tx)`;
- a pixel `p` is to the right of the edge at a vertex `v` where
  `tx · (p.y − v.y) − ty · (p.x − v.x) > 0`, to the left where it is
  negative, and on the line through `v` along the tangent where it is `0`.

For a tangent toward `+x`, `(tx, ty) = (1, 0)`, the right is `(0, 1)`,
toward `+y`, which is down in the photograph as displayed: a driver heading
to the right of the picture has the bottom of the picture on their right.
For a tangent toward `+y`, down the picture, the right is `(-1, 0)`, the
left of the picture. Because `y` increases downward, this is the opposite
sign from the right-hand side in a graph whose `y` axis points up, where the
right of `(tx, ty)` is `(ty, -tx)`. The statement is for the photograph
displayed as stored, `x` to the right and `y` down; a view that shows it
mirrored would show the sides exchanged, and the stored tangent and flags
mean the direction and the sides in pixel coordinates.

So reading a vertex's sides takes the vertex's own row and nothing else: its
pixel, its tangent and its flags. It takes no neighbour, no pose and no 3D
position, and it does not change when the reconstruction is solved again.
The first and the last vertex, a vertex whose neighbour is at the same
pixel, and an edge of one vertex are read as any vertex is.

**Decided: the tangent is required.** The maintainer: "Let's require the
tangent. If a user is entering a vertex of the edge, they need to be able to
see the edge's direction for it to make sense." So every vertex has a
tangent, and the file has no value that means a tangent was not stated.
Proposed from it: the reader and the verifier refuse a tangent that is zero,
not finite or not of unit length within the tolerance (§ 1), and the editing
step that adds a vertex takes a tangent, entered by the person or worked out
by the viewer and shown, so that the person sees the direction before the
vertex is accepted (§ 6).

**Decided, tentatively: a vertex with both flags clear is not allowed.** The
draft asked "Whether both flags clear is allowed, and what it means." The
maintainer, under "likely": "Disallow both flags being clear"
(§ "[Four answers to open points](#four-answers-to-open-points)"). So every
vertex has at least one of its two flags set, and the file has no value that
means the sides were not stated, as it has none for a tangent that was not
stated. What the earlier version of this draft read into a vertex with both
flags clear, "not stated", is gone with it. What follows from the answer is
this draft's proposal, each part where its subject is:

- the reader and the verifier refuse a row of the flags' entry with both
  columns `0`, with a stated error (§ 1);
- in memory, a caller's vertex with neither flag set is an error and never a
  panic
  ([STANDARDS.md § "Caller input never panics"](../STANDARDS.md#caller-input-never-panics)),
  and the editing step that sets a vertex's flags refuses to clear the last
  one that is set, with a reason (§ 6);
- a new vertex has its flags before it is accepted, as it has its tangent.
  What the first vertex of a new edge has is open, and what a later vertex
  takes from the one before it is as the draft had it (§ 6);
- the reading of a vertex's position has no case without a restriction by
  side (§ 8).

The statements on reversing an edge, below, and on a command that mirrors
an image (§ 7) hold as they were: each exchanges a vertex's two flags, and
the exchange of a pair that has a flag set is a pair that has a flag set.

**Decided: a consistency check is wanted, and postponed.** The file stores
the order of the vertices and each tangent separately, so it can hold a
tangent that points against the parametrisation. The draft asked whether
anything checks that. The maintainer: "We will want some kind of consistency
check, but let's postpone it until we have real examples of data to work
with." So the first version has no such check: the reader, the verifier and
the commit of an edited edge accept a tangent that points against the order
of the vertices, and a vertex where the polyline doubles back, and read the
flags by the stored tangent all the same. The check is listed under
"[Not in this draft](#not-in-this-draft)" with what the draft had worked out
for it.

**Reversing an edge's vertex order** has to negate every vertex's tangent,
so that each still points the way the vertex index increases. Negating a
tangent exchanges its left and its right: the right of `(tx, ty)` is
`(-ty, tx)`, and the right of `(-tx, -ty)` is `(ty, -tx)`, the left of the
first. So an editor that reverses an edge also exchanges each vertex's two
flags, and every flag then states the same side of the edge in the
photograph as before. Whether a step that reverses is offered at all is open
(§ 6).

**Not chosen: a direction computed from the neighbours.** The two other
options put to the maintainer computed the direction at a vertex and stored
none. Under (a), a neighbour in another image stood in the vertex's image as
the pixel its 3D position projects to. Left and right at such a vertex then
depended on the reconstruction's poses, cameras and points, could change
when it was solved again, and were undefined while the neighbour had no
position, was behind the camera or projected to the vertex's own pixel; and
at a vertex with one neighbour in its image and one in another the bisector
was of one direction between stored pixels and one toward a projection.
Under (b), the direction came only from neighbours in the same image, so an
edge was a chain of runs, each run in one image, and a vertex with no
neighbour in its image had no direction. Under both, the first and the last
vertex used their one segment, a vertex within the polyline used the
bisector, taken as the sum of the unit directions of the arriving and the
leaving segment, normalised, a segment of no length had to be passed over,
and a vertex that doubled back had flags that were not used. These
computations are kept in § 6 as ways the viewer works out a tangent to
offer.

**What the flags are for** is the maintainer's first sentence above: they
restrict where the rule of § 8 looks for a vertex's position. § 8 says how.

**Open questions on the tangent and the flags**, none decided here:

- **The tangent's entry**: `float32` or a smaller type, and the tolerance
  on its length (§ 1). Its name is decided.
- **Per vertex or per segment.** The maintainer said flags per vertex. A
  side is defined along a segment, and a flag on a vertex takes its
  direction from the tangent stored there. Whether flags per segment would
  serve better is noted as a question only.
- **No surface on either side.** Both flags clear is not allowed (above),
  so the first version cannot state that an edge has no surface on either
  side of it at a vertex, such as a wire seen against the sky. Whether
  anything should is open; nothing in this draft needs it.
- **Whether a flag counts a far surface.** At the end of a near surface the
  photograph shows another surface past the edge, behind it. Whether the
  flag on that side is set because a surface is seen there, or clear
  because no surface meets the edge there, is open. The reading of step 8 does not
  try to tell the two apart. The use the maintainer
  names, looking for patches on a flagged side that give the vertex's
  position, fits the second reading, and
  "[The type of an edge](#a-possible-future-addition-the-type-of-an-edge)"
  below takes it.
- **Both flags set, and the two sides disagree.** Chosen in step 8, the
  maintainer's to change: both sides' positions and the distance between them, with
  the endpoint rule's own order picking the vertex's one position of the two
  (§ "[What step 8 took](#what-step-8-took)").

### A possible future addition: the type of an edge

Nothing in this subsection is part of the first version. It keeps what a
later reader needs if a type is added. The type is the only addition kept
here.

**Why a type may come.** The maintainer, before the decision above: "We'll
want to distinguish between an edge where we see both surfaces that connect,
and an edge that's a cliff, where behind it is a different surface". The two
cases are the crease and the cliff above.

**Where it would be stored.** As the first proposal had it: an entry
`annotations/edge/types.{N}.uint8.zst`, a code per edge into a legend
`edge_type_names` in the kind's metadata, written canonically and read
through the file's legend, as the measurements' `unit_names` is.

**The candidate names** are `"crease"` and `"depth_edge"`, with canonical
codes `0` and `1`. Neither word is a glossary entry. Both are words the
standing specs and the code use for these two cases: Fill Surface Gaps
refuses a pair of patches as `crease` or as `depth_edge`
([core/bench/fill-surface-gaps.md § "Sites"](../core/bench/fill-surface-gaps.md#sites)),
and *crease* is the word of the masked-plane normal and the flood-fill
draft. *Cliff*, the maintainer's word, appears in the tree only for a jump
in a sorted list of descriptor distances
([core/features/track-cluster-matching.md](../core/features/track-cluster-matching.md)).
`"cliff"` is shorter and is the maintainer's word; `"depth_edge"` reads the
same in the file as in the Fill Surface Gaps report.

**How it relates to the side flags**, now that they are stored. This is
the draft's reading, not the maintainer's. Both flags set at a vertex is
the crease's case: the photograph shows both of the connected surfaces.
One flag set is the cliff's case, the surface ending at the edge, and it
also says which side that surface is on, which a type alone does not. The
reading takes a flag to count a surface that meets the edge and not the
far surface the photograph shows past it, which is open ("The side flags"
above). Flags can change along one edge, and a type is one value for the
whole edge. A type would then add a name for the whole edge and whatever
the flags cannot say: a sharp rim against a rounded outline, the end of a
surface with nothing behind it, a mark that is only texture. Whether a
stored type has to agree with the flags, and what a reader does where they
do not, would be open then.

**What adding it later costs.** It adds one entry and one metadata key and
changes no entry the first version writes, so the polylines of an older
file read as they are. It still changes the format version: a new entry
does, and so does each later legend name
([format-versions.md § "When a format's version changes"](../formats/format-versions.md#when-a-formats-version-changes)).
A file written before the addition holds edges with no type, so the
addition has to say what such an edge is: the entry optional, or a legend
name for an edge whose type is not stated. The editable item would gain the
type and a step that sets it, and Image Detail could tell the types apart
by colour or line style (§ 6).

**Questions that come with a type**, none of which the first version has
to answer:

- **Which side of a cliff is the near surface.** The two sides are not
  alike: one is the near surface, which ends, and the other is the far one,
  which goes on behind it. A type does not say which side is which. The
  side flags do, by the reading above: the one flagged side is the near
  surface's. A reader that compares the cells on the two sides of a cliff
  needs it.
- **A sharp rim or a rounded outline.** Whether a further type, or a flag,
  says which a cliff is.
- **The end of a surface with nothing behind it**: the top of a wall against
  the sky, the edge of what was photographed. No second surface is there to
  be reconstructed. Whether it is a type of its own or a cliff whose far
  side is unknown.
- **Only texture.** A mark that says "this looks like an edge and is not
  one": the border of a rug on a floor, a painted line, a shadow's edge.
  [flood-fill-surface.md](flood-fill-surface.md#a-roll-against-a-crease)
  gives the rug's border as a change of texture on one plane. It states the
  absence of a geometric edge, so it is also part of the answer to § 4.
  Whether it belongs among an edge's types, or is a different kind of
  annotation because it marks no edge.
- **Whether a type chooses among the candidates of a vertex's position.**
  The side flags already restrict a vertex's candidates to the flagged
  sides (§ 8). A type would change no position and add no candidate.
  Whether it should do anything more to the reading than the flags do
  would be open then.

### Two further kinds of annotation

A direction given by the maintainer, with nothing built or designed. On 2026-12-31,
of pictures that showed an edge drawn along the outline of the seoul bull's back: "the
bull ones are good segmentation boundaries, but not actual edges. We'll probably also want
to add segmentation boundaries as another annotation later, where the whole boundary is
in one image. Then we might also want to add segmentation region labels as another
annotation, where we label a surface by sampling points on it at a specified density
(i.e. every 1 or 2 cm)."

Both would be further kinds under `annotations/`, beside the distance and the edge.

- **Segmentation boundary**: a boundary that lies whole in one image. Open: whether it is
  closed, and how it is told from an edge, whose vertices each have an image of their own
  and which marks a line fixed on the object.
- **Segmentation region label**: a surface labelled by points sampled on it at a stated
  density, "every 1 or 2 cm". Open: whether the points are stored as an image and a pixel,
  as a vertex is, or as places in 3D; that a density in centimetres needs a
  reconstruction with a physical scale; and what the label is.

## 3. Each vertex has its own image

**Decided: each vertex of an edge has its own image, and one edge's vertices
may be in different images.** This draft first proposed that a whole edge is
drawn in one image, stored as one image index per edge, "the image each edge
is drawn in". The maintainer: "This implies an edge is completely in one
image? I was imagining the edge is a 3D shape that might curve around an
object, and be impossible to fully capture from a single image. So, each
vertex would get its own image index (each vertex is an "endpoint" like for
measurements, even though it isn't necessarily at the end of anything)".

So an edge is a shape in the scene, marked through the photographs. Each
vertex is an endpoint in the measurement's sense, an image and a pixel in
it, and a distance measurement's two endpoints may already be in two images.
The vertices of one edge may be in as many images as it has vertices, or all
in one.

What follows from it is this draft's, and each part is in the section named:

- **Storing.** One image index per vertex, in a column parallel to the
  pixels, the tangents and the side flags (§ 1).
- **A segment.** A segment between two vertices in the same image is a line
  in that photograph. A segment between vertices in different images is a
  line in neither. It joins two places of the scene, and it is drawn only in
  the 3D view, where both vertices have a position (§ 6, § 8).
- **Left and right.** The side flags are stated at a vertex in its own
  image, by the tangent stored with the vertex, so they need no neighbour
  and no other image (§ 2).
- **Reading an edge against one image.** A reader that wants an edge as a
  curve in one photograph takes the edge's vertices in that image; each
  largest sequence of consecutive vertices in one image is a curve there
  (§ 5).
- **An outline of a rounded object** is true in one photograph only, and is not an
  edge but a segmentation boundary (§ 2).
- **An image that is dropped** holds some of an edge's vertices and not
  others, which the measurements' rule does not cover as it stands. Each of
  those vertices is switched to another image that shows the same place,
  and dropped if there is none (decided, tentatively, § 7; whether the
  vertex is dropped by itself or with its whole edge is open there).

**Not chosen: one image per edge.** The alternative was the draft's first
proposal: every vertex of an edge in one image, a vertex in another image
refused. Its reasons were that each use named under "What sfmtool wants it
for" reads an edge as a curve in one photograph, that a segment can be drawn
as a line only in one photograph, and that an outline of a rounded object
has no meaning across photographs. Its cost was that a crease seen whole in
no photograph became several edges, one per photograph, with nothing that
said they were the same edge.

**Lifting a vertex to a 3D position is ambiguous at a cliff.** The endpoint
rule resolves a pixel through the squares of the observations that hold it,
and where squares of two surfaces hold it, it ranks only the front layer
([core/reconstruction/measurement-endpoint.md § "Occlusion at an edge"](../core/reconstruction/measurement-endpoint.md#occlusion-at-an-edge)).
A vertex of a cliff lies on the boundary between the near surface and the
far one, so a small move of the pixel changes which surface answers, and the
squares of both reach across the line. The rule as it stands would give the
near surface where a near square holds the pixel and the far one otherwise,
vertex by vertex. A crease does not have this problem in depth, since both
surfaces are at the same place there, though the two squares differ in
normal. The file therefore stores no 3D position. A vertex's 3D position is a
reading taken against the reconstruction as it stands, by the endpoint
rule, which § 8 proposes to make more liberal. A vertex's side flags say
which of the candidates that rule returns the vertex takes: those on a
flagged side of the edge
(§ "[A vertex's 3D position](#8-a-vertexs-3d-position)").

## 4. Saying where there is no edge

A photograph with no polyline is not a statement that it has no edge: the
person may not have looked at it. A check of a step against the edges can
count the drawn edges the step respected. To count the edges a step found
where there is none, it needs to know which parts of which photographs a
person looked over.

| Option | What is stored | What a reader may conclude |
|---|---|---|
| **A reviewed area** | a closed outline in one image, as a further kind of annotation, inside which every edge has been drawn | inside the outline, a place with no edge has none; outside it, nothing |
| **A flag per image** | one boolean per image: every edge in this photograph has been drawn | the same, for the whole photograph. Marking a whole photograph is much more work than marking the part around one surface, so the flag would rarely be set truthfully |
| **Only-texture marks** | a polyline of a type that says so, which needs the type the first version leaves out (§ 2) | along that polyline there is no geometric edge. Says nothing about the rest of the photograph |
| **Nothing, in the first version** | the edges only | where an edge is drawn, there is one. A reader can check that a step stops at, or does not round, the drawn edges; it cannot count wrong detections |

**Recommended: nothing in the first version**, with the reviewed area as the
form to add when a check needs to count wrong detections. A reviewed area is
a second kind under the same section and needs no change to the edge kind,
so leaving it out costs nothing later, and what it has to promise (every
edge, down to what size) is better decided against a real check. The
only-texture mark waits on a type, which § 2 leaves as a possible future
addition.

## 5. What reads the edges

*Steps 1 and 2 built the first, second and fourth points of this list*: the
Python surface is in
[core/reconstruction/stored-annotations.md § "Python bindings"](../core/reconstruction/stored-annotations.md#python-bindings),
and the line of `sfm inspect` in
[cli/reconstruction/inspect-command.md § "Default Summary"](../cli/reconstruction/inspect-command.md#default-summary).
What `sfm inspect` leaves open below stays open.

**In the first version**, by the measurements' example:

- **The format crate and `sfmtool.fileio`**: read, write and verify the
  section, as `measurements` is a key of the dict `read_sfmr` returns and
  `write_sfmr` takes ([python-bindings.md](../python-bindings.md)). The edge
  kind's arrays there are under the entries' names: `vertex_counts`, `(N,)`
  `uint32`; `image_indexes`, `(V,)` `uint32`; `vertices_xy`, `(V, 2)`
  `float32`; `vertex_tangents_xy`, `(V, 2)` `float32`;
  `vertex_sides_left_right`, `(V, 2)` `uint8`; and `labels`.
  `EdgeAnnotationsData` holds the same columns, the vertices' images beside
  their pixels as `DistanceMeasurementsData` holds `image_indexes` beside
  `endpoints_xy`.
- **The Python API**: the section on `SfmrReconstruction`, a count per kind
  beside `distance_measurement_count`, and `clone_with_changes` taking a
  replacement, as it takes `measurements=`.
- **SfM Explorer**: lists them, draws them in Image Detail and in the 3D
  view, with an option that shows or hides them and a second that shows or
  hides the vertices' tangents and flagged sides, and edits them (§ 6).
- **`sfm inspect`**: a count per kind. It prints nothing about measurements
  today, so this would be the first such line; whether the measurements get
  theirs in the same change is open. Proposed: the line gives the edges,
  their vertices and the number of images the vertices are in, and prints no
  tangent and no flag. It prints no warning about a tangent, since the check
  that would find one is postponed (§ 2). Whether it also counts the
  vertices by their flags (left only, right only, both) is open.

**Comparing an edge with a masked-plane fit's cells** is the use the storage
should allow. Asked for with
`MaskedPlaneNormalOptions::report_cell_positions`, a fit's `cell_positions`
say where each view of the fit shows each cell of the read square in its
photograph, one row per view, and `cell_position_images` names the image
each row is of
([core/bench/masked-plane-normal.md § "The cells' positions in the photographs"](../core/bench/masked-plane-normal.md#the-cells-positions-in-the-photographs)).
A row is a map from the cells' grid to a photograph. So a vertex in an image
the fit has a row of can be put on the cells' grid: the vertex is a pixel of
that row's photograph, and the grid place that shows it is the place
`MaskedPlaneCellPositions::at_pixel` finds on the way to its answer. No
public call returns that grid place today; `at_pixel` returns the other
views' pixels for it. Each vertex goes through the row of its own image, so
the vertices of one edge that are in several of the fit's views land on the
one grid. On the grid, the edge's vertices are places among the cells, and a
reader can set them beside the cells' classes, heights and mask, which the
fit's `state` holds. Consecutive vertices in one image are a curve in that
row's photograph. Between two vertices of different images the grid holds
the two places and no drawn line.

This is what stored pixels make possible, with no pose and no 3D position: a
vertex and the row of its image are in the same photograph. A vertex in an
image the fit has no row of cannot be placed this way. The draft designs no
such comparison, no detector and no score, and it states no measurement of
how well the cells show an edge: the repository holds none.

## 6. Editing

An edge would be edited as a measurement is: taken out of the reconstruction
onto the bench as an item, changed by steps, and written back by a commit
([core/bench/editable-measurement.md](../core/bench/editable-measurement.md)).

**Decided: the tangent is entered in the image viewer, edges are shown in
the 3D viewer, and an option shows or hides them.** The draft suggested that
the person enters a vertex's tangent in Image Detail by dragging a short
handle at the vertex. The maintainer: "The entry sounds right, in the image
viewer. We'll also want to show the edge in the 3D viewer, and have an
option to show edges or not, similar to how we show or hide measurements".
With the sentence that chose a stored tangent, "we can make the UX be so you
enter it, or SfM Explorer figures it out for the user by projecting the
neighbors or similar" (§ 2), and the sentence on showing the tangents and
the flagged sides, quoted under "The tangents and the flagged sides in the
3D view" below, that is what is decided
of the viewer's part. The rest of this section is the draft's proposal.

*The core part below was built in step 3*, as
[core/bench/editable-annotation.md](../core/bench/editable-annotation.md)
describes it; that spec is the text to read for what the code does, and the
step's entry under § "[The steps](#the-steps)" lists what it took for each
open point. What follows is kept for the reasons and for the choices still
open to change.

**In core**, an editable annotation beside the editable track and the
editable measurement, holding only what the file stores: an origin (a kind
and a row at a version), the label, and for an edge its vertices, each
vertex an image and a pixel, which are the two fields of
`MeasurementEndpoint`, its tangent, and its two side flags as two booleans.
The steps, each from one item to the next with nothing else changed, as the
measurement's are:

- start an edge from one pixel of an image, a tangent there and the
  vertex's two side flags, as `start_measurement` starts a distance from
  endpoint A;
- add a vertex at the end, or between two vertices, at a pixel of any image
  of the reconstruction, with its tangent. It takes the flags of the vertex
  before it ("What a new vertex's flags are" below) unless the caller gives
  them;
- set a vertex's image and pixel, as `set_measurement_endpoint` sets an
  endpoint's, which leaves its flags as they are. A move within the vertex's
  image leaves its tangent as it is. A move to another image takes a tangent
  with it, since the one held is a direction in the other image's axes;
- set a vertex's tangent;
- set a vertex's side flags, and set the side flags of every vertex of the
  edge at once. Both take the two flags together and refuse a pair with
  neither set, with a reason, so no step leaves a vertex with both flags
  clear (§ 2);
- reverse the edge: the vertices in the opposite order, each with its
  tangent negated and its two flags exchanged, so that every tangent points
  the way the vertex index increases and every flag still states the same
  side of the edge in the photograph (§ 2). Whether this step is offered is
  open;
- remove a vertex, which leaves the other vertices' tangents and flags as
  they are;
- set the label;
- commit: replace the origin's row or append, writing nothing where the row
  already holds the item, with the preconditions as a function of their own
  so that a button and the step cannot disagree;
- delete a stored edge directly, as `delete_measurement` does, returning the
  row map.

Each vertex is checked as an endpoint is: an image of the reconstruction and
a pixel inside it as the `float32` the file will hold. A vertex may be in
any image of the reconstruction, whichever images the edge's other vertices
are in. A step that takes a tangent takes any finite direction that is not
zero and holds it normalised, as the `float32` unit vector the file will
hold; a direction that is zero or not finite is refused with a reason
([STANDARDS.md § "Caller input never panics"](../STANDARDS.md#caller-input-never-panics)).
Because the tangent is required (§ 2), no step makes a vertex without one,
and because a vertex with both flags clear is not allowed (§ 2), no step
makes a vertex with neither flag set: the steps that start an edge and add a
vertex refuse such a pair as the step that sets the flags does. The commit's
preconditions check both again.
No step compares a tangent with the neighbouring vertices (§ 2).

**Working out a tangent**, proposed. The maintainer's sentence names
"projecting the neighbors or similar". The draft's proposal is a function
that offers a tangent for a vertex of an item, which the viewer shows and
the person accepts or changes. Its result is an offer and no part of how a
file is read. In this order:

- *From neighbours in the vertex's own image*, by their stored pixels. A
  vertex with one such neighbour takes the direction of that segment, toward
  the next vertex or from the one before. A vertex with both takes the
  bisector, the maintainer's earlier "approximation of the tangent, probably
  the bisector": with `a` the unit direction from the vertex before to this
  one and `b` the unit direction from this one to the next,
  `(a + b) / |a + b|`, which halves the turn at the vertex. It is the
  tangent of the circle through the three vertices only where the two
  segments have the same length; in general that tangent is
  `l_b · a + l_a · b` normalised, with `l_a` and `l_b` the lengths of the
  arriving and the leaving segment. Which of the two is offered is open. A
  neighbour at the vertex's own pixel gives no direction and is passed over.
- *From a neighbour in another image*, by the pixel its 3D position projects
  to in the vertex's image, through that image's pose and camera, the
  position being the neighbour's reading by the rule of § 8 with no
  restriction by its flags. It gives nothing while the neighbour has no
  position, while the vertex's image has no pose, where the position is
  behind the camera or outside the camera model's domain, and where it
  projects to the vertex's own pixel. This offer depends on the
  reconstruction as it stands; once accepted, the stored tangent does not.
- *Where the polyline doubles back*, `a + b` is zero or close to it and the
  bisector turns by a large angle for a small move of a vertex. The function
  then offers no bisector and says why.
- *Where nothing gives a direction*, as at the first vertex of a new edge,
  the function offers none and the person enters the tangent.

Open: whether a tangent that was worked out and not changed by the person is
worked out again when a neighbouring vertex is added, moved or removed while
the item is on the bench. The last vertex's offer comes from one segment,
and after the next vertex is placed the bisector would be offered instead. As built
in step 5, a vertex placed by a click keeps the tangent it was given, so at a
corner it points along the segment before the corner, where the bisector of
both segments would be better.
Following the neighbours needs the item or the viewer to hold which tangents
the person entered, which the file does not store.

**What a new vertex's flags are**, proposed. An earlier version of this
draft started an edge's first vertex with both flags clear, read as "not
stated". A vertex with both flags clear is not allowed (decided,
tentatively, § 2), so a first vertex needs flags before it is accepted, as
it needs a tangent. In core the step that starts an edge takes the two flags
as an argument, with no default, and so does the wire tool that makes that
step: a caller states them. What the viewer gives the step for a first
vertex was open, and is decided since: both flags set (step 5, "Decided: the
gestures"), and built. The options were:

- *Both set.* The two toggles of "Setting the side flags" below start
  ticked, and the first vertex takes what they show, drawn before the press
  with its two ticks as the offered tangent is drawn. Of the three values a
  vertex may hold this is the one that leaves out neither side's candidates
  when its position is read (§ 8). Its cost is that a person who does not
  look at the toggles stores "a surface on both sides" at a vertex where a
  surface ends, an answer nobody gave.
- *Given with the tangent, in the same gesture.* The drag that sets the
  first vertex's tangent also states its sides, for example by a modifier
  key held during it. No vertex then has a side the person did not state.
  The gesture has to be found among those the interaction rules allow.
- *No starting value.* The toggles start with neither ticked, and the first
  vertex is refused, with the reason, until at least one is ticked, as it
  is refused until a drag has given its tangent.

Proposed: both set, with the ticks of the vertex about to be placed drawn
before the press. A vertex added after the first, at the end or between two
vertices, takes the flags of the vertex before it in the edge's order,
which is unchanged by the answer. So a person sets the sides once and they
carry along the edge as it is drawn, and sets them again at the vertex
where they change.

Open: whether the flags carry to a vertex placed in another image than the
vertex before it, and whether a step that moves a vertex to another image
keeps its flags. Left and right are sides in a vertex's own image (§ 2), and
the same side of an edge in the scene can be the left in one photograph and
the right in another, for example where two photographs see a thin sheet's
rim from opposite sides. Proposed: the flags carry and are kept, as within
one image, and the ticks drawn in the new photograph show the person what
was carried (below).

Open: whether the measurement's and the annotation's items share code (the
origin, the label rule, the vertex check, the commit's replace-or-append)
through a common part, or the annotation copies the shape; and what an
edge's default label is, given that a measurement's is `measurement N`.

**In the viewer**, at the level of a draft:

- **The Scene tree** lists a reconstruction's stored annotations and its
  annotation items on the bench, as it lists measurements and measurement
  items.
- **Image Detail** is where an edge is drawn and edited, since it is the
  panel that shows a photograph and already draws measurement marks as
  handles there. On the focused item the vertices in the image shown are
  handles: a drag sets a vertex's pixel, and a gesture adds a vertex at the
  pointer and removes one. The gestures are decided (step 5 of the step plan,
  "Decided: the gestures") and built.
- **Entering the tangent** (decided: in Image Detail, by a short handle at
  the vertex). Proposed: on the focused item each vertex in the image shown
  has a short line from its mark along its tangent, ending in an arrowhead,
  and the end of that line is a handle. Dragging it turns the tangent toward
  the pointer; the handle's length on the screen is fixed and carries no
  value. Proposed for a new vertex: a press places the pixel, and while the
  button is held a drag away from it sets the tangent, toward the pointer,
  with the handle drawn as it will be stored; a click with no drag takes the
  tangent the viewer worked out, drawn before the press as the handle of the
  vertex about to be placed. Where the viewer has none to offer, as at the
  first vertex of an edge, the vertex is accepted only once a drag has given
  a direction. So the person sees the direction before the vertex is
  accepted, which is the reason the maintainer gives for requiring the
  tangent (§ 2). Both are decided and built (step 5).
- **What Image Detail draws of an edge**, proposed, and built (step 5; the
  sign below with the second part of the entering half). It follows what the
  panel draws of a measurement, "a mark at that endpoint's pixel, and a line
  between the two where both are in that image"
  ([gui/annotation-view.md § "Drawing measurements"](../gui/annotation-view.md#drawing-measurements)):
  a mark at each vertex that is in the image shown, with its tangent and its
  flagged sides (below), and a line between two consecutive vertices where
  both are in it. An edge with no vertex in the image shown draws nothing
  there. Open: what is drawn at a vertex whose neighbour is in another
  image. The options are nothing; a sign at the vertex that the edge goes
  on, with the other image's name in its hover text and a click that shows
  that image; and a line toward the pixel the neighbour's position projects
  to, where it has one (§ 8), drawn so that it does not read as a segment a
  person drew. Decided: a small sign that can be clicked to go to the other
  image (step 5), built. The projected line depends on the
  reconstruction and is not a mark.
- **Continuing an edge in another photograph**, decided and built (step 5):
  the edge is continued by showing the other photograph and placing on, and new
  vertices go on the end of the edge. With a
  measurement item focused, Image Detail shows a photograph of the item's
  node, and *Set Endpoint B Here* sets the endpoint to "the image shown and
  the pixel the menu was opened at"
  ([gui/annotation-view.md § "Setting an endpoint by hand"](../gui/annotation-view.md#setting-an-endpoint-by-hand)).
  An edge would be continued the same way: the edge stays the focused item
  when another image is shown, and the gesture that adds a vertex adds it to
  the focused edge at the pointer's pixel in the image shown, whichever
  image the vertex before it is in. No step of its own changes an edge's
  image, since an edge has none. The first vertex placed in a photograph has
  no neighbour there, so its offered tangent comes from the vertex before it
  projected into that photograph, or from the person. As built it comes from the
  person alone: the projection needs the vertex's 3D position, which step 8
  gives, and is not built. Open: whether the viewer helps a person
  find where to go on in the next photograph, for example by a sign where
  the last vertex's position projects to in it, where it has one; and
  whether it says anything when an edge whose flags mark the end of a
  surface is continued into another photograph, which is wrong for the
  outline of a rounded object (§ 2).
- **Drawing the tangent and the side flags**, proposed, and built but for the
  hatching (step 5, the drawing half). In Image Detail each
  drawn vertex has its tangent as a short arrow, on a stored edge as
  on the focused item, so that a person sees the direction of every vertex.
  A short tick is drawn from the vertex toward each flagged side, at a right
  angle to the stored tangent (§ 2): a tick on one side or on both.
  The ticks are on the side they state, so a person checks a flag against
  the photograph directly. Whether the stretch between two vertices that
  flag the same side is hatched on that side is open.
- **Setting the side flags**, decided for the two toggles and built (step 5).
  While an edge is the focused item, two toggles, *Surface on left* and
  *Surface on right*, show and set the flags of the vertex last placed or
  picked, and a new vertex takes them as "What a new vertex's flags are" above
  says. Unticking the one toggle
  that is ticked is refused, with the reason, since it would leave the
  vertex with neither flag set (§ 2); a person who wants the other side
  alone ticks it first. A command sets the whole edge's flags to those of
  that vertex. The toggles are on the vertex's row in
  Annotation View.
- **The 3D view** (decided: it shows the edge; built in step 9, and
  "[What step 9 took](#what-step-9-took)" says what it chose of what follows). Proposed, on the model of a
  measurement there, which "puts a mark, a ring with a dot at its centre, at
  each endpoint that resolves to a finite position, and a line between the
  two where both do", the positions "put through the node's display
  transform", in the layer the measurements' marks and lines are drawn in
  ([gui/annotation-view.md § "Drawing measurements"](../gui/annotation-view.md#drawing-measurements)):
  each vertex is drawn at its 3D position as the rule of § 8 reads it, among
  the candidates on its flagged sides, and consecutive vertices are joined
  by a line where both have a finite position. This is the one view that
  draws a segment between vertices of different images. A vertex on an edge
  is typically at the border of the squares around it or just past it, where
  the rule as it stands refuses, so most of an edge is drawn there only once
  the rule is changed as § 8 proposes; a vertex whose position is
  extrapolated is marked as such. Open:
  - *A vertex with no position*, refused by the rule or read at infinity.
    Proposed: it draws nothing and the polyline is broken there, the
    vertices before and after it not joined to each other, since a line
    across the gap would draw a segment the edge does not have. The
    alternative joins its two neighbours with a line drawn differently.
  - *A vertex with both flags set whose two sides read different positions*:
    which is drawn waits on the open question of § 8.
  - *Reading every drawn edge's vertices after each edit* has the cost noted
    in § 8; the measurements keep their readings once per version on the
    node, and the edges would do the same.
- **The tangents and the flagged sides in the 3D view** (decided: an option
  of their own shows or hides them, on by default; built in step 9). The draft had left open
  whether they are shown in the 3D view at all. The maintainer: "Yes, let's
  add another option to show/hide the tangents as little arrows with
  arrowheads and the flagged sides (default that to on). Maybe call it "Edge
  vertex annotations"? For the flagged sides, maybe we get the normal
  direction of the surface from the same patch we get the 3D position, and
  then show a little surface on the left, right, or both sides of the vertex
  to represent the flagged sides." So there is a second option, apart from
  the one that shows or hides edges and on by default, which shows each
  vertex's tangent as a small arrow with an arrowhead and its flagged sides.
  Tentative, in the maintainer's "Maybe": the option's name, *Edge vertex
  annotations*, and drawing a flagged side as a small piece of surface on
  the left, the right or both sides of the vertex, oriented by the normal of
  the patch the vertex's 3D position is read from. The rest is the draft's
  proposal, each part open:
  - *From a direction in the image to an arrow in the scene.* The tangent is
    a direction in the vertex's image. Proposed: it is carried onto the
    plane through the vertex's position with the normal of the patch the
    position was read on. The ray through the vertex's pixel and the ray
    through a pixel a short step along the tangent are each met with that
    plane, and the arrow runs from the first place toward the second. The
    driver's right in the image, `(-ty, tx)`, is carried the same way, and
    the left is the opposite direction in the plane. Open: what is drawn
    where the vertex's image sees that plane nearly edge-on. The second ray
    then meets the plane far from the vertex, or behind the camera, and a
    small error in the normal turns the arrow by a large angle.
  - *The small surfaces.* Proposed: for each flagged side a small flat piece
    in that plane, beside the vertex on the carried left or right of the
    arrow, with nothing drawn on a side that is not flagged.
  - *Their size.* A share of the patch's half-extent makes them part of the
    scene and small on a far patch; a size on the screen keeps them readable
    at any distance. Proposed: a size on the screen, as the widths of the
    measurements' lines are given in points. Open.
  - *A vertex with no position* has no plane to carry them onto and draws
    neither. A vertex whose position is extrapolated (§ 8) uses the plane of
    the patch it was extrapolated from, and is marked as extrapolated.
  - *Both sides flagged, and the two sides read different candidates* (§ 8).
    Proposed: each side's small surface takes the position and the normal of
    its own side's pick, which fits the reading of § 8 that reports each
    side's pick; at a crease the two pieces then show the two surfaces'
    different normals. Which of the two the arrow is drawn on waits on the
    open question of § 8 on the vertex's one position.
  - *On a measured patch surface* the normal at the place read differs from
    the patch's own. Which of the two orients the plane is open; the
    maintainer's sentence names "the normal direction of the surface from
    the same patch".
- **The two options that show or hide** (decided: one for the edges, similar
  to how measurements are shown or hidden, and one for the tangents and
  flagged sides, on by default). The measurements' model
  ([gui/annotation-view.md § "Drawing measurements"](../gui/annotation-view.md#drawing-measurements)):
  the selected measurement and the focused measurement item are drawn, and
  "A **Show all measurements** option, off by default, draws every stored
  measurement of every visible reconstruction as well". "Each view has its
  own": a checkbox in the Layers section of the 3D view's HUD
  ([gui/viewport-hud.md § "Sections"](../gui/viewport-hud.md#sections)) and
  one in Image Detail's toolbar
  ([gui/multi-panel-image-browser.md](../gui/multi-panel-image-browser.md)),
  which draws those with an endpoint in the image shown. A hidden
  reconstruction draws none of its stored measurements, and the focused item
  is drawn whatever the node's eye says. The HUD's settings are held in
  `AppState` and "Nothing is persisted across runs"
  ([gui/viewport-hud.md § "State ownership"](../gui/viewport-hud.md#state-ownership)).
  On the wire each view's option is the field `show_all_measurements` of
  `get_viewer_3d_display` / `set_viewer_3d_display` and of
  `get_image_detail_display` / `set_image_detail_display`
  ([gui/mcp-server.md](../gui/mcp-server.md#get_viewer_3d_display--set_viewer_3d_display)),
  and a change is an Action Log row, `Show all measurements {on|off}` and
  `Show all measurements in Image Detail {on|off}`.

  Both options are built as proposed here, in Image Detail (step 5, the drawing
  half) and in the 3D view (step 9).

  Proposed for the edges, on that model: a *Show all edges* checkbox beside
  each of the two, off by default, each view with its own. Off, a view draws
  the selected edge and the focused edge item; on, every stored edge of
  every visible reconstruction as well, in Image Detail those with a vertex
  in the image shown. A hidden reconstruction draws none of its stored
  edges, and the focused item is drawn regardless. The option is a setting
  of the session, not saved, a field `show_all_edges` of the same four
  tools, with Action Log rows of the same form. Open: the label and the
  field's name; whether it is off or on by default, since a person
  continuing an edge in a second photograph is helped by seeing the others;
  and whether one option serves every kind of annotation once there is a
  second kind.

  Proposed for the second option: a checkbox *Edge vertex annotations* (the
  maintainer's tentative name) beside *Show all edges* in the 3D view's HUD,
  on by default, a setting of the session, a field
  `show_edge_vertex_annotations` of `get_viewer_3d_display` /
  `set_viewer_3d_display`, with an Action Log row. It governs only what is
  drawn at the vertices of the edges a view draws: with an edge not drawn,
  nothing of it is drawn, so the option has an effect only on the selected
  edge, the focused item and, with *Show all edges* on, the others. Open:
  whether Image Detail has the same option for its arrows and ticks. The
  maintainer spoke of it for the 3D view. Proposed: Image Detail has a
  checkbox of its own under the same name, on by default, as each view has
  its own *Show all measurements*, and the focused item's tangent handles
  are drawn whatever it says, since they are how a tangent is entered.

  The code of the new layers follows
  [STANDARDS.md § "Viewer items are no more visible than their users need"](../STANDARDS.md#viewer-items-are-no-more-visible-than-their-users-need),
  which is about the visibility of Rust items and not about what is drawn.
- **The panel** (decided, as a direction: Measurement View becomes Annotation
  View and shows the edges with the measurements; both are built, panel
  steps P2 and P3). The draft had left open whether an edge needs a panel, and the
  bench part of step 4 was built with none.
  § "[Annotation View and the one selection](#9-annotation-view-and-the-one-selection)"
  quotes the maintainer and proposes what the panel shows for an edge. An edge
  has a label and a list of vertices, each an image and a pixel with its
  tangent and flags, and no reading, so its body is shorter than a
  measurement's. The vertices, their tangents and their flags are still
  entered in Image Detail.
- **Whether a step is committed as it is made.** The panel has an
  Auto-Commit checkbox, which commits each step on a measurement item with
  it, and with the edges in the same panel the question becomes what that
  box means for an edge. Decided: it applies to an edge as it does to a
  measurement (§ 9). Proposed there: a step that leaves an edge of one
  vertex is kept on the bench alone, since a stored edge has at least two.
  An earlier version
  of this draft gave the length of the undo list as a reason for a commit
  only on request. That reason does not hold: a step on a bench item is one
  version whether or not it is committed with it. The bench part of step 4
  was built with a commit only on request, which panel step P4 has changed.
- **The MCP tools** would mirror the measurement tools: list and read the
  stored annotations, put one on the bench, make each step, commit, delete.
  The tool that reads an edge gives each vertex's image and pixel, its
  tangent as two numbers and its two flags as two booleans; the step tools
  include the ones that set a vertex's tangent, a vertex's flags and the
  whole edge's, and the tool that adds a vertex takes a tangent or asks for
  the worked-out one and returns it. A tool gives the tangent the viewer
  would offer for a vertex. The display tools of each view carry the option
  that shows the edges and the one that shows the vertices' tangents and
  flagged sides, as above. Their names are not proposed here. This draft
  proposes no `sfm` command that draws or edits an edge.

## 7. Existing commands and files

*Step 1 built the first form of this section's rules*: what each operation
and command does to the stored edges today is in
[core/reconstruction/stored-annotations.md](../core/reconstruction/stored-annotations.md).
Step 10 built the switch of a vertex in a dropped image to another image; what it
settled of the proposals below is under § "[What step 10 took](#what-step-10-took)".
Step 2 built `sfm merge`'s
rule in the form this section describes below, the test that leaves out only
an exact copy
([core/reconstruction/point-correspondence.md § "Merging edges"](../core/reconstruction/point-correspondence.md#merging-edges-merge_edge_annotations));
whether the merge should also treat two edges that differ as one stays open.

**A file without annotations reads as before.** The section is optional. A
file of an older version has none, and no reader of annotations is on the
path of a command that does not ask for them.

**The rule when the images change** follows the measurements' where that
rule covers an edge. A vertex's tangent and side flags go with the vertex:
an edge that is kept or carried keeps its vertex order and the tangent and
flags of every vertex that stays in its image, and an edge that is dropped
is dropped with them. A vertex that is switched to another image has its
tangent carried into that image (below).

- **An image is dropped** (`SfmrReconstruction::subset_by_image_indices`,
  which the viewer's image delete, `sfm xform`'s image-range filter and the
  range options of other commands use). *The measurement rule when this was
  written*, changed since (§ "[What step 10 took](#what-step-10-took)"): a
  stored distance row is kept where every endpoint it has placed is in a
  kept image, with the images' new indexes, and a row with an endpoint in a
  dropped image is dropped whole; an absent endpoint drops no row
  (`subset_distance_measurements` in
  [`reconstruction/edit.rs`](../../crates/sfmtool-core/src/reconstruction/edit.rs);
  [gui/annotation-view.md § "The selection"](../gui/annotation-view.md#the-selection):
  "Deleting an image drops the measurements with an endpoint in it"). A
  measurement item on the bench is treated differently: its endpoint in the
  deleted image is cleared, and the item is discarded when it is left with
  no endpoint
  ([core/bench/editable-measurement.md § "When an image is deleted"](../core/bench/editable-measurement.md#when-an-image-is-deleted)).

  An edge whose vertices are all in kept images is kept, each vertex with
  its image's new index.

  **Decided, tentatively: a vertex in a dropped image is switched to a
  different image, and dropped if none is available.** The draft proposed
  "When an image is dropped, remove only its vertices and keep the rest of
  the edge." The maintainer, under "likely": "try to switch the endpoint to
  a different image (the panel gui shows the alternatives, the code for
  finding them is there), and drop if none available"
  (§ "[Four answers to open points](#four-answers-to-open-points)"). This
  draft reads "the endpoint" as the vertex, which the maintainer's earlier
  sentence calls an "endpoint" like a measurement's (§ 3). So a vertex in a
  dropped image is first looked for in another image, and is dropped only
  where no other image is available for it. Whether that drop is of the
  vertex alone or of its whole edge is open (below).

  **The code that sentence names, as it is today.** Annotation View's
  *Switch image…* popup lists, for an endpoint of a measurement item on the
  bench, the other photographs that show the same place
  ([gui/annotation-view.md § "Switching an endpoint's image"](../gui/annotation-view.md#switching-an-endpoints-image)).
  Core's `endpoint_views` finds them
  ([core/reconstruction/measurement-endpoint.md § "The views of an endpoint"](../core/reconstruction/measurement-endpoint.md#the-views-of-an-endpoint),
  [`measurement_endpoint.rs`](../../crates/sfmtool-core/src/reconstruction/measurement_endpoint.rs)):

  - It resolves the endpoint's image and pixel by the endpoint rule. Each
    candidate of that answer, chosen or not, excluded or not, is a texel
    `(s, t)` of its point's patch.
  - For each candidate, every other observation of its point gives one
    **view**: the pixel of that observation's image at which its square,
    the patch slid onto that observation's keypoint, holds the same texel,
    at the surface's height there on a measured surface. `texel_pixel` is
    the same mapping for one observation and one texel.
  - A view is dropped where its image has no pose, where the texel's place
    projects outside the image or behind the camera, and where the square
    faces away from that camera. On a measured surface it is also dropped
    where the texel is excluded, where the observation's visibility bit for
    it is `0`, and where another part of the surface hides the texel from
    that camera.
  - Each view carries the observation's stored `ℓ`, the semi-major axis of
    its self-similarity ellipse on the patch, where it has a stored
    reading, its viewing angle, and `resolves_to`, the point the
    rule picks at the view's pixel in that image. That point is another one
    where another square holds the pixel there and wins, and there is none
    where the rule refuses the pixel there.
  - The views of the chosen candidate's point come first, then those of the
    other candidates in the rule's order of candidates, each point's views
    in the order of its track. In a stored file a track's observations are
    in the order of their image indexes
    ([formats/sfmr-file-format.md](../formats/sfmr-file-format.md), "Tracks
    must be sorted lexicographically"). Within one point's views the order
    says nothing about which view shows the place best; the popup shows `ℓ`
    and the viewing angle so that a person chooses.

  **It offers no view** in these cases. Where the rule refuses the
  endpoint's own pixel, `endpoint_views` returns that refusal and no list:
  "there is no texel to carry anywhere", and the popup's button is greyed
  with *Endpoint B has no position, so no other image can be offered:* and
  the rule's sentence. That includes a pixel no square holds, which is
  where § 8 expects a vertex on an edge to be under the rule as it stands.
  Where the endpoint resolves, the list is empty when no candidate's point
  has another observation, or when every other observation's view is
  dropped by the tests above. `texel_pixel` also answers `None` for a texel
  outside `[−1, 1]²`, so a position extrapolated past a square, as § 8
  proposes, has no view in another image as the code stands (§ 8, "The
  views of an endpoint").

  The code reads the reconstruction as it stands and knows nothing of an
  image about to be dropped. It is called by the popup, by the MCP tool
  `get_distance_endpoint_views` and by Python's
  `SfmrReconstruction.measurement_endpoint_views`, and the step the popup
  then makes is `set_measurement_endpoint`, which sets the image and the
  pixel and nothing else. When this was written no command that drops an image
  called it, and a stored measurement with an endpoint in a dropped image was
  dropped whole, as above.

  **What the switch needs that this code does not give** was this draft's
  proposal, written before step 10. § "[What step 10 took](#what-step-10-took)"
  says what was built where the two differ:

  - *When it runs.* A view is found from the vertex's reading, its 3D
    position and the texel of the patch that position is on, and the
    reading is taken by the rule of § 8 in the image that is about to go,
    with that image's pose and the observations in it. After the drop the
    vertex's pixel
    names no image and nothing can be read from it. So the switch is part
    of the command that drops the image and reads the reconstruction as it
    was before the drop: inside `subset_by_image_indices` for stored
    edges, and for an item on the bench in the viewer's image delete, where
    `Bench::delete_image` today is given the image's index and no
    reconstruction.
  - *Which candidate's views.* `endpoint_views` starts from the rule's own
    pick. A vertex's position is its reading under its side flags (§ 8),
    which can be another candidate. Proposed: the views are those of the
    candidate the vertex's reading takes. Where both flags are set and the
    two sides' picks differ, whose views are taken is open with the
    question of that vertex's one position (§ 8).
  - *Which view is taken.* The popup leaves the choice to a person, and a
    command has none to ask. Proposed: among the views of the reading's own
    point, take only those in an image the command keeps, since a command
    may drop several images at once, and only those where the vertex, read
    at the view's pixel with its carried tangent and flags, lands on the
    same point; of those, the one with the smallest viewing angle, and
    between equal angles the earlier in the list. The alternatives are the
    first in the list, which is the lowest image index in a stored file and
    has no relation to how well the view shows the place; the smallest `ℓ`,
    which an observation with no stored reading lacks; and the rule's cost
    at the view's pixel, which exists only where several squares hold that
    pixel. The views of the other candidates' points are not taken: they
    are other squares that held the pixel, and a switch through one would
    move the vertex to another surface.
  - *The pixel.* The view's pixel, as the `float32` the file holds, which
    is what a switch of a measurement endpoint stores.
  - *The tangent.* The stored tangent is a direction in the axes of the
    image that is dropped, so it has to be carried into the new image, as
    § 6 says of a move to another image. Proposed: by the mapping that
    carries the pixel. The vertex's pixel and the pixel a short step along
    its tangent are each read as a place `(s, t)` on the plane of the
    square the reading took, which the rule's system gives for any pixel
    whose ray meets that plane; each place is mapped into the new image
    through the new observation's square, as the view's pixel is; and the
    tangent is the direction from the first of the two pixels to the
    second, made a unit vector again. This is the lift onto the patch's
    plane that § 6 proposes for the arrow in the 3D view, followed by a
    projection into the new image. What § 6 leaves open applies here too:
    the plane seen nearly edge-on from either image, and which normal
    orients the plane on a measured surface. Where the two pixels in the new
    image are not finite or are the same pixel, the view gives no tangent
    and is not taken.
  - *The flags.* Left and right are sides in a vertex's own image (§ 2), so
    the flags have to be exchanged where the new image shows the edge from
    its other side. Proposed test: carry the driver's right in the old
    image, `(-ty, tx)`, into the new image by the same mapping as the
    tangent, and compare it with the right of the carried tangent
    `(tx', ty')` there, `(-ty', tx')`. Where their dot product is positive
    the flags are kept; where it is negative the two flags are exchanged;
    where it is zero or not finite the view is not taken. This draft
    expects the test to keep the flags for every view `endpoint_views`
    offers of a finite point: that function drops a view whose square
    faces away from its camera, and the rule does not pick a square seen
    from behind, so both photographs see the same face of the patch, and a
    plane seen from one face by two cameras keeps its handedness. That
    expectation is not confirmed by a test, and the step should not depend
    on it. The case § 6 names, a thin sheet's rim seen from opposite sides,
    is two patches on two faces, which no view of one point joins.
  - *What "drop if none available" drops.* The maintainer's words do not
    say whether it is the vertex or the edge. **This draft's reading, not
    the maintainer's:** the vertex is dropped and the rest of the edge is
    kept in order, as the draft proposed before for every vertex of a
    dropped image; and an edge left with fewer vertices than a stored edge
    may have (§ 1, open) is dropped whole. The vertex before a dropped
    stretch and the vertex after it then become neighbours, joined by a
    segment nobody drew. The other reading is that an edge with a vertex
    that cannot be switched is dropped whole, as a stored measurement is.
    Which of the two is meant is an open question.
  - *An item on the bench.* Proposed: the same switch, for the vertices of
    an edge item in the deleted image, the item being discarded when no
    vertex is left. A measurement item's endpoint is cleared today with no
    switch.
  - *What the command reports.* Proposed: how many vertices were switched,
    how many were dropped, and how many edges were dropped, so that a
    person sees that an edge changed.
  - *The cost.* One call of `endpoint_views` makes one pass over the
    reconstruction's points before it reads the views. A form that gathers
    the observations by image once for all the vertices of a dropped image
    is wanted, and the time on an edge with many vertices is to be
    measured, since a call that can run longer than about a second takes a
    `&Progress`
    ([STANDARDS.md § "Long-running functions take a Progress"](../STANDARDS.md#long-running-functions-take-a-progress)).
  - *A stored measurement's endpoint.* The maintainer's sentence is about an
    edge's vertex. A stored measurement with an endpoint in a dropped image
    was dropped whole when this was written. Since 2026-12-31 its endpoint is moved
    in the same way (§ "[What step 10 took](#what-step-10-took)").

  **How far the switch reached before steps 6 to 8.** A view exists only for
  a vertex whose own pixel resolves, and § 8 expects a vertex on an edge to
  be at the border of the squares around it or just past it. Until the rule
  is made more liberal (§ 8), and until a position extrapolated past a
  square has views in other images, which is open there, most vertices of a
  dropped image would have no view and would be dropped.
  § "[Step plan](#step-plan)" orders the steps by that.

  A vertex that stays in its image keeps its tangent and its flags, and so
  its sides: they are read from the vertex's own row and do not depend on
  which vertices are its neighbours (§ 2).

  **Considered before this answer.** Three options, none of which tried
  another image: the edge dropped whole, the stored measurement's rule,
  which loses an edge that goes around an object when any one of its images
  is deleted; the vertices in the dropped image removed and the rest kept
  in order, which the draft proposed and which is now what happens to a
  vertex with no other image, under this draft's reading; and the edge
  divided where vertices are removed, each remaining stretch a row of its
  own with the edge's label, which adds no segment and makes one row
  several, something the row map the viewer's history follows a selected
  measurement through does not express today.
- **The images are sorted**: each vertex takes its image's new index.
- **Images are added**: the edges are carried as they are.
- **The viewer's history** follows a selected annotation and an item's
  origin through a row map per kind, as it follows measurements through the
  two edits that renumber their rows.

**Commands that rewrite a `.sfmr`:**

- **Those that edit a loaded reconstruction and save it** (`sfm xform`'s
  transforms and filters, the viewer's save, `sfm ws upgrade`) carry the
  section if the in-memory reconstruction holds it where it holds the
  measurements, in the image set, and each path that copies the measurements
  copies the annotations. A similarity, a bundle adjustment, a change of
  camera model and any edit of points leave an edge as it is: each vertex
  names a pixel of an image, which none of them moves, and its tangent and
  flags state a direction and sides in that image's pixel coordinates, which
  need no pose and no point. That each such path does carry them is to be
  checked path by path when the section is built, with a test that saves
  through each.
- **`sfm merge`** builds its output from parts and passes the merged
  measurements in explicitly, so it would drop the annotations unless it
  merges them too. The merge keeps every image of every input, so no vertex
  loses its image. The rule for two inputs that hold the same edge is open:
  `merge_measurements` treats two rows as the same when they join the same
  pixels of the same images, and the same test on an edge, every vertex's
  image, pixel, tangent and flags in order, would leave out only an exact
  copy. Two inputs that hold the same polyline with different tangents or
  flags, or with its vertices in the opposite order, would then both be
  kept; whether the merge should treat them as one edge, and whose tangents
  and flags it keeps, is part of the open rule, and so is an edge that one
  input holds in part and another holds with further vertices in other
  images.
- **`sfm align`, `sfm xform --scale-to-median-measurement` and the readers
  of the distance kind** read no annotation and change nothing in them.
- **A command that writes new images**, so that a pixel of the old image is
  not that pixel of the new one, cannot carry an edge without mapping its
  vertices through the change, each vertex through the change to its own
  image; an edge whose vertices are in several images needs every one of
  those mappings. Which commands these are, and whether they write a `.sfmr`
  that could hold annotations, is to be listed when the section is built;
  until an edge is mapped, such a command drops the section and says so. A
  mapping of an image, whether a rotation, a mirroring, a resizing or an
  undistortion, has to map a vertex's tangent as a direction as well as its
  pixel: the tangent is carried through the mapping's derivative at the
  vertex's pixel and made a unit vector again. A rotation turns it, a
  resizing that scales `x` and `y` differently changes its direction, and an
  undistortion changes it by a different amount at each pixel. The flags
  stay as they are under a mapping that keeps the image's handedness. A
  mirroring exchanges left and right: the mapped tangent's right-hand side
  is the side that was its left, so a mapping that mirrors an image has to
  exchange the two flags of each vertex in that image as well.

**Checked-in files** under `test-data/` hold no annotations and are not
rewritten for this change.

### What step 10 took

**Decided by the maintainer:** "try to switch the endpoint to a different image (the
panel gui shows the alternatives, the code for finding them is there), and drop if none
available."

**Decided by the maintainer on 2026-12-31:** with one flag, as with both, a view is
taken where the vertex reads the same place, also from another point. The side rule
stays strict in the new image, so with one flag a patch across the line is not read
there: "Let's keep it strict for now, and see how it fares".

**Settled in step 10, each the maintainer's to change but for that decision:**

- *What is dropped* is the vertex. The others keep their order. An edge left
  with fewer than two vertices, the least a stored edge may have, is dropped
  whole, and a vertex that had moved goes with it and counts as dropped.
- *The view taken* is one of the views of the point the vertex is read from, in
  a kept image where the moved pixel reads, under the same flags, the same
  place, whichever point the position is then taken from. Of those it is the one
  with the smallest viewing angle, and of equal angles the one with the lower image
  index. "The same place" is within a hundredth of the width of the patch the
  vertex was read from before the move. The first form of the rule asked with one
  flag for the same point too, which refused 68 of 1989 vertices on a larger
  reconstruction with measured surfaces and 31 of 2060 on another, and none on two
  test reconstructions.
- *With both flags* the point is the one the vertex's one position is on. A view
  counts whichever side the position is then taken from, and also where only one
  side has a patch in reach. The vertex keeps both flags. A view where both sides
  read is taken before any where one does, whatever the angle. A view that reads
  another place stays refused. This is the second form of the rule. The first asked
  for the same side and for a patch on each side that had one, and left out views
  that show the right place: of the vertices with a patch on both sides it moved 93%
  and 99% on two test reconstructions and 72% on a larger one with measured
  surfaces, where the rule moves 98%, 99% and 89%, and the chosen side's flag alone
  99%, 100% and 94%.
- *A vertex with no position* in its image is dropped.
- *The tangent* is carried by the mapping that carries the pixel, through the
  plane of the patch the reading took, by the cameras' own rays, and made a unit
  vector again.
- *The flags* are exchanged where the carried right is the left of the carried tangent.
- *The reading* is of the reconstruction before the drop, so a point that goes
  with the image still says where the vertex is. The vertex has to read a
  position in the result too, and it does, because the point keeps the
  observation it moved to.
- *An edge on the bench* is treated the same way, but for one thing it had
  before: an item left with one vertex stays, where a stored edge is dropped.
  Undo restores both.
- *The report.* `sfm xform`'s image filters, the viewer's Action Log row and the
  MCP tool's report say how many vertices moved, how many were dropped and how
  many edges went whole, and nothing where there are none.
- *A distance* kept its rule in step 10: a stored one with an endpoint in a dropped
  image was dropped whole, and an item's endpoint cleared. That has changed since, as
  follows.

**Decided by the maintainer on 2026-12-31:** "fix up the distance end points for
dropping an image too." An endpoint in a dropped image moves to a kept image that
reads the same place
([core/reconstruction/measurement-endpoint.md § "Moving a distance's endpoint to another image"](../core/reconstruction/measurement-endpoint.md#moving-a-distances-endpoint-to-another-image)).
Settled when it was built, each the maintainer's to change:

- *One rule and one search* for an endpoint and a vertex: the same place within a
  hundredth of a patch's width, whichever point it is read from, the smallest viewing
  angle first and ties by image index, read in the reconstruction before the drop.
  An endpoint has no tangent, flags or sides, so nothing of those applies.
- *A distance is dropped whole* when an endpoint in a dropped image has no such view or
  read no position, since one end alone is no distance. Otherwise the other endpoint
  stays where it is, or moves by itself. An endpoint not placed drops nothing.
- *The stated length, the unit, the label and the order* stay.
- *An endpoint a square holds* goes to a view where one holds it before a view where
  none does, so that a command that reads no extrapolated endpoint still reads it.
  This is a preference: with no such view the endpoint moves all the same.
- *A distance on the bench* gets the same search. Where an endpoint has no other image
  it is cleared and the item stays with its other one, as before, and as an edge's item
  stays with one vertex; the item is discarded when neither endpoint is left. Undo
  restores it. A selected endpoint stays selected when it moves, and no endpoint is
  selected when its item is discarded.
- *The report* counts the endpoints moved and the distances dropped, in a line of its
  own before the edges' line. An endpoint that could have moved, of a distance dropped
  for its other one, is not counted.

**Found while building it:** the flags are exchanged only between a camera and a
mirrored one, whose pixels are of opposite handedness, such as one with a
negative focal length on one axis. A photograph taken upside down turns the
tangent round and the right with it, so the flags stay as they are, and a
photograph of the other face of a patch is never offered. This confirms what § 7
expected, by a test, and the exchange is still made by comparing the directions
and not by assuming the cameras are alike.

**The commands it applies to**, all through
`SfmrReconstruction::subset_by_image_indices`: `sfm xform --include-range`,
`--exclude-range`, `--include-glob`, `--exclude-glob` and
`--include-by-distribution`; the viewer's image delete, from its menus, and the
MCP tool `delete_camera_image`. The range and list options of `sfm
to-colmap-bin` and `sfm to-nerfstudio`, and `sfm panorama`, use it too, and
their outputs hold no annotations, so they say nothing. *Sort Images by Name* uses it
and drops no image. No command drops images from a `.sfmr` by another path. `sfm
merge`, which leaves out an edge's vertices with an image it does not take, `sfm
undistort`, which writes new images, and `sfm densify`, which leaves the edges
out and says so, are as they were.

## 8. A vertex's 3D position

**Decided: one rule, and that rule made more liberal.** A vertex's image and
pixel are read as a 3D position by the rule that reads a measurement
endpoint's, and that one rule is to be made more liberal, for a measurement
endpoint and a vertex alike. The maintainer: "Let's change it so it's the
same rule as the measurement endpoint's, but make that rule more liberal".
What more liberal means is the maintainer's earlier direction, which stands
with its details open: "For these vertexes, we'll likely need to be a bit
more liberal about how we map the image-and-pixel data to a 3D position.
Currently I believe we're very strict about that. We'll want to look at the
nearest keypoint(s) on the image in question, and extend their square or
surface by a few texels, extrapolating to get the 3D point." This section
says how strict the rule is today, why that does not suit a place on an
edge, what the change to the rule would be, and what it changes for
measurements. The rule that reads an image and a pixel stays one rule, the
measurement endpoint's. With an image per vertex (§ 3), each vertex is an
endpoint in the measurement's sense, an image and a pixel in it, so the rule
is given for a vertex what it is given for an endpoint, and each vertex of
an edge is read in its own image, whichever images the edge's other vertices
are in. An edge's vertex also has side flags (§ 2), and they restrict which
of that rule's candidates the vertex takes
("[What a vertex reads, with its side flags](#what-a-vertex-reads-with-its-side-flags)"
below); a measurement endpoint has no flags and is read as the rule alone
reads it. The file stores a vertex's image, pixel, tangent and flags, and no
position (§ 1, § 3). The position is a reading taken against the
reconstruction as it stands and taken again after every edit, as an
endpoint's is.

**Built for a flat square (step 6), a measured surface (step 7) and a vertex's side
flags (step 8).** The rule
extends the nearest flat square or measured surface
to a pixel no square holds
([core/reconstruction/measurement-endpoint.md § "Past a square's border"](../core/reconstruction/measurement-endpoint.md#past-a-squares-border)
and [§ "Past a measured surface"](../core/reconstruction/measurement-endpoint.md#past-a-measured-surface)).
A vertex is read by the same rule from the observations on the sides it flags
([§ "An edge's vertex"](../core/reconstruction/measurement-endpoint.md#an-edges-vertex)).
What was decided and chosen for them is under
"[What step 6 took](#what-step-6-took)",
"[What step 7 took](#what-step-7-took)" and
"[What step 8 took](#what-step-8-took)" below. The subsections after those
were written before they were built and are kept as the reasons: "today" in them is
the rule before step 6.

### What step 6 took

**Decided by the maintainer, 2026-12-30: the limit.** The nearest patch answers,
and how far it is extended is a fraction of the patch's width: "Maybe make it a
fraction of the patch width instead of in texels, so it is independent of the
patch resolution". The default follows from 3 texels at the default patch
resolution of 24, `1/8` of the width.

**Chosen here, each the maintainer's to change:**

- *The field* is `max_past_border_patch_widths`, a fraction of the patch's full
  width, the whole square's and not half of it, so the default is `0.25` past the
  border in `(s, t)`. It is finite and not negative, the limit itself is in
  reach, and `0` is the rule as it was.
- *Nearest* is the distance past the border in the patch's own frame, as that
  same fraction, so a small patch whose keypoint is close in the photograph can
  lose to a large one that ends nearer in its own widths. One observation
  answers, and nothing is blended. A tie goes to the lower cost, and then as
  among squares that hold the pixel.
- *A pixel some square holds* resolves as it did, bit for bit, and the extended
  squares are neither considered nor returned for it. No reading that existed
  changed. A scale can: a measurement left out before because no square held an
  endpoint now counts in the median.
- *Seen from behind, behind the camera or grazing.* An extended square is
  excluded where one that holds the pixel is. The limit bounds the place in
  space, so no limit on the angle is set.
- *A point at infinity* extends the same way and stays a direction.
- *An observation with a measured surface* was not extended; step 7 does that.
- *What the rule reports.* Each candidate has `past_border_patch_widths`, `0`
  inside a square; the standing `Nearest` and the exclusion `NotNearest`; and the
  refusal `NoCoveringSquare` is renamed `NoSquareInReach`, with the nearest
  observation and its distance past the border.
- *The measurement scale* takes such an endpoint and says so. *Alignment by
  points* takes none: it asks with a limit of `0`, and so does the demo scene's
  generator.
- *The views in other images* are offered at the same place past the other
  squares' borders, within the same limit.
- *Where it is said:* Annotation View's endpoint block and its *Switch image…*
  popup, the Scene tree row's hover text, the scale dialog, `sfm xform` and the
  MCP tools. The marks in Image Detail and the 3D view look as they did, and the
  patch in Annotation View has no cross where the endpoint is off it.

### What step 7 took

**Decided by the maintainer:** a measured surface is extended past its included
texels, outside the square and over the holes inside it alike; from its nearest
point as it projects into the image; at that nearest texel's height, the tangent
plane being for later; and the limit is a fraction of the patch's width, `1/8`
by default, as in step 6.

**Settled for the step by its coordinator, or chosen while building it, each the
maintainer's to change:**

- *One setting.* `max_past_border_patch_widths` serves both and keeps its name:
  the edge of a measured surface is its border, whether or not it is the square's.
  For a surface the distance is measured on the patch, from the place found to
  the nearest texel there that is included and seen.
- *The height comes from the texel nearest in the photograph*, as the maintainer
  directed, *and the distance from the one nearest on the patch*, which can be
  another. The two were one texel at first. On a foreshortened patch the nearest
  point of the border in the photograph can lie further along the border than the
  place, so a flat surface could come out further off than its flat square, and
  some pixels the square answers were refused.
- *Nearest in the photograph* is nearest to a texel's drawn outline and not to its
  centre. It is the closer reading of "the nearest point we rendered on the
  patch". Measured, the centre gives the same medians, a longer tail close to
  the edge and fewer views in other images. The outline costs `(R + 1)²`
  projections where the centre costs `R²`.
- *Included and seen.* A texel that is excluded, or that the observation does not
  see, is never continued from. A ray that meets the surface at an included texel
  the observation does not see stays a miss.
- *Flat squares and measured surfaces compete* by the same distance in widths,
  with the ties of step 6. What a square or surface holds comes first and is
  unchanged. This has one consequence that a strict reading of "no pixel that has a
  position today may change" excludes: a pixel nothing holds, which step 6 alone
  answered from a flat square's plane, now goes to a measured surface that ends
  nearer. Keeping step 6's answer there would let a flat square
  further off win over a nearer surface.
- *A distance of 0 can be extrapolated*, where the place at the texel's height lies over
  a texel although the ray passed the surface beside it. So a candidate has
  `extrapolated_from`, `patch_plane` or `measured_surface`, and its texel, and
  that field and not the distance says that it was extrapolated.
- *The views in other images* are offered only where the other photograph's
  surface continues to the same place, so that a switch never moves the endpoint.
- *What a person reads* is "past the edge of the patch's measured surface" where a
  surface was continued, since that edge can be a hole's inside the border. The
  patch in Annotation View has a cross where the place is inside its border. The
  texel's number is on the wire and in Python and not in the panel.
- *Wording of step 6 changed with it:* the refusal is one short sentence with no
  bare index or pixel in it, the panel says "patch" throughout, and the *Switch
  image…* popup says where an extrapolated endpoint's rows are.

The error and the cost are measured in the standing spec.

### What step 8 took

**Decided by the maintainer:** the flags are per vertex, with at least one set; right is a
driver's right along increasing vertex index; the stored tangent gives the
direction in the vertex's own image; and "if there is only a surface to the left or
right, only look for patches on that side of the edge. If there are both, we ideally
find patches on both sides, that share a point at the edge."

**Settled in step 8, each the maintainer's to change:**

- *The side of a candidate* is its keypoint's, against the straight line through the
  vertex along the stored tangent. On the line it is on neither side and is not taken.
  Not the polyline, and not the outline of a square that lies across the edge.
- *One flag set.* The rule runs on that side's candidates alone, held or
  extended. A patch on the other side is not taken even where it holds the pixel.
  With none in reach there is no position, and the refusal says which side had nothing
  and what the rule would have answered without the flags.
- *Both flags set.* Each side's pick is reported, with the distance between the two
  places. The vertex's one position is the pick that the rule's own order puts first of
  the two: the rule is run on those two observations. Where only one side has a pick
  it is that one, and the reading says that the other side has none. The place
  on the line where two extended planes meet is not worked out.
- *A far surface.* A flag does not try to tell a far surface from one that meets the
  edge. The distance between the sides is reported, so that a person or a later
  check can.
- *The rule takes no flags*, and the answers for a distance's endpoint are as they
  were. Extended candidates beside a square that holds the pixel are gathered only
  for a vertex, and only of a flagged side, so an endpoint costs what it did.
- *What the readers show.* Annotation View's vertex row has the position, the point it is
  on with how far past the patch's border it is, and with both flags the other
  side's point and how far off it is. The MCP tools give each side's candidates.
  The Scene tree's row and its hover text have no position, since they take one line per
  edge and per vertex.

*Not built in step 8:* the offer of a tangent from a neighbour in another image
(§ 6). It changes what the offer of step 3 takes, which reads no reconstruction
now, with every caller of it, and what *Add vertices* does with the first vertex in
another photograph, so it is a change of its own and comes next.

How much the flags change the error is measured in the standing spec, on constructed
edges: no position read with one flag was off by more than a patch width, where 66 of
573 read without were, and the flag refuses about half of what the rule answers
there, most of it right. Decided, for now: a patch whose keypoint is across the line is not
taken however close to the line it lies. A tolerance on the line brings right answers back
and wrong ones with them, and the maintainer, shown the figures for both, answered on
2026-12-31: "Let's keep it strict for now, and see how it fares". Edges drawn by a person
are what will show that.

### What step 9 took

**Decided by the maintainer:** the 3D view shows edges, with an option that shows or
hides them as the measurements' does; and a second option, on by default,
tentatively called *Edge vertex annotations*, shows or hides "the tangents as little
arrows with arrowheads and the flagged sides", a flagged side as a little surface
oriented by the patch the 3D position is read from.

**Settled in step 9, each the maintainer's to change:**

- *Where a vertex is.* At its reading's position under its side flags. One with none,
  or at infinity, is not drawn, and the edge is broken there. An extrapolated position
  is drawn as any other, as a distance's is; the vertex's row says that it is.
- *Show all edges* is off by default and does what *Show all measurements* does: the
  selected edge and the one on the bench are drawn whatever it says.
- *The arrow* is in the plane of the patch the position is read from, with the
  tangent carried onto it by the camera's rays half a pixel to each side of the
  vertex. Where the camera sees that plane at less than 5 degrees it is left out, the
  bar the bench's plane handles already have.
- *The flagged sides.* A translucent rectangle beside the arrow's line for each, starting at the
  vertex, on the patch that side is read from and at that side's own position. A side
  with no patch in reach has none, and so has one whose plane is seen nearly edge-on,
  since the direction of the rectangle's side is the carried tangent too.
- *A measured surface* takes its patch's plane.
- *The sizes* are in the scene, where § 6 proposed sizes on the screen: the arrow is the
  patch's half-extent long, and at most a twentieth of the distance from the vertex's
  camera. An arrow that falls inside its vertex's ring, seen from far away, is not drawn.
- *Colours, widths, hover and click* are a distance's. Neither the eraser nor the
  lasso takes an edge.

**Chosen while building it:**

- *Edge vertex annotations covers the edge on the bench.* In Image Detail that edge
  keeps its arrows whatever the option says, because they are handles. The 3D view has
  none.
- *The arrows and rectangles take no press*, so a point under one can still be clicked.
- *The arrow at the view's edge* that points to a selected distance out of view serves a
  selected edge too, and a double-click on an edge's row in the Scene tree frames the
  edge. The row moved no view only because the 3D view drew no edge.
- *The edges are drawn under the distances*, as in Image Detail.

### How strict the endpoint rule is

This subsection describes the rule as it was before steps 6 and 7. None of it is the
proposal: the change, which does extend past a square and past a measured
surface, is under
"[The change proposed to the endpoint rule](#the-change-proposed-to-the-endpoint-rule)"
below. Checked against
[core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)
and [`measurement_endpoint.rs`](../../crates/sfmtool-core/src/reconstruction/measurement_endpoint.rs):

- **Only squares in the endpoint's own image, and only where one holds the
  pixel.** The candidates are the observations in the endpoint's image; a
  patch with no observation there is not one. An observation's square is its
  point's patch slid onto the keypoint's ray, and the pixel's ray is met
  with it as `(λ, s, t)`. The square holds the pixel where `λ > 0`,
  `|s| ≤ 1` and `|t| ≤ 1`. The border is inside: a ray that meets the square
  exactly on its edge is held. Any amount past the edge is outside, with no
  tolerance, and the observation is then not a candidate at all.
- **Today, on a measured patch surface the ray is met with the surface,
  inside the square only.** This is the rule as it stands, which the
  proposal changes
  ("[How a measured surface is continued](#how-a-measured-surface-is-continued)"
  below). The ray is marched through the box `[−1, 1]²` by the range
  of the surface's heights
  ([core/reconstruction/patch-surface.md § "Marching a ray through the surface"](../core/reconstruction/patch-surface.md#marching-a-ray-through-the-surface)).
  Out to the square's edge, across the half texel past the outermost texel
  centres, the surface's height is the clamped one. An excluded texel is a
  hole the ray passes through, and so is the half texel around it. A ray
  that meets no included texel, or meets the surface at a texel whose
  visibility bit the observation has at `0`, makes the observation no
  candidate, and the rule does not fall back to the flat square. So today,
  past a surface's included texels there is no position, inside the square
  as well as outside it.
- **Otherwise it refuses.** Where no square holds the pixel the answer is
  `EndpointRefusal::NoCoveringSquare`, whose sentence names the remedy:
  "use Create Track Here at the endpoint's pixel to build a track observed
  there". The other refusals are an endpoint not placed, an image index
  past the images, an image with no pose, a pixel outside the image or the
  camera model's domain, a reconstruction with no patch frames, an image no
  point is observed in, and squares that are all seen from behind.
- **The position is on the point's own patch**, `X_p + s·u + t·v`, or
  `X_p + s·u + t·v + h·e·n` on a measured surface, not on the pixel's ray,
  so that an observation's reprojection residual does not enter it
  (§ "[From the pixel to a texel](../core/reconstruction/measurement-endpoint.md#from-the-pixel-to-a-texel)").

**What the strictness gives a measurement.** Inside a square the pixel is,
in that spec's words, "a known position `(s, t)` on that point's patch, a
texel of every render of the patch", and the ranking reads the observation's
stored readings, which were "taken on exactly the square the pixel was mapped
through". A measurement's distance is compared with the reconstruction to
set its scale and to check its distortion, so each endpoint is a place the
reconstruction holds. Where it holds none, the remedy is to make one: a
track observed at the pixel.

**Why it does not suit a place on an edge.** An edge is drawn where a
surface creases or ends, and that is where a patch laid on the surface
ends too: a square that crossed a crease or a cliff would lie partly off
its surface, and on a measured surface the texels past the edge are the
ones excluded or not seen. A vertex on the edge is therefore typically at
the border of the squares around it or just past it, which is where the
rule changes from an answer to a refusal. The remedy does not
carry over either: a track centred on a vertex has its square half on each
side of the edge. A measurement endpoint placed on an edge, at the rim of a
table whose width is measured, is at the same place for the same reason. No
count of how often a drawn vertex or a placed endpoint falls outside every
square is stated here, since none has been taken.

### The change proposed to the endpoint rule

This is built, as "[What step 6 took](#what-step-6-took)" and
"[What step 7 took](#what-step-7-took)" say. The rule would read a pixel of an image as follows, the same for a
measurement's endpoint and an edge's vertex:

1. Take the observations in the pixel's image, as the rule does today.
2. Where a square holds the pixel, on a place of the surface where it has
   one, the answer is the one the rule gives today, and it is reported as
   not extrapolated.
3. Otherwise take the nearest observation or observations and extend each
   one's square past its border, or its measured surface past its included
   texels, by up to a few texels. The pixel's ray is met with the extended
   plane or surface, which gives `(s, t)` with `|s|` or `|t|` over `1`, and
   the position is that place on the point's own patch continued,
   `X_p + s·u + t·v` with the surface's height where there is one, for the
   reason the rule reads the point's own patch today. A measured surface
   is continued from its nearest point as it projects into the image
   ("[How a measured surface is continued](#how-a-measured-surface-is-continued)"
   below).
4. Past the allowed extension the rule refuses, with a reason.

For a flat square the extension is the patch's plane, and the system the rule
already solves gives `(s, t)` for any pixel whose ray meets that plane in
front of the camera; only the test on `|s|` and `|t|` changes. The square of a
point at infinity is a set of directions met by the same system, so it extends
by the same test, and its answer stays a direction.

The steps are stated for one surface. At a cliff a far surface's square can
hold the pixel where the near surface's square ends just short of it (§ 3),
and step 2 would then answer with the far surface. "What a vertex reads,
with its side flags" below says what a reader of an edge gets there, and
what is open for the rule's own pick.

#### What the change means for measurements

**Refusals that become answers.**

- *A pixel just outside every square.* Today it is `NoCoveringSquare`.
  Within the limit of the nearest observation's square it would resolve, to
  a place on that point's patch continued past its border.
- *A hole in a measured surface.* Today a ray that passes through excluded
  texels makes the observation no candidate, and the endpoint is
  `NoCoveringSquare` where no other square holds the pixel
  (§ "[On a measured patch surface](../core/reconstruction/measurement-endpoint.md#on-a-measured-patch-surface)").
  With the surface continued from its nearest point across excluded
  texels, a pixel within the limit of the included ones would resolve, in
  a hole inside the square as it would outside the square.

**Refusals that stay.** An endpoint not placed, an image index past the
images, an image with no pose, a pixel outside the image or the camera
model's domain, a reconstruction with no patch frames, and an image no point
is observed in, which has no observation to extend. Squares that are all
seen from behind stay `AllExcluded`, and an extended square seen from behind
is excluded as one that holds the pixel is. A pixel past the limit of every
observation is still refused, and Create Track Here at the pixel is still
its remedy; `NoCoveringSquare`'s name and sentence say that no square holds
the pixel, so both would be reworded.

**A texel the observation does not see** is open. Today a ray that meets the
surface at a texel whose visibility bit the observation has at `0` is a
miss, because "the photograph shows something else at the pixel, which is
what the bit records". That reason holds however far the rule extends a
surface, which is a case for leaving it a miss. Against it, this section's
own account is that the texels past an edge are the ones excluded or not
seen. The same question decides whether such a texel can be the nearest
point a surface is continued from ("How a measured surface is continued"
below).

**A pixel that resolves today** resolves the same under step 2, so a stored
measurement whose two endpoints resolve today keeps its reading. That is no
longer so if the rule's pick changes where a far square holds the pixel
("What a vertex reads, with its side flags" below, open). A vertex's side
flags change nothing for a measurement: its endpoints have none.

**What a distance's value does.** The stated distance is the file's and does
not change. The reconstruction's reading of the length, `scene_distance`, is
the distance between the two endpoints' positions where both are finite.
Under the change a measurement with an endpoint refused today, and within
the limit, gets a `scene_distance` where it had none, and that distance is
between positions of which one or both lie on a plane or a surface continued
past where the patch was fitted or measured. On a flat square the position
is the same expression `X_p + s·u + t·v` on both sides of the border, so the
reading changes continuously as an endpoint moves across the border, and
ends at the limit, where the endpoint is refused. Past a measured surface's
included texels the position is continued from the surface's nearest
point at that point's height (decided, tentatively, for the first version,
below). The height has no step at that point; whether the reading is
continuous as the pixel moves depends also on how the nearest point is
chosen, which is open (below). The standing spec gives the reason
an answer is less certain away from the patch's centre: "A patch is a plane
fitted to the surface around its centre, and how far the surface departs
from that plane, through curvature or an error in the normal, grows with
the distance from the centre". Past the border the distance from the centre
is larger still.
No measurement of that error past a border is stated in the repository.

**Readers of the distance.** The measurement scale leaves out a measurement
with an endpoint the rule refuses
([core/reconstruction/measurement-scale.md § "Theory"](../core/reconstruction/measurement-scale.md#theory)).
Such a measurement, within the limit, would have a finite scene distance and
would enter the scale's median unless that reader leaves it out, and part of
the factor it contributes would come from the extrapolation and not from a
place the reconstruction holds. Whether the scale takes an extrapolated
endpoint, leaves it out with a reason of its own, or takes it and says so,
is open.

**Other readers of the rule.**

- *Alignment by points* resolves the keypoint of a track seen in one shared
  image with `resolve_measurement_endpoints`, and "a pixel no square holds,
  or one the resolver refuses, gives nothing"
  ([core/analysis/reconstruction-alignment.md § "Correspondences by points"](../core/analysis/reconstruction-alignment.md#correspondences-by-points-cross_triangulationrs)).
  Under the change such a keypoint within the limit would give a
  correspondence. Its 1-σ length there is `σ_q · (1 + w·ρ²) / |n · d|`, with
  `ρ = max(|s|, |t|)`, which is over `1` for an extrapolated answer, so the
  correspondence would weigh less the further it is extended. Whether the
  alignment takes extrapolated answers is open.
- *The views of an endpoint.* `texel_pixel` answers `None` for a texel
  outside `[−1, 1]²`, "which no square holds", and `endpoint_views` offers
  only views that show the candidate's texel
  (§ "[The views of an endpoint](../core/reconstruction/measurement-endpoint.md#the-views-of-an-endpoint)").
  An extrapolated endpoint's texel is outside every observation's square of
  its point, so *Switch image…* would have no view to offer for it unless
  the other observations' squares are extended as well. Open. The switch of
  a vertex whose image is dropped finds its other images through the same
  code (§ 7), so the answer also decides how many vertices on an edge can
  be switched.
- *Annotation View* draws a cross at the endpoint's texel on the chosen
  point's patch bitmap
  ([gui/annotation-view.md § "The distance body"](../gui/annotation-view.md#the-distance-body)).
  An extrapolated texel is off the bitmap.
- *The cost.* The offset factor `O = 1 + offset_weight · ρ²` is defined for
  any `ρ` and keeps growing past `1`. It is read only where candidates are
  ranked.

**Whether a measurement says that an endpoint was extrapolated.** The rule's
answer would carry it ("What the rule reports" below), so no reader has to
infer it from `(s, t)`. Whether Annotation View's endpoint blocks, the
measurement scale's report and the measurement tools show it, and whether an
extrapolated endpoint is drawn differently in Image Detail and the 3D view,
is open.

#### What is open in the rule itself

**How far, and in what unit.** "A few texels." A texel is `2 / R` wide in
`(s, t)`, in which the square is `2` wide, `R` being the patch resolution.

| Unit | What it means | Cost |
|---|---|---|
| Texels of the patch | the maintainer's wording; the same count on every patch of a reconstruction | a reconstruction that stores no bitmaps and no readings has no `R`: the endpoint code's own grid resolution falls back to `1` there, a texel then being the patch's whole width |
| Patch half-extents | a share of the patch's size, the unit `(s, t)` is already in | none in code; `k` texels is `2k / R` half-extents, so the two are one setting where `R` is known |
| Photograph pixels | how far the person's click is from the square as drawn | depends on the view: the same extension is more scene on a patch seen obliquely or from afar |

Recommended: state the limit in the patch's own coordinates, as a setting of
the rule, and give its default in texels where the reconstruction has a patch
resolution. The plane is extrapolated in the patch's frame, so the error of
the extrapolation grows with the distance in that frame and not with the
distance in the photograph. A limit of `0` is the rule as it is today. The
default's value is open; nothing measured sets it. Beyond the limit the rule
refuses and reports the nearest observation and how far past its border the
pixel is, so a caller can say how much further it would have had to reach.

**What "nearest" is measured in, and whether one observation answers.**

- *Photograph pixels from the keypoint* is the plain reading of the
  maintainer's "nearest keypoint(s) on the image" and needs only the
  keypoints. It prefers a small patch whose keypoint is
  close over a large one whose border is closer, and the small patch is
  then extended further in its own terms.
- *Distance past the border in the patch's own coordinates*,
  `max(|s|, |t|) − 1`, is the amount of extrapolation itself, so the nearest
  by this measure is the one extended least. It needs the ray met with each
  observation's plane first, which the rule already does for each
  observation in the image that it reads as a flat square.
- *One or several.* One observation gives an answer a person can inspect,
  which is what the rule's pick is today. Several combined (a mean of
  their positions, or a plane fitted through their patches) is smoother as
  a pixel moves and has no single observation to report. The endpoint
  draft leaves the same question open for the front layer
  ([measurement-endpoints.md](measurement-endpoints.md), "Blending").

Recommended: the distance past the border in the patch's coordinates,
because it is the quantity the limit above is stated in, so one number says
both which observation is nearest and whether it is near enough. One
observation or several is left to the maintainer; the direction says
"keypoint(s)".

##### How a measured surface is continued

**Decided, its details open: a measured surface is extended past its
included texels, from its nearest point as it projects into the image.**
The maintainer, on reading the account of today's rule above: "Is this
saying that we don't extend past the surface? I think we should. Not sure
if there's a really efficient way to get it, but imagine drawing the patch
projected onto the image. Now if the keypoint is 2 or 3 pixels from the
surface, we could find the nearest point we rendered on the patch, and
extrapolate the surface to the keypoint." This draft reads "the keypoint"
in that sentence as the pixel being read, the endpoint's or the vertex's
own pixel, and not an observation's keypoint. So, as the maintainer's
direction:

- the rule gives a position past a measured surface's included texels;
- it finds the nearest point of the surface as the surface projects into
  the image, and extrapolates the surface from there to the pixel;
- the distance is thought of in image pixels, "2 or 3 pixels";
- how to compute it efficiently is not settled.

The rest of this subsection is the draft's proposal for the details as it was
written before step 7, which settled each as
"[What step 7 took](#what-step-7-took)" says.

- **Nearest in what measure.** Proposed: the distance in image pixels, in
  the photograph being read, from the pixel to the projection of the centre
  of a texel of the observation's surface that is included and that the
  observation sees. The projection is the one `texel_pixel` makes for one
  observation and one texel
  ([core/reconstruction/measurement-endpoint.md § "The views of an endpoint"](../core/reconstruction/measurement-endpoint.md#the-views-of-an-endpoint)).
  Nearest to a texel's centre and nearest to the outline of the drawn
  texels differ by up to half a texel's size in the image; which is meant
  is open.
- **Holes as well as the outside.** The same step covers a pixel past the
  square's border and a pixel inside the square over excluded texels: in
  both the ray meets no included texel, and the nearest included one is
  looked for.
- **What is extrapolated. Decided, tentatively: the first version holds
  the nearest texel's height.** The draft put "Extrapolate past a measured
  surface by holding the nearest texel's height, with the tangent plane as
  the alternative" to the maintainer, who answered, under "likely": "Start
  with nearest texel's height, we can evaluate the tangent plane later."
  (§ "[Four answers to open points](#four-answers-to-open-points)"). So in
  the first version the surface is continued at the nearest texel's height:
  the pixel's ray is met with the plane through that texel's place parallel
  to the patch's own, and the position is `X_p + s·u + t·v + h·e·n` with
  `h` that texel's height. That needs one texel, it has no step at that
  texel, and it is how the rule already treats the half texel past the
  outermost centres. The other form, the tangent plane, is not part of the
  first version. Its evaluation is listed under
  "[Not in this draft](#not-in-this-draft)" with what the draft had worked
  out for it. Which texel is the nearest is still open (above and below).
- **Not taken: the plane the heights are stated against**, the patch's own
  frame at height `0`, which the draft listed before this direction. It
  does not start from the surface's nearest point, and where the surface's
  edge stands off that plane the position would step there, as Track
  View's picture of a tile does, which "steps at the box"
  ([gui/track-view.md](../gui/track-view.md)).
- **The limit, in pixels or in texels.** The maintainer's earlier
  direction for extending says "a few texels", and this one says "2 or 3
  pixels". The two differ by the size of a texel in the image: `k` texels
  are `k` pixels only where a texel is drawn one pixel wide, more on a
  patch seen large and fewer on one seen small or obliquely. The limit
  recommended above for a flat square is in the patch's coordinates with a
  default in texels. Whether a measured surface's limit is in image
  pixels, the flat square's stays in texels, or one unit serves both is
  open, and so are the defaults.
- **A texel the observation does not see.** Whether a texel whose
  visibility bit the observation has at `0` can be the nearest point is the
  question already open above ("A texel the observation does not see").
  The measure proposed here takes only texels the observation sees.
- **Which observation.** Where several observations' surfaces are near the
  pixel, the distance in image pixels to each one's nearest point is a
  measure of *nearest* beside the two above, and is the one this direction
  uses. Whether it replaces the distance past the border for a measured
  surface is open with that question.
- **One possible way to compute it, not decided.** No render is needed:
  for each candidate observation, project the centre of each included
  texel it sees into the image and take the one nearest the pixel. That is
  at most `R²` projections through the camera model for one observation,
  `R` the surface's resolution, and it is done for every observation in the
  image unless those whose projected square is further from the pixel than
  the limit are left out first. Whether that cost is acceptable where
  every vertex of every edge is read after each edit, and whether a
  faster search is needed, is open; the maintainer names efficiency as
  unsettled.

#### What a vertex reads, with its side flags

The rule reads a pixel and knows nothing of edges: it gives the position
from the nearest square or surface, and it returns every candidate with the
one it picked, as it does today so that a person can see which other
squares held the pixel. A measurement endpoint's reading is that answer. A
vertex's reading is taken from the same candidates, restricted by the
vertex's side flags. The maintainer's sentence on what the flags are for
(§ 2): "if there is only a surface to the left or right, only look for
patches on that side of the edge. If there are both, we ideally find
patches on both sides, that share a point at the edge."

The rest of this subsection is the draft's proposal for that, as it was before
step 8. What was built, and which of its open points were settled how, is under
"[What step 8 took](#what-step-8-took)".

- **One flag set.** Only the candidates on the flagged side of the edge are
  looked at, and the vertex's reading is the rule's pick among them: the
  rule's steps run on that subset of the observations in the image. A
  square on the other side is not taken, whether or not it holds the
  pixel. At the end of a near surface this leaves out the far surface's
  squares, which lie past the edge in the photograph, where the rule alone
  would answer with one of them that holds the pixel. Where no candidate on
  the flagged side is within the limit, the vertex has no position, and
  the reading says so and gives the unrestricted candidates beside it.
- **Both flags set.** The candidates of each side are looked at
  separately, and the reading gives each side's pick. Ideally the two are
  one place, the point the two surfaces share at the edge. Each is a plane
  or a surface extrapolated to the vertex, so the two need not agree.
  Open: what the reading returns as the vertex's one position where they
  differ. The options are the nearer side's; no single position, with both
  reported and the distance between them; and the place nearest the
  vertex's ray on the line where the two extended planes meet, which is
  not a candidate of the rule. Proposed until that is chosen: both picks
  and the distance between them are always reported.

Every vertex has a tangent (§ 2), so no vertex is read without its flags for
lack of a direction, and every vertex has at least one flag set (§ 2), so
every vertex's reading is restricted by side. An earlier version of this
draft had a third case, a vertex with both flags clear read with no
restriction, as the rule alone reads a pixel. That case is gone: every
vertex's reading is restricted by side. The offer of a tangent from a
neighbour in another image (§ 6) still reads the neighbour's pixel by the
rule alone; that is the offer's own choice and not the vertex's reading.

**Which side a candidate is on**, proposed with its details open. A
candidate is an observation in the vertex's own image, and its square is
centred on the anchor, a point on the keypoint's ray, so the square's centre
is seen at the observation's keypoint
([core/reconstruction/measurement-endpoint.md § "From the pixel to a texel"](../core/reconstruction/measurement-endpoint.md#from-the-pixel-to-a-texel)).
The candidate is on the right of the edge at a vertex `v` where its keypoint
`k` has `tx · (k.y − v.y) − ty · (k.x − v.x) > 0`, with `(tx, ty)` the
tangent stored at `v`, and on the left where that is negative (§ 2). "On
that side" is therefore by the line through the vertex along its stored
tangent, in the vertex's own image; it needs no neighbouring vertex and does
not change with the reconstruction. A keypoint exactly on the line is on
neither side and is not taken under a restriction. Where the observation has
no anchor or no inline keypoint, that spec centres the square on the point
itself, and `k` is then the pixel the point projects to. Open:

- *The line or the polyline.* The test above is against the straight line
  through the vertex along its stored tangent. A candidate some way along an
  edge that curves can be on one side of that line and on the other side of
  the polyline. Testing against the nearest segments of the polyline follows
  the edge as drawn and costs a definition of side near a turn; only the
  segments between vertices in `v`'s image are lines in it, so such a test
  could read no further than those.
- *The keypoint or the place the ray meets.* The keypoint is the centre of
  the square. The place where the vertex's ray meets the extended square
  is at the vertex's own pixel, on the edge, so it cannot give the side.
  The projected outline of the square could: a square that lies across the
  edge is partly on each side, and whether it counts for the side its
  centre is on, for both, or for neither is open.
- *How far along the edge.* A restriction by side takes any candidate on
  that side within the rule's limit; nothing here uses the neighbouring
  vertices' flags.

**The rule itself is unchanged by the flags.** They are an input of the
vertex's reading, with the vertex's tangent, and not of the rule that reads
an image and a pixel, which takes no edge and no direction. A measurement
endpoint has no flags and no edge: its reading, its candidates and its
refusals are what the rule gives, and nothing in this subsection changes a
measurement's reading. Whether a measurement endpoint placed on a rim should
be able to state a side as well is not proposed.

**Open: whether the rule returns the extended candidates beside a square
that holds the pixel.** Proposed: every observation in the image whose
square or surface, extended by the limit, the pixel's ray meets, each with
its position, its depth and how far it was extended, beside any square that
holds the pixel. It has two uses: a vertex's restriction by side chooses
among them, taking an extended candidate on a flagged side over a square on
the other side that holds the pixel, and the second option for the rule's
pick below needs them. Its cost is open: today a pixel in one square is
answered with no ranking and no stored reading read.

**Open: the rule's own pick where a far square holds the pixel.** A
measurement endpoint placed on a rim meets this case. A vertex flagged
only on the near surface's side does not, by the restriction above. A
vertex's reading runs the rule on the candidates of one side at a time, so
it meets the case only where a far square and a near one are on the same
side of the line through the vertex. Two options:

- *A square that holds the pixel answers*, as step 2 states. Every reading
  that exists today is unchanged. At a rim the endpoint resolves to the far
  surface wherever the near surface's square stops short of the pixel, as
  it does today.
- *The front layer is formed over every candidate, extended ones included.*
  At a rim the near surface answers. A pixel that today resolves to a far
  square, with a near square within the limit, would then resolve to the
  near one, so some readings that exist today would change, and a pixel in
  one square would no longer be answered without looking at the squares
  around it.

**Not chosen: a second rule for vertices.** The alternative was to leave
the endpoint rule as it is, with an endpoint outside every square still
refused, and to read a vertex by a separate, looser rule that shared the
candidates, the ray's meeting, the depth and the front layer with it. Its
reason was the effect on the measurement scale, which is kept above as an
open question on that reader.

#### What the rule reports, its names and its readers

**What the rule reports.** So that a reader can tell an extrapolated position
from one inside a square, each candidate carries what it carries today, the
point and the observation, `(s, t)`, the position, the depth and its standing,
and in addition: how far past the border it went, in the unit of the limit,
`0` inside a square, with `(s, t)` outside `[−1, 1]` where it is extended; and
whether a measured surface was continued, from which texel, and how far
from the pixel that texel projects in the image. A refusal for a
pixel past the limit names the nearest observation and its distance past the
border. Where a pixel has an answer on each of two surfaces, as at a
crease, the two are two of the candidates.

**Names.** None is proposed. The limit would be a field of
`MeasurementEndpointOptions`, and the new parts of a candidate and of the
refusal are to be named when the change is built. The glossary's entry for
*resolve* says the observation's square holds the pixel
([GLOSSARY.md § "Measurements"](../GLOSSARY.md#measurements)), so the entry
would be reworded. `resolve_measurement_endpoint` and its types are named
for a measurement's endpoint; whether they keep those names once an
annotation's vertex is read by them is part of the naming.

**What reads a vertex's position.** The 3D view draws an edge through its
vertices' positions (§ 6), the viewer projects a neighbour's position into a
vertex's image to offer a tangent (§ 6), and a reader could set a vertex's
candidates beside each other. Nothing in this draft uses the positions
inside a step (§ "[Not in this draft](#not-in-this-draft)").

**What it would change in the standing specs**, when it is built:

- [core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md):
  the opening paragraphs, which say a pixel no square holds is refused;
  § "[Rust API](../core/reconstruction/measurement-endpoint.md#rust-api)"
  (`EndpointCandidate`, whose `patch_coords` are stated as inside
  `[-1, 1]²`, `EndpointRefusal::NoCoveringSquare` and
  `MeasurementEndpointOptions`);
  § "[From the pixel to a texel](../core/reconstruction/measurement-endpoint.md#from-the-pixel-to-a-texel)"
  and its § "On a measured patch surface", where a miss is not a candidate;
  § "[Parameters](../core/reconstruction/measurement-endpoint.md#parameters)";
  § "The views of an endpoint" by the answer to its open question; the
  Python bindings and the tests; and
  § "[Occlusion at an edge](../core/reconstruction/measurement-endpoint.md#occlusion-at-an-edge)"
  if the rule's pick changes.
- [GLOSSARY.md § "Measurements"](../GLOSSARY.md#measurements): the entry for
  *resolve*.
- By the answers to their open questions:
  [core/reconstruction/measurement-scale.md](../core/reconstruction/measurement-scale.md),
  [core/analysis/reconstruction-alignment.md § "Correspondences by points"](../core/analysis/reconstruction-alignment.md#correspondences-by-points-cross_triangulationrs)
  and [gui/annotation-view.md](../gui/annotation-view.md).

## 9. Annotation View and the one selection

**Decided by the maintainer, as a direction.** After the bench part of step
4 was built with no panel for an edge, the maintainer said: "I suspect we'll
want to put annotations and measurements together in the same panel. Have
Measurement View become Annotation View, and then have 1 selection from the
union of annotations and measurements". Two things are decided by that:

1. The Measurement View panel becomes the Annotation View panel, and shows
   annotations as well as measurements: edges now, other kinds when the
   section has them.
2. There is one selection, drawn from the union of the stored annotations
   and the stored measurements. At most one of them is selected at a time.

The words are "I suspect", so both are recorded as the direction decided,
and may still change. The maintainer has since answered the four questions
this section asked, and
"[The answers to questions 12 to 15](#the-answers-to-questions-12-to-15)"
below records what each answer decides. Everything else in this section is
this draft's proposal, each part open for the maintainer to change. The
decision answers
one point that § 6 and question 7 left open, whether an edge has a panel,
and puts the other, a commit on request or with each step, in the terms of
the panel's Auto-Commit. It changes choices that the built parts of
step 4 made. "[The panel steps](#the-panel-steps)"
in the step plan gives the pull requests and names each of those choices.
Of this section, the one selection is built (panel step P1,
§ "[The one selection](#the-one-selection)"), and so are the panel's rename
(panel step P2, § "[The panel](#the-panel)"), the edge in the panel (panel
step P3, in the same section), and Auto-Commit and the **Label** field for an
edge (panel step P4, in the same section). The controls that change a vertex
are in Image Detail (step 5).

### The answers to questions 12 to 15

This section's four questions, 12 to 15 under
§ "[Open questions](#open-questions)", were put to the maintainer, who
answered them in order:

> Annotation view is the panel. Maybe you find a better name.

> Refuse the old wire name, no cruft from back compat.

> Both kinds

> Choose the order, whichever seems best

Each is taken up where its subject is, and what the maintainer's words do
not reach is written there as this draft's proposal:

1. **The word *annotation* in the viewer (question 12).** Annotation View is
   the panel's name. On whether a measurement is spoken of as an annotation
   the maintainer has since decided, on 2026-12-29: it is one
   (§ "[The word *annotation* in the viewer](#the-word-annotation-in-the-viewer)").
   The maintainer is open to a better name for the panel, and this draft
   proposes none. That is the one part of the question still open.
2. **The old wire name (question 13).** `measurement_view` is refused, with
   no alias, as the standing rule for a renamed panel has it
   ([gui/panel-layout.md § "Vocabulary"](../gui/panel-layout.md#vocabulary)).
   The cost is accepted: a saved layout that names `measurement_view`, the
   default layout file included, is refused whole, and a viewer that finds
   such a default file starts on the stock grid
   (§ "[The panel](#the-panel)").
3. **Auto-Commit for an edge (question 14).** One Auto-Commit setting covers
   both kinds, the measurement items and the annotation items. The answer
   does not say whether the setting is ticked at launch for an edge. One
   setting has one starting value, and that is the value it has today:
   ticked at launch (`measurement_auto_commit: true` in `AppState::new`).
   This follows from the one setting and is not a separate decision. That an
   edge of one vertex stays on the bench, because it cannot be committed,
   stays this draft's proposal (§ "[The panel](#the-panel)").
4. **The order of the panel steps (question 15).** The maintainer left the
   order to whoever builds the steps. The order chosen is P1, the one
   selection; P2, the rename; P3, the edge in the panel; and P4, Auto-Commit
   and the fields for an edge; all four before step 5. The rename may land
   before the panel shows an edge. This order is this draft's choice and not
   the maintainer's decision
   (§ "[The panel steps](#the-panel-steps)").

### The panel and the two selections before the panel steps

Read from the code on the branch of the bench part of step 4, before any
panel step. Panel step P1 has since replaced the two selections with one, so
the paragraphs "The two selections", "The focused item" and "On the wire"
below, and the table between them, describe the code as it was then, and
"What does not change" and P1's entry say what it is now. Panel step P2 has
since renamed the panel, and the paragraphs below give it its present names.
Panel step P3 has since built the edge in the panel, so "What it shows" and
"What raises it" describe the panel before that step, and P3's entry says what
it is now. Panel step P4 has since made Auto-Commit cover an annotation item, so
"Auto-Commit" describes the setting before that step. The other paragraphs still hold.

**The panel.** It is the dock tab `Tab::AnnotationView`
([`dock.rs`](../../crates/sfm-explorer/src/dock.rs)), titled `Annotation
View` by `Tab::title`. Its name on the wire and in a layout file is
`annotation_view`, given by `Tab::wire_name` in
[`layout.rs`](../../crates/sfm-explorer/src/layout.rs). It is the seventh
entry of `Tab::ALL`, which is the order of the Panels menu, after Track
View. Its default group (`GROUPS`) is Track View, Annotation View, Camera
Intrinsics and Colour Model, and where none of that group is open its home
is the right edge with a share of 0.33 (`Tab::home`). The code is the module
[`annotation_view.rs`](../../crates/sfm-explorer/src/annotation_view.rs),
the struct `AnnotationView`, with its tests under `annotation_view/`, and
its spec is [gui/annotation-view.md](../gui/annotation-view.md).

**What it shows** (`AnnotationView::show`). With no reconstruction loaded,
one line. Otherwise the **Edit** box, and under it one of three things: the
focused measurement item, where the focused item is a measurement on the
selected node's bench (`AppState::focused_measurement_label`), with the
toolbar, the header's fields and the endpoint blocks; else the selected
stored measurement, read-only; else a line saying that none is selected and
a list of the reconstruction's measurements as links. It reads nothing of an
annotation: with an edge selected or an annotation item focused it shows
what it would show without them.

**What raises it.** A double-click on a Measurements row of the Scene tree
and *Edit on Bench* in its menu (`app::apply_measurement_open`), a
double-click on a Bench Measurements row
(`AppState::edit_bench_item_at`, which returns without a raise for an
annotation item), and *New Measurement from Here*
(`AppState::start_measurement_here`).

**The two selections.** `AppState` in
[`state.rs`](../../crates/sfm-explorer/src/state.rs) held
`selected_measurement: Option<MeasurementRef>`, with `selected_endpoint`
for the endpoint of that measurement a click on its block selected, and
`selected_annotation: Option<AnnotationRef>`. The second field's comment
said it was "beside the selected measurement and not instead of it".
Neither `select_measurement` nor `select_annotation` read the other
kind's field, and each left it as it was inside the reconstruction it
selected (`select_recon` cleared a selection of either kind that was in
another reconstruction), so a measurement and an edge of one reconstruction
could both be selected.

| | The selected measurement | The selected annotation |
|---|---|---|
| Set by a click | `click_measurement`: a Measurements row, a link in the panel's empty state, the measurement's line in the 3D view or Image Detail | `click_annotation`: an Annotations row |
| Set by a tool | `select_measurement` | no tool then; `select_annotation` since P1 |
| Set by a step | `put_measurement_on_bench`; a commit, which selects the row written, a commit that Auto-Commit makes included; focusing a measurement item, which selects its origin | `put_annotation_on_bench`; `commit_bench_annotation`, which selects the row written; focusing an annotation item, which selects its origin |
| Cleared by | a Ctrl-click on the selected one (`deselect_measurement`); `clear_selection` with scope `all`; focusing a measurement item that has no origin; a selection that moves to another reconstruction (`keep_measurement_in`); closing its node or *Close All* | a Ctrl-click on the selected one (`deselect_annotation`); `clear_selection` with scope `all`; focusing an annotation item that has no origin; a selection that moves to another reconstruction (`keep_annotation_in`); closing its node or *Close All* |
| Across an edit that renumbers rows | `follow_measurement_rows` | `follow_annotation_rows` |
| Across an undo or a redo | `follow_measurement_step`, through the version's measurement map | `follow_annotation_step`, through the version's annotation map |
| Where the version on screen has no such row | `prune_measurement_selection`, every frame | `prune_annotation_selection`, every frame |

`clear_selection` has the scopes `all`, `camera_image`, `camera_intrinsics`
and `point` (`SelectionScope`), so no call clears the measurement or the
annotation alone. That still holds.

**The focused item.** There is at most one focused item in the viewer, of
any kind (`AppState::focused_item`). Before P1, while a measurement item was
focused, the selected measurement was its origin or none:
`select_measurement` of any other measurement unfocused the item. While an
annotation item was focused, the selected annotation was its origin or none,
in the same way. Neither rule read the other kind's selection.
`select_annotation` left a focused measurement item focused and
`select_measurement` left a focused annotation item focused, and focusing an
item of one kind left the other kind's selection as it was
(`AppState::select_focused_item` in
[`bench.rs`](../../crates/sfm-explorer/src/bench.rs)). An undo or a redo
kept each selection on its focused item's origin where it was there before
the move (`move_cursor` in
[`state/edits.rs`](../../crates/sfm-explorer/src/state/edits.rs)).

**On the wire.** The `selection` block of `get_scene`, which every
selection tool also returns (`render::selection` in
[`mcp/render.rs`](../../crates/sfm-explorer/src/mcp/render.rs)), has
`measurement` (`reconstruction_label`, `measurement_kind`,
`measurement_index`, or null), `measurement_endpoint` (`a`, `b` or null) and
`annotation` (`reconstruction_label`, `annotation_kind`, `annotation_index`,
or null). Before P1, `measurement` and `annotation` could both be set.

**In the Action Log.** `Selected distance #2 in dino` and `Selected edge #2
in dino`; `Deselected measurement`, `Deselected endpoint` and `Deselected
edge` for a Ctrl-click; and `Cleared selection`
([gui/action-log.md](../gui/action-log.md)).

**Auto-Commit.** `AppState::measurement_auto_commit`, ticked at launch,
drawn as a checkbox in the panel's edited-mode toolbar and read and set over
MCP by `get_measurement_auto_commit` and `set_measurement_auto_commit`.
While it is ticked, each step on a measurement item is committed with it,
and the step and its commit are one version (`History::push_pair`). With it
clear, a step is also one version, of the bench alone
(`History::push_bench`). An annotation item is committed only by
`commit_bench_annotation`
([gui/bench.md § "Annotation items"](../gui/bench.md#annotation-items)).

### The panel

The first paragraph below and the cost that follows it are decided, and so
is the one Auto-Commit setting for both kinds. Every other paragraph is a
proposal. The rename is built (panel step P2), and so are the panel's states,
the first body for an edge, the **Edit** box for an edge, the toolbar's
*Commit*, *Discard* and *Rename*, and the raises (panel step P3), and
Auto-Commit and the **Label** field for an edge (panel step P4); their entries
under § "[The panel steps](#the-panel-steps)" say what each took for each point
left open here. Where a paragraph below says "today", it means the code before
those steps.

**The title is `Annotation View`**, which is the maintainer's name for it,
**and the name on the wire is `annotation_view`, with the old name
refused.** Decided
("[The answers to questions 12 to 15](#the-answers-to-questions-12-to-15)").
A panel's wire name is its title, lower-cased and joined with
underscores
([gui/panel-layout.md § "Vocabulary"](../gui/panel-layout.md#vocabulary)),
so the title fixes the name. If the panel is given a better name, its wire
name follows that title in the same way.

The rename is built (panel step P2). What it costs, from the code. One
function gives a panel its name and one reads a name back: `Tab::wire_name`,
and `Tab::from_wire_name`, which compares a name with each panel's exactly.
The layout file's reader (`tab_from_json`), the `panel_name` argument of every
MCP tool (`Args::panel` in
[`mcp/tools.rs`](../../crates/sfm-explorer/src/mcp/tools.rs)) and the
argument's schema (`panel_name_schema`, an enum built from `Tab::ALL`) all go
through those two. So changing one string renamed the panel in a saved layout,
in `get_window_layout` and `set_window_layout`, and in the `panel_name` of
`show_panel`, `hide_panel`, `screenshot`, `get_widgets`,
`click`, `hover`, `drag`, `scroll` and `press_key`. After it:

- *A saved layout that names `measurement_view` is refused whole*, with
  `unknown panel "measurement_view"` and the list of the panels. Any layout
  saved with the panel open names it, the default layout file
  `~/.sfm-explorer-default-layout.json` included. A viewer that finds such a
  default file starts on the stock grid and writes one failed row saying
  why, which is also shown on the status line
  ([gui/panel-layout.md § "The default layout file"](../gui/panel-layout.md#the-default-layout-file)).
  The person arranges the panels again and saves, or replaces the name in
  the file by hand. `LAYOUT_VERSION` does not change, since a panel's name
  is a value and not part of the document's shape.
- *An MCP call with `panel_name: "measurement_view"` is refused*, in the
  sentence that lists the panels.

That is what the standing rule prescribes: "a name no panel carries is not an
alias for one", and the layout tests hold a case for it, "A renamed panel's
old name refuses the whole file", which covers this panel's old name beside
those of the panels renamed before it (`point_track` and `track_edit`, now
`track_view`, and `background_task`, now `background_tasks`). Reading the old
name as the new one would be a few lines in `Tab::from_wire_name`. It is not
done: it would make this panel the one whose old name is read, which
[STANDARDS.md § "A convention has no documented exceptions"](../STANDARDS.md#a-convention-has-no-documented-exceptions)
rules out, and the other way to keep old layouts loading, a change of the rule
for every renamed panel, was put to the maintainer as question 13. The answer
keeps the rule: "Refuse the old wire name, no cruft from back compat." The two
refusals above are the cost of the rename, and it is accepted.

**The code and the spec were renamed with the panel**: `Tab::AnnotationView`,
the module `annotation_view.rs` with its tests under `annotation_view/`, the
struct `AnnotationView`, and the spec `gui/annotation-view.md`. Counted in the
viewer's source before the rename, tests included: the variant was written as
`Tab::MeasurementView` in 10 places outside the tests; `MeasurementView`
appeared 105 times in 16 files; and the title `Measurement View` appeared 97
times in 36 files, 13 of those lines in the MCP tool catalog's descriptions.
The `ui_basic` tests named the panel 18 times by its title and 16 by its wire
name. 83 links in 30 files pointed at `measurement-view.md`, this draft's own
included, 8 of those files Rust sources whose comments cite the spec. The
module is 2,704 lines and nearly all of it is the distance measurement's body.
The rename moved the files and changed the names and nothing else. Proposed:
the step that adds the edge's body puts it in a submodule,
`annotation_view/edge.rs`. Whether the distance body then moves to a submodule
of its own is left to that step.

**The placement does not change**: the same group, the same home and the
same place in the Panels menu.

**What the panel shows.** The **Edit** box first, as now. It is ticked
exactly when the focused item is a measurement or an annotation on the
selected node's bench. Under it:

| The state | The panel shows |
|---|---|
| A stored measurement selected, the box clear | What Annotation View shows today, unchanged |
| A measurement item focused | The edited mode of today, unchanged |
| A stored edge selected, the box clear | The edge's header and its vertices, read-only (below) |
| An annotation item focused | The item's toolbar and header, and its vertices (below) |
| Neither selected | One line saying so, then the reconstruction's measurements and its edges, each listed as the Scene tree lists it, as a link that selects it |

Because there is one selection and at most one focused item, these states
exclude each other, and the panel never has to choose between a measurement
and an edge.

**The first body for an edge** shows what exists and no more:

- *The header*: the kind and index (`Edge #2`), the reconstruction's label,
  and the edge's label.
- *A count line*, as the Scene tree row has it: `3 vertices in 2 images`.
- *One row per vertex*, in the edge's order: its index, its image's name,
  its pixel, its tangent as the two numbers the file stores, and its flagged
  sides in words (a surface on the left, on the right, or on both). These
  are the fields `get_annotation` returns for a vertex.
- A click on a vertex row selects the vertex's image and asks Image Detail
  to reveal the pixel, as a click on an endpoint block does (G1, G5), and a
  double-click enters camera view through the image, turned toward the
  pixel (G2, a pixel of an image). Image Detail draws the selected edge, so
  the photograph has a mark at that pixel (step 5, the drawing half). The
  viewer also holds a selected vertex of the focused edge item, as it holds a
  selected endpoint, for the toggles of step 5, which built it.

What the body does not have, and the step that brings each:

- *A crop of the photograph around each vertex*, with the tangent's arrow
  and the ticks of the flagged sides, as an endpoint block has its crop with
  a cross. It comes with step 5, whose drawing half has written the drawing of
  the arrow and the ticks for Image Detail and has not added the crop.
- *Each vertex's 3D position*, the point it is read on, and a refusal's
  sentence. Built in step 8, in the vertex's row.
- *Framing the edge in the 3D view* on a double-click of its row, as a
  measurement's endpoints are framed. Built in step 9.

The row for a measurement has a reading and the header a median line; an
edge has neither, since it states no quantity.

**The Edit box for an edge**, on the measurement's model. Ticking it with a
stored edge selected puts the edge on the bench and focuses it
(`put_annotation_on_bench`). Ticking it with nothing selected focuses the
most recently focused measurement or annotation item still on a bench.
Clearing it unfocuses the item and leaves the selection. A double-click on
an Annotations row, and *Edit on Bench* in its menu, do what a tick does and
raise the panel beside the tree through `show_panel_beside`, and a
double-click on a Bench Annotations row focuses the item and raises the
panel; today both raise nothing. With an annotation item focused the panel
shows:

- *The toolbar*: **Auto-Commit**, *Commit*, *Discard* and *Rename*, as for a
  measurement item.
- *The header*: the item's label on the bench and its node; where it came
  from, `From Edge #2: Commit replaces it` or `From no stored row: Commit
  adds it as a new row`; and the edge's own label in a **Label** field.
- *The vertex rows*, read from the item. The controls that change a vertex
  (its image and pixel, its tangent, its flags, removing it, reversing the
  edge) are added as the viewer has each step to call; the third part of
  step 4 built those steps with their tools. All but the reversal are gestures
  and controls in Image Detail (step 5). Whether any of them is also a field in
  the panel is open.

**Auto-Commit for an edge.** Decided: the panel has one Auto-Commit, the
setting it has today, and it applies to an annotation item as it applies to
a measurement item ("Both kinds", the answer to question 14). The answer
does not speak of the starting value. One setting has one starting value,
so for both kinds it is the one the setting has today, ticked at launch;
that follows from the one setting and is not a separate decision. The
cases below are this draft's proposal for what the one setting
does with an edge. While it is ticked, a step on an edge item is committed
with it, in the step's own version, when the item as the step leaves it can
be committed. A stored edge has at least two vertices and the commit
refuses fewer, so:

- *A new edge of one vertex stays on the bench alone.* The step that adds
  its second vertex is the first one committed, and that commit appends the
  row. Until then the panel shows *Commit* greyed with the commit's own
  sentence and a line under the toolbar saying that the edge is not
  committed and why, as it does for a measurement item whose commit is
  refused. Proposed: for this case the line is drawn in the ordinary text
  colour and not the error colour, since every new edge passes through it.
- *A step that leaves a committed edge with one vertex*, the removal of one
  of its two, stands on the bench alone. The stored row keeps its two
  vertices, and the panel shows *Commit* greyed and the line, until a vertex
  is added, which is committed, or the stored edge is deleted.
- *Every other step* (a vertex added, moved or removed with two or more
  left, a tangent, the flags, a reversal, the label) is committed in its
  own version, as a measurement's steps are.
- *The other refusals* are the measurement's: a camera model proposal open
  on the node leaves the step on the bench, and a busy node or a view-only
  bench refuses the step itself.
- *Ticking the box* commits what the focused item holds uncommitted, of
  either kind, where it can be committed.

The one setting answers, in the panel's terms, the point § 6 and question 7
left open as "commit on request or with each step": each step is committed
while the box is ticked, and committed on request while it is clear.
§ 6 used to give
the length of the undo list as a reason against committing each step. That
reason does not hold: a step on a bench item is one version whether it is
committed with it or not, so the Edit History has one entry per vertex
either way. What differs is that the node is marked dirty from the second
vertex on and that a half-drawn edge is in the reconstruction, and so in a
save made then, which is also true of a measurement started with endpoint B
not placed.

The parts of step 4 already built chose otherwise, and panel step P4 has
changed them. The
bench part (pull request 1981) committed an edge item only by
`commit_bench_annotation`, and its `create_bench_edge` did not read the
setting. The third part of step 4, the tools for the other steps (pull
request 1985), was built on the same choice. With the one setting those step
tools follow it
as the measurement item's step tools do. Proposed: each reply carries
`auto_commit`, `committed` and, where the commit was refused,
`commit_refused`. The box is ticked at launch, so a caller that wants to
build an edge on the bench and commit it once clears the box first. The
setting is read and set over MCP by `get_measurement_auto_commit` and
`set_measurement_auto_commit`, which keep their names, since nothing but
the panel is renamed.

**Creating an edge**, in outline. An edge is started where its first vertex
is named, in Image Detail, as a measurement is started by *New Measurement
from Here*. The entry, its gesture, and what the first vertex has for a
tangent and flags are step 5's. The panel's part: starting an edge raises
Annotation View beside the panel the gesture was made in
(`show_panel_beside`, G9), the header says `From no stored row`, and with
Auto-Commit ticked the row appears with the second vertex. The wire's
`create_bench_edge` starts one without the raise, as it does today.

**Deleting an edge**, in outline. It stays what the bench part built: a
direct edit from the Annotations row's menu and `delete_annotation`, with
no button in the panel, as a measurement has none. An item whose row was
deleted stays on the bench with no row, the panel shows *Commit* for it,
and with Auto-Commit ticked its next step adds the edge back as a new row
where the item has two or more vertices, as a measurement item's does.

### The one selection

Each paragraph below is a proposal, but for the two that name the decision of
2026-12-29. Panel step P1 built them, but for the
edge's link and the vertex row, which panel step P3 built, and for those two,
which panel step P5 built; P1's entry under
§ "[The panel steps](#the-panel-steps)" says what it took for each point left
open here. Where a paragraph says "today", it means the code before P1.

**The state is one value that holds either kind**:

```rust
/// What Annotation View shows with its Edit box clear: one stored
/// annotation of the selected reconstruction, of either kind.
pub(crate) enum AnnotationRef {
    Measurement(MeasurementRef),
    Edge(EdgeRef),
}

// on AppState, in place of a field per kind
pub(crate) selected_annotation: Option<AnnotationRef>,
pub(crate) selected_vertex: Option<SelectedVertex>,
```

`AppState::selected_measurement()` and `AppState::selected_edge()`
read the value where only one kind is wanted, so the code that draws a
row as selected and the measurement layers need no other change.

**One selected vertex, for both kinds.** The decision of 2026-12-29: the
selected endpoint of a distance and the selected vertex of an edge are one
state, an index into the annotation's vertices, with one set of rules. A
distance's endpoint a is its vertex 0 and b its vertex 1. The vertex is of the
focused annotation item, or of the selected annotation where none is focused
([gui/bench.md § "The selected vertex"](../gui/bench.md#the-selected-vertex)).

**Selecting one replaces the other.** `select_measurement` and
`select_annotation` each set the one value, so selecting a measurement
while an edge is selected leaves the measurement selected and no edge, and
the reverse. Each still selects its reconstruction and nothing else: no
image, no point, and no view moves. Everything that selects one today does
this, since each goes through one of those two calls: a click on a row, a
link in the panel or a measurement's line, `select_measurement`, a put on
the bench, and a commit, which selects the row it wrote.

One consequence can be seen in the views. They draw the selected
measurement and, with *Show all measurements* off, no other stored one. So
selecting an edge stops the measurement that was selected from being drawn,
which today stays drawn.

**A Ctrl-click** on the selected measurement or the selected edge clears
the selection, as now. On one that is not selected it selects it, which
replaces a selection of the other kind.

**`clear_selection`** with scope `all` clears the one selection, as it
clears both today. No scope is added for it.

**A tool selects an annotation**: `select_annotation`, taking
`reconstruction_label`, `annotation_kind` and `annotation_index` as
`get_annotation` does and answering the `selection` block. No tool selects
one today, and an agent needs it to bring an edge into the panel without
putting it on the bench.

**Across edits, undo and redo the selection follows the row map of its own
kind.** A version keeps a measurement map and an annotation map, and they
stay two maps. A measurement delete, an annotation delete and an image
delete each move or clear the selection only where it is of the kind whose
rows they renumber: an image delete renumbers both kinds, and the selection
follows the one map that is its own. The viewer's image sort moves the
selection of neither kind today, and that stays. An undo or a redo carries
the selection through the step's map for its kind, and the frame's prune
clears it where the version on screen holds no such row. These are today's
`follow_*_rows`, `follow_*_step` and `prune_*_selection`, each acting only
on a selection of its kind.

**The focused item keeps the selection with it, for both kinds at once.**
While a measurement item or an annotation item is focused, the selection is
that item's origin, or none. So:

- focusing an item of either kind selects its origin, or clears the
  selection where it has none, whichever kind was selected before. Today
  focusing an annotation item leaves a selected measurement selected, and
  the reverse;
- selecting any stored measurement or edge other than the focused item's
  origin unfocuses the item. Today selecting an edge leaves a focused
  measurement item focused, and the reverse;
- across an undo or a redo the selection stays on the focused item's origin
  where it was there before the move, as today, by one rule in place of
  two.

A focused track is not changed by this. It keeps the selected point with
it, and the selection of a measurement or an edge is left alone while a
track is focused, as the selected measurement is today.

**`get_scene`'s `selection` names the one selected annotation once**, as
`annotation`, with its `annotation_kind` (`distance` or `edge`) and its
`annotation_index` within that kind, and the selected vertex of either kind as
`vertex`, its index. This follows from the decision of 2026-12-29. It replaces the
block P1 left, whose `measurement`, `measurement_endpoint` and `annotation`
kept the two kinds apart.

**The Action Log's texts stay**: `Selected distance #2 in dino`, `Selected
edge #2 in dino`, `Deselected measurement`, `Deselected endpoint`,
`Deselected edge`, `Cleared selection`. Selecting one kind while the other
is selected writes the one `Selected …` row and no `Deselected …` row, as
selecting a point while another point is selected does. The rename changes
the rows that carry the panel's title, such as `Opened Annotation View
panel`. `Auto-Commit on` and `Auto-Commit off` stay. A step on an edge item
that is committed with it is labelled as a measurement's is, the step's
text followed by ` and committed edge #2 in dino` or ` and added edge #4 in
dino`.

**Against the interaction rules.** The proposal gives no gesture a meaning
of its own. It changes what these rows of
[gui/interaction-rules.md](../gui/interaction-rules.md) say:

- *G1, the opening sentence*, which lists the viewer's one selected item of
  each kind and has "a measurement and its endpoint, a stored annotation"
  as two kinds: they become one, a measurement with its endpoint or a
  stored annotation.
- *G1's table, "A stored annotation"*: a Ctrl-click still clears the
  annotation. The sentence after it, that the selected measurement stays as
  it is, goes, since none can be selected with it. Its targets gain the
  edge's link in Annotation View's empty state.
- *G1's table, "A stored measurement"* is unchanged, and so is the
  sentence that both clicks of a kind go through one `AppState::click_*`
  method.
- *G1's table, "An image"*, gains the vertex row of Annotation View among
  its targets.
- *G2's table, "A pixel of an image"*, gains the vertex row, and names the
  endpoint block of Annotation View.
- *G2's table, "An item on the bench"*: the panel raised is Annotation View
  for a measurement and for an annotation, in place of "none for an
  annotation, which no panel edits".
- *G2's table, "A stored measurement"*: the panel raised is Annotation
  View.
- *G2's table, "A stored annotation"*: put it on the bench, focus its item
  and raise Annotation View on it. No view moves until step 9 draws an
  edge.
- *G1's table, "An endpoint"*, names the panel.

### What does not change

- **The file format.** `measurements/` and `annotations/` stay sibling
  sections, each with its kinds, its counts and its hash, as the maintainer
  decided (§ 1). The decision above is about the viewer's panel and
  selection, and stores nothing. Panel step P7 has since made them one
  section.
- **Core's editable types and the bench.** `EditableMeasurement` and
  `EditableAnnotation` stay two kinds of item with their own steps and
  commits, and the bench's item kinds stay `measurement` and `annotation`.
- **The row maps.** A version keeps its measurement map and its annotation
  map apart, and a `MeasurementRef` and an `EdgeRef` each still name a
  row within its kind.
- **The Scene tree's groups.** Measurements and Annotations stay two
  groups, and Bench Measurements and Bench Annotations two. The tree lists
  what the file holds, section by section, and its groups' names are the
  sections'. Panel step P6 has since made each pair one group,
  *Annotations* and *Bench Annotations*.
- **The MCP tools' names and arguments**, the measurement tools and the
  annotation tools both, but for the panel's name in `panel_name`, the
  additions above (`select_annotation`, and the Auto-Commit fields in the
  replies of the edge's step tools), and the `vertex` argument of the two
  selection tools (panel step P5). Panel step P6 has since made one tool of each
  pair.
- **The Python API.** `SfmrReconstruction.measurements` and `.annotations`,
  the counts, the `sfmtool.bench` functions and `sfmtool.fileio`'s keys are
  untouched: none of them knows of a panel or a selection. Panel step P7 has
  since made the first two one, with the format's names.
- **The measurement's own behaviour in the panel**: its bodies, its steps,
  its drawing and its Auto-Commit are as today.

### The word *annotation* in the viewer

**Decided by the maintainer, 2026-12-29**: "I think we should define a
measurement as a type of annotation, so we don't need the "or" everywhere.
Then, maybe use annotation vertex selection for both the endpoint in a distance
measurement and the poly line vertex in an edge annotation".

An **annotation** is something a person marks in the photographs of a
reconstruction. It has a **kind**, *distance* or *edge* so far. A
**measurement** is an annotation whose kind states a quantity; the distance is
the only one so far. An annotation has **vertices**: an edge has one or more in
order, and a distance has exactly two, which may still be called its endpoints
where the text is about distances alone
([GLOSSARY.md § "Annotations"](../GLOSSARY.md#annotations)).

This replaces the earlier rule, that Annotation View is the panel's name and a
measurement is not spoken of as an annotation. The viewer's selection and its
spec text follow it, and so do the `selection` block of `get_scene` (panel step
P5), the MCP tools, the Scene tree's group and the names of the viewer's modules
and files (panel step P6), and the `.sfmr` format with core's and Python's names
for what it stores (panel step P7). Not changed: core's two editable items on the
bench, the editable measurement for a distance and the editable annotation for
an edge, so `put_annotation` and `commit_annotation` cover the edges
alone. The word has another use that the MCP catalog has to keep apart, a tool's
annotations (§ 1).

The options that were put to the maintainer as question 12, before that decision:

1. *The panel's title is a name and defines nothing.* *Annotation* keeps
   its one meaning, the section's. The panel is named for one of the two
   things it shows, and its spec says in its first paragraph that it shows
   the stored annotations and the stored measurements. Nothing else is
   renamed. The cost is a title that names less than the panel holds.
2. *In the viewer's wording, a measurement is an annotation that states a
   quantity.* The glossary takes the wider sense for the viewer's prose and
   the narrower stays the section's and the code's. Then two senses of the
   word are in use beside the catalog's, and each sentence has to show
   which it means.
3. *The wider sense everywhere in the viewer*: one Scene tree group with
   the measurements and the edges under it, and tools and fields renamed to
   match. This is the largest change, it renames tools on the wire, and it
   sets the viewer's words against the file's sections, which stay two.

The answer then was "Annotation view is the panel. Maybe you find a better
name.", which this draft took as option 1. The decision of 2026-12-29 is the wider
sense of options 2 and 3. The renaming of option 3, for the tools
and the groups, is panel step P6.

The maintainer is open to a better name for the panel, and this draft
proposes none. That is the one part of question 12 still open.

## Not in this draft

- **A type for an edge.** The first version stores the polyline and each
  vertex's tangent and side flags; a type is a possible future addition
  (§ 2).
- **Segmentation boundaries and segmentation region labels**, two further kinds the
  maintainer has named (§ "[Two further kinds of annotation](#two-further-kinds-of-annotation)").
- **A check that a stored tangent agrees with the order of the vertices.**
  Postponed by the maintainer: "We will want some kind of consistency check,
  but let's postpone it until we have real examples of data to work with."
  (§ 2). The first version therefore accepts a tangent that points against
  the order of its edge's vertices, and a vertex where the polyline doubles
  back, which the maintainer's earlier sentence said to detect and not
  refuse. What the draft had worked out, kept for when the check is designed
  and decided by nothing here: from the file alone, at a vertex `v` with
  tangent `t` whose next vertex `n` is in the same image, `t · (n − v) < 0`
  says the tangent points away from the next vertex, and likewise against
  the vertex before; a neighbour in another image can be compared only
  through its projected position, which depends on the reconstruction;
  doubling back can be found by a bound on the turn between the two segments
  at a vertex, for which 150° was suggested with nothing measured behind it;
  and a disagreement can be reported, as a value a caller reads, a warning
  colour in Image Detail and a `WARNING:` line of `sfm inspect`, or refused.
- **The tangent plane past a measured surface.** Postponed by the
  maintainer: "Start with nearest texel's height, we can evaluate the
  tangent plane later." (§ 8, "How a measured surface is continued"). The
  first version holds the nearest texel's height. What the draft had worked
  out for the other form, kept for that evaluation and decided by nothing
  here: the surface is continued on the plane through the nearest texel's
  place with the surface's slope there, taken from
  `PatchSurfaceHeights::slope_at` a little inside the border, since it
  gives `0` across the clamped half texel; it follows a sloped or curved
  surface better than a held height; over two or three pixels a slope adds
  little, and it is the part most sensitive to noise in the outermost
  texels. The held height's error past a surface is measured in
  [core/reconstruction/measurement-endpoint.md § "Past a measured surface"](../core/reconstruction/measurement-endpoint.md#past-a-measured-surface),
  which is what the evaluation would compare with.
- **Detecting edges automatically**, in a photograph or from the patches.
- **A stored 3D curve.** § 8 reads each vertex's position against the
  reconstruction as it stands, by the endpoint rule; nothing of it is
  written to the file, and the reading is taken again after every edit.
- **Triangulating an edge across photographs.** An edge may have vertices in
  several photographs (§ 3), and each vertex is one pixel in one image, read
  by itself (§ 8). Nothing says that two vertices, of one edge or of two,
  are the same place of the scene, and nothing intersects the rays of a
  crease marked in several photographs or joins two stored edges into one.
- **Using edges, or their vertices' positions, inside any step**: the
  masked-plane normal, the placement of keypoints, Fill Surface Gaps, a
  flood fill, the bundle adjustment. The edges are a stated answer to check
  steps against.
- **A score** of a step against the edges, and any threshold.
- **The corner kind** and any other kind beyond the edge; the section is
  only shaped to take them.
- **Annotations in a recording of an editing session**
  ([session-recording.md](session-recording.md)), which names a stored
  measurement by its endpoints and would need the like for an edge.

## Open questions

1. The names not yet decided: `annotations/`, `edge`, `edge_vertex_count`,
   `annotations_xxh128`, `vertex_counts`, `vertices_xy` and `labels`; the
   names of the code (`AnnotationsData`, `EdgeAnnotationsData`, the Python
   keys, getters and arguments); the wire fields; and the element type of
   the flags' entry (`uint8` proposed). Decided: `annotation_edge_count`,
   and, tentatively, the entry names `image_indexes`, `vertex_tangents_xy`
   and `vertex_sides_left_right` (§ 1).
2. The tangent's entry (§ 1): `float32` or a smaller type, and the tolerance
   on its length (`1e-5` suggested). That each vertex stores a unit tangent,
   and that it is required, are decided (§ 2).
3. The least number of vertices a stored edge has (built as two, also after an image
   is dropped), whether two neighbouring
   vertices may be at one pixel of one image, and whether a polyline may be
   closed.
4. Whether and how a file says where there is no edge (recommended: not in
   the first version).
5. The format version: 22, or version 21 in place under the rule for a
   version no release wrote.
6. What `sfm inspect` prints, whether it counts the vertices by their
   flags, and whether the measurements get a line too.
7. The editing (§ 6). Decided: the tangent is entered in Image Detail by a
   handle at the vertex, or worked out by the viewer; edges are shown in the
   3D view; an option shows or hides them; and a second option, on by
   default, shows or hides the tangents as small arrows and the flagged
   sides. Open: shared code with the editable measurement; the default
   label; how the viewer works out a tangent to offer (proposed: from
   neighbours in the vertex's image, then from a neighbour projected into
   it), which approximation it offers within a run of vertices, and whether
   an offer follows the neighbours while the item is on the bench. Decided
   (step 5): the gestures in Image Detail, and that the first vertex of a new
   edge has both flags set, drawn before the press; the two toggles that set
   the flags; that an edge is continued in another photograph by showing it and
   placing on; and a small sign, not drawn yet, at a vertex whose neighbour is
   in another image. Open: whether a later vertex's flags carry into another
   image; whether an edge can be reversed; how the
   tangent and the flags are drawn (built as § 6 proposes); whether *Show all
   edges* serves every kind of annotation; the name of the option *Edge vertex
   annotations* (tentative); and the tools. Built in step 9 and open to change: what the
   3D view draws at a vertex with no position (the polyline is broken there), how a
   tangent and a side in the image are carried into the scene (onto the plane
   of the patch each is read from), and the small surfaces and their size
   (§ "[What step 9 took](#what-step-9-took)"). Decided since, as a
   direction: an edge is shown in the panel that shows a measurement,
   renamed Annotation View, and one selection holds either (§ 9). That
   answers "a panel or none", which this question held, and turns "commit
   on request or with each step" into question 14, since answered.
8. A dropped image (§ 7). Decided, tentatively: a vertex in a dropped image
   is switched to a different image, and dropped if none is available. Built in
   step 10 and open to change (§ "[What step 10 took](#what-step-10-took)"): what is
   dropped is the vertex, and an edge left with fewer than two goes whole; which view is
   taken, with one flag and with both; how the tangent is carried and the flags
   tested; an item on the bench; and what the command reports. A
   stored measurement's endpoint in a dropped image moves too, decided on 2026-12-31.

   Also open here: `sfm merge`'s rule for the same edge in two inputs, and
   the commands that write new images, which have to map each tangent.
9. The endpoint rule made more liberal (§ 8), in the rule itself. Decided for a
   flat square on 2026-12-30, and built (step 6): the nearest patch answers, and
   the limit is a fraction of the patch's width, `1/8` by default. The
   maintainer: "Maybe make it a fraction of the patch width instead of in
   texels, so it is independent of the patch resolution". Chosen in step 6, the
   maintainer's to change (§ "[What step 6 took](#what-step-6-took)"): *nearest*
   is that same fraction past the border, one observation answers, the extended
   candidates are not returned beside a square that holds the pixel, what the
   rule reports, and its names. Built for a measured surface (step 7), which is
   continued from its nearest point as it projects into the image, outside the
   square and over holes alike, at that point's height, with the limit a fraction
   of the patch's width (all decided). Settled in step 7, the
   maintainer's to change (§ "[What step 7 took](#what-step-7-took)"): the
   nearest texel is the one whose drawn outline is nearest in the image, included
   and seen by the observation; the distance is measured on the patch from the
   nearest such texel there, with step 6's setting; a texel the observation does not
   see stays a miss; and a flat square and a surface compete by the same
   distance. Settled in step 8, the maintainer's to change
   (§ "[What step 8 took](#what-step-8-took)"): a vertex's reading is given the
   extended candidates of a flagged side beside a square of the other side that holds
   the pixel, at the cost of one more run of the rule, and an endpoint's is not. The
   tangent plane past
   a measured surface is to be evaluated later
   (§ "[Not in this draft](#not-in-this-draft)").
10. What the change means for measurements (§ 8). Chosen in step 6, each the
    maintainer's to change: a square that holds the pixel answers, so no reading
    that existed changed; the measurement scale takes a measurement with an
    extrapolated endpoint and says so; alignment by points takes no extrapolated
    answer; an extrapolated endpoint offers views in other images, within the
    same limit; and Annotation View, the Scene tree row's hover text, the scale's
    reports and the MCP tools say that an endpoint was extrapolated and by how
    much. The limit those rest on is decided: "Maybe make it a fraction of the
    patch width instead of in texels, so it is independent of the patch
    resolution" (2026-12-30). A far square that holds the pixel still answers for an
    endpoint where a near one reaches it only extended; an edge's vertex reads the side
    it flags (step 8).
11. The side flags (§ 2, "[The side flags](#the-side-flags)"). Decided: they
    are stored per vertex; in an image an edge's direction is that of
    increasing vertex index, and right is a driver's right; each vertex
    stores the edge's tangent as a unit vector in the direction the polyline
    is parametrised, and the tangent is required; a check of the tangent
    against the order of the vertices is postponed
    (§ "[Not in this draft](#not-in-this-draft)"); and, tentatively, a
    vertex with both flags clear is not allowed. The earlier decisions
    that the direction at a vertex within the polyline is an approximation
    of the tangent, probably the bisector, and, tentatively, that a
    doubling-back vertex is detected and not refused, stand as quoted; § 2
    gives the draft's reading of their part now. Settled in step 8, the
    maintainer's to change (§ "[What step 8 took](#what-step-8-took)"): a candidate's
    side is its keypoint's, against the line through the vertex along its stored
    tangent; and with both flags set the reading gives both sides' positions, the
    distance between them, and as the vertex's own the one the rule prefers. Open:
    - whether flags would be better per segment than per vertex;
    - the wording of the error for a vertex with both flags clear, and
      whether anything should state that an edge has no surface on either
      side;
    - whether a flag counts a far surface the photograph shows past the
      edge, or only a surface that meets the edge, which the reading does not tell
      apart;
    - whether an edge that curves near a vertex needs the polyline in place of the
      line.
    Decided, for now: a square that lies across the edge counts for its keypoint's
    side alone, with no tolerance on the line
    (§ "[What step 8 took](#what-step-8-took)").
12. The word *annotation* in the viewer
    (§ "[The word *annotation* in the viewer](#the-word-annotation-in-the-viewer)").
    The question was whether, with a panel titled Annotation View that
    shows distance measurements, the title names the panel and defines
    nothing, or a measurement is, in the viewer's wording, a kind of
    annotation, with the Scene tree's groups, the tools and the `selection`
    block's fields renamed to follow. Decided: Annotation View is the
    panel's name, and, by the maintainer on 2026-12-29, a measurement is a
    type of annotation. The `selection` fields follow; the groups and the
    tools do not yet.
    Open: a better name for the panel, which the maintainer is open to and
    this draft does not propose.
13. The panel's old wire name (§ 9, "The panel"). Decided: `annotation_view`
    with `measurement_view` refused and no alias, as the standing rule for
    a renamed panel has it, so a saved layout that names the old one, the
    default layout file included, is refused whole and the viewer starts on
    the stock grid. The alternative asked about, changing that rule for
    every renamed panel so that a former name is read as the panel's new
    one, is not taken.
14. Auto-Commit for an edge (§ 9, "The panel"). Decided: one setting covers
    both kinds. It has one starting value, the one it has today, ticked at
    launch; the answer does not speak of the starting value, which follows
    from there being one setting. So an agent building an edge step by step
    over MCP writes the edge into the reconstruction from its second vertex
    on unless it clears the box first. This changes what the bench part of
    step 4 built and what its third part built. Proposed still: a
    step that leaves an edge of one vertex stays on the bench alone.
15. The order of the panel steps against the rest (§ "[The panel steps](#the-panel-steps)").
    The maintainer left the order to whoever builds the steps. Chosen, by
    this draft and not by the maintainer: P1, the one selection; P2, the
    rename; P3, the edge in the panel; P4, Auto-Commit and the fields for
    an edge, after the third part of step 4; all four before step 5. The
    rename may land before the panel shows an edge, so for the time between
    two pull requests a panel titled Annotation View shows only
    measurements.

A type for an edge, and the questions that come with one, are under
§ "[A possible future addition: the type of an edge](#a-possible-future-addition-the-type-of-an-edge)".

## Step plan

This section is the draft's proposal, for the maintainer to reorder. The
maintainer: "Let's start implementing it as stacked PRs after the current
one we're working on"
(§ "[Four answers to open points](#four-answers-to-open-points)"). Each
step below is one pull request: one change on its own branch, with its
tests and the spec sections it makes true, as the step plans of
[session-recording.md](session-recording.md#step-plan) and
[demo-scene.md](demo-scene.md#step-plan) are. Each is meant to be small
enough to review and to leave `main` working: after it, what is built does
what its spec says, and no command writes an edge with an image index
that no longer names its image or loses an edge that a file holds without
saying so. "[What step 1 has to cover](#what-step-1-has-to-cover)" below
lists the commands that claim is checked against. A stack is opened and
rebased as `AGENTS.md` § "Opening a pull request" says, and a step that
changes what the viewer draws brings its screenshots. When a step is built,
its content moves to the standing specs and the step is marked here, as
those drafts mark theirs.

**The precedent** is how the distance measurements were built, read from
`git log`:

- the section in the file first, with `sfmtool.fileio` (#1333, "Add optional
  measurements/ section to .sfmr format (version 17)"), then the Python
  bindings and core support (#1334);
- the rule that reads an endpoint as a change of its own (#1337), and its
  extension to measured patch surfaces as a later one (#1467);
- the entries moved under `measurements/distance/` in a second change to the
  format crate, core and the bindings (#1340), which is a reason to settle
  the names before step 1;
- the viewer in small steps: the Scene tree and a read-only panel (#1346),
  then the bench with put on, commit and delete and their MCP tools
  (#1357), then one step of the item in each pull request, the label and
  the stated distance (#1358), the switch of an endpoint's image (#1359),
  an endpoint set by hand (#1360) and creating a measurement (#1362), each
  with its tool;
- the drawing in the 3D view and Image Detail last, with the *Show all
  measurements* option and its fields of the display tools (#1366);
- `sfm merge` came to carry the measurements five weeks after the section
  (#1914). Step 1 below has `sfm merge` say that it drops the edges, and
  step 2 gives it its rule, so that no command drops edges without saying
  so in between.

**Two groups.** Steps 1 to 5 need no 3D position of a vertex: they store
edges, carry them, edit them and draw them in the photographs. Steps 6 to
10 need the endpoint rule made more liberal (§ 8), which has the most
undecided questions and also changes measurements. Steps 6 and 7 touch
only the measurement code and its specs, depend on none of steps 1 to 5,
and can be reviewed before them or beside them. The order below puts the
group with fewer open questions first.

### What step 1 has to cover

Once the in-memory reconstruction holds the section, every command that
builds an image set or writes a `.sfmr` from a loaded reconstruction meets
it. Checked against the code, these are the places:

- **The image set is built in six places**, each an `ImageSet { … }`
  literal. Five name every field, so a new field stops the compiler there;
  `materialize` takes the fields it does not name from the base's image
  set, so a new field is copied from the base with no compile error:
  `SfmrReconstruction::from_sfmr_data`, which is the load
  ([`data/conversion.rs`](../../crates/sfmtool-core/src/reconstruction/data/conversion.rs));
  `SfmrReconstruction::demo` and the demo scene, which hold no edge;
  `apply_se3_transform` and `subset_by_image_indices`
  ([`reconstruction/edit.rs`](../../crates/sfmtool-core/src/reconstruction/edit.rs));
  and `EditedReconstruction::materialize`
  ([`reconstruction/edited.rs`](../../crates/sfmtool-core/src/reconstruction/edited.rs)),
  through which every edit of the viewer is written. `to_sfmr_data`, beside
  the load, reads the fields back for the save.
- **Paths that give images other indexes or drop images.**
  `subset_by_image_indices` is the one function that does it. Its callers
  are `sort_images_by_name`, which keeps every image
  ([`sort_images.rs`](../../crates/sfmtool-core/src/reconstruction/sort_images.rs)),
  the viewer's image delete, `sfm xform`'s image-range filter
  ([`_filter_by_image_range.py`](../../src/sfmtool/xform/_filter_by_image_range.py)),
  the range options of other commands
  ([`_range_options.py`](../../src/sfmtool/_commands/_range_options.py)) and
  `sfm panorama`.
- **Paths that keep every image at its index** and copy the image set:
  `add_images`, which appends
  ([`add_images.rs`](../../crates/sfmtool-core/src/reconstruction/add_images.rs)),
  `apply_se3_transform`, `materialize`, and the other transforms of `sfm
  xform`, `sfm embed-patches` and `sfm align`, which edit a loaded
  reconstruction and save it, and `sfm ws upgrade`, which loads each file
  and saves it.
- **Python's `clone_with_changes`** can change the number of images and
  each image's camera, through `image_names`, `quaternions_wxyz`, `cameras`
  and `camera_indexes`
  ([`reconstruction/clone.rs`](../../crates/sfmtool-py/src/reconstruction/clone.rs)).
  It validates the measurements against the settled images and cameras and
  raises where they no longer fit.
- **Commands that build their output from parts**, so that the output
  holds only what the command passes in. `sfm merge` clones the first
  input with the merged images, cameras and tracks through
  `clone_with_changes` and passes the merged measurements explicitly
  (`_create_merged_reconstruction` in
  [`merge/reconstructions.py`](../../src/sfmtool/merge/reconstructions.py)),
  so the first input's edges would be kept with the first input's image
  indexes unless the merge replaces them. `sfm undistort` writes new
  images and builds its `.sfmr` from a dict
  (`SfmrReconstruction.from_data` in
  [`_undistort_images.py`](../../src/sfmtool/_undistort_images.py)), and
  `sfm densify` builds its output from the COLMAP reconstruction it
  densified (`pycolmap_to_rust_sfmr`, called in
  [`_densify.py`](../../src/sfmtool/_densify.py)). Neither passes the
  measurements on today, and neither says so
  ([`reports/2026-12-28-findings-annotations-draft-decisions.md`](../../reports/2026-12-28-findings-annotations-draft-decisions.md)).
- `sfm solve` and `sfm from-colmap-bin` make a reconstruction from no
  `.sfmr` and have nothing to carry.

**Proposed: step 1 takes the least that keeps that claim true**, and step
2 the rest. In step 1:

- `subset_by_image_indices` gives each vertex its image's new index. A
  vertex in a dropped image is dropped there, the decision's "drop if none
  available" with no other image looked for, by this draft's reading of
  what is dropped (§ 7); step 10 added the switch. The function reports how
  many vertices and how many edges it dropped, and each command that calls
  it prints or logs those counts. The image sort keeps every image, so it
  only gives new indexes.
- `add_images`, `apply_se3_transform` and `materialize` copy the section
  as they copy the measurements.
- `clone_with_changes` validates the section after its changes, as it
  validates the measurements, and raises where a vertex's image or pixel no
  longer fits. It takes a keyword that replaces the section, which is what
  `sfm merge` needs to pass an empty one.
- `sfm merge`, `sfm undistort` and `sfm densify` write an output without
  the section and say how many edges they left out, as § 7 prescribes for a
  command that writes new images.

Step 2 then has the rest of the Python surface, `sfm inspect`, `sfm
merge`'s rule, and whether `sfm densify`, whose images are its input's,
can carry the edges.

**The alternatives, for the maintainer to choose between:**

- *Keep the section out of the in-memory reconstruction until step 2*, so
  that step 1 is the format crate and `sfmtool.fileio` only. A loaded
  reconstruction keeps nothing of the file but its fields: the save builds
  the file's data again from them in `to_sfmr_data`. So a load and a save
  would lose the edges, in `sfm ws upgrade` and in every `sfm xform`,
  unless the load refuses a file that holds edges until step 2. With that
  refusal the alternative holds, at the cost that no command but
  `sfmtool.fileio` opens such a file in between.
- *Fold all of step 2's command rules into step 1*: `sfm merge`'s rule and
  the carrying through `sfm densify` with the rest. Nothing is then left
  out in between, the first pull request is larger, and it waits on `sfm
  merge`'s rule (question 8) as well.

### The steps

1. **The section in the file.** In the format crate, `annotations/edge/`
   with its metadata and entries, the reader, the writer and the verifier
   with every rule of § 1 (the vertex check, the unit tangent, the flags'
   values and the refusal of a vertex with both flags clear), the section
   hash folded into `content_xxh128`, and the section's data types. In
   `sfmtool.fileio`, the key of the dict `read_sfmr` returns and
   `write_sfmr` takes. The in-memory reconstruction holds the section so
   that a load and a save keep it, which is what makes `sfm ws upgrade`
   and every command that saves a loaded reconstruction carry it, with
   what "What step 1 has to cover" above lists for the commands that
   change the images or build their output from parts: new image indexes
   in the subset and the sort, a vertex in a dropped image dropped and
   counted, the validation and the replacing keyword in
   `clone_with_changes`, and `sfm merge`, `sfm undistort` and `sfm
   densify` leaving the section out and saying so. A test saves through
   each of those paths. The version change with all its parts
   ([format-versions.md § "What a version change consists of"](../formats/format-versions.md#what-a-version-change-consists-of)):
   the constant, the tests of each older version, the format spec's
   section, version subsection and history line, and the release note.
   After it, a file can hold edges, no tool of sfmtool but
   `sfmtool.fileio` makes one, and no command writes one with a stale image
   index or leaves one out without saying so. *Waits on:* the names still
   open, the section's, the kind's, the keys' and the types', the flags'
   element type, and the keyword of `clone_with_changes` (question 1); the
   tangent's type and the tolerance on its length (question 2); the least
   number of vertices and whether two neighbours may be at one pixel
   (question 3); the format version (question 5); whether a vertex with no
   other image is dropped by itself or with its whole edge (question 8);
   and flags per vertex or per segment (question 11), which would change
   the entries if it were reopened. Whether dropping vertices for the time
   between this step and step 10 is acceptable is the maintainer's to say;
   the alternative is to refuse, until step 10, to drop an image that holds
   a vertex.

   *Built.* The section's types and rules are in
   [`annotations.rs`](../../crates/sfmtool-sfmr-format/src/annotations.rs),
   read, written and verified beside the measurements; the format's text is
   [formats/sfmr-file-format.md § "Annotations"](../formats/sfmr-file-format.md#10-annotations-optional-version-17),
   and what a reconstruction in memory, each operation, the Python surface
   and each command do with the edges is
   [core/reconstruction/stored-annotations.md](../core/reconstruction/stored-annotations.md).
   For each point the step waited on, it took this draft's proposal, and
   each stays the maintainer's to change:

   - *The names* (question 1): as § 1 has them, `annotations/`, `edge`,
     `annotation_edge_count`, `edge_vertex_count`, `annotations_xxh128` and
     the six entries; `AnnotationsData` and `EdgeAnnotationsData` in Rust;
     the key `"annotations"` and the keyword `annotations=` in Python; and
     `uint8` for the flags.
   - *The tangent* (question 2): `float32`, its length within `1e-5` of `1`.
   - *The vertices* (question 3): an edge has at least two; two neighbouring
     vertices may be at one pixel of one image; the format does not say
     whether a polyline is closed.
   - *The format version* (question 5): version 21 in place, since no
     release writes version 21 and no file under `test-data/` holds an
     annotation.
   - *A vertex in a dropped image* (question 8) is dropped, and an edge left
     with fewer than two vertices is dropped whole. No image is refused a
     drop for holding a vertex.
   - *The counts dropped.* `subset_by_image_indices` keeps its signature and
     returns no counts: a caller compares the number of edges and of
     vertices before and after. `sfm xform`'s image filters print what was
     dropped, and the viewer's image delete says it in its Action Log row.
     The range options of `sfm to-colmap-bin` and `sfm to-nerfstudio` and
     `sfm panorama` print nothing, since their outputs hold no edges.
   - *Python.* Beyond the key of `read_sfmr` and `write_sfmr` and the
     keyword of `clone_with_changes`, the step added the two counts
     `SfmrReconstruction.annotation_edge_count` and `edge_vertex_count`,
     which the commands need to say what they dropped or left out. The
     getter of the section is left to step 2.
   - *The release note* is still to be written, with the release that ships
     the section: the repository holds no release-notes file to add it to.
2. **The rest of the Python surface, `sfm inspect` and `sfm merge`'s
   rule.** The section's getters on `SfmrReconstruction` in Python and a
   count per kind; the line of `sfm inspect`; `sfm merge` merging the
   inputs' edges in place of leaving them out; and `sfm densify` carrying
   them if its images are its input's in the same order, which is to be
   checked. `sfm undistort` keeps leaving them out and saying so until an
   edge is mapped through the change of its images (§ 7). After it, the
   only commands that leave edges out are the ones that write new images.
   *Waits on:* `sfm merge`'s rule for one edge in two inputs (question 8);
   what `sfm inspect` prints (question 6); and the Python names (question
   1).

   *Built*, but for `sfm densify`, which still leaves the edges out. The
   Python surface and what each command does are in
   [core/reconstruction/stored-annotations.md](../core/reconstruction/stored-annotations.md),
   the merge of the edges in
   [core/reconstruction/point-correspondence.md § "Merging edges"](../core/reconstruction/point-correspondence.md#merging-edges-merge_edge_annotations)
   and
   [cli/reconstruction/merge-command.md § "Edges"](../cli/reconstruction/merge-command.md#edges),
   and the line of `sfm inspect` in
   [cli/reconstruction/inspect-command.md § "Default Summary"](../cli/reconstruction/inspect-command.md#default-summary).
   For each point the step waited on, it took this draft's proposal, and
   where the draft proposes nothing it did what the distance measurements
   do in the same place. Each stays the maintainer's to change:

   - *`sfm merge`'s rule for one edge in two inputs* (question 8): the test
     § 7 describes. An edge of a later input is left out when an earlier
     input holds an edge with the same vertices in the same order, each in
     the same merged image with the same pixel, tangent and flags, the
     `float32` values compared exactly. It leaves out only an exact copy:
     two inputs that hold one polyline in opposite orders, with other
     tangents or flags, or one with further vertices, both keep their edge.
     Not proposed by the draft and taken from the measurements: the labels
     are not compared and the earlier edge keeps its label, and the edges of
     one input are not compared with each other.
   - *A vertex whose image the merge leaves out.* `sfm merge` keeps every
     image, so it has none. `merge_annotations`, since renamed `merge_edge_annotations`, takes any image mapping, and
     for one that leaves an image out it drops the vertex, and an edge left
     with fewer than two, as the image subset does, and returns both counts,
     which `sfm merge` would print.
   - *What `sfm inspect` prints* (question 6): the proposal of § 5, one line
     with the edges, their vertices and the number of images the vertices
     are in, no tangent and no flag. It does not count the vertices by their
     flags, and the measurements get no line, both of which § 5 leaves open.
     Not proposed by the draft: the line is in both the default and the
     verbose report, and a file that stores no edge has no line, as a file
     with no rig has no `Rigs` line.
   - *The Python names* (question 1): the getter is
     `SfmrReconstruction.annotations`, the word of the key and the keyword
     of step 1, beside `measurements`; the count per kind is step 1's
     `annotation_edge_count`. Not named by the draft: the merge is
     `sfmtool.analysis.merge_annotations`, beside `merge_measurements`, with
     the keys `annotations`, `repeated`, `dropped_vertices` and
     `dropped_edges` in what it returns.
   - *`sfm densify`*, checked against the code: its output's photographs
     are its input's, and its images are not always in its input's order.
     `pycolmap_to_rust_sfmr` lists the output's images in the image name
     order, and an input lists its images in whatever order it holds them,
     which is another order after images were added and for rig frames. So
     the command still leaves the edges out and says so
     ([cli/reconstruction/densify-command.md § "Edges"](../cli/reconstruction/densify-command.md#edges)).
     Carrying them needs each vertex's image found in the output by its
     name, which this step did not build. The command leaves out its
     input's distance measurements too, which the same mapping by name
     would carry
     ([`reports/2026-12-28-findings-annotations-draft-decisions.md`](../../reports/2026-12-28-findings-annotations-draft-decisions.md)).
3. **The editable edge in core.** The item beside the editable track and
   the editable measurement, every step of § 6 with its refusals, the
   commit and its preconditions, the direct delete with its row map, what
   an item reads as after an image is deleted or the images are put in
   another order, the function that offers a tangent from neighbours in
   the vertex's own image, and the Python bindings, as the editable
   measurement has them. After it, an edge can be made and edited from
   Python. *Waits on:* in question 7, shared code with the editable
   measurement, the default label, which approximation is offered within a
   run of vertices, whether an offer follows the neighbours, whether a
   later vertex's flags carry into another image, and whether an edge can
   be reversed; question 3, for the commit's preconditions; and the names
   of the item and its steps (question 1).

   *Built.* The item, its steps, the offered tangent, the commit and the
   direct delete are in
   [`bench/annotation.rs`](../../crates/sfmtool-core/src/bench/annotation.rs),
   bound in `sfmtool.bench`; their text is
   [core/bench/editable-annotation.md](../core/bench/editable-annotation.md),
   with the item's place on the bench in
   [core/bench/bench.md](../core/bench/bench.md) and the annotations a
   reconstruction value holds of its own in
   [core/reconstruction/edited-reconstruction.md § "Annotations of the value's own"](../core/reconstruction/edited-reconstruction.md#annotations-of-the-values-own).
   The viewer changed only so that it still compiles: it puts no annotation
   on its bench. For each point the step waited on, it took this draft's
   proposal where the draft has one, and where it has none it did what the
   editable measurement does in the same place. Each stays the maintainer's
   to change:

   - *Shared code with the editable measurement* (question 7). The draft
     names two options and proposes neither. Built: the annotation copies
     the measurement's shape in code of its own and shares the label rule
     and the bench, so the measurement's types and refusals are unchanged.
     This step's choice.
   - *The default label* (question 7). The draft proposes none. Built, as
     the measurement's `measurement N`: `edge N`, the smallest `N` from 1
     that no stored edge and no annotation item on the bench holds.
   - *Which approximation is offered within a run of vertices* (question
     7): the bisector `(a + b) / |a + b|`, the first of the two forms § 6
     gives and the maintainer's "probably the bisector". The tangent of the
     circle through the three vertices is not offered.
   - *Whether an offer follows the neighbours* (question 7). The draft
     leaves it open and says what following would need. Built: it does not.
     The item holds only what the file stores, so it does not record which
     tangents were entered, and no step changes one vertex's tangent because
     another vertex changed. The offer is a function a caller calls again.
     This is the smaller surface, and it leaves the other answer open.
   - *Whether a later vertex's flags carry into another image* (question
     7): the draft's proposal. A vertex added with no flags given takes
     those of the vertex before it, in whichever image that one is, and a
     vertex moved to another image keeps its flags.
   - *Whether an edge can be reversed* (question 7): the draft's step is
     built, `reverse_edge`, with the order reversed, the tangents negated
     and the flags exchanged. Whether the viewer offers it is for steps 4
     and 5.
   - *The commit's preconditions* (question 3): what step 1 built for a
     stored edge. A commit needs at least two vertices, takes two
     neighbouring vertices at one pixel, and says nothing on whether a
     polyline is closed. An item on the bench may have one vertex, as a new
     edge does.
   - *The names* (question 1). The draft names none of these. Built on the
     measurement's names, *annotation* where the section's word goes and
     *edge* where the kind's does: `AnnotationKind`, `EditableAnnotation`,
     `EditableAnnotationBody`, `EditableEdge`, `EditableEdgeVertex`,
     `EdgeSides`, `AnnotationOrigin`; `put_annotation`, `start_edge`,
     `default_edge_label`, `set_annotation_label`, `add_edge_vertex`,
     `set_edge_vertex`, `set_edge_vertex_tangent`, `set_edge_vertex_sides`,
     `set_edge_sides`, `reverse_edge`, `remove_edge_vertex`,
     `offer_edge_vertex_tangent`, `commit_annotation`,
     `commit_annotation_preconditions`, `delete_annotation`; and
     `EditedReconstruction::annotations` and `with_annotations`. The bench's
     kind of item is `annotation`, and its labels are `edge #2` and `edge
     from IMG_0042@142,198`.

   Points the step did not wait on. Each is this step's own choice, except
   where the entry names the section of this draft it follows:

   - *Where a vertex is added.* § 6 says "at the end, or between two
     vertices", so no step adds one before the first; reversing, adding at
     the end and reversing again does.
   - *The only vertex of an edge is not removed*, since every add places a
     vertex after another one and an item with none could take none.
   - *A move within the vertex's image may give a tangent too*, which is
     then set with the place. § 6 says only that such a move leaves the
     tangent as it is, which it does when none is given.
   - *How the item holds a tangent*: as the `float32` unit vector the file
     will hold, as § 6 proposes. A pixel stays `float64` until the commit,
     as a measurement endpoint's does.
   - *Where the polyline doubles back.* § 6 says the function offers no
     bisector where `a + b` is "zero or close to it" and gives no figure.
     Built: no bisector where the two segments turn by more than 150°, the
     figure this draft suggests for the postponed check "with nothing
     measured behind it". The edge is refused nowhere for it.
   - *A neighbour that is "passed over".* Built: on each side the search
     goes on past a vertex at the vertex's own pixel, as the `float32` the
     file holds, to the next vertex in the same image, and ends at a vertex
     of another image.
   - *The first vertex's flags.* `start_edge` takes the two flags as an
     argument with no default, as § 6 proposes for core. What the viewer
     gives it is open, for step 5.
   - *An image deleted under an item*: a vertex in it is removed and the
     item is discarded when it has none left, as § 7 has it for an item, with
     no other image looked for; the switch is step 10. An item left with one
     vertex stays on the bench. A reorder gives each vertex its image's new
     index.
   - *The commit also runs the format's own check* on the rows it would
     write, so a value it returns is never one a save refuses.
   - *Python.* The direct delete has no binding, as the measurement's has
     none, and neither have `Bench::delete_image` and
     `Bench::renumber_images`; an item's vertices read as
     `(image, (x, y), (tx, ty), (left, right))`, and the offer as a dict.
4. **The edge on the viewer's bench, with its MCP tools.** The Scene tree's
   group of stored annotations and of annotation items, the selection, the
   item in the node's history with its row map, the viewer's image delete
   and image sort acting on stored edges and on items, and the tools that
   list and read stored edges, put one on the bench, make each step, commit
   and delete. After it, an edge can be made and edited over MCP and is
   listed in the viewer, which draws nothing of it until step 5. *Waits on:* in
   question 7, the tools and their names; a panel or none and commit on
   request or with each step, which the parts below settled for themselves,
   and both of which the maintainer has since decided otherwise (§ 9,
   "[The panel steps](#the-panel-steps)" below); and the word *annotation*
   beside the tool catalog's annotations (§ 1, question 1). This step can
   be divided as the measurements' was, the listing and reading first and
   each group of steps after.

   *Built: the listing and reading part.* The Scene tree's Annotations group
   with a row per stored edge, the selected annotation, the tools
   `list_annotations` and `get_annotation`, and the selection kept right by
   the viewer's image delete, image sort, undo and redo. Their text is
   [gui/scene-graph.md § "Tree rows"](../gui/scene-graph.md#tree-rows)
   ("Annotations group row") and
   [gui/mcp-server.md § "`list_annotations` / `get_annotation`"](../gui/mcp-server.md#list_annotations--get_annotation);
   the code is
   [`annotations.rs`](../../crates/sfm-explorer/src/annotations.rs),
   [`scene_graph/annotations.rs`](../../crates/sfm-explorer/src/scene_graph/annotations.rs)
   and
   [`mcp/annotations.rs`](../../crates/sfm-explorer/src/mcp/annotations.rs).
   *Not built by that part:* an edge on the viewer's bench, the group of
   annotation items, the item in the node's history with its row map, the
   tools that put an edge on the bench, make each step, commit and delete,
   and a panel; the bench part below built some of them, and the panel is
   the panel steps'. For each point the step waited on that this part
   touches, it took this draft's proposal where the draft has one, and where
   it has none it did what the stored measurements do in the same place.
   Each is this part's choice and stays the maintainer's to change:

   - *The tools and their names* (question 7). The draft says the tools
     "would mirror the measurement tools" and proposes no names. Built on
     `list_measurements` and `get_measurement`: `list_annotations`, which
     lists every kind, and `get_annotation`, which names one by
     `annotation_kind` (`edge`, the default) and `annotation_index`, as a
     measurement is named by `measurement_kind` and `measurement_index`.
     `get_scene` gives `annotation_counts` beside `measurement_counts`, and
     its `selection` block an `annotation` beside `measurement`.
   - *What the tool that reads an edge gives*: the draft's proposal in § 6,
     each vertex's image and pixel, its tangent as two numbers and its two
     flags as two booleans. The field names are this part's: `vertex`,
     `camera_image` and `camera_image_name` as a measurement endpoint has
     them, `pixel`, `tangent`, and `surface_left` and `surface_right`, the
     names of `EdgeVertex`'s fields. The list gives `vertex_count` and
     `camera_image_count` where a measurement's gives its endpoints. No
     reading and no 3D position, which is step 8's.
   - *The word* annotation *beside the tool catalog's annotations* (§ 1,
     question 1). The draft asks for the section's name to be confirmed
     once a tool brings the two uses into one catalog, and proposes no other
     word. Built with the section's word: the tools above, and a tool
     category titled *Annotations* after *Measurements*. So that a reader of
     the catalog does not take one for the other, `list_annotations`'
     description and the tools' section of the MCP spec say that these are
     the reconstruction's stored annotations and not a tool's.
   - *The group's name and its rows' text.* The draft says only that the
     Scene tree lists the stored annotations as it lists measurements. Built
     on the Measurements group: `Annotations (N)`, counting every kind, after
     the Measurements group and before the Bench groups, with one row per
     edge directly under it, `Edge #0  ridge  3 vertices in 2 images`: the
     kind and index as a measurement's row has them, the label, and, where a
     measurement's row has its stated distance and reading, the number of
     vertices and of different images they are in. The hover text lists the
     vertices.
   - *The selection.* Built as the selected measurement is: one selected
     annotation in the viewer, set by a click on its row and cleared by a
     Ctrl-click, which selects no image and no point. It is held beside the
     selected measurement, so one of each can be selected at once. Not
     built: a tool that selects an annotation, as `select_measurement`
     selects a measurement; `clear_selection` clears it. The maintainer has
     since decided on one selection for the two (§ 9); panel step P1 made
     it and added the tool, `select_annotation`.
   - *A double-click and a right-click on a row.* A measurement's row puts
     the measurement on the bench on a double-click and has a menu with
     *Edit on Bench* and *Delete*. Both waited on the bench part, so in the
     first part a double-click did nothing after its clicks and a row had no
     menu. The interaction rules gained a row for a stored annotation under
     G1 and under G2, which the bench part changed.
   - *Undo and redo with an edge selected.* A version records a map of its
     measurement rows and none of its annotation rows, which is the row map
     of the bench part. In the first part the selected edge was kept across
     a step that left the number of edges as it was and cleared across one
     that changed it; the bench part replaced that with the row map.
   - *A panel or none* and *commit on request or with each step* (question
     7) are not touched by this part.

   *Built: the bench part.* An annotation item on the viewer's bench, listed
   in the Scene tree under a Bench Annotations group; the item in the node's
   history, with an annotation row map on each step, which an item's origin
   and the selected annotation follow through an annotation delete, an image
   delete, an image sort, an undo and a redo; an Annotations row's
   double-click and its menu (*Edit on Bench*, *Delete*); and the tools
   `put_annotation_on_bench`, `create_bench_edge`, `commit_bench_annotation`
   and `delete_annotation`, with `get_annotation` reading an item by `item`
   and `get_bench` listing annotation items. Their text is
   [gui/bench.md § "Annotation items"](../gui/bench.md#annotation-items),
   [gui/scene-graph.md § "Tree rows"](../gui/scene-graph.md#tree-rows),
   [gui/document-model.md](../gui/document-model.md) and
   [gui/mcp-server.md](../gui/mcp-server.md#put_annotation_on_bench--create_bench_edge--commit_bench_annotation--delete_annotation);
   the code is
   [`bench/annotation.rs`](../../crates/sfm-explorer/src/bench/annotation.rs),
   [`scene_graph/annotations.rs`](../../crates/sfm-explorer/src/scene_graph/annotations.rs)
   and
   [`mcp/annotations.rs`](../../crates/sfm-explorer/src/mcp/annotations.rs).
   *Not built by that part:* the tools for the other steps on an item,
   which the step tools part below built: adding, moving and removing a
   vertex, setting a vertex's tangent and flags and the whole edge's flags,
   reversing the edge, setting its label, and the offered tangent. Also not
   built: a panel, which is the panel steps' below, and anything drawn. As
   in the first part, each point below is this part's choice, taken from this
   draft's proposal where it has one and from the editable measurement in
   the viewer where it has none, and stays the maintainer's to change:

   - *The tools and their names* (question 7). Named after the measurement
     tools: `put_annotation_on_bench` and `delete_annotation` take
     `annotation_kind` and `annotation_index`; `commit_bench_annotation`
     takes `item`, the focused item where it names none; an item is taken
     off the bench by the existing `discard_bench_item`. The tool that
     starts an edge is `create_bench_edge`, named for the kind as core's
     `start_edge` is, where the measurement's is `create_bench_measurement`.
     It takes `camera_image`, `pixel`, `tangent` as `[dx, dy]` and
     `surface_left` and `surface_right`.
   - *What the first vertex of a new edge has for flags* (question 7), over
     MCP only: both flags are required arguments with no default, the third
     of the draft's three proposals ("no starting value"). What the viewer's
     own gesture starts with is step 5's.
   - *A panel or none* (question 7). None, the option § 6 described when
     this part was built. A double-click on a stored edge's row, and *Edit
     on Bench*, put the edge
     on the bench and focus it; they raised no panel and moved no view, where
     a measurement's raise Annotation View and frame its endpoints. A
     double-click on a Bench Annotations row focused the item and raised
     nothing. The maintainer has since decided that the panel shows edges
     (§ 9); panel step P3 has changed this, and the three gestures raise
     Annotation View.
   - *Commit on request or with each step* (question 7). On request: an
     item is written only by `commit_bench_annotation`. The draft proposes
     neither. The viewer's measurement items follow Annotation View's
     Auto-Commit, which is a checkbox of that panel, ticked at launch; this
     part does not apply it to annotation items. Neither of this part's two
     steps could be committed with itself: after a put the row already
     holds the item, and a new edge has one vertex, which a commit refuses.
     The third part, whose steps can be committed, is built on the same
     choice. The maintainer has since decided that the panel's one
     Auto-Commit covers an edge too (§ 9, question 14); panel step P4
     has changed both parts.
   - *The group of annotation items and its rows.* `Bench Annotations (N)`,
     the fourth bench group, after Bench Measurements, which panel step P6
     has since merged into it. A row is the item's
     label, and its hover text gives the item's kind, its own label and how
     many vertices it has in how many images.
   - *The selection and the focused item.* As a focused measurement item
     keeps the selected measurement: focusing an annotation item selects the
     stored annotation its origin names, or clears the selected annotation
     where it names none, and selecting any other stored annotation
     unfocuses the item. Neither rule read the selected measurement when
     this part was built. Under the one selection, which panel step P1
     built as § 9 proposes it, focusing an annotation item also clears a
     selected measurement, and selecting a stored measurement unfocuses the
     item.
   - *A view-only bench* (a reconstruction whose patches are in `.sift`
     files). As for a measurement: a stored edge is put on the bench and a
     stored edge is deleted, and starting an edge and committing an item are
     refused in the bench's sentence.
   - *The Action Log.* Each step's row is the measurement step's with the
     edge's title: `Put edge #2 on the bench`, `Put edge from
     IMG_0042@142,198 on the bench`, `Committed edge #2 in dino`, `Added
     edge #4 in dino`, `Deleted edge #2 in dino`. An image delete's row says
     how many vertices of annotation items it removed.
   - *What the tools answer.* `get_bench` lists an annotation item with
     `kind: "annotation"`, `annotation_kind`, `origin`, `label` and
     `counts` (`vertices`, `camera_images`), and `get_annotation` with
     `item` adds the vertices in the shape a stored edge's have, each
     `pixel` the item's `float64`. `create_bench_edge` answers the vertex as
     the item holds it, the tangent normalised. Panel step P4 has added
     `auto_commit`, `committed` and `commit_refused` to its reply.
   - *Track View's recent items strip* lists every bench item, so an
     annotation item has a chip there, whose hover text says it is an edge
     annotation and how many vertices it has. A click on the chip focuses
     the item, as it does for a measurement item.

   *Built: the step tools part.* The MCP tools for every other step on an
   annotation item: `add_bench_edge_vertex`, `set_bench_edge_vertex`,
   `set_bench_edge_vertex_tangent`, `set_bench_edge_vertex_sides`,
   `set_bench_edge_sides`, `reverse_bench_edge`, `remove_bench_edge_vertex`
   and `set_bench_annotation_label`, each one bench version that an undo
   takes back, and the offered tangent read with `get_annotation`. With
   `create_bench_edge` and `commit_bench_annotation` an edge of two or more
   vertices, in one image or several, is built, edited and committed over
   MCP from nothing. Their text is
   [gui/bench.md § "Annotation items"](../gui/bench.md#annotation-items) and
   [gui/mcp-server.md § "The edge item's step tools"](../gui/mcp-server.md#the-edge-items-step-tools);
   the code is
   [`bench/annotation.rs`](../../crates/sfm-explorer/src/bench/annotation.rs)
   (now `AppState::step_bench_edge`, in `bench/annotation/edge.rs`) and
   [`mcp/annotations.rs`](../../crates/sfm-explorer/src/mcp/annotations.rs).
   This completes step 4. *Left to later steps:* a gesture for any of these
   steps and anything drawn (step 5), and a panel. As in the first two parts, each
   point below is this part's choice, taken from this draft's proposal where
   it has one and from the editable measurement in the viewer where it has
   none, and stays the maintainer's to change:

   - *The tools and their names* (question 7). Named after the measurement
     item's step tools (`set_bench_measurement_label`,
     `set_bench_measurement_endpoint`) and after core's steps: the eight
     names above, each taking `item`, the focused item where it names none.
     The steps of an edge carry `edge` in their names, as
     `create_bench_edge` does, and the label's, which every kind of
     annotation has, carries `annotation`. A vertex is named by `vertex`,
     its index in the edge, the name `get_annotation` gives it. The tool
     that moves a vertex is `set_bench_edge_vertex`, after core's
     `set_edge_vertex` and the measurement's
     `set_bench_measurement_endpoint`.
   - *Adding a vertex with no tangent.* § 6 says that the tool that adds a
     vertex "takes a tangent or asks for the worked-out one and returns
     it", and does not say how a call asks. Built: `tangent` is optional,
     and a call without it takes the offered tangent for the vertex in its
     place and answers it with `tangent_from`, which neighbours it is from.
     Where core's function offers none, the call is refused with the
     function's reason and a sentence saying to pass `tangent`. This reads
     the two decisions, that the tangent is required in the stored edge and
     that the person enters it or the viewer works it out, as: no vertex is
     ever held without a tangent, and a caller that enters none gets the
     worked-out one or a refusal, never a placeholder. The other reading,
     refusing every add without `tangent`, would leave a caller to read the
     offer and pass it back for each vertex. A tangent taken this way is
     taken once; it does not follow the neighbours (the choice of step 3).
     A vertex moved to another image is not given an offered tangent: with
     the offer of step 3, which reads only neighbours in the vertex's own
     image, a vertex that has just arrived in an image has a neighbour
     there only where the edge already has vertices in it, and core's step
     refuses the move without a tangent in its own sentence.
   - *Where a vertex is added.* At the end, or at an index from 1 to the
     number of vertices, as core's `add_edge_vertex` takes it. No tool adds
     a vertex before vertex 0; reversing the edge, adding at the end and
     reversing again does it in three steps.
   - *An added vertex's flags over MCP.* `surface_left` and `surface_right`
     together, or neither, which gives the vertex the flags of the vertex
     before it (the draft's proposal in § 6, built in step 3). One flag
     alone is refused.
   - *The tool that gives the offered tangent* (§ 6: "A tool gives the
     tangent the viewer would offer for a vertex"). Built as a field and
     not a tool of its own: `get_annotation` with `item` gives every vertex
     an `offered_tangent`, with the tangent and which neighbours it is
     from, or the reason there is none. One read then shows the offer
     beside the tangent held for every vertex of the item, and the catalog
     gains no ninth tool. A caller takes an offer by passing it to
     `set_bench_edge_vertex_tangent`.
   - *Whether a reversal is offered* (§ 6, open). Built as a tool,
     `reverse_bench_edge`, core's step unchanged.
   - *Commit on request or with each step* (question 7). On request, as the
     bench part chose: an item is written only by
     `commit_bench_annotation`, and no step commits, whatever Annotation
     View's Auto-Commit says. No setting was added. The draft's own note in
     § 6 gives the cost of the other choice, "one version per vertex makes a
     long undo list; a commit only on request loses nothing while the item
     is on the bench"; and a new edge's first steps could not be committed
     with themselves, since an edge of one vertex is refused. The cost of
     this choice is that a caller who forgets the commit leaves the edge on
     the bench, which a save does not write. The maintainer has since decided
     that the one Auto-Commit covers an edge too (§ 9, question 14), and panel
     step P4 has changed this choice: with the setting ticked a step is
     committed with its item.
   - *What a step that changes nothing does.* As the measurement's steps:
     no version, a no-effect row in the Action Log, and `changed: false`.
     A pixel is compared as the `float32` the file would store.
   - *A view-only bench, a busy node and a camera model proposal.* The
     steps are refused on a view-only bench, where the start of an edge
     is, in the bench's sentence ending *then edit the annotation again*,
     and while a background task holds the node. A camera model proposal
     refuses the commit and not a step, as it refuses a measurement's
     commit and not its steps: a step writes no reconstruction. Since P4 a
     step whose commit the proposal refuses stands on the bench alone.
   - *The Action Log.* One `Bench` row per step in the step's words (since
     P4, one `Edit` row where the step is committed with the item):
     `Added vertex 2 of edge #1 at IMG_0042.jpg (412.0, 230.5)`, `Moved
     vertex 1 of edge #1 to …`, `Set the tangent of vertex 1 of edge #1 to
     (0.600, 0.800)`, `Set the sides of vertex 1 of edge #1 to left and
     right`, `Set the sides of edge #1 to left`, `Reversed edge #1`,
     `Removed vertex 1 of edge #1`, `Set the label of edge #1 to "rim"`.
   - *What the tools answer.* The edit reply with `item`,
     `annotation_label`, `vertex_count` and, for a step on one vertex, that
     `vertex` as the item holds it; since P4 also `auto_commit`, `committed`
     and `commit_refused`.
5. **Edges in Image Detail.** Drawing first: the marks, the segments
   between consecutive vertices in the image shown, the tangent arrows and
   the ticks of the flagged sides, *Show all edges* and the option for the
   vertices' tangents and sides in Image Detail, with their fields of
   `get_image_detail_display` and `set_image_detail_display`. Then
   entering: the gesture that places a vertex with its tangent, the
   tangent handle, the two toggles for the flags, and continuing an edge
   in another photograph. Drawing and entering can be two pull requests.
   After it, a person can draw and edit an edge. All of it is built: the
   drawing, and the entering in two parts, adjusting the vertices an edge has
   and placing new ones. All are below.

   *Built: the drawing.* Its text is
   [gui/annotation-view.md § "Drawing edges"](../gui/annotation-view.md#drawing-edges),
   [gui/multi-panel-image-browser.md § "The edges"](../gui/multi-panel-image-browser.md#the-edges)
   and the rows of [gui/interaction-rules.md](../gui/interaction-rules.md) that
   name an edge in Image Detail; the code is
   [`image_detail/edges.rs`](../../crates/sfm-explorer/src/image_detail/edges.rs).
   What the drawing half waited on is taken from
   the proposals of § 6. Each point below is this part's choice, the
   maintainer's to change:

   - *The two options.* The labels *Show all edges* and *Edge vertex
     annotations*, the first off by default and the second on. Image Detail has
     the second of its own. The fields are `show_all_edges` and
     `show_edge_vertex_annotations`, and the Action Log rows `Show all edges in
     Image Detail {on|off}` and `Edge vertex annotations in Image Detail
     {on|off}`, in the form *Show all measurements* has there.
   - *The sizes.* The arrow's tip is 26 screen points from the vertex and a tick
     is 10 long from the ring of the vertex's mark, at any zoom. The marks and
     lines have the measurements' sizes, widths, halo and colours.
   - *The order.* The edges are drawn under the measurements, and of the edges
     the selected one is over the others and the focused item over it. For a
     press, the marks of both kinds come before the lines of both, and within
     each a measurement before an edge.
   - *A vertex whose neighbour is in another image.* Nothing is drawn there to
     say that the edge goes on. The second part of the entering half adds a sign.
   - *The stretch between two vertices that flag the same side.* Not hatched.
   - *The focused item before it had handles.* Its marks and lines own their
     press (G7) as a stored edge's do. A click on one asked for nothing, since
     the item is focused already, and a drag from one moved nothing. The marks
     are handles since the first part of the entering half; the lines are as
     they were.
   - *A double-click on an edge's mark.* It enters camera view through the
     vertex's image, turned toward the pixel, as a double-click on the vertex's
     row does (G2, a pixel of an image). On a stored edge's mark it also
     selects the edge, and on the focused item's it leaves the item focused.
   - *A selected vertex.* None was held. The first part of the entering half
     adds it.
   - *A selected edge out of view.* No arrow at the panel's edge points to it,
     as one does to a selected measurement.

   *Decided: the gestures.* The maintainer was asked about four proposals and
   answered "Yes to all four" (2026-12-29):

   1. A right-click entry *New Edge from Here* starts an edge and turns on an
      *Add vertices* toggle in Image Detail. While it is on, each press places a
      vertex and a drag before the release sets its tangent; Escape turns it
      off. Afterwards a drag on a vertex or on its arrow's tip adjusts it, and a
      right-click on it removes it.
   2. A click with no drag takes the tangent the viewer works out from the
      neighbouring vertices, drawn before the press. The first vertex has no
      neighbours, so it needs a drag.
   3. The first vertex starts with both sides flagged, shown as two ticks before
      the press, with *Surface on left* and *Surface on right* toggles beside
      *Add vertices*. Later vertices copy the one before.
   4. An edge is continued in another photograph by showing it and placing on.
      New vertices go on the end of the edge. A vertex whose neighbour is in
      another image gets a small sign that can be clicked to go there.

   *Built: the entering, first part, adjusting.* A drag of a vertex's mark or of
   its arrow's tip on the focused edge, the selected vertex, *Surface on left*,
   *Surface on right* and *Sides to All Vertices*, and *Remove Vertex* in the
   photograph's menu. Its text is
   [gui/annotation-view.md § "Drawing edges"](../gui/annotation-view.md#drawing-edges)
   and [§ "The side controls"](../gui/annotation-view.md#the-side-controls),
   [gui/bench.md § "The selected vertex"](../gui/bench.md#the-selected-vertex) and
   the rows of [gui/interaction-rules.md](../gui/interaction-rules.md) that name
   a vertex of the focused edge item; the code is
   [`image_detail/edges.rs`](../../crates/sfm-explorer/src/image_detail/edges.rs),
   [`annotation_view/edge/sides.rs`](../../crates/sfm-explorer/src/annotation_view/edge/sides.rs)
   and
   [`bench/annotation/selected_vertex.rs`](../../crates/sfm-explorer/src/bench/annotation/selected_vertex.rs).
   Every gesture makes a step part 3 of step 4 built, and adds none.
   What the four answers do not settle is this part's choice, the maintainer's to
   change:

   - *What a press takes.* A mark, then an arrow's tip, then a line. Where the
     next vertex's mark lies over a tip, zooming in separates them, since the
     arrow keeps its length on the screen. Of coincident vertices the selected
     one is taken, and otherwise the last, which is drawn on top.
   - *A click on a tip.* It selects its vertex, and a double-click looks through
     its image, as on the mark. A right-click on a tip does not offer the
     removal, which is on the mark alone.
   - *A tip released near its vertex.* Within the radius the mark is drawn at, 5
     points or the selected vertex's 8, it gives no direction and changes
     nothing.
   - *A drag's grab.* The mark goes to the pixel under the pointer, as a
     measurement's handle does, without keeping the distance from the pointer
     to the mark's centre. A drag does not select its vertex.
   - *The ticks of the focused item.* Drawn with its arrows whatever *Edge vertex
     annotations* says, though only the arrows are handles.
   - *How the selected vertex is shown.* Its mark is 1.6 times as large, as a
     selected endpoint's is, and its row in Annotation View has the selection's
     fill and outline. Selecting it in the photograph does not scroll the row
     into view.
   - *What ends a selected vertex.* Its removal, another selected image and
     another annotation (since panel step P5 the vertex goes between a stored edge and
     its own item, and a stored edge's vertex can be selected with no item). It follows its vertex through every step and through
     one undo or redo, and a jump over several versions clears it unless the
     edge has the same vertices.
   - *The one flag that is set.* Its toggle is greyed, rather than taking a
     click that is refused, with a hover text of its own that says to tick the
     other side first.
   - *Where the side controls are.* In Annotation View, decided by the maintainer on
     2026-12-31, since a person uses that panel beside Image Detail or the 3D view:
     two toggles on each vertex's row. They were in Image Detail's toolbar at first,
     for the selected vertex.
   - *The whole edge's flags.* *Sides to All Vertices*, a button on the selected
     vertex's row and an entry of every row's right-click menu, so that the row says
     whose flags are copied. The button's place is a choice of the change that moved
     the controls. The maintainer has been told of it and has not objected, and it
     stays theirs to change.
   - *The removal's entry.* *Remove Vertex N*, with the vertex's index, in a group
     of its own before *Save Patch...*.
   - *Over MCP.* `get_scene` reports the selected vertex as `vertex`, and since panel
     step P5 the two selection tools select one.

   *Built: the entering, second part, placing.* *New Edge from Here*, *Add
   vertices*, the tangent offered before a press, continuing in another
   photograph, and the sign at a vertex whose neighbour is in another image. Its
   text is
   [gui/annotation-view.md § "Adding vertices"](../gui/annotation-view.md#adding-vertices),
   the sign's paragraph of
   [§ "Drawing edges"](../gui/annotation-view.md#drawing-edges) and
   [§ "The side controls"](../gui/annotation-view.md#the-side-controls); the code is
   [`bench/annotation/adding.rs`](../../crates/sfm-explorer/src/bench/annotation/adding.rs)
   and
   [`image_detail/new_vertex.rs`](../../crates/sfm-explorer/src/image_detail/new_vertex.rs).
   Every gesture makes a step part 3 of step 4 built, and adds none. What the
   four answers do not settle is this part's choice, the maintainer's to change:

   - *The start.* The menu's pixel is marked, and a drag begun within 9 points of
     the mark places the first vertex at it, while one begun elsewhere places it
     there. The entry unfocuses the focused item, raises Annotation View beside
     Image Detail and puts nothing on the bench: the first vertex does.
   - *What a press takes while adding.* Every unmodified left press on the
     photograph adds a vertex, also over a mark, a tip, a sign or a line, as the
     eraser brush takes every such press in the 3D view. To adjust a vertex in
     between, a person turns *Add vertices* off. The other buttons, Shift, Ctrl
     and the wheel do what they did.
   - *A click and a drag.* A drag that ends within 5 points of the vertex is a
     click. The second click of a double-click adds nothing.
   - *A click with no tangent to offer.* It adds nothing, and the hint says why.
   - *A click on the last vertex.* Inside its mark as drawn, 5 points or the
     selected vertex's 8, it adds nothing, also where an earlier vertex would
     give it a direction. A drag from there adds a vertex.
   - *The hint.* A row above the photograph, there while *Add vertices* is on, so
     the photograph is drawn lower and smaller then.
   - *The ticks before there is a tangent.* Drawn as for an edge that runs up the
     panel, so the left tick is on the left.
   - *The side toggles.* They are of the next vertex, with the label *Next
     vertex:*, and what they show carries to the vertices after it.
   - *The added vertex is not selected.* The selected vertex stays as it was.
   - *The checkbox is in Annotation View*, with the edge item focused or with no
     annotation selected, where it starts a new edge. It and the next vertex's side
     toggles moved there with the side controls. Moving these two is a choice of that
     change too, which the maintainer has been told of and has not objected to, and it
     stays theirs to change.
   - *What turns it off* beside Escape and its own click: another focused item or
     none, the item leaving the bench, closing Image Detail and, for an edge with
     no vertex yet, another selected reconstruction. It stays on while another
     tab covers Image Detail, and Escape is then the front panel's. While a mouse
     button is held on anything but a vertex being added, Escape is that press's.
   - *Undo and redo.* An undo takes back one vertex and leaves *Add vertices* on;
     that of the first takes the item off the bench and so turns it off, and a
     redo of it turns nothing on.
   - *The sign.* Two overlapping squares, 44 points ahead of the vertex for the
     next one and 28 behind it for the previous one, so a vertex with both
     neighbours elsewhere has two. It is drawn whatever *Edge vertex annotations*
     says.
   - *Over MCP.* No new tool and no new field: `get_widgets` reports the checkbox.

   *Open:* whether a tangent taken by a click is worked out again when the next
   vertex is added (§ 6). *Not built here:* a tangent offered from a vertex in
   another image (step 8), and a gesture that inserts a vertex between two
   others.

   *Built since: vertices of other images.* Image Detail draws a vertex in every
   photograph its position projects into. Its text is the paragraphs on projected
   vertices of
   [gui/annotation-view.md § "Drawing edges"](../gui/annotation-view.md#drawing-edges);
   the code is
   [`image_detail/edges/projected.rs`](../../crates/sfm-explorer/src/image_detail/edges/projected.rs).
   Decided by the maintainer on 2026-12-31: "once a vertex has a 3D coordinate, we
   should render it projected in all images in some way"; of the edge being edited
   on the bench, all its vertices and the lines that connect them; of other edges,
   the vertices in the image and the ones before and after each of those that have
   3D coordinates; and a projected vertex at 0.6 opacity, where one defined for the
   image is at 1.0. The first list is what was proposed to the maintainer with that,
   who has not objected; the second is this change's choice. Both stay the
   maintainer's to change.

   Proposed:

   - *A line* is at full strength only where both its ends are in the image shown,
     and at 0.6 otherwise.
   - *The mark* is hollow, with no arrow and no ticks.
   - *What is not drawn.* A vertex with no position, behind the camera or outside
     what the lens model covers, and the line breaks there.
   - *The gestures.* A click selects the vertex and leaves the image shown, a
     double-click goes to the vertex's own image, and a drag does nothing. *Move
     Vertex N to This Image* in the menu makes the step of *Switch image…*.
   - *The signs* stay only where the neighbour cannot be drawn here.
   - *A vertex behind a surface* is drawn anyway, to start with.

   Chosen:

   - *The line to a vertex behind the camera or outside the photograph* is cut off
     where the photograph ends, rather than left out, so that the edge is seen to
     go on. Only a vertex with no position breaks the line on both its sides.
   - *The shape of a line.* The curve the lens makes of the segment, as the outline
     of a patch on the bench is drawn. A distance's line is straight, and so is an
     edge's between two vertices of the image shown, as before.
   - *What a fisheye covers.* Nothing is drawn past the angle where its lens model
     folds back (`forward_fold_deg`), nor within 0.003 radians of straight behind
     it. Core's projection puts the first inside the picture, and a line past the
     second would be drawn across it. Nor is anything drawn that would be further
     than the photograph's own size outside it without its rolling shutter, whose
     step leads back into the picture from there.
   - *The selected stored edge* shows what every other stored edge shows, not what
     the one on the bench does.
   - *The 0.6 is times the edge's own opacity*, so an edge dimmed to 0.55 by *Show
     all edges* has its projected vertices at 0.33.
   - *A press between two marks.* Inside the ring of a vertex of the image shown it is
     that vertex's, which is a handle, and elsewhere the nearest mark's.
   - *The interaction rules.* A click on a mark selected the vertex's image before,
     which G1 did not state. G1 says now that a click on a mark or a line drawn over
     a photograph leaves the photograph shown. The sign, which changes it, is a
     control (G10).
   - *A projected mark's menu* has *Remove Vertex N* too, since it is a vertex of the
     edge on the bench. Of several places for the vertex in one photograph, *Move
     Vertex N to This Image* takes the first that *Switch image…* does not warn about.
   - *While vertices are added* the projected vertices stay, and the line to the next
     vertex comes from the last one where it projects. A click still gives no
     direction there.
   - *Over MCP.* No tool lists the marks Image Detail draws, so none lists these.

   *Open:* whether a vertex hidden behind a surface should be drawn otherwise, and
   whether the other photographs should show an edge that is stored and has no vertex
   in them.
6. **The endpoint rule past a flat square.** The limit as a field of
   `MeasurementEndpointOptions`, what a
   candidate and a refusal report, the reworded refusal, the Python
   binding, the readers of the rule, and the standing specs § 8 lists. It changes
   measurements and no edge code.

   *Built.* Its text is
   [core/reconstruction/measurement-endpoint.md § "Past a square's border"](../core/reconstruction/measurement-endpoint.md#past-a-squares-border);
   the code is
   [`measurement_endpoint.rs`](../../crates/sfmtool-core/src/reconstruction/measurement_endpoint.rs).
   What was decided for it, and what it chose, is under
   § "[What step 6 took](#what-step-6-took)". The default is `1/8` of the patch's
   width and not `0`, by the maintainer's answer on the limit. The pixel beside a
   cliff that a far surface's square holds, and the extended candidates beside a
   square that holds the pixel, came with step 8, for an edge's vertex.
7. **The endpoint rule past a measured surface.** The surface continued
   from its nearest point as it projects into the image, at the nearest
   texel's height. A change of its own, as the rule on measured surfaces
   was for measurements (#1467).

   *Built.* Its text is
   [core/reconstruction/measurement-endpoint.md § "Past a measured surface"](../core/reconstruction/measurement-endpoint.md#past-a-measured-surface);
   the code is
   [`measurement_endpoint/continued_surface.rs`](../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/continued_surface.rs).
   What was decided for it, and what it chose, is under
   § "[What step 7 took](#what-step-7-took)". *Left for later:* the tangent plane
   in place of the held height (§ "[Not in this draft](#not-in-this-draft)").
8. **A vertex's reading under its side flags.** The core function that
   reads a vertex's position from the rule's candidates, restricted by its
   tangent and flags, with each side's pick where both flags are set; its
   Python binding; the reading in the tool that reads an edge; and the
   offer of a tangent from a neighbour in another image, which needs the
   neighbour's position. Needs steps 1 and 6, and step 7 on measured
   surfaces; the offer extends the function of step 3, and the tool is one
   of step 4.

   *Built, but for the offer of a tangent.* Its text is
   [core/reconstruction/measurement-endpoint.md § "An edge's vertex"](../core/reconstruction/measurement-endpoint.md#an-edges-vertex)
   and [gui/annotation-view.md § "The edge"](../gui/annotation-view.md#the-edge); the code is
   [`measurement_endpoint/edge_vertex.rs`](../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/edge_vertex.rs).
   What it chose for the points it waited on is under
   § "[What step 8 took](#what-step-8-took)". *Left for the next change:* the offer
   of a tangent from a neighbour in another image, which now has the position it
   needs.
9. **Edges in the 3D view.** Each vertex at its reading's position, the
   lines between consecutive vertices, *Show all edges* in the 3D view's
   HUD, and the second option, *Edge vertex annotations*, with the arrows
   and the small surfaces of the flagged sides, and their fields of
   `get_viewer_3d_display` and `set_viewer_3d_display`. Needs step 8. It
   comes before step 10 so that a vertex's reading can be looked at before
   a command relies on it.

   *Built.* Its text is
   [gui/annotation-view.md § "Edges in the 3D view"](../gui/annotation-view.md#edges-in-the-3d-view);
   the code is
   [`viewer_3d/edges.rs`](../../crates/sfm-explorer/src/viewer_3d/edges.rs) and
   [`annotations/edge/shape.rs`](../../crates/sfm-explorer/src/annotations/edge/shape.rs).
   What it chose for the points of question 7 it waited on is under
   § "[What step 9 took](#what-step-9-took)".
10. **The switch when an image is dropped.** In the command that drops an
    image, each vertex in it is switched to a view in a kept image, with
    its tangent carried and its flags tested, and dropped where there is
    none; the same for an item on the bench; and the report of what was
    switched and dropped. Needs steps 1 and 8, and steps 3 and 4 for the
    item on the bench. An extrapolated position has views in other images since
    step 6.

    *Built.* Its text is
    [core/reconstruction/measurement-endpoint.md § "Moving an edge's vertex to another image"](../core/reconstruction/measurement-endpoint.md#moving-an-edges-vertex-to-another-image)
    and [core/reconstruction/stored-annotations.md](../core/reconstruction/stored-annotations.md#what-each-operation-does-to-the-edges);
    the code is
    [`measurement_endpoint/moved_vertex.rs`](../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/moved_vertex.rs).
    What it chose for the points of question 8 it waited on is under
    § "[What step 10 took](#what-step-10-took)".

### The panel steps

The decision of § "[Annotation View and the one selection](#9-annotation-view-and-the-one-selection)"
adds four pull requests, P1 to P4, and the decision of 2026-12-29 two more, P5
and P6. They are numbered apart from steps 1 to
10, so that every reference to a numbered step in this draft and in
[gui/bench.md § "Annotation items"](../gui/bench.md#annotation-items) stays
right. Each leaves the viewer working and its specs true. What each step
holds is the draft's proposal, but for the parts the maintainer decided:
the panel's name, the refused old wire name and the one Auto-Commit.

**The order** is P1, P2, P3, P4, all four before step 5. The maintainer
left it to whoever builds the steps ("Choose the order, whichever seems
best"), so it is this draft's choice and not the maintainer's decision. It
is the order the draft proposed before the answer, kept because the
dependencies below hold: P3 needs P1 and P2, and P4 needs P3 and the third
part of step 4, which is built. P1 and P2 depend on neither each other nor that
part, so either can come first, and P1 is put first, as the draft had it.
The rename lands
before the panel shows an edge, in a pull request of its own.

**Where they sit.** P1, P2 and P3 need only what is built through the bench
part of step 4 (pull request 1981). The third part of step 4, the MCP tools
for the remaining editing steps (pull request 1985), depends on none of
them. P4 needs the third part, because
Auto-Commit for an edge needs steps that can be committed. All four come
before step 5, so that step 5's gestures in Image Detail are
written once, against the one selection, raise the panel that exists, and
follow Auto-Commit. Steps 8 and 9 each add to the panel: a vertex's 3D
position in its row, and the framing of an edge on a double-click.

- **P1. The one selection.** `AppState` holds one value for a selected
  stored measurement or annotation in place of the two fields;
  `select_measurement` and `select_annotation` each replace it; the focused
  item's rule covers both kinds at once; an undo or a redo follows the map
  of the selection's kind; and the tool `select_annotation`. `get_scene`'s
  `selection` keeps its fields. No panel changes and nothing is renamed.
  What a person sees: selecting an edge deselects the selected measurement,
  whose row is no longer drawn selected and whose marks, with *Show all
  measurements* off, are no longer drawn in the views; and selecting a
  measurement deselects the selected edge; so the pull request carries
  screenshots of
  the Scene tree and a view. It makes true the selection sections of
  [gui/annotation-view.md](../gui/annotation-view.md),
  [gui/scene-graph.md](../gui/scene-graph.md),
  [gui/bench.md § "The focused item"](../gui/bench.md#the-focused-item),
  [gui/mcp-server.md](../gui/mcp-server.md) and G1 of
  [gui/interaction-rules.md](../gui/interaction-rules.md). *Changes these
  built choices:* in the listing and reading part of step 4, "The
  selection" (held beside the selected measurement, one of each at once,
  and no tool that selects an annotation); in the bench part, "The
  selection and the focused item" (an annotation item's focus and a stored
  annotation's selection leave the selected measurement and a focused
  measurement item alone). *Waits on:* nothing but the direction; the names
  of the type and the field are the draft's proposal and can be changed
  later without a change on the wire.

  *Built: the one selection.* `AppState` holds one value for either kind,
  so a stored measurement and a stored edge are never both selected. Its text is
  [gui/annotation-view.md § "The selection"](../gui/annotation-view.md#the-selection),
  [gui/scene-graph.md § "Tree rows"](../gui/scene-graph.md#tree-rows),
  [gui/bench.md § "The focused item"](../gui/bench.md#the-focused-item),
  [gui/mcp-server.md § "The six selection tools"](../gui/mcp-server.md#the-six-selection-tools)
  and G1 of [gui/interaction-rules.md](../gui/interaction-rules.md); the
  code is [`state.rs`](../../crates/sfm-explorer/src/state.rs),
  `select_focused_item` in
  [`bench.rs`](../../crates/sfm-explorer/src/bench.rs), `move_cursor` in
  [`state/edits.rs`](../../crates/sfm-explorer/src/state/edits.rs) and
  `select_annotation` in
  [`mcp/annotations.rs`](../../crates/sfm-explorer/src/mcp/annotations.rs).
  *Not built in this step:* any change to the panel, whose rename (P2) and
  whose edge (P3) have been built since, and Auto-Commit for an edge, which P4
  has built since.
  That there is one selection from the union is the maintainer's decision. Each point below is this step's choice, taken from § 9's proposal
  where it has one, and stays the maintainer's to change:

  - *The state's names.* Those of this step named both kinds; panel step P5
    has replaced them with the ones § 9 gives.
  - *The selected endpoint.* § 9 says only that it is kept "only with a
    measurement selected". Built: selecting an annotation clears it, and so
    does focusing an annotation item, with the measurement. It is still set
    for an endpoint of a focused measurement item that has no stored row, as
    before. Panel step P5 has since made it the one selected vertex.
  - *The Action Log.* As § 9 proposes: a selection that replaces one of the
    other kind writes its own `Selected …` row and no `Deselected …` row.
    No text changed.
  - *The focused item.* As § 9 proposes: focusing a measurement or an
    annotation item selects its origin or clears the one selection,
    whichever kind was selected, and selecting a stored row unfocuses a
    focused measurement or annotation item whose origin it is not, so a row
    of the other kind always does. Everything that selects a row goes
    through `select_measurement` or `select_annotation` and so follows this:
    a click, a tool, a put on the bench, and a commit, which selects the row
    it wrote. So committing a measurement item that is not the focused one
    unfocuses a focused annotation item, as it already unfocused a focused
    measurement item, and the reverse. A focused track is left alone by
    both.
  - *Undo and redo with an item focused.* One rule for the two kinds: where
    a measurement or an annotation item is focused and the one selection was
    its origin before the move (or both were none), the selection after the
    move is its origin at the version landed on.
  - *The row maps.* Two, unchanged. The selection follows the map of its own
    kind (`AppState::follow_annotation_step`). An image sort moves the selection of neither
    kind, as before.
  - *`select_annotation`.* Takes `reconstruction_label` (the selected
    reconstruction where it names none), `annotation_kind` (default `edge`)
    and `annotation_index`, as `get_annotation` does, and answers the
    `selection` block. It is listed in the tool category *Scene and
    selection*, beside `select_measurement`, and not under *Annotations*,
    which this draft does not say; the selection tools are documented
    together. Its refusals are `select_measurement`'s in the same words: an
    index that is not a whole number zero or more, a missing index, an index
    past the rows with the count, an unknown kind and an unknown
    reconstruction. A refused call changes nothing.
  - *A background task.* The draft does not say. `select_annotation` is
    taken while a task holds the node, as `select_measurement` and every
    other selection tool is: a selection pushes no version.
  - *The wire's `selection` block.* This step left it as it was; panel step P5
    has since given it one `annotation` and one `vertex`.
  - *The interaction rules.* Of the rows § 9 lists, this step changed G1's
    opening sentence and the sentence of G1's "A stored annotation" row that
    said the selected measurement stays. P2 has since changed the panel's
    name in the rows that have it, and P3 what the rows say of the edge's
    link, the vertex row and the panel raised for an edge.
  - *What a person sees.* As § 9 says: with *Show all measurements* off,
    selecting an edge stops the views drawing the measurement that was
    selected, and its Measurements row is drawn unselected; selecting a
    measurement draws the edge's row unselected.
- **P2. The rename.** `Tab::AnnotationView`, the title `Annotation View`,
  the wire name `annotation_view`, the module `annotation_view.rs` and its
  tests, the struct, the spec moved to `gui/annotation-view.md` with every
  link and anchor that points at it, the tool catalog's descriptions, the
  `ui_basic` tests, and the layout tests' case for a renamed panel's old
  name, which gains `measurement_view`. The panel shows exactly what it
  showed. A before and after screenshot of the tab and of the Panels menu.
  It is a rename and nothing else, so that it can be reviewed by reading
  the names. *Changes these built choices:* none of this draft's; it
  changes the panel's name in [gui/panel-layout.md](../gui/panel-layout.md)
  and in every spec that names the panel, and the release that carries it
  says that a saved layout naming `measurement_view` has to be saved again.
  *Waits on:* nothing; the old wire name is refused (question 13). A better
  name for the panel, if one is found before this step, changes the names
  it writes and nothing else. It is independent of P1. Between P2 and P3
  the panel titled Annotation View shows only measurements. Folding P2 into
  P3 would avoid that at the cost of a rename of some hundreds of lines in
  the same review as the new body, and is not chosen (question 15).

  *Built: the rename.* The panel is `Tab::AnnotationView`, titled Annotation
  View and named `annotation_view` in a layout file and over MCP. Its text is
  [gui/annotation-view.md](../gui/annotation-view.md), moved from
  `gui/measurement-view.md`, and
  [gui/panel-layout.md § "Vocabulary"](../gui/panel-layout.md#vocabulary);
  the code is
  [`annotation_view.rs`](../../crates/sfm-explorer/src/annotation_view.rs),
  [`dock.rs`](../../crates/sfm-explorer/src/dock.rs) and
  [`layout.rs`](../../crates/sfm-explorer/src/layout.rs). The panel's name
  and the refused old wire name are the maintainer's decisions. A layout file
  or an MCP call that names `measurement_view` is refused with the ordinary
  unknown-panel sentence, and `LAYOUT_VERSION` is unchanged. *Not built:*
  anything of an edge in the panel (P3) and Auto-Commit for an edge (P4), both
  built since. Two
  points are this step's own:

  - *What keeps its name.* The items named for a measurement and not for the
    panel, such as `AppState::measurement_auto_commit`, the module
    `measurement_marks` and `app::apply_measurement_open`.
  - *The release's statement.* The repository holds no changelog or release
    notes file, so the sentence that a saved layout naming
    `measurement_view` has to be saved again is not in it. It is for the
    notes of the release that carries this step.
- **P3. The edge in the panel.** The panel's states for a stored edge and
  for a focused annotation item: the header, the count line and the vertex
  rows with their click and double-click; the empty state listing the
  edges; the **Edit** box ticked for an annotation item, with the toolbar's
  *Commit*, *Discard* and *Rename*, each of which calls a step the bench
  part built; and the raise of the panel from a double-click on an
  Annotations row, *Edit on Bench* and a double-click on a Bench
  Annotations row. Commit stays on request in this step. Screenshots of
  each state. *Changes these built choices:* in the bench part, "A panel or
  none" (none, with no raise); the rows of G2 for a stored annotation and
  for an item on the bench, which the first two parts of step 4 wrote; and the
  sentence of [gui/bench.md § "Annotation items"](../gui/bench.md#annotation-items)
  that no panel edits an annotation item. *Waits on:* nothing in the open
  questions; what a vertex row shows is § 9's proposal. Needs P1, so that
  the panel has one thing to show, and P2.

  *Built: the edge in the panel.* Its text is
  [gui/annotation-view.md § "The edge"](../gui/annotation-view.md#the-edge)
  and [§ "The Edit box"](../gui/annotation-view.md#the-edit-box) there,
  [gui/bench.md § "Annotation items"](../gui/bench.md#annotation-items),
  [gui/scene-graph.md § "Tree rows"](../gui/scene-graph.md#tree-rows) and the
  rows of [gui/interaction-rules.md](../gui/interaction-rules.md) that § 9
  lists; the code is
  [`annotation_view/edge.rs`](../../crates/sfm-explorer/src/annotation_view/edge.rs),
  [`annotation_view.rs`](../../crates/sfm-explorer/src/annotation_view.rs) and
  `app::apply_annotation_open`. *Not built in this step:* Auto-Commit
  for an edge and the **Label** field, which P4 has built since; the controls
  that change a vertex; the crop of a
  vertex and the entry that starts an edge (step 5); its mark in Image Detail,
  which the drawing half of step 5 has added since; a vertex's 3D position
  (step 8); and the edge in the 3D view (step 9), both added since.
  The panel says nothing of what it does not have. The states, the bodies, the
  gestures, the box and the raises are as § 9 proposes. Each point below is
  this step's choice, and stays the maintainer's to change:

  - *Where the body is.* `annotation_view/edge.rs`, as § 9 proposes. The
    distance measurement's body stays in `annotation_view.rs`, which § 9
    leaves to this step: moving it would put some two thousand unchanged lines
    in the same review.
  - *A vertex row.* Three lines: the index and the image's name, the pixel
    and the tangent, and the flagged sides in the words the Scene tree's hover
    text has. The pixel is written to one decimal and the tangent to three,
    with the whole numbers in the hover text. The rows are of one height, so
    that only the ones in view are laid out.
  - *A selected vertex.* None was held, § 9 leaving that to step 5, whose
    entering half adds it for the focused edge item. On a stored edge a
    Ctrl-click on a vertex row of the selected image clears the image, which
    is what G1 says of a target that denotes an image.
  - *A vertex row's right-click.* No menu, as a stored measurement's endpoint
    block has none.
  - *The toolbar.* *Commit* is always shown for an annotation item, and greyed
    with the commit's own sentence, since with no Auto-Commit it is the
    panel's only way to write the item. A commit of an item its row already
    holds writes the no-effect row, as a measurement's does with Auto-Commit
    clear. *Rename* renames the item on the bench, as a measurement item's
    does, and leaves the edge's own label. An open *Rename* field closes when
    another item is focused. This holds for a measurement item too, whose field
    came back before this step when the focus went to another measurement item
    and returned. No Auto-Commit box is drawn, since the setting did not
    govern an annotation item before P4, which has added the box and hides
    *Commit* while the row holds the item.
  - *The edge's own label.* In the header of both states, read-only. § 9
    gives an item's label a field, which P4 has added.
  - *The empty state.* Its line covers both kinds, `No annotation
    selected`, and the measurements and the edges are two
    lists with a heading each, in the Scene tree's order. A kind with nothing
    stored has no list. The two scroll together, where the measurements' list
    had no scroll area of its own.
  - *The **Edit** box with nothing selected.* The last item of either kind,
    as § 9 proposes; the sentence that greys it names the ways in for both.
  - *A label that is long or holds a line break.* One line in the panel, with
    the rest in the hover text.
- **P4. Auto-Commit and the fields for an edge.** The panel's Auto-Commit
  governs annotation items: each step on an edge item is committed with it
  where the item can be committed, in one version, with the line under the
  toolbar for an edge of one vertex; *Commit* hidden where the row holds
  the item; a tick commits what the focused item holds; the **Label**
  field; and the edge's step tools and `create_bench_edge` following the
  setting, their replies carrying `auto_commit`, `committed` and
  `commit_refused`. The controls on a vertex row are added here for the
  steps the viewer has by then. *Changes these built choices:* in the bench
  part, "Commit on request or with each step" (on request, with Auto-Commit
  not applied to an annotation item) and "What the tools answer" for
  `create_bench_edge`; the same choice in the third part of step 4; and the
  sentence of [gui/bench.md § "Annotation items"](../gui/bench.md#annotation-items)
  that an annotation item is committed only by `commit_bench_annotation`.
  *Waits on:* nothing in the open questions. Needs P3, whose toolbar,
  header and vertex rows for an annotation item it changes, and the third
  part of step 4, which is built (pull request 1985). That one setting
  covers both kinds
  is decided (question 14); the case of an edge of one vertex and the
  fields of the replies are § 9's proposal.

  *Built: Auto-Commit and the **Label** field for an edge.* Its text is
  [gui/annotation-view.md § "Auto-Commit"](../gui/annotation-view.md#auto-commit)
  and [§ "The edge"](../gui/annotation-view.md#the-edge) there,
  [gui/bench.md § "Annotation items"](../gui/bench.md#annotation-items) and
  [gui/mcp-server.md § "The edge item's step tools"](../gui/mcp-server.md#the-edge-items-step-tools);
  the code is
  [`bench/annotation.rs`](../../crates/sfm-explorer/src/bench/annotation.rs),
  [`bench/annotation/distance.rs`](../../crates/sfm-explorer/src/bench/annotation/distance.rs),
  [`annotation_view/edge.rs`](../../crates/sfm-explorer/src/annotation_view/edge.rs)
  and
  [`mcp/annotations.rs`](../../crates/sfm-explorer/src/mcp/annotations.rs).
  *Left to step 5:* the controls that change a vertex, below. What the setting does
  with an edge is as § 9 proposes. Each point below is this step's choice, and
  stays the maintainer's to change:

  - *The setting's name.* `AppState::measurement_auto_commit`,
    `get_measurement_auto_commit` and `set_measurement_auto_commit` keep their
    names, and so does the field `measurement_auto_commit` of the tools'
    replies, as § 9 says. Their texts say that the setting covers both kinds. It
    lives for the session and is saved nowhere, so no stored value is affected.
  - *The controls on a vertex row.* None is added. § 9 leaves which of them are
    fields in the panel and which are gestures in Image Detail open with step
    5's gestures, and puts none on the row, so the image and pixel, the
    tangent, the two flags, the removal and the reversal were left to step 5,
    which has all of them but the reversal in Image Detail. The reversal is made
    over MCP.
  - *The line's colour.* The ordinary text colour for an edge that has no
    stored row and one vertex, where that is what refuses the commit. The error
    colour where a camera model proposal refuses it, and for a stored edge cut
    to one vertex, whose row no longer holds what the item does.
  - *The replies of a start.* `create_bench_edge` carries the three fields
    though `committed` is null in every reply, so that a caller reads one shape
    from every tool that steps an item.
  - *What the tick's reply names.* `committed` of `set_measurement_auto_commit`
    is `annotation_kind`, `annotation_index` and `replaced` where the focused
    item is an annotation, the shape the commit tool gives.
  - *The **Label** field.* A measurement's label field, with the text being
    typed dropped when another item is focused, also one of the same label on
    another node's bench.

- **P5. A measurement is an annotation.** The maintainer's decision of
  2026-12-29 (§ "[The word *annotation* in the viewer](#the-word-annotation-in-the-viewer)"),
  in the glossary, the viewer's selection and the `selection` block. *Built:*
  `AnnotationRef` names a stored annotation of either kind and
  `AppState::selected_annotation` holds the selected one;
  `AppState::selected_vertex` holds the selected vertex of either kind, with one set of
  rules in
  [`bench/annotation/selected_vertex.rs`](../../crates/sfm-explorer/src/bench/annotation/selected_vertex.rs),
  specified in
  [gui/bench.md § "The selected vertex"](../gui/bench.md#the-selected-vertex). Each
  point below is this step's choice, the maintainer's to change:

  - *Where the two sets of rules differed.* A distance's endpoint could be selected
    on the stored row and an edge's vertex only on the item, so the vertex of a stored edge
    can now be selected too, by a click on its row or mark. An edge's vertex was
    cleared when its item was unfocused and a distance's endpoint was not, so both are now
    kept while the row and the item hold the same vertices.
  - *The wire.* `annotation` with `annotation_kind` `distance` or `edge`, and
    `vertex`, an index. `select_measurement` and `select_annotation` take `vertex` too.
  - *The panel's list of edges* is headed `The edges X stores:`.
  - *Not built in this step:* one tool in place of each pair, one group in the
    Scene tree and the module and file names, which P6 has built since, and
    anything of the `.sfmr` format or the Python names.

- **P6. One group, one set of tools.** Decided by the maintainer: one
  *Annotations* group in the Scene tree, the paired MCP tools merged into one
  each, and "Refuse the old wire name, no cruft from back compat", so an old
  tool name or argument is refused as any unknown one is. *Built:*
  [gui/scene-graph.md § "Tree rows"](../gui/scene-graph.md#tree-rows),
  [gui/mcp-server.md](../gui/mcp-server.md#list_annotations--get_annotation) and
  the viewer's `AppState` calls, one for both kinds in
  [`bench/annotation.rs`](../../crates/sfm-explorer/src/bench/annotation.rs).
  Each point below is this step's choice, the maintainer's to change:

  - *One document shape.* A distance reports its endpoints under `vertices`, as
    an edge its vertices, because the selection's `vertex` and the `vertex`
    argument of `select_annotation` count both alike.
  - *A name of its own.* The tool that sets the distance a person states is
    `set_bench_stated_distance`, after core's `set_stated_distance`, since
    `set_bench_distance_distance` reads badly.
  - *What keeps its name.* `get_measurement_scale`,
    `scale_reconstruction_to_median_measurement` and *Show all measurements*,
    which are about every measurement whatever its kind, and *New Measurement
    from Here*.
  - *The bench's group.* One *Bench Annotations* group holds the distance items
    and the edge items, in the bench's own order, which is the order `get_bench`
    lists them in, and not the distances first as the stored group has them.
  - *Not built in this step:* anything of the `.sfmr` format, core or the Python
    names, which P7 has changed since.

- **P7. One section in the file.** Decided by the maintainer on 2026-12-29:
  "Let's move the distances into the annotations directory as you recommend".
  *Built:* `.sfmr` version 22 stores the distances under `annotations/distance/`,
  with the count `annotation_distance_count` and one hash for both kinds, and a
  file of version 17 to 21 is read from `measurements/distance/`
  ([formats/sfmr-file-format.md § "Version 21 → Version 22"](../formats/sfmr-file-format.md#version-21--version-22)).
  In Rust and Python one value holds both kinds
  ([core/reconstruction/stored-annotations.md](../core/reconstruction/stored-annotations.md)).
  Each point below is this step's choice, the maintainer's to change:

  - *One value for both kinds.* `clone_with_changes(annotations=...)` replaces
    every kind, so a caller that changes one passes the other along.
  - *What keeps its name.* `resolve_distance_measurements` and
    `distance_measurement_scale`, which compute with the length as a
    measurement, and the bench's editable measurement and editable annotation.

Step 5 then adds what it adds today, and three things to the panel: the
crop of each vertex with its arrow and ticks, the raise of the panel by the
entry that starts an edge, and, if they are put there, the two toggles for
the flags.

The questions that block the first step are the ones to settle first: the
names still open, the format version, the tangent's tolerance and type, the
least number of vertices, and whether a vertex with no other image is
dropped by itself or with its whole edge. The limit of the endpoint rule
and its unit, and what the rule's change means for measurements, block step
6 and with it steps 7 to 10, and block nothing in steps 1 to 5.
