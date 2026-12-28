# Geometric annotations: edges drawn in the photographs

**Status:** Draft. Nothing here is built. Decided by the maintainer: the edges
are stored in a section of their own beside `measurements/`, not as a kind of
measurement, and that section is made to hold several kinds of geometric
annotation, the edge first and a corner later
(§ "[Where it is stored](#1-where-it-is-stored-and-what-it-is-called)"); in
the first version an edge is marked by its polyline, with no type stored, and
each vertex carries two flags, whether there is a surface to the left of the
edge and whether there is one to the right; the direction of an edge in its
image is that of increasing vertex index, and right is a driver's right when
driving along the edge on the image; at a vertex within the polyline the
direction is an approximation of the edge's tangent, probably the bisector;
and the count of the edges is named `annotation_edge_count`
(§ "[An edge is its polyline and side flags, with no type](#2-an-edge-is-its-polyline-and-side-flags-with-no-type)").
The maintainer said earlier that two kinds of edge should be distinguished,
one where the photograph shows both of the surfaces that meet at the edge, and
one where a surface ends and a different surface is seen behind it. That is
kept as the reason a type may be added later, and the type is a possible
future addition.
Proposed and not decided: every other name here, the section's and the
flags' entry included, and how the flags are stored, set, drawn and read.
Open: whether an edge lies in one image or has an image per vertex; how a
file says where there is no edge; what reads the edges in the first version;
the editing steps and the viewer's part; and the format version the change
takes. See each numbered section. Also decided by the maintainer: a vertex's
image and pixel are read as a 3D position by the same rule as a measurement
endpoint's, and that one rule is made more liberal, for endpoints and
vertices alike. The direction on what more liberal means stands, its details
all open: the rule looks at the nearest keypoints in the image and extends
their square or surface by a few texels
(§ "[A vertex's 3D position](#8-a-vertexs-3d-position)"), and a measured
patch surface is continued past its included texels from its nearest point
as it projects into the image. A vertex's flags
restrict which of that rule's candidates the vertex takes. The file still
stores no 3D position.

New. It would add a section to
[formats/sfmr-file-format.md](../formats/sfmr-file-format.md) and a third kind
of item to the bench
([core/bench/bench.md](../core/bench/bench.md),
[gui/bench.md](../gui/bench.md)), and it follows the editable measurement
([core/bench/editable-measurement.md](../core/bench/editable-measurement.md))
and Measurement View ([gui/measurement-view.md](../gui/measurement-view.md))
throughout. It would also change the rule that reads a measurement
endpoint as a 3D position
([core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)).

## Purpose

A reconstruction can store distance measurements: lengths between two
**endpoints**, each a pixel in one image and not a 3D point
([formats/sfmr-file-format.md § 10 "Measurements"](../formats/sfmr-file-format.md#10-measurements-optional-version-17)).
This draft proposes that it can also store **edges drawn in its photographs**.
An edge is a polyline whose vertices are pixels of an image, stored as a
measurement's endpoints are. A person draws it by eye in a photograph, where
a surface has a crease or where a surface ends. The file stores no type that
says which of the two an edge is. It stores, for each vertex, whether there
is a surface to the left of the edge and whether there is one to the right
(§ 2).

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
  its continuity test's thresholds needs each test's reading "at edges of the
  four kinds, marked by a person, which neither the recorded session nor its
  saved files supply": a crease that a person says is the end of a surface,
  beside a roll that a person kept
  (§ "[The four tests](flood-fill-surface.md#the-four-tests)"). Its open
  questions on the continuity test and on a roll against a crease wait on
  such examples (§ "[Open questions](flood-fill-surface.md#open-questions)").
  An edge drawn in the photographs is part of such a mark. It says where
  the edge is in a photograph and, at each vertex, on which sides of it
  there is a surface. The first version stores no type that names the kind
  of the edge (§ 2), and it does not state the turn across a crease.

This draft covers storing the marks, editing them and reading them back. It
designs no step that uses them (§ "[Not in this draft](#not-in-this-draft)").

## What exists

The draft builds on these, each checked against the code:

- **The `measurements/` section**
  ([formats/sfmr-file-format.md § 10](../formats/sfmr-file-format.md#10-measurements-optional-version-17)).
  One subdirectory per kind, each with its own `metadata.json.zst` and
  columns; `distance/` is the only kind. A kind is present if and only if its
  metadata is, and then has at least one row. Its count is a top-level key
  named for the kind, `distance_measurement_count`, repeated in the kind's own
  metadata. One section hash, `measurements_xxh128`, covers every kind's
  entries and is folded into `content_xxh128`. The unit of a row is a `uint8`
  code into a legend the kind's metadata holds (`unit_names`); a writer writes
  the canonical legend and a reader accepts any legend of defined names. The
  labels are a JSON array, one non-empty string per row. An endpoint is an
  index into `images/` as `uint32` and an `(x, y)` pixel as `float32`, inside
  `[0, width) × [0, height)` of that image's camera; an absent endpoint is
  `0xFFFFFFFF` and `NaN`. In the format crate the section is
  `MeasurementsData`, with one `Option` field per kind.
- **The format's variable-length rows.** A point's observations are stored as
  flat per-observation columns of `M` rows, sorted by point, with the number
  of each point's observations in
  [`tracks/observation_counts.{N}.uint32.zst`](../formats/sfmr-file-format.md#tracksobservation_countsnuint32zst).
  The total `M` is a metadata count, so every entry's name is fixed by the
  metadata.
- **The format-version rule**
  ([formats/format-versions.md § "When a format's version changes"](../formats/format-versions.md#when-a-formats-version-changes)):
  a new optional entry changes the version, and so does a change to what a
  hash covers. `SFMR_FORMAT_VERSION` is 21.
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
  measurements and its measurement items on the bench, Measurement View shows
  and edits one, Image Detail and the 3D view draw them, and the item's marks
  in Image Detail are handles that set an endpoint's pixel
  ([gui/measurement-view.md](../gui/measurement-view.md),
  [gui/bench.md § "Measurement items"](../gui/bench.md#measurement-items)).
  The MCP tools for them are listed in
  [gui/measurement-view.md § "MCP"](../gui/measurement-view.md#mcp) and
  specified in [gui/mcp-server.md](../gui/mcp-server.md#list_measurements--get_measurement).
- **What happens to measurements when the reconstruction changes.**
  `SfmrReconstruction::subset_by_image_indices` keeps a stored row whose
  present endpoints all lie in images that are kept, gives them their new
  indexes, and drops every other row; the viewer's image delete does the
  same to the stored rows
  ([gui/measurement-view.md § "The selection"](../gui/measurement-view.md#the-selection)).
  An item on the bench has an endpoint in the deleted image cleared, and is
  discarded when it is left with none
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

## 1. Where it is stored and what it is called

**Decided:** a sibling section of `measurements/`, which holds geometric
annotations of several kinds. The maintainer: "Probably a sibling section.
Something where we'll put multiple geometric annotations like edge, corner,
etc." The alternative, a kind under `measurements/` beside `distance/`, was
not chosen. An annotation states no quantity: a measurement is "a real-world
quantity tied to places in the photographs", and an edge says only where
something is.

**Proposed, not decided: the names.** The section is `annotations/`, with one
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
- `labels.json.zst`, a JSON array of one string per row, under the rule the
  measurement labels follow (not empty, not only white space, stored as
  given);
- a **vertex**: an index into `images/` as `uint32` and an `(x, y)` pixel as
  `float32`, in the pixel convention of `tracks/keypoints_xy`, finite and
  inside `[0, width) × [0, height)` of the image's camera. This is a
  measurement endpoint's form and its validity rule, so one check in the
  format crate and one in core can serve both.

A corner, by these rules, is one vertex per row: `image_indexes.{N}.uint32`,
a pixel column of shape `(N, 2)`, and the labels. It is named here only to
show that the layout holds it; this draft does not propose it.

### The edge kind's entries

An edge has a variable number of vertices. The format's one precedent is the
tracks: flat per-element columns and a per-row count. The edge kind follows
it, with `N` the number of edges and `V` the total number of vertices:

```
annotations/
└── edge/
    ├── metadata.json.zst
    ├── image_indexes.{N}.uint32.zst     # the image each edge is drawn in
    ├── vertex_counts.{N}.uint32.zst     # vertices per edge
    ├── vertices_xy.{V}.2.float32.zst    # every edge's vertices, edge by edge, in the order that gives the edge its direction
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
are the next `vertex_counts[i]` rows of `vertices_xy`. Offsets in place of
counts would let a reader find an edge without a running sum, but the format
has no offset column and a reader of this size of data sums at no cost.

**The side flags' entry** (the flags are decided, § 2; the entry's name and
layout are proposed). `vertex_sides_left_right.{V}.2.uint8.zst` has shape
`(V, 2)` and type `uint8`, row `j` for the vertex of row `j` of
`vertices_xy`. Column `0` is `1` where there is a surface to the left of the
edge at that vertex and `0` where there is not, and column `1` is the same
for the right. A reader and a verifier refuse any other value. The entry is
required where the kind is present: an edge without its flags is not a valid
edge of the first version. The name ends with its columns in their order, as
`vertices_xy` does, and the layout is the one the format has for two
yes-or-no values per row,
[`tracks/zncc_self_similarity_ellipse_axes_is_at_least.{M}.2.uint8.zst`](../formats/sfmr-file-format.md#the-self-similarity-ellipse).
The alternative is one `uint8` per vertex with bit 0 for the left and bit 1
for the right, `vertex_side_bits.{V}.uint8.zst`. It is half the size before
compression and leaves six bits for later flags; the format packs bits only
for the per-texel visibility, where there are many per row, and a column per
flag reads without a mask. The kind's metadata takes no key for the flags:
their row count is `edge_vertex_count`.

This is the layout for an edge that lies in one image, which § 3 recommends.
With an image per vertex, `image_indexes.{N}` becomes
`vertex_image_indexes.{V}.uint32.zst`, one per vertex, and nothing else
changes in the entries; left and right would then need a direction for a
segment that lies in no one image, which § 2's definition does not give.

Two rules are left open because they depend on the editing steps (§ 6):

- **The least number of vertices.** A distance row may be stored with an
  endpoint absent, "so a row can be stored while it is still being placed".
  The same reasoning allows an edge of one vertex, which draws no segment. The
  alternative is at least two, which keeps every stored edge drawable and
  means an edge with one vertex exists only on the bench. An edge has no
  absent vertex either way: a vertex not placed is not in the row. An edge
  of one vertex has no segment and so no direction, and its flags then say
  nothing about a side (§ 2), which counts for at least two. The same holds
  for an edge whose vertices are all at one pixel; whether two neighbouring
  vertices may be at the same pixel is open with it.
- **Whether a polyline may be closed.** Nothing in this draft needs it but
  one option of § 4. A closed polyline keeps a direction: its first and
  last vertex would each have a segment arriving and one leaving, as a
  vertex within the polyline has, and what is enclosed is to the right of
  one drawn clockwise as the photograph is displayed and to the left of one
  drawn the other way.

### What a new section costs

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
  wrote. The side flags are an entry of the section from its first version,
  so they take no version of their own and no file holds an edge without
  them. A reader of the older version, given a file with annotations,
  refuses it as newer, which is what stops it from dropping them on a
  re-save. A file of an older version has no annotations and reads as
  before; a file of the new version without the section is valid, and its
  hash and metadata carry no annotation key.
- **The parts of a version change**
  ([format-versions.md § "What a version change consists of"](../formats/format-versions.md#what-a-version-change-consists-of)):
  the constant, the writer, the reader, the verifier, the tests of each
  older version and the format spec's section, version subsection and
  history line. `sfm ws upgrade` rewrites a `.sfmr` by loading and saving,
  so it follows from the reader and the writer.
- **`MeasurementKind` and the editable measurement do not change.**
  `MeasurementKind` keeps its one variant, and every reader of the
  measurements (`resolve_distance_measurements`, the scale to median
  measurement, `merge_measurements`, Measurement View, the measurement
  tools) reads what it reads today. The cost is on the other side: the
  annotations need what the measurements have, a kind enum, an editable
  item, a place in `ImageSet` and in `EditedReconstruction`'s overlay beside
  the measurements of the value's own
  ([core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md#measurements-of-the-values-own)),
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

**Decided: each vertex carries two side flags** ("[The side flags](#the-side-flags)"
below), which the maintainer first raised as a possibility and then adopted
for the first version.

So a stored edge is its image, its vertices, each vertex's two flags, and its
label (§ 1). It says that a person saw an edge along that polyline in that
photograph, and at each vertex whether there is a surface to the left of the
edge and whether there is one to the right. It stores no name for the kind
of edge. The label is free text and can say more, but no reader may rely on
it.

This draft still uses two words for the two cases a person draws an edge at.
They are words for the scene, and the file records neither:

- **A crease.** The photograph shows both of the surfaces that meet at the
  edge, and they are connected along it: a wall meeting the floor, a fold.
- **A cliff.** One surface ends at the edge, and what the photograph shows
  beside it is a different surface, behind it: a table's rim against the
  floor, a chair leg against a carpet.

**An edge is a statement about its own photograph.** A crease is a line on
the object: every photograph that sees it shows the same line of the
surface. A cliff is where a surface stops being seen from one camera. Where
the surface ends at a sharp rim, that is again one line on the object. On a
rounded object it is not: the outline seen from each photograph is a
different curve on the object, the places where that camera's rays graze the
surface. The file does not say which of these an edge is, so nothing may
carry an edge into another view through the reconstruction's geometry and
treat the result as a mark a person made. A step that wants an edge in
another photograph needs one drawn there.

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
- the direction of an edge in its image is the direction of increasing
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

The rest of this subsection is this draft's working-out of those sentences.
It is proposed, not decided.

**Right, stated in pixel coordinates.** A vertex's pixel is in the format's
pixel space: the origin at the image's top-left, `x` increasing to the right,
`y` increasing downward, and the pixel in column `x` and row `y` with its
centre at `(x + 0.5, y + 0.5)`
([formats/sfmr-file-format.md § "Pixel space"](../formats/sfmr-file-format.md#pixel-space)),
which is the convention of `tracks/keypoints_xy` and of a measurement
endpoint. Let the direction of the edge at a vertex be `(dx, dy)` in those
coordinates. Then:

- the right-hand side is the direction `(-dy, dx)`, and the left-hand side
  is `(dy, -dx)`;
- a pixel `p` is to the right of the edge at a vertex `v` where
  `dx · (p.y − v.y) − dy · (p.x − v.x) > 0`, to the left where it is
  negative, and on the line through `v` along the direction where it is `0`.

For an edge that runs toward `+x`, `(dx, dy) = (1, 0)`, the right is
`(0, 1)`, toward `+y`, which is down in the photograph as displayed: a
driver heading to the right of the picture has the bottom of the picture on
their right. For an edge that runs toward `+y`, down the picture, the right
is `(-1, 0)`, the left of the picture. Because `y` increases downward, this
is the opposite sign from the right-hand side in a graph whose `y` axis
points up, where the right of `(dx, dy)` is `(dy, -dx)`. The statement is
for the photograph displayed as stored, `x` to the right and `y` down; a
view that shows it mirrored would show the sides exchanged, and the stored
flags mean the sides in pixel coordinates.

**The direction at each vertex.**

- *The first and the last vertex* use the one segment they have: the first
  the direction to the second vertex, the last the direction from the one
  before it.
- *A vertex within the polyline* uses the bisector, taken as the sum of the
  unit directions of the arriving and the leaving segment, normalised:
  with `a` the unit direction from the vertex before to this one and `b`
  the unit direction from this one to the next, `(a + b) / |a + b|`. It
  halves the turn at the vertex. It is the tangent at the vertex of the
  circle through the three vertices only where the two segments have the
  same length; in general that tangent is `l_b · a + l_a · b` normalised,
  with `l_a` and `l_b` the lengths of the arriving and the leaving segment,
  which leans toward the direction of the shorter segment. Proposed: the
  plain bisector. It is the maintainer's likely choice, and it depends only
  on the two directions, so moving a far vertex along its segment's line
  changes no side at this one. Both forms reverse exactly when the edge's
  vertex order is reversed, so either keeps "reversing swaps left and
  right" true. Open: which approximation, and whether the difference
  matters at the turns a person draws.
- *A segment of no length*, between two neighbouring vertices at the same
  pixel, has no unit direction. Proposed: the direction at a vertex is
  taken from the nearest vertex before it, and the nearest after it, that
  is at a different pixel. An edge whose vertices are all at one pixel, an
  edge of one vertex included, has no direction, and its flags are then not
  used (§ 8). Whether the file may hold such neighbours or such an edge at
  all is open with the least number of vertices (§ 1).

**A vertex where the polyline doubles back.** Where the leaving segment
runs back along the arriving one, `a + b` is zero or close to it. The
bisector is then undefined or turns by a large angle for a small move of a
vertex, and the left of the arriving segment is the right of the leaving
one, so a flag there has no one side to mean. Proposed, all of it open:

- *What counts.* `a + b = 0` exactly almost never happens with `float32`
  pixels, so detection is by a bound on the turn at the vertex, the angle
  between `a` and `b`: a vertex doubles back where the turn is more than
  the bound. A starting value of 150° is suggested, with nothing measured
  behind it; the value is open.
- *What left and right mean there meanwhile.* The flags of such a vertex
  stay stored as the person set them and are not used by the rule of § 8:
  the vertex is read without a restriction, as a measurement endpoint at
  that pixel is, and the reading says that its flags were not used and
  why. The alternative, the leaving segment's direction, would give the
  flags a definite meaning that is the opposite of the one the arriving
  segment gives, with nothing to say which the person meant.
- *Where it is reported.* The detection is a value a caller reads, not an
  error: core has a function of an edge that returns the vertices that
  double back, as `resolve_distance_measurements` does not fail where an
  endpoint does not resolve and returns that endpoint's `EndpointRefusal`,
  with its sentence, inside the measurement's result
  ([core/reconstruction/measurement-endpoint.md § "Rust API"](../core/reconstruction/measurement-endpoint.md#rust-api)).
  The format reader and the verifier accept the edge, and the commit of an
  edited edge does not refuse it. Image Detail draws such a vertex in the
  warning colour, as it draws a refused endpoint's mark
  ([gui/measurement-view.md § "Drawing measurements"](../gui/measurement-view.md#drawing-measurements)),
  with the reason in its hover text. The tool that reads an edge gives the
  condition as a field of the vertex, and `sfm inspect` prints the number
  of such vertices where there are any, as a line marked `WARNING:` in the
  manner of `sfm xform --scale-to-median-measurement`'s
  ([§ "Output"](../cli/reconstruction/xform/scale-to-median-measurement-command.md#output)).

So no reader gets a side computed from an unstable direction without being
told, and no input makes the computation fail: a segment of no length and a
doubled-back vertex each have a stated result
([STANDARDS.md § "Caller input never panics"](../STANDARDS.md#caller-input-never-panics)).

**What the flags are for** is the maintainer's first sentence above: they
restrict where the rule of § 8 looks for a vertex's position. § 8 says how.

**Open questions on the flags**, none decided here:

- **Per vertex or per segment.** The maintainer said per vertex. A side is
  defined along a segment, and a flag on a vertex needs the direction rule
  above where a flag on a segment would not. Whether flags per segment
  would serve better is noted as a question only.
- **Both flags clear.** Whether a vertex may have neither flag set, and
  what that means: that the sides were not stated, or that there is no
  surface on either side. The entry of § 1 can hold it, and the default
  proposed in § 6 uses it as "not stated".
- **Whether a flag counts a far surface.** At the end of a near surface the
  photograph shows another surface past the edge, behind it. Whether the
  flag on that side is set because a surface is seen there, or clear
  because no surface meets the edge there, is open. The use the maintainer
  names, looking for patches on a flagged side that give the vertex's
  position, fits the second reading, and
  "[The type of an edge](#a-possible-future-addition-the-type-of-an-edge)"
  below takes it.
- **Both flags set, and the two sides disagree.** What the reading of § 8
  returns where the two sides' positions at the vertex differ (§ 8).
- **Reversing an edge's vertex order** reverses its direction and so
  exchanges left and right. An editor that reverses an edge has to exchange
  each vertex's two flags with it, or the flags would then state the
  opposite sides. Whether a step that reverses is offered at all is open
  (§ 6).
- **An edge of one vertex, and a segment of no length**, as above.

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

## 3. One image for a whole edge, or an image per vertex

A distance measurement's two endpoints may be in two images, since the
length is between two places of the scene. An edge's vertices can be stored
either way.

| | One image per edge | An image per vertex |
|---|---|---|
| Drawing | the polyline is drawn in one photograph, and every segment is a line in it | a segment between vertices of two images is not a line in either photograph; it can be drawn only in the 3D view, and only where both vertices resolve |
| Storing | `image_indexes.{N}`, one per edge | `vertex_image_indexes.{V}`, one per vertex |
| Reading against an image | the edge is a curve in that image, as stored | a reader first splits the polyline into its runs of one image |
| A long edge seen whole in no photograph | several edges, one per photograph, with nothing that says they are the same edge | one edge |
| An edge at a cliff | fits: on a rounded object such an edge is true in one photograph only (§ 2) | allows such an edge with vertices in several photographs, which § 2 says has no meaning on a rounded object |
| Deleting an image | the edge is dropped, by the rule a measurement follows | by that rule the edge is dropped whole; clearing only its vertices in that image would be a second rule |

**Recommended: one image per edge.** Each use named under "What sfmtool wants
it for" reads an edge as a curve in one photograph, the only place a person
can draw a segment is in one photograph, and an edge at a cliff on a rounded
object has no meaning across photographs (§ 2). The cost is the fourth row:
the same crease marked in three photographs is three edges. A way to say that
edges in different photographs are the same edge of the scene is left out of
this draft; a shared label is the informal way until one is needed. In memory
a vertex can still be an image and a pixel, the endpoint's form, with the
rule that an edge's vertices name one image.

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

**In the first version**, by the measurements' example:

- **The format crate and `sfmtool.fileio`**: read, write and verify the
  section, as `measurements` is a key of the dict `read_sfmr` returns and
  `write_sfmr` takes ([python-bindings.md](../python-bindings.md)). The
  edge kind's side flags are one of its arrays there, `(V, 2)` `uint8`
  under the entry's name, and `EdgeAnnotationsData` holds them as a column
  beside the vertices.
- **The Python API**: the section on `SfmrReconstruction`, a count per kind
  beside `distance_measurement_count`, and `clone_with_changes` taking a
  replacement, as it takes `measurements=`.
- **SfM Explorer**: lists and draws them (§ 6).
- **`sfm inspect`**: a count per kind. It prints nothing about measurements
  today, so this would be the first such line; whether the measurements get
  theirs in the same change is open. Proposed for the flags: the line gives
  the edges and their vertices and prints no flag, and a `WARNING:` line
  follows where a vertex doubles back (§ 2). Whether it also counts the
  vertices by their flags (left only, right only, both, neither) is open.

**Comparing an edge with a masked-plane fit's cells** is the use the storage
should allow. Asked for with
`MaskedPlaneNormalOptions::report_cell_positions`, a fit's `cell_positions`
say where each view of the fit shows each cell of the read square in its
photograph, one row per view, and `cell_position_images` names the image
each row is of
([core/bench/masked-plane-normal.md § "The cells' positions in the photographs"](../core/bench/masked-plane-normal.md#the-cells-positions-in-the-photographs)).
A row is a map from the cells' grid to a photograph. So an edge drawn in an
image the fit has a row of can be put on the cells' grid: each vertex is a
pixel of that row's photograph, and the grid place that shows it is the
place `MaskedPlaneCellPositions::at_pixel` finds on the way to its answer.
No public call returns that grid place today; `at_pixel` returns the other
views' pixels for it. On the grid, the edge is a curve through the cells,
and a reader can set it beside the cells' classes, heights and mask, which
the fit's `state` holds.

This is what one image per edge and stored pixels make possible, with no
pose and no 3D position: the edge and the row are in the same photograph.
An edge in an image the fit has no row of cannot be compared this way. The
draft designs no such comparison, no detector and no score, and it states
no measurement of how well the cells show an edge: the repository holds
none.

## 6. Editing

An edge would be edited as a measurement is: taken out of the reconstruction
onto the bench as an item, changed by steps, and written back by a commit
([core/bench/editable-measurement.md](../core/bench/editable-measurement.md)).

**In core**, an editable annotation beside the editable track and the
editable measurement, holding only what the file stores: an origin (a kind
and a row at a version), the label, and for an edge its image and its
vertices, each vertex a pixel and its two side flags as two booleans. The
steps, each from one item to the next with nothing else changed, as the
measurement's are:

- start an edge from one pixel of an image, as `start_measurement` starts a
  distance from endpoint A;
- add a vertex at the end, or between two vertices;
- set a vertex's pixel, which leaves its flags as they are;
- set a vertex's side flags, and set the side flags of every vertex of the
  edge at once;
- reverse the edge: the vertices in the opposite order, each with its two
  flags exchanged, so that every flag still states the same side of the
  polyline in the photograph (§ 2). Whether this step is offered is open;
- remove a vertex, which leaves the other vertices' flags as they are;
- set the label;
- commit: replace the origin's row or append, writing nothing where the row
  already holds the item, with the preconditions as a function of their own
  so that a button and the step cannot disagree;
- delete a stored edge directly, as `delete_measurement` does, returning the
  row map.

Each vertex is checked as an endpoint is: an image of the reconstruction and
a pixel inside it as the `float32` the file will hold. With one image per
edge, a vertex in another image is refused.

**What a new vertex's flags are**, proposed. The edge's first vertex starts
with both flags clear, read as "not stated", which depends on the open
question of whether both clear is allowed (§ 2); if it is not, the step
that starts an edge takes the flags as an argument. A vertex added after
that, at the end or between two vertices, takes the flags of the vertex
before it in the edge's order. So a person sets the sides once and they
carry along the edge as it is drawn, and sets them again at the vertex
where they change. A default that stated a side the person did not choose
would put an answer in the file that nobody gave.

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
  handles there. A stored edge is drawn as its polyline. On the focused
  item the vertices are handles: a drag sets a vertex's pixel, and a gesture
  adds a vertex at the pointer and removes one. Which gestures, by the
  interaction rules
  ([gui/interaction-rules.md](../gui/interaction-rules.md)), is open.
- **Drawing the side flags**, proposed. At each vertex a short tick is
  drawn from the vertex toward each flagged side, at a right angle to the
  edge's direction at that vertex (§ 2): a tick on one side, on both, or
  none. The ticks are on the side they state, so a person checks a flag
  against the photograph without knowing the edge's direction. A vertex
  that doubles back is drawn in the warning colour and with no tick, since
  it has no direction to draw one from (§ 2). Whether the stretch between
  two vertices that flag the same side is hatched on that side, and whether
  the focused item also shows its direction, for example by marking its
  first vertex, is open.
- **Setting the side flags**, proposed. While an edge is the focused item,
  two toggles, *Surface on left* and *Surface on right*, show and set the
  flags of the vertex last placed or picked, and a new vertex takes them as
  the core default says. A command sets the whole edge's flags to those of
  that vertex. Where the toggles are (Image Detail's toolbar, a context
  menu on a vertex, keys) is open with the gestures.
- **The 3D view** could draw an edge through its vertices' positions, which
  the endpoint rule gives (§ 8). A vertex on an edge is typically at the
  border of the squares around it or just past it, where the rule as it
  stands refuses, so an edge would be drawn there once the rule is changed
  as § 8 proposes, each vertex marked where it is extrapolated. The
  position drawn is the vertex's reading, taken among the candidates on its
  flagged sides (§ 8).
- **Whether an edge needs a panel of its own.** Measurement View shows a
  measurement's endpoints, how each resolves, and the reconstruction's
  reading of the length. An edge has a label and a list of pixels with
  their flags, and no reading. The label could be set from the Scene tree
  row's menu, and the vertices and their flags are edited in Image Detail,
  with no panel. Open.
- **Whether a step is committed as it is made**, as Measurement View's
  Auto-Commit does for a measurement. Drawing a polyline is many steps, and
  one version per vertex makes a long undo list; a commit only on request
  loses nothing while the item is on the bench. Open.
- **The MCP tools** would mirror the measurement tools: list and read the
  stored annotations, put one on the bench, make each step, commit, delete.
  The tool that reads an edge gives each vertex's pixel, its two flags as
  two booleans, and whether the vertex doubles back (§ 2); the step tools
  include the ones that set a vertex's flags and the whole edge's. Their
  names are not proposed here. This draft proposes no `sfm` command that
  draws or edits an edge.

## 7. Existing commands and files

**A file without annotations reads as before.** The section is optional. A
file of an older version has none, and no reader of annotations is on the
path of a command that does not ask for them.

**The rule when the images change** is the measurements'. A vertex's side
flags go with the vertex: an edge that is kept or carried keeps every
vertex's flags and its vertex order, so its direction and its sides are
unchanged, and an edge that is dropped is dropped with them.

- **An image is dropped** (`SfmrReconstruction::subset_by_image_indices`,
  which the viewer's image delete, `sfm xform`'s image-range filter and the
  range options of other commands use): a stored edge whose vertices all
  lie in kept images is kept with its new image index, and any other edge is
  dropped. With one image per edge that is: an edge goes with its image. An
  item on the bench in the deleted image is discarded, as a measurement
  item left with no endpoint is.
- **The images are sorted**: each edge takes its image's new index.
- **Images are added**: the edges are carried as they are.
- **The viewer's history** follows a selected annotation and an item's
  origin through a row map per kind, as it follows measurements through the
  two edits that renumber their rows.

**Commands that rewrite a `.sfmr`:**

- **Those that edit a loaded reconstruction and save it** (`sfm xform`'s
  transforms and filters, the viewer's save, `sfm ws upgrade`) carry the
  section if the in-memory reconstruction holds it where it holds the
  measurements, in the image set, and each path that copies the
  measurements copies the annotations. A similarity, a bundle adjustment, a
  change of camera model and any edit of points leave an edge as it is: it
  names pixels of an image, which none of them moves, and its flags state
  sides in that image's pixel coordinates. That each such path
  does carry them is to be checked path by path when the section is built,
  with a test that saves through each.
- **`sfm merge`** builds its output from parts and passes the merged
  measurements in explicitly, so it would drop the annotations unless it
  merges them too. The merge keeps every image of every input, so no edge
  loses its image. The rule for two inputs that hold the same edge is open:
  `merge_measurements` treats two rows as the same when they join the same
  pixels of the same images, and the same test on an edge's image,
  vertices and flags would leave out only an exact copy. Two inputs that
  hold the same polyline with different flags, or with its vertices in the
  opposite order, would then both be kept; whether the merge should treat
  them as one edge, and whose flags it keeps, is part of the open rule.
- **`sfm align`, `sfm xform --scale-to-median-measurement` and the readers
  of the distance kind** read no annotation and change nothing in them.
- **A command that writes new images**, so that a pixel of the old image is
  not that pixel of the new one, cannot carry an edge without mapping its
  vertices through the change. Which commands these are, and whether they
  write a `.sfmr` that could hold annotations, is to be listed when the
  section is built; until an edge is mapped, such a command drops the
  section and says so. A mapping that mirrors the image exchanges left and
  right, so it would have to exchange each vertex's flags as well; one that
  rotates or scales the image does not.

**Checked-in files** under `test-data/` hold no annotations and are not
rewritten for this change.

## 8. A vertex's 3D position

**Decided: one rule, and that rule made more liberal.** A vertex's image and
pixel are read as a 3D position by the rule that reads a measurement
endpoint's, and that one rule is to be made more liberal, for a measurement
endpoint and a vertex alike. The maintainer: "Let's change it so it's the same
rule as the measurement endpoint's, but make that rule more liberal". What
more liberal means is the maintainer's earlier direction, which stands with
its details open: "For these vertexes, we'll likely need to be a bit more
liberal about how we map the image-and-pixel data to a 3D position. Currently
I believe we're very strict about that. We'll want to look at the nearest
keypoint(s) on the image in question, and extend their square or surface by a
few texels, extrapolating to get the 3D point." This section says how strict
the rule is today, why that does not suit a place on an edge, what the change
to the rule would be, and what it changes for measurements. The rule that
reads an image and a pixel stays one rule, the measurement endpoint's. An
edge's vertex also has side flags (§ 2), and they restrict which of that
rule's candidates the vertex takes
("[What a vertex reads, with its side flags](#what-a-vertex-reads-with-its-side-flags)"
below); a measurement endpoint has no flags and is read as the rule alone
reads it. The file stores a vertex's image, pixel and flags, and no
position (§ 1, § 3). The position is a reading taken
against the reconstruction as it stands and taken again after every edit, as
an endpoint's is.

The rule is built, and this draft changes neither its code nor its spec.
"What it would change in the standing specs" below names the sections the
change would rewrite.

### How strict the endpoint rule is

This subsection describes the rule as it is built today. None of it is the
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

The rule would read a pixel of an image as follows, the same for a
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
point, and whether the reading is continuous there depends on what is
extrapolated from that point (below). The standing spec gives the reason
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
  the other observations' squares are extended as well. Open.
- *Measurement View* draws a cross at the endpoint's texel on the chosen
  point's patch bitmap
  ([gui/measurement-view.md § "The distance body"](../gui/measurement-view.md#the-distance-body)).
  An extrapolated texel is off the bitmap.
- *The cost.* The offset factor `O = 1 + offset_weight · ρ²` is defined for
  any `ρ` and keeps growing past `1`. It is read only where candidates are
  ranked.

**Whether a measurement says that an endpoint was extrapolated.** The rule's
answer would carry it ("What the rule reports" below), so no reader has to
infer it from `(s, t)`. Whether Measurement View's endpoint blocks, the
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

The rest of this subsection is the draft's proposal for the details, each
open.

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
- **What is extrapolated.** Two forms. *The height held*: the surface is
  continued at the nearest texel's height, the pixel's ray is met with the
  plane through that texel's place parallel to the patch's own, and the
  position is `X_p + s·u + t·v + h·e·n` with `h` that texel's height.
  *The tangent plane*: the plane through that texel's place with the
  surface's slope there, taken from `PatchSurfaceHeights::slope_at` a
  little inside the border, since it gives `0` across the clamped half
  texel. Proposed: the height held. It needs one texel, it has no step at
  that texel, it is how the rule already treats the half texel past the
  outermost centres, and over two or three pixels a slope adds little
  while being the part most sensitive to noise in the outermost texels.
  The tangent plane follows a sloped or curved surface better and is the
  form to take if a measurement shows the held height is not enough; none
  is stated in the repository.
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

The rest of this subsection is the draft's proposal for that, its details
open.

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
- **Both flags clear**, if that is allowed (§ 2): no restriction, the
  rule's own answer, as for a measurement endpoint.
- **A vertex whose flags are not used**, because it doubles back or its
  edge has no direction (§ 2): no restriction, and the reading says that
  the flags were not used.

**Which side a candidate is on**, proposed with its details open. A
candidate is an observation in the edge's image, and its square is centred
on the anchor, a point on the keypoint's ray, so the square's centre is
seen at the observation's keypoint
([core/reconstruction/measurement-endpoint.md § "From the pixel to a texel"](../core/reconstruction/measurement-endpoint.md#from-the-pixel-to-a-texel)).
The candidate is on the right of the edge at a vertex `v` where its
keypoint `k` has `dx · (k.y − v.y) − dy · (k.x − v.x) > 0`, with
`(dx, dy)` the edge's direction at `v`, and on the left where that is
negative (§ 2). A keypoint exactly on the line is on neither side and is
not taken under a restriction. Where the observation has no anchor or no
inline keypoint, that spec centres the square on the point itself, and `k`
is then the pixel the point projects to. Open:

- *The line or the polyline.* The test above is against the straight line
  through the vertex along its direction. A candidate some way along an
  edge that curves can be on one side of that line and on the other side
  of the polyline. Testing against the nearest segments of the polyline
  follows the edge as drawn and costs a definition of side near a turn.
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
vertex's reading and not of the rule that reads an image and a pixel, which
takes no edge and no direction. A measurement endpoint has no flags and no
edge: its reading, its candidates and its refusals are what the rule
gives, and nothing in this subsection changes a measurement's reading.
Whether a measurement endpoint placed on a rim should be able to state a
side as well is not proposed.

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
measurement endpoint placed on a rim meets this case, and so does a vertex
of an edge at a cliff whose flags do not restrict it. A vertex flagged
only on the near surface's side does not, by the restriction above. Two
options:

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

**What reads a vertex's position.** The 3D view could draw an edge through
its vertices' positions (§ 6), and a reader could set a vertex's candidates
beside each other. Nothing in this draft uses the positions inside a step
(§ "[Not in this draft](#not-in-this-draft)").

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
  and [gui/measurement-view.md](../gui/measurement-view.md).

## Not in this draft

- **A type for an edge.** The first version stores the polyline and each
  vertex's side flags; a type is a possible future addition (§ 2).
- **Detecting edges automatically**, in a photograph or from the patches.
- **A stored 3D curve.** § 8 reads each vertex's position against the
  reconstruction as it stands, by the endpoint rule; nothing of it is
  written to the file, and the reading is taken again after every edit.
- **Triangulating an edge across photographs**: intersecting the rays of a
  crease drawn in several photographs, or joining edges of different
  photographs into one edge of the scene.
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

1. The names: `annotations/`, `edge`, `edge_vertex_count`,
   `vertex_sides_left_right` with its layout of two `uint8` columns, and
   the names of the code. `annotation_edge_count` is decided (§ 1).
2. One image per edge (recommended) or an image per vertex.
3. The least number of vertices a stored edge has, whether two neighbouring
   vertices may be at one pixel, and whether a polyline may be closed.
4. Whether and how a file says where there is no edge (recommended: not in
   the first version).
5. The format version: 22, or version 21 in place under the rule for a
   version no release wrote.
6. What `sfm inspect` prints, whether it counts the vertices by their
   flags, and whether the measurements get a line too.
7. The editing: shared code with the editable measurement, the default
   label, a new vertex's flags, whether an edge can be reversed, the
   gestures in Image Detail and where the flags are set, how the flags are
   drawn, a panel or none, commit on request or with each step, and the
   tools.
8. `sfm merge`'s rule for the same edge in two inputs, and the commands
   that write new images.
9. The endpoint rule made more liberal (§ 8), in the rule itself: how far
   a square or a surface is extended and in what unit, and the default;
   what *nearest* is measured in and whether one observation answers; for
   a measured surface, which is continued from its nearest point as it
   projects into the image (decided), the measure of nearest, what is
   extrapolated from that point (proposed: its height held), whether the
   limit is in image pixels or in texels, and how it is computed; whether a
   texel the observation does not see stays a miss; whether the extended
   candidates are returned beside a square that holds the pixel, and at
   what cost; what the rule reports; and its names.
10. What the change means for measurements (§ 8): the rule's own pick where
    a far square holds the pixel and a near one reaches it only extended,
    which decides whether any reading that exists today changes; whether
    the measurement scale takes a measurement with an extrapolated endpoint,
    leaves it out, or takes it and says so; whether alignment by points
    takes extrapolated answers; whether an extrapolated endpoint offers
    views in other images; and whether and where a measurement says that an
    endpoint was extrapolated.
11. The side flags (§ 2, "[The side flags](#the-side-flags)"). Decided:
    they are stored per vertex, an edge's direction is that of increasing
    vertex index, right is a driver's right, the direction at a vertex
    within the polyline is an approximation of the tangent, probably the
    bisector, and, tentatively, a doubling-back vertex is detected and not
    refused. Open:
    - the exact approximation of the tangent at a vertex within the
      polyline (proposed: the normalised sum of the two segments' unit
      directions), the first and last vertex (proposed: their one
      segment), and a segment of no length;
    - what counts as doubling back and the bound on the turn (150°
      suggested), what the flags mean at such a vertex meanwhile
      (proposed: not used by the reading of § 8), and where the detection
      is reported;
    - whether flags would be better per segment than per vertex;
    - whether both flags clear is allowed, and whether it means that the
      sides were not stated or that there is no surface on either side;
    - whether a flag counts a far surface the photograph shows past the
      edge, or only a surface that meets the edge;
    - with both flags set, what the reading returns where the two sides'
      positions at the vertex differ;
    - which side a candidate is on: by its keypoint against the line
      through the vertex (proposed) or against the polyline, and a square
      that lies across the edge;
    - reversing an edge's vertex order, which exchanges left and right, so
      an editor that reverses must exchange each vertex's flags;
    - an edge of one vertex, or with all its vertices at one pixel, which
      has no direction.

A type for an edge, and the questions that come with one, are under
§ "[A possible future addition: the type of an edge](#a-possible-future-addition-the-type-of-an-edge)".
