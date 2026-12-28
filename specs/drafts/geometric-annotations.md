# Geometric annotations: edges drawn in the photographs

**Status:** Draft. Nothing here is built. Decided by the maintainer: the edges
are stored in a section of their own beside `measurements/`, not as a kind of
measurement, and that section is made to hold several kinds of geometric
annotation, the edge first and a corner later
(§ "[Where it is stored](#1-where-it-is-stored-and-what-it-is-called)"); and an
edge has at least two types that are kept distinct, one where the photograph
shows both of the surfaces that meet at the edge, and one where a surface ends
and a different surface is seen behind it
(§ "[The type of an edge](#2-the-type-of-an-edge)"). Proposed and not decided:
every name here, the section's and the types' included. Open: whether a
surface that ends with nothing behind it, and a mark that says an apparent
edge is only texture, are further types; whether an edge lies in one image or
has an image per vertex; how a file says where there is no edge; what reads
the edges in the first version; the editing steps and the viewer's part; and
the format version the change takes. See each numbered section.

New. It would add a section to
[formats/sfmr-file-format.md](../formats/sfmr-file-format.md) and a third kind
of item to the bench
([core/bench/bench.md](../core/bench/bench.md),
[gui/bench.md](../gui/bench.md)), and it follows the editable measurement
([core/bench/editable-measurement.md](../core/bench/editable-measurement.md))
and Measurement View ([gui/measurement-view.md](../gui/measurement-view.md))
throughout.

## Purpose

A reconstruction can store distance measurements: lengths between two
**endpoints**, each a pixel in one image and not a 3D point
([formats/sfmr-file-format.md § 10 "Measurements"](../formats/sfmr-file-format.md#10-measurements-optional-version-17)).
This draft proposes that it can also store **edges drawn in its photographs**.
An edge is a polyline whose vertices are pixels of an image, stored as a
measurement's endpoints are, with a type that says what kind of edge the
person saw there. A person draws it by eye in a photograph, where a surface
has a crease or where a surface ends.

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
  An edge with a type, drawn in the photographs, is such a mark. It says
  where the edge is in a photograph and which kind it is; it does not state
  the turn across a crease.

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
something is and what it is.

**Proposed, not decided: the names.** The section is `annotations/`, with one
subdirectory per kind as `measurements/` has, and the first kind is `edge`,
under `annotations/edge/`. A corner would be `annotations/corner/`. The names
of the code follow the rule the glossary gives for the measurements
([GLOSSARY.md § "Measurements"](../GLOSSARY.md#measurements)): the section's
names are the section's and each kind is named by what it marks, so
`AnnotationsData` with one `Option` field per kind, `EdgeAnnotationsData` for
the edge kind's columns, and a count per kind, `edge_annotation_count`.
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
- its count as `<kind>_annotation_count`, at the top level of
  `metadata.json.zst` and in the kind's own metadata, present if and only if
  the kind is;
- `labels.json.zst`, a JSON array of one string per row, under the rule the
  measurement labels follow (not empty, not only white space, stored as
  given);
- a **vertex**: an index into `images/` as `uint32` and an `(x, y)` pixel as
  `float32`, in the pixel convention of `tracks/keypoints_xy`, finite and
  inside `[0, width) × [0, height)` of the image's camera. This is a
  measurement endpoint's form and its validity rule, so one check in the
  format crate and one in core can serve both;
- where a kind has a type, a `uint8` code per row into a legend in the kind's
  metadata, written canonically and read through the file's legend, as
  `unit_names` is.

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
    ├── types.{N}.uint8.zst              # code per edge, indexing edge_type_names
    ├── image_indexes.{N}.uint32.zst     # the image each edge is drawn in
    ├── vertex_counts.{N}.uint32.zst     # vertices per edge
    ├── vertices_xy.{V}.2.float32.zst    # every edge's vertices, edge by edge, in drawing order
    └── labels.json.zst
```

```json
{
  "edge_annotation_count": 2,
  "edge_vertex_count": 9,
  "edge_type_names": ["crease", "depth_edge"]
}
```

`sum(vertex_counts)` equals `edge_vertex_count`, as
`sum(observation_counts)` equals `observation_count`, and an edge's vertices
are the next `vertex_counts[i]` rows of `vertices_xy`. Offsets in place of
counts would let a reader find an edge without a running sum, but the format
has no offset column and a reader of this size of data sums at no cost.

This is the layout for an edge that lies in one image, which § 3 recommends.
With an image per vertex, `image_indexes.{N}` becomes
`vertex_image_indexes.{V}.uint32.zst`, one per vertex, and nothing else
changes.

Two rules are left open because they depend on the editing steps (§ 6):

- **The least number of vertices.** A distance row may be stored with an
  endpoint absent, "so a row can be stored while it is still being placed".
  The same reasoning allows an edge of one vertex, which draws no segment. The
  alternative is at least two, which keeps every stored edge drawable and
  means an edge with one vertex exists only on the bench. An edge has no
  absent vertex either way: a vertex not placed is not in the row.
- **Whether a polyline may be closed.** Nothing in this draft needs it but
  one option of § 4.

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
  wrote. A reader of the older version, given a file with annotations,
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

## 2. The type of an edge

**Decided:** two types, kept distinct, and told apart by what the photograph
shows. The maintainer: "We'll want to distinguish between an edge where we
see both surfaces that connect, and an edge that's a cliff, where behind it
is a different surface".

- **A crease.** The photograph shows both of the surfaces that meet at the
  edge, and they are connected along it: a wall meeting the floor, a fold.
- **A cliff.** One surface ends at the edge, and what the photograph shows
  beside it is a different surface, behind it: a table's rim against the
  floor, a chair leg against a carpet.

**Proposed, not decided: the stored names** `"crease"` and `"depth_edge"`, in
the legend `edge_type_names`, canonical codes `0` and `1`. Neither word is a
glossary entry. Both are the words the standing specs and the code already
use for these two cases: Fill Surface Gaps refuses a pair of patches as
`crease` or as `depth_edge`
([core/bench/fill-surface-gaps.md § "Sites"](../core/bench/fill-surface-gaps.md#sites)),
and *crease* is the word of the masked-plane normal and the flood-fill
draft. *Cliff*, the maintainer's word, appears in the tree only for a jump
in a sorted list of descriptor distances
([core/features/track-cluster-matching.md](../core/features/track-cluster-matching.md)).
`"cliff"` is shorter and is the word the decision was made in; `"depth_edge"`
reads the same in the file as in the Fill Surface Gaps report. The
maintainer chooses. The type is stored as units are: a code per row, the
legend in the kind's metadata, and a new type later is a new legend name,
which changes the format version.

**A cliff is true only in the photograph it was drawn in.** A crease is a
line on the object: every photograph that sees it shows the same line of the
surface. A cliff is where a surface stops being seen from one camera. Where
the surface ends at a sharp rim, that is again one line on the object. On a
rounded object it is not: the outline seen from each photograph is a
different curve on the object, the places where that camera's rays graze the
surface. What follows:

- an edge is a statement about its own photograph, and nothing may carry a
  cliff into another view through the reconstruction's geometry and treat
  the result as a mark a person made. A step that wants a cliff in another
  photograph needs one drawn there;
- the file does not say whether a cliff is a sharp rim or a rounded
  outline. Whether a further type, or a flag, should say so is open;
- the two sides of a cliff are not alike: one is the near surface, which
  ends, and the other is the far one, which goes on behind it. The polyline
  as stored does not say which side is which. A convention on the drawing
  order (the near surface on the left of the direction of drawing, say), or
  a stored side, would. Open; a reader that compares the cells on the two
  sides of a cliff needs it.

**Open: further types.**

- **The end of a surface with nothing behind it**: the top of a wall against
  the sky, the edge of what was photographed. It differs from a cliff in
  that no second surface is there to be reconstructed. Whether it is a type
  of its own or a cliff whose far side is unknown is open.
- **Only texture.** A mark that says "this looks like an edge and is not
  one": the border of a rug on a floor, a painted line, a shadow's edge.
  [flood-fill-surface.md](flood-fill-surface.md#a-roll-against-a-crease)
  gives the rug's border as a change of texture on one plane. It is the one
  type that states the absence of a geometric edge, so it is also part of
  the answer to § 4. Whether it belongs among an edge's types, or is a
  different kind of annotation because it marks no edge, is open.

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
| A cliff | fits: a cliff is true in one photograph | allows a cliff with vertices in several photographs, which § 2 says has no meaning on a rounded object |
| Deleting an image | the edge is dropped, by the rule a measurement follows | by that rule the edge is dropped whole; clearing only its vertices in that image would be a second rule |

**Recommended: one image per edge.** Each use named under "What sfmtool wants
it for" reads an edge as a curve in one photograph, the only place a person
can draw a segment is in one photograph, and a cliff on a rounded object has
no meaning across photographs (§ 2). The cost is the fourth row: the same
crease marked in three photographs is three edges. A way to say that edges in
different photographs are the same edge of the scene is left out of this
draft; a shared label is the informal way until one is needed. In memory a
vertex can still be an image and a pixel, the endpoint's form, with the rule
that an edge's vertices name one image.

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
normal. This draft therefore stores pixels only and proposes no 3D position
for a vertex (§ "[Not in this draft](#not-in-this-draft)").

## 4. Saying where there is no edge

A photograph with no polyline is not a statement that it has no edge: the
person may not have looked at it. A check of a step against the edges can
count the drawn edges the step respected. To count the edges a step found
where there is none, it needs to know which parts of which photographs a
person looked over.

| Option | What is stored | What a reader may conclude |
|---|---|---|
| **A reviewed area** | a closed outline in one image, as a further kind of annotation or a type of edge, inside which every edge of the stored types has been drawn | inside the outline, a place with no edge has none; outside it, nothing |
| **A flag per image** | one boolean per image: every edge in this photograph has been drawn | the same, for the whole photograph. Marking a whole photograph is much more work than marking the part around one surface, so the flag would rarely be set truthfully |
| **Only-texture marks** (§ 2) | a polyline of that type | along that polyline there is no geometric edge. Says nothing about the rest of the photograph |
| **Nothing, in the first version** | the edges only | where an edge is drawn, there is one of that type. A reader can check that a step stops at, or does not round, the drawn edges; it cannot count wrong detections |

**Recommended: nothing in the first version**, with the reviewed area as the
form to add when a check needs to count wrong detections. A reviewed area is
a second kind under the same section and needs no change to the edge kind,
so leaving it out costs nothing later, and what it has to promise (every
edge of which types, down to what size) is better decided against a real
check. The only-texture mark is decided with § 2's types.

## 5. What reads the edges

**In the first version**, by the measurements' example:

- **The format crate and `sfmtool.fileio`**: read, write and verify the
  section, as `measurements` is a key of the dict `read_sfmr` returns and
  `write_sfmr` takes ([python-bindings.md](../python-bindings.md)).
- **The Python API**: the section on `SfmrReconstruction`, a count per kind
  beside `distance_measurement_count`, and `clone_with_changes` taking a
  replacement, as it takes `measurements=`.
- **SfM Explorer**: lists and draws them (§ 6).
- **`sfm inspect`**: a count per kind. It prints nothing about measurements
  today, so this would be the first such line; whether the measurements get
  theirs in the same change is open.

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
and a row at a version), the label, and for an edge its type, its image and
its vertices. The steps, each from one item to the next with nothing else
changed, as the measurement's are:

- start an edge from one pixel of an image, as `start_measurement` starts a
  distance from endpoint A;
- add a vertex at the end, or between two vertices;
- set a vertex's pixel;
- remove a vertex;
- set the type;
- set the label;
- commit: replace the origin's row or append, writing nothing where the row
  already holds the item, with the preconditions as a function of their own
  so that a button and the step cannot disagree;
- delete a stored edge directly, as `delete_measurement` does, returning the
  row map.

Each vertex is checked as an endpoint is: an image of the reconstruction and
a pixel inside it as the `float32` the file will hold. With one image per
edge, a vertex in another image is refused. Open: whether the measurement's
and the annotation's items share code (the origin, the label rule, the
vertex check, the commit's replace-or-append) through a common part, or the
annotation copies the shape; and what an edge's default label is, given that
a measurement's is `measurement N`.

**In the viewer**, at the level of a draft:

- **The Scene tree** lists a reconstruction's stored annotations and its
  annotation items on the bench, as it lists measurements and measurement
  items.
- **Image Detail** is where an edge is drawn and edited, since it is the
  panel that shows a photograph and already draws measurement marks as
  handles there. A stored edge is drawn as its polyline, its type told by
  colour or line style. On the focused item the vertices are handles: a drag
  sets a vertex's pixel, and a gesture adds a vertex at the pointer and
  removes one. Which gestures, by the interaction rules
  ([gui/interaction-rules.md](../gui/interaction-rules.md)), is open.
- **The 3D view** draws nothing for an edge in the first version, because a
  vertex has no 3D position (§ 3). A crease could be drawn there later
  through the endpoint rule; a cliff could not without the choice of side.
- **Whether an edge needs a panel of its own.** Measurement View shows a
  measurement's endpoints, how each resolves, and the reconstruction's
  reading of the length. An edge has a type, a label and a list of pixels,
  and no reading. The type and label could be set from the Scene tree row's
  menu and Image Detail alone. Open.
- **Whether a step is committed as it is made**, as Measurement View's
  Auto-Commit does for a measurement. Drawing a polyline is many steps, and
  one version per vertex makes a long undo list; a commit only on request
  loses nothing while the item is on the bench. Open.
- **The MCP tools** would mirror the measurement tools: list and read the
  stored annotations, put one on the bench, make each step, commit, delete.
  Their names are not proposed here.

## 7. Existing commands and files

**A file without annotations reads as before.** The section is optional. A
file of an older version has none, and no reader of annotations is on the
path of a command that does not ask for them.

**The rule when the images change** is the measurements':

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
  names pixels of an image, which none of them moves. That each such path
  does carry them is to be checked path by path when the section is built,
  with a test that saves through each.
- **`sfm merge`** builds its output from parts and passes the merged
  measurements in explicitly, so it would drop the annotations unless it
  merges them too. The merge keeps every image of every input, so no edge
  loses its image. The rule for two inputs that hold the same edge is open:
  `merge_measurements` treats two rows as the same when they join the same
  pixels of the same images, and the same test on an edge's image and
  vertices would leave out only an exact copy.
- **`sfm align`, `sfm xform --scale-to-median-measurement` and the readers
  of the distance kind** read no annotation and change nothing in them.
- **A command that writes new images**, so that a pixel of the old image is
  not that pixel of the new one, cannot carry an edge without mapping its
  vertices through the change. Which commands these are, and whether they
  write a `.sfmr` that could hold annotations, is to be listed when the
  section is built; until an edge is mapped, such a command drops the
  section and says so.

**Checked-in files** under `test-data/` hold no annotations and are not
rewritten for this change.

## Not in this draft

- **Detecting edges automatically**, in a photograph or from the patches.
- **A 3D curve from an edge**: lifting vertices to positions, triangulating
  a crease drawn in several photographs, or joining edges of different
  photographs into one edge of the scene.
- **Using edges inside any step**: the masked-plane normal, the placement
  of keypoints, Fill Surface Gaps, a flood fill, the bundle adjustment. The
  edges are a stated answer to check steps against.
- **A score** of a step against the edges, and any threshold.
- **The corner kind** and any other kind beyond the edge; the section is
  only shaped to take them.
- **Annotations in a recording of an editing session**
  ([session-recording.md](session-recording.md)), which names a stored
  measurement by its endpoints and would need the like for an edge.

## Open questions

1. The names: `annotations/`, `edge`, `edge_annotation_count`,
   `edge_vertex_count`, `edge_type_names`, the types' names (`"depth_edge"`
   or `"cliff"`), and the names of the code.
2. Further types: the end of a surface with nothing behind it; only
   texture, as a type or as another kind.
3. Whether a cliff says which side is the near surface, and whether it says
   a sharp rim from a rounded outline.
4. One image per edge (recommended) or an image per vertex.
5. The least number of vertices a stored edge has, and whether a polyline
   may be closed.
6. Whether and how a file says where there is no edge (recommended: not in
   the first version).
7. The format version: 22, or version 21 in place under the rule for a
   version no release wrote.
8. What `sfm inspect` prints, and whether the measurements get a line too.
9. The editing: shared code with the editable measurement, the default
   label, the gestures in Image Detail, a panel or none, commit on request
   or with each step, and the tools.
10. `sfm merge`'s rule for the same edge in two inputs, and the commands
    that write new images.
