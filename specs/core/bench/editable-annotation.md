# The editable annotation

A reconstruction can store geometric annotations: places a person marked in
its photographs that say where something of the scene is. The one kind is an
edge, a polyline drawn where a surface creases or ends, whose vertices are
each a pixel in one image with the direction of the edge there and the sides
on which there is a surface. Drawing one takes many steps: a person places a
vertex, turns its direction, goes on in another photograph, and only then
wants the edge written into the file. The **editable annotation** is a stored
annotation taken out of the reconstruction onto the bench to be worked on
that way, or a new edge started from one vertex, and the **commit** is the
one step that writes it back. It holds only what the file stores of an
annotation, so nothing in it goes stale when the reconstruction under it is
solved again.

The bench and its other kinds of item are [bench.md](bench.md),
[editable-track.md](editable-track.md) and
[editable-measurement.md](editable-measurement.md), and the editable
annotation follows the editable measurement wherever this spec does not say
otherwise. What the file stores is
[`../../formats/sfmr-file-format.md`](../../formats/sfmr-file-format.md#10-annotations-optional-version-17)
§ 10 "Annotations", and what a reconstruction in memory and each command do
with stored annotations is
[`../reconstruction/stored-annotations.md`](../reconstruction/stored-annotations.md).
SfM Explorer lists the stored annotations and reads them over MCP
([`../../gui/scene-graph.md`](../../gui/scene-graph.md#tree-rows)), and puts
an edge on its bench, starts one, commits one and deletes a stored one, and
makes every other step here on an item, with the offered tangent read, over
MCP ([`../../gui/bench.md`](../../gui/bench.md#annotation-items)). Its Image
Detail panel draws an edge on the photograph, and has gestures and controls
there that move a vertex, turn its tangent, set the side flags and remove a
vertex, start an edge and add vertices to it
([`../../gui/annotation-view.md`](../../gui/annotation-view.md#drawing-edges));
its Annotation View has a field for the label and shows the 3D position each
vertex reads
([`../reconstruction/measurement-endpoint.md`](../reconstruction/measurement-endpoint.md#an-edges-vertex)).
Its 3D view draws an edge through those positions
([`../../gui/annotation-view.md`](../../gui/annotation-view.md#edges-in-the-3d-view)).
No gesture reverses an edge. A tangent offered from a neighbour in another image is in
[`../../drafts/geometric-annotations.md`](../../drafts/geometric-annotations.md),
whose step plan this spec is step 3 of.

## Rust API

The item and its steps live in
[bench/annotation.rs](../../../crates/sfmtool-core/src/bench/annotation.rs),
re-exported from `sfmtool_core::bench`, and bound as
`sfmtool.bench.EditableAnnotation` and the functions of `sfmtool.bench` that
§ "Python bindings" lists.

```rust
pub enum AnnotationKind {
    Edge,
}

impl AnnotationKind {
    pub const ALL: [AnnotationKind; 1];
    pub fn title(self) -> &'static str;               // "Edge"
    pub fn name(self) -> &'static str;                // "edge", the file's subdirectory
    pub fn from_name(name: &str) -> Option<AnnotationKind>;
    pub fn count(self, annotations: &AnnotationsData) -> usize;
}

/// `edge #2`.
pub fn annotation_title(kind: AnnotationKind, index: u32) -> String;

pub struct EditableAnnotation {
    pub origin: Option<AnnotationOrigin>,
    pub label: String,
    pub body: EditableAnnotationBody,
}

pub enum EditableAnnotationBody {
    Edge(EditableEdge),
}

pub struct EditableEdge {
    /// In the order the polyline is parametrised.
    pub vertices: Vec<EditableEdgeVertex>,
}

pub struct EditableEdgeVertex {
    pub image: u32,
    pub pixel: [f64; 2],
    /// The `float32` unit vector the file will hold.
    pub tangent: [f32; 2],
    pub sides: EdgeSides,
}

pub struct EdgeSides {
    pub left: bool,
    pub right: bool,
}

impl EdgeSides {
    pub const BOTH: EdgeSides;
    pub fn any(self) -> bool;
    pub fn exchanged(self) -> EdgeSides;
}

pub struct AnnotationOrigin {
    /// The version the row was read out of, as the caller numbers versions.
    pub version: u64,
    pub kind: AnnotationKind,
    pub index: u32,
}

impl EditableAnnotation {
    pub fn from_stored(
        edited: &EditedReconstruction,
        kind: AnnotationKind,
        index: u32,
        version: u64,
    ) -> Result<Self, NoSuchAnnotation>;
    pub fn kind(&self) -> AnnotationKind;
    pub fn as_edge(&self) -> Option<&EditableEdge>;
    pub fn vertex_count(&self) -> usize;
    pub fn with_origin(&self, version: u64, index: u32) -> Self;
    pub fn delete_image(
        &self, edited: &EditedReconstruction, image: u32,
    ) -> Option<AnnotationImageDeletion>;
    pub fn renumber_images(&self, new_indexes: &[u32]) -> Option<EditableAnnotation>;
}

/// What `EditableAnnotation::delete_image` made of an item.
pub struct AnnotationImageDeletion {
    pub annotation: EditableAnnotation,
    /// Where each vertex it had is now, `None` for one removed.
    pub places: Vec<Option<usize>>,
    /// How many of its vertices were in the image and moved to another.
    pub vertices_moved: usize,
}
impl AnnotationImageDeletion { pub fn vertices_removed(&self) -> usize; }

pub fn put_annotation(
    bench: &Bench,
    edited: &EditedReconstruction,
    kind: AnnotationKind,
    index: u32,
    version: u64,
) -> Result<(Bench, String), NoSuchAnnotation>;

/// A new edge of one vertex, on the bench as `edge from IMG_0042@142,198`.
pub fn start_edge(
    bench: &Bench,
    edited: &EditedReconstruction,
    image: u32,
    pixel: [f64; 2],
    tangent: [f64; 2],
    sides: EdgeSides,
) -> Result<(Bench, String), EdgeStepRefusal>;

/// `edge N`, the first `N` from 1 no stored edge and no annotation item on
/// `bench` has as its own label.
pub fn default_edge_label(bench: &Bench, edited: &EditedReconstruction) -> String;

pub fn set_annotation_label(
    item: &EditableAnnotation,
    label: &str,
) -> Result<EditableAnnotation, StoredLabelError>;

/// `index` is the index the new vertex takes: the number of vertices for one
/// at the end, `k` from 1 for one between vertices `k - 1` and `k`.
pub fn add_edge_vertex(
    edited: &EditedReconstruction,
    item: &EditableAnnotation,
    index: usize,
    image: u32,
    pixel: [f64; 2],
    tangent: [f64; 2],
    sides: Option<EdgeSides>,
) -> Result<EditableAnnotation, EdgeStepRefusal>;

pub fn set_edge_vertex(
    edited: &EditedReconstruction,
    item: &EditableAnnotation,
    vertex: usize,
    image: u32,
    pixel: [f64; 2],
    tangent: Option<[f64; 2]>,
) -> Result<EditableAnnotation, EdgeStepRefusal>;

/// Vertex `vertex` in image `image` at the pixel coordinates it has.
pub fn set_edge_vertex_image(
    edited: &EditedReconstruction,
    item: &EditableAnnotation,
    vertex: usize,
    image: u32,
) -> Result<EditableAnnotation, EdgeStepRefusal>;

pub fn set_edge_vertex_tangent(
    item: &EditableAnnotation,
    vertex: usize,
    tangent: [f64; 2],
) -> Result<EditableAnnotation, EdgeStepRefusal>;

pub fn set_edge_vertex_sides(
    item: &EditableAnnotation,
    vertex: usize,
    sides: EdgeSides,
) -> Result<EditableAnnotation, EdgeStepRefusal>;

pub fn set_edge_sides(
    item: &EditableAnnotation,
    sides: EdgeSides,
) -> Result<EditableAnnotation, EdgeStepRefusal>;

pub fn reverse_edge(item: &EditableAnnotation) -> EditableAnnotation;

pub fn remove_edge_vertex(
    item: &EditableAnnotation,
    vertex: usize,
) -> Result<EditableAnnotation, EdgeStepRefusal>;

pub enum EdgeStepRefusal {
    NoSuchVertex { vertex: usize, vertex_count: usize },
    NoSuchPlace { index: usize, vertex_count: usize },
    TangentNotADirection { vertex: usize, tangent: [f64; 2] },
    TangentNeeded { vertex: usize, from_image: u32, to_image: u32 },
    OnlyVertex,
    /// The commit's `NoSuchImage`, `PixelOutsideImage` or `NoSide`.
    Vertex(AnnotationCommitRefusal),
}

pub const EDGE_DOUBLE_BACK_TURN_DEG: f64 = 150.0;

pub fn offer_edge_vertex_tangent(
    item: &EditableAnnotation,
    vertex: usize,
) -> Result<EdgeTangentOffer, EdgeStepRefusal>;

pub enum EdgeTangentOffer {
    Tangent { tangent: [f32; 2], from: EdgeTangentSource },
    NoNeighbourInImage,
    DoublesBack { turn_deg: f64 },
}

impl EdgeTangentOffer {
    pub fn tangent(&self) -> Option<[f32; 2]>;
    /// Why none is offered, as a sentence.
    pub fn reason(&self) -> Option<String>;
}

pub enum EdgeTangentSource {
    NextVertex,
    PreviousVertex,
    Bisector,
}

impl EdgeTangentSource {
    pub fn name(self) -> &'static str; // "next_vertex", "previous_vertex", "bisector"
}

pub fn commit_annotation(
    base: &EditedReconstruction,
    item: &EditableAnnotation,
    origin_row: Option<u32>,
) -> Result<AnnotationCommit, AnnotationCommitRefusal>;

pub fn commit_annotation_preconditions(
    base: &EditedReconstruction,
    item: &EditableAnnotation,
    origin_row: Option<u32>,
) -> Result<(), AnnotationCommitRefusal>;

pub struct AnnotationCommit {
    pub value: EditedReconstruction,
    pub kind: AnnotationKind,
    pub index: u32,      // the row written, or the row that already held it
    pub replaced: bool,  // a row replaced rather than appended
    pub wrote: bool,     // false where the row already held exactly this
}

impl AnnotationCommit {
    pub fn label(&self, node: &str) -> String;
}

pub enum AnnotationCommitRefusal {
    Label(StoredLabelError),
    TooFewVertices { vertex_count: usize },
    NoSuchImage { vertex: usize, image: u32, image_count: usize },
    PixelOutsideImage { vertex: usize, image: u32, pixel: [f64; 2], width: u32, height: u32 },
    TangentNotUnit { vertex: usize, tangent: [f32; 2] },
    NoSide { vertex: usize },
    NoSuchRow(NoSuchAnnotation),
    /// The format's own check refused the annotations with the item written.
    Invalid(String),
}

pub fn delete_annotation(
    base: &EditedReconstruction,
    kind: AnnotationKind,
    index: u32,
) -> Result<(EditedReconstruction, Vec<Option<u32>>), NoSuchAnnotation>;

pub struct NoSuchAnnotation {
    pub kind: AnnotationKind,
    pub index: u32,
    pub count: usize,
}
```

### Why it is shaped this way

**The item holds only what the file stores.** For an edge: its vertices in
order, each an image, a pixel, a tangent and two side flags, and the label.
A vertex's 3D position is not held, since it would go stale with any edit of
the reconstruction under the item. Reading a vertex's sides takes the
vertex's own fields and nothing else: left and right are a driver's left and
right when driving along the vertex's tangent on its image, so the right of
a tangent `(tx, ty)` is the direction `(-ty, tx)` in pixel axes, `x` to the
right and `y` downward.

**The pixel is `f64` and the tangent is the `float32` the file holds.** A
caller gives a pixel as it has it, and the commit rounds it to `float32`, as
it rounds a measurement's endpoint. A tangent is different: a caller gives
any direction, and what is stored is that direction made a unit vector. The
item holds the unit vector as the `float32` pair the file will hold, so a
stored row put on the bench and committed unchanged writes the same bytes,
and the commit can compare an item with a row exactly.

**A vertex always has a tangent and at least one side.** The file has no
value for a tangent that was not stated and refuses a vertex with both flags
clear, so no step makes a vertex without them: `start_edge` and
`add_edge_vertex` take a tangent, every step that takes a pair of flags
refuses one with neither set, and `set_edge_vertex` refuses to carry a
tangent into another image, where it would be a direction in the wrong
axes. The flags have no default at `start_edge`: a caller states them.

**An item can have one vertex, and a stored edge has at least two.** A new
edge starts with one vertex and is given the others, so an edge of one
vertex is a state of an item on the bench, and the commit refuses it. No
step leaves an item with no vertex: every step that adds one places it after
another, so an item with none could take none, and `remove_edge_vertex`
refuses the only vertex. A caller that wants the item gone discards it.

**No step compares a tangent with the neighbouring vertices.** A tangent
that points against the order of the vertices, two neighbouring vertices at
one pixel, and a vertex where the polyline doubles back are all kept and
committed. `offer_edge_vertex_tangent` reports doubling back, as its reason
for offering no bisector, and refuses nothing.

**The origin, the label, the row passed to the commit, the shared base and
the preconditions as their own function** are as the editable measurement
has them, for the reasons
[editable-measurement.md](editable-measurement.md) § "Why it is shaped this
way" gives: the origin is a row at a version in the caller's numbering,
`label` is the annotation's and not the item's bench label, the commit takes
the row the caller resolved the origin to, the commit and the delete return
`base.with_annotations(...)`
([`../reconstruction/edited-reconstruction.md`](../reconstruction/edited-reconstruction.md)
§ "Annotations of the value's own"), and a caller greys a
commit button with `commit_annotation_preconditions`, which the commit asks
first.

**The annotation's code is its own.** It shares with the editable
measurement the label rule (`validate_stored_label` and its
`StoredLabelError`, which the format applies to every label) and the bench, and
nothing else: the types, the vertex check and the commit are written beside the
measurement's and not over a common part, so `MeasurementKind`,
`EditableMeasurement` and their refusals are unchanged and a refusal here names
a vertex by its index where the measurement's names endpoint A or B.

### Example

```rust
use sfmtool_core::bench::{
    add_edge_vertex, commit_annotation, start_edge, Bench, EdgeSides,
};

let left = EdgeSides { left: true, right: false };
// A vertex in image 4, the edge running to the right of the picture there,
// with the surface above it: a driver heading right has the top on the left.
let (bench, label) = start_edge(&Bench::new(), &edited, 4, [142.0, 198.0], [1.0, 0.0], left)?;
let item = bench.annotation(&label).expect("just put on");
// A second vertex in the same image, taking the first one's flags.
let item = add_edge_vertex(&edited, item, 1, 4, [260.0, 204.0], [1.0, 0.1], None)?;
let commit = commit_annotation(&edited, &item, None)?;
assert_eq!(commit.label("dino"), "Added edge #0 in dino");
```

## Starting an edge

`start_edge` puts a new edge on the bench with one vertex and nothing else:
no origin, so its commit appends a row, and its own label from
`default_edge_label`, `edge N` for the smallest `N` from 1 that no stored
edge of the reconstruction and no annotation item on the bench holds as its
own label. Its bench label is minted from where it starts, `edge from ` and
the form a cluster seeded at the pixel is labelled with, the image's stem
and the pixel rounded to whole pixels, `edge from IMG_0042@142,198`, with
the bench's collision suffix where another item holds that
([bench.md](bench.md) § "Labels"). The vertex is asked what
`add_edge_vertex` asks of one.

`put_annotation` puts a stored row on the bench instead, under `edge #2`,
with the row's vertices and label copied as the file holds them and its
origin that row at the version given.

## The steps on the vertices

Each step is a function from one `EditableAnnotation` to the next with
nothing else changed, and a refusal leaves nothing half-applied. A caller
that keeps versions replaces the item's `Arc` under the same `ItemId` with
the result.

**A vertex's place** is checked as a measurement endpoint's is: an image of
the reconstruction, and a pixel inside `[0, width) × [0, height)` of that
image's camera as the `float32` the file will hold. A vertex may be in any
image, whichever images the edge's other vertices are in. The refusals are
the commit's, in its sentences, wrapped as `EdgeStepRefusal::Vertex`:
*"vertex 2's pixel (1920, 3) is outside image 0, which is [0, 1920) x
[0, 1080)"*.

**A tangent** given to a step is any finite direction that is not zero, in
the pixel axes of the vertex's image, pointing the way the vertex index
increases. It is held normalised. One that is zero or not finite is
`TangentNotADirection`: *"vertex 0's tangent (0, 0) is not a direction: it
must be finite and not zero"*.

- **`add_edge_vertex`** adds a vertex at the end of the edge or between two
  of its vertices: the new vertex takes index `index`, from 1 to the number
  of vertices. An index of 0 or past that is `NoSuchPlace`. With `sides`
  `None` the vertex takes the flags of the vertex before it, vertex
  `index - 1`, also where that vertex is in another image, so a person sets
  the sides once and they carry along the edge as it is drawn. No step adds
  a vertex before the first: `reverse_edge`, an add at the end and
  `reverse_edge` again do.
- **`set_edge_vertex`** moves a vertex to a pixel of its image or of another
  image. The vertex keeps its flags in both cases. With `tangent` `None` it
  keeps its tangent, which is allowed only within its image; a move to
  another image with no tangent is `TangentNeeded`. A tangent that is given
  is set with the place, in either case.
- **`set_edge_vertex_image`** puts a vertex in another image at the pixel
  coordinates it has, for a person who picks the image first and then says where in
  it the vertex is. The vertex keeps its flags. Its tangent becomes the edge's
  direction on the surface the vertex reads, as the new image shows it at that pixel
  (`edge_direction_in_image`,
  [measurement-endpoint.md](../reconstruction/measurement-endpoint.md#a-direction-in-another-image-at-the-same-pixel)).
  Where there is none the vertex keeps the two numbers of its tangent, as it keeps
  those of its pixel, since both are then to be set in the new image. The image the
  vertex is in already changes nothing.
- **`set_edge_vertex_tangent`** sets one vertex's tangent.
- **`set_edge_vertex_sides`** sets one vertex's two flags together, and
  **`set_edge_sides`** those of every vertex. Both refuse a pair with
  neither set, in the commit's sentence: *"vertex 1 has neither side flag
  set: a vertex states a surface to the left of the edge, to the right, or
  both"*. A caller that wants the other side alone gives the pair it wants.
- **`reverse_edge`** puts the vertices in the opposite order, negates every
  tangent and exchanges every vertex's two flags. A tangent points the way
  the vertex index increases, so reversing the order negates it; negating a
  tangent exchanges its left and its right, so exchanging the flags leaves
  each one stating the same side of the edge in the photograph. It refuses
  nothing, and reversing twice gives the item back.
- **`remove_edge_vertex`** removes one vertex and leaves the others' order,
  tangents and flags as they are. The vertex before it and the vertex after
  it become neighbours. The only vertex of an edge is refused as
  `OnlyVertex`.
- **`set_annotation_label`** sets the label, kept as given. One that breaks
  the file's rule for a label
  ([../../formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#labels))
  is refused with the `StoredLabelError` of the format crate's
  `validate_stored_label`, in the commit's sentence, such as *"a label has at
  most 512 characters, and this one has 513"*.

A vertex index past the vertices is `NoSuchVertex` in each step that names
one: *"the edge has 3 vertices, 0 to 2, so there is no vertex 3"*.

## The offered tangent

`offer_edge_vertex_tangent` works out a tangent for one vertex of an item
from its neighbours in its own image, by their pixels. It is an offer for a
caller to show and a person to accept or change: it changes no item, it is
no part of how an edge is read, and it reads none of the item's stored
tangents. A caller that takes it sets it with `set_edge_vertex_tangent`.

On each side of the vertex, the neighbour is the nearest vertex of the edge
that is in the vertex's image at another pixel, with no vertex of another
image in between. A neighbour at the vertex's own pixel gives no direction
and is passed over, and a vertex in another image ends the search on that
side: its pixel is a place in another photograph and gives no direction in
this one. Pixels are compared as the `float32` the file holds.

| Neighbours | The offer |
|---|---|
| One after, none before | the direction from the vertex to it (`NextVertex`) |
| One before, none after | the direction from it to the vertex (`PreviousVertex`) |
| Both | the bisector `(a + b) / |a + b|`, with `a` the unit direction of the arriving segment and `b` of the leaving one (`Bisector`) |
| Both, turning by more than `EDGE_DOUBLE_BACK_TURN_DEG` | none: `DoublesBack`, with the turn |
| None | none: `NoNeighbourInImage` |

The bisector halves the turn at the vertex whatever the lengths of the two
segments are. It is the tangent of the circle through the three vertices
only where the two segments have the same length; that tangent is
`l_b · a + l_a · b` normalised, with `l_a` and `l_b` the two lengths, and is
not offered.

**Doubling back.** `a + b` has length `2 cos(θ / 2)` for a turn of `θ`
between the two segments, which goes to zero as the turn goes to `180°`, so
near it a small move of a vertex turns the bisector by a large angle. Past
`150°`, where that length is about `0.52`, no bisector is offered, and the
answer carries the turn in degrees and `reason()` gives the sentence:
*"the edge doubles back at this vertex, turning by 180 degrees, more than
150, so the bisector of its two segments is not stable"*. The edge is not
refused for it by any step or by the commit.

**The offer does not follow the neighbours.** The item does not record which
of its tangents a person entered and which were taken from an offer, so no
step changes one vertex's tangent because another vertex was added, moved or
removed. A caller that wants the offer again calls the function again.

## The commit

The commit checks, in order, that the label follows the file's rule; that the
edge has at least two vertices (`EDGE_MIN_VERTEX_COUNT`); for each vertex, that
it names an image of the reconstruction and a pixel inside that image as the
`float32` the file will hold, that its tangent is finite and of unit length
within the format's tolerance (`EDGE_TANGENT_LENGTH_TOLERANCE`), which a
tangent set by a step always is and one written into the item's field by hand
may not be, and that at least one of its side flags is set; and that
`origin_row`, where given, is a row of the item's kind. Each refusal's
`Display` is the sentence a person reads: *"a stored edge has at least 2
vertices, and this one has 1"*.

It does not check a tangent against the neighbouring vertices, it takes two
neighbouring vertices at one pixel, and it does not ask whether any square
of the reconstruction holds a vertex's pixel: the pixel is what the file
stores.

**The rows with the item written pass the format's own check.** After the
item's own checks, the commit builds the kind's rows with the item in place
and asks `validate_annotations` of them, the check the file's reader, writer
and verifier share
([`../reconstruction/stored-annotations.md`](../reconstruction/stored-annotations.md)).
So a value a commit returns is never one a save would refuse. The item's own
checks cover every rule of that check for the item's row, so a refusal here,
`Invalid` with the check's sentence, names another stored row, which only a
reconstruction built by hand in memory can hold in a state the format
refuses.

**Replacing a row that already holds the item writes nothing.** The row is
compared with the item as the file stores it, `float32` pixels and tangents,
the flags and the label; where they are equal, the commit reports
`wrote: false` with the value unchanged, and the caller pushes no version.
Otherwise the rows are rebuilt with the item in place of row `origin_row`,
or appended after the last, and the kind's columns are rebuilt from them.

`commit_annotation_preconditions` runs the same checks, the last one
included, and builds no value.

`AnnotationCommit::label` is the sentence a log records: `Committed edge #2
in dino` for a replaced row, `Added edge #4 in dino` for an appended one,
and `Committed edge #2 in dino: no effect, the row already holds it` where
nothing was written.

## The direct delete

`delete_annotation` removes one stored row. It is not a bench step: it edits
the reconstruction directly, as `delete_measurement` does, and returns with
the value the row map of the kind, entry `i` the new row of row `i` and
`None` for the deleted one. The rows after it move down by one. Deleting the
last row of a kind leaves the kind absent, as a file with none of it stores
it. A caller that keeps versions follows a selected annotation and every
item's origin through that map; an item whose origin was the deleted row is
left with none, so its commit appends the edge back.

## When an image is deleted

Deleting an image from the reconstruction moves every later image down by
one, and a vertex names its image by index.
`EditableAnnotation::delete_image` is the item as it reads after the delete. It
takes the reconstruction as it was before, in which a vertex in the deleted image
is looked for in the other images
([measurement-endpoint.md § "Moving an edge's vertex to another image"](../reconstruction/measurement-endpoint.md#moving-an-edges-vertex-to-another-image)).
The vertex moves to the one it is found in, and is removed where there is none,
the vertices before and after it then becoming neighbours. The other vertices
keep their tangents and flags, and one in a later image moves down by one. It
returns `None` when no vertex is in the deleted image or after it, so the caller
keeps the same `Arc`, and otherwise the item, where each of its vertices is now
and how many moved to another image. The origin is left alone.
`Bench::delete_image` discards an item left with no vertex ([bench.md](bench.md)
§ "Deleting an image"); an item left with one stays on the bench, as a new edge
with one vertex does.

This is what a stored edge's vertex in a dropped image gets too
([`../reconstruction/stored-annotations.md`](../reconstruction/stored-annotations.md)),
but for the last step: a stored edge left with fewer than two vertices is
dropped, and an item is discarded only at none.

## When the images are put in another order

`EditableAnnotation::renumber_images(new_indexes)`, `new_indexes[i]` being
the index image `i` takes, is the item with each vertex in its image's new
index, at its pixel and with its tangent and flags. It returns `None` when
no vertex's image takes a new index. The origin is left alone, since no
annotation row moves ([bench.md](bench.md) § "Putting the images in another
order").

## Python bindings

`sfmtool.bench.EditableAnnotation` has the read-only properties `kind`
(`"edge"`), `label`, `origin` (`{"version", "kind", "index"}` or `None`) and
`vertices`, a list with one `(image, (x, y), (tx, ty), (left, right))` per
vertex: the image's index, the pixel, the unit tangent (the `float32` values
as Python floats) and the two side flags; and `with_origin(version, index)`.
`Bench.annotation(label)` gives the annotation called `label`, or `None`;
`Bench.kind(label)` gives `"annotation"` for one; `Bench.replace` takes one.

A tangent is passed as `(tx, ty)` and a pair of side flags as
`(left, right)`, two booleans.

```python
from sfmtool import bench as bench_module

bench, edge = bench_module.start_edge(
    bench_module.Bench(), edited, 4, (142.0, 198.0), (1.0, 0.0), (True, False)
)
edge = bench_module.add_edge_vertex(edited, edge, 1, 4, (260.0, 204.0), (1.0, 0.1))
edited, report = bench_module.commit_annotation(edited, edge, node="dino")
assert report["label"] == "Added edge #0 in dino"
```

`put_annotation(bench, edited, kind, index, *, version=0)` and
`start_edge(bench, edited, image, xy, tangent, sides)` return
`(Bench, EditableAnnotation)`; `default_edge_label(bench, edited)` returns
the label a new edge would take. `set_annotation_label(annotation, label)`,
`add_edge_vertex(edited, annotation, index, image, xy, tangent, sides=None)`,
`set_edge_vertex(edited, annotation, vertex, image, xy, tangent=None)`,
`set_edge_vertex_tangent(annotation, vertex, tangent)`,
`set_edge_vertex_sides(annotation, vertex, sides)`,
`set_edge_sides(annotation, sides)`, `reverse_edge(annotation)` and
`remove_edge_vertex(annotation, vertex)` each return the next
`EditableAnnotation` and leave their input as it was. `set_edge_vertex_image`,
the step of the viewer's image drop-down, has no binding: a script gives
`set_edge_vertex` the pixel and the tangent.
`offer_edge_vertex_tangent(annotation, vertex)` returns a dict with
`tangent` (`(tx, ty)` or `None`), `from` (`"next_vertex"`,
`"previous_vertex"`, `"bisector"` or `None`) and `reason` (the sentence, or
`None` where a tangent is offered).
`commit_annotation(edited, annotation, origin_row=None, *, node="the
reconstruction")` returns `(EditedReconstruction, report)`, the report
carrying `index`, `replaced`, `wrote` and `label`. A refusal is a
`ValueError` carrying the core sentence. The direct delete has no binding,
as the measurement's has none.

## Testing

[bench/tests/annotation.rs](../../../crates/sfmtool-core/src/bench/tests/annotation.rs)
covers putting a stored edge on the bench (its vertices and label copied as
stored, its origin, its label and the collision suffix, a row past the rows
refused with the count), the kind's names, starting an edge (the one vertex
with its tangent normalised, the default label and the next one, the labels
stored edges hold skipped, each refusal of a vertex), each step changing its
field and nothing else with each of its refusals (adding at the end and
between two vertices with the flags carried or given, moving within an image
and to another, a tangent of any length held as a unit vector, the flags set
for one vertex and for all, reversing and reversing back, removing a vertex
but not the only one, the label), the offered tangent (each of the three
sources, the bisector against the two lengths, a neighbour in another image
not read, a neighbour at the same pixel passed over, doubling back with its
turn and its sentence, no neighbour), deleting an image and reordering the
images on the item and on the bench (a vertex removed, one moved down, an
item left with none discarded, an item not reached keeping its `Arc`, every
item its ID), the commit (a replaced row and the rows around it, a first row
of a kind, an appended row, the no-effect case, each refusal with the
preconditions giving the same one, the result passing the format's check,
the shared base, the measurements kept, a commit into annotations the format
refuses), materializing a value with annotations of its own, and the direct
delete with its row map and the last row leaving the kind absent.
[tests/rust_bindings/bench/test_bench_annotation_rust_bindings.py](../../../tests/rust_bindings/bench/test_bench_annotation_rust_bindings.py)
covers the bindings: each function's result, a refusal of each function
that has one, and an edge made from Python saved to a file and read back.

## Non-goals

- **A vertex's 3D position as part of the item.** The file stores none.
- **A kind other than edge.** `AnnotationKind` has one variant, as the file
  has one kind.
- **A check of a tangent against the order of the vertices.** A tangent that
  points against it is kept and committed.
- **A tangent offered from a neighbour in another image.** That needs the
  neighbour's 3D position.

## Open questions

The names here, the default label `edge N`, the bisector as the tangent
offered within a run of vertices, the `150°` past which none is offered,
that an offer does not follow the neighbours, that a vertex's flags carry
into another image, that `reverse_edge` exists, and that this code shares no
part with the editable measurement's are each a choice the maintainer has
not confirmed.
[`../../drafts/geometric-annotations.md`](../../drafts/geometric-annotations.md)
§ "The steps", entry 3, lists them with where each came from.
