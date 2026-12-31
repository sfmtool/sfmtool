# The bench

The **bench** is where an item is held and judged before it is committed to
a reconstruction: a track whose sightings of one point on a surface are still
being chosen, a measurement whose endpoints are still being placed, or an
edge drawn in the photographs whose vertices are still being placed.
Deciding whether two photographs show the same point on a surface takes
several steps: assembling a set of sightings, measuring each against the rest,
keeping some and dropping others, comparing the result with another item that
is also not decided yet, and only then writing the result into the
reconstruction. A reconstruction cannot hold a track during those steps,
because everything in it is a point that exists, so the bench is kept apart
from it. The bench is a list of labelled **items**, in the order they were put
there, each with an ID that stays the same when its label changes, and nothing
on it is part of the reconstruction: a save does not write an item, the point
count does not include one, and a commit is the one step that writes an item
into the reconstruction, a track as a point and a measurement or an
annotation as a row. The item stays on the bench after its commit.

The bench is a value. Putting something on, taking something off and renaming
an item are each a function from one bench to the next, and every item the operation did not touch is the same shared pointer in
both. That is what lets a caller keep a run of benches and go back to any of
them, and it is why the viewer can hold the bench as the second half of a
version and undo the reconstruction and the bench with one gesture.

There are three kinds of item. The **editable track**
([editable-track.md](editable-track.md)) is a track taken out of the
reconstruction, or started from a pixel, the **editable measurement**
([editable-measurement.md](editable-measurement.md)) is a stored measurement
taken out to have its endpoints worked on, and the **editable annotation**
([editable-annotation.md](editable-annotation.md)) is a stored edge taken out
to have its vertices worked on, or a new one. Each kind is a variant of one
enum, so a kind joins without touching the list, the labels or the steps that
work on another kind. Each kind has its own commit: `commit` writes a track as
a point, `commit_measurement` writes a measurement as a row, and
`commit_annotation` writes an annotation as a row.

Related specs: [editable-track.md](editable-track.md),
[editable-measurement.md](editable-measurement.md) and
[editable-annotation.md](editable-annotation.md) (the three kinds of item),
[`../reconstruction/edited-reconstruction.md`](../reconstruction/edited-reconstruction.md)
(the reconstruction value a commit writes into),
[`../../gui/bench.md`](../../gui/bench.md) (the viewer's half: the version each
step is pushed as, the Scene tree group and the row each writes), and
[`../../drafts/sfm-explorer-track-editing.md`](../../drafts/sfm-explorer-track-editing.md)
(the proposal for what remains of it: the searches, the overlays and the wire).

## Rust API

The bench lives in
[bench/mod.rs](../../../crates/sfmtool-core/src/bench/mod.rs), bound as
`sfmtool.bench.Bench`.

```rust
pub struct Bench { /* … */ }

pub enum BenchItem {
    Track(Arc<EditableTrack>),
    Measurement(Arc<EditableMeasurement>),
    Annotation(Arc<EditableAnnotation>),
}

impl BenchItem {
    pub fn kind(&self) -> ItemKind;
    pub fn as_track(&self) -> Option<&Arc<EditableTrack>>;
    pub fn as_measurement(&self) -> Option<&Arc<EditableMeasurement>>;
    pub fn as_annotation(&self) -> Option<&Arc<EditableAnnotation>>;
    /// The same `Arc`, which is how a step that did not touch an item leaves it.
    pub fn same_value(&self, other: &BenchItem) -> bool;
}

pub enum ItemKind {
    Track,
    Measurement,
    Annotation,
}
// Display writes `track`, `measurement` or `annotation`.

/// Minted by `put` from one counter shared by the whole process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ItemId(u64);

impl ItemId {
    pub fn get(self) -> u64;
}
// Display writes `#<n>`.

pub struct BenchEntry {
    pub id: ItemId,
    pub label: String,
    pub item: BenchItem,
}

pub enum BenchError {
    NoSuchItem(String),
    LabelTaken(String),
    EmptyLabel,
    ControlCharacter(char),
}

pub fn check_label(label: &str) -> Result<(), BenchError>;

impl Bench {
    pub fn new() -> Self;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn entries(&self) -> &[BenchEntry];
    pub fn labels(&self) -> impl Iterator<Item = &str>;
    pub fn position(&self, label: &str) -> Option<usize>;
    pub fn get(&self, label: &str) -> Option<&BenchItem>;
    pub fn track(&self, label: &str) -> Option<&Arc<EditableTrack>>;
    pub fn measurement(&self, label: &str) -> Option<&Arc<EditableMeasurement>>;
    pub fn annotation(&self, label: &str) -> Option<&Arc<EditableAnnotation>>;
    pub fn id(&self, label: &str) -> Option<ItemId>;
    pub fn label_of(&self, id: ItemId) -> Option<&str>;

    pub fn mint_label(&self, base: &str) -> String;
    pub fn put(&self, base: &str, item: BenchItem) -> (Bench, String);
    pub fn replace(&self, label: &str, item: BenchItem) -> Result<Bench, BenchError>;
    pub fn discard(&self, label: &str) -> Result<Bench, BenchError>;
    pub fn rename(&self, label: &str, to: &str) -> Result<Bench, BenchError>;

    pub fn delete_image(&self, edited: &EditedReconstruction, image: u32)
        -> (Bench, ImageDeletion);
    pub fn renumber_images(&self, new_indexes: &[u32]) -> (Bench, bool);
}

/// What `Bench::delete_image` did.
pub struct ImageDeletion {
    /// Tracks still on the bench whose observations moved, with where each
    /// observation went (`None` for one in the deleted image).
    pub renumbered: Vec<(ItemId, Vec<Option<usize>>)>,
    /// Observations that were in the deleted image, over every track.
    pub dropped: usize,
    /// Measurements still on the bench whose endpoints changed.
    pub moved_measurements: Vec<ItemId>,
    /// Measurement endpoints in the deleted image that moved to another one.
    pub endpoints_moved: usize,
    /// Measurement endpoints in the deleted image that were cleared, over every
    /// measurement.
    pub endpoints_cleared: usize,
    /// Annotations still on the bench whose vertices changed, with where each
    /// vertex is now (`None` for one removed).
    pub moved_annotations: Vec<(ItemId, Vec<Option<usize>>)>,
    /// Annotation vertices in the deleted image that moved to another one.
    pub vertices_moved: usize,
    /// Annotation vertices in the deleted image that were removed, over every
    /// annotation.
    pub vertices_dropped: usize,
    /// Items discarded because every observation, endpoint or vertex they had
    /// was in the deleted image, and no endpoint or vertex moved to another.
    pub discarded: Vec<String>,
}

impl ImageDeletion {
    pub fn changed(&self) -> bool;
    pub fn observation_map(&self, id: ItemId) -> Option<&[Option<usize>]>;
    pub fn vertex_map(&self, id: ItemId) -> Option<&[Option<usize>]>;
}
```

### Why it is shaped this way

**The bench is only its list of items.** It does not record which item a caller
is working on: that is the caller's to hold. In the viewer it is the focused
item ([`../../gui/bench.md`](../../gui/bench.md) § "The focused item"), held
beside the selection and outside the version; in a script it is the script's
own variable. A second record of it inside the bench could disagree with the
caller's, so there is none. Every step that puts an item on (`create_track`,
`create_cluster`, `split`, `duplicate`, and `put` itself) returns the label it
minted, which is what a caller goes on to work on. Two benches are equal when
their entries are.

**The label is the bench's, not the item's.** Uniqueness is a property of a
particular bench: two benches may hold items minted from the same origin and
neither knows about the other, so a label stored inside the value being worked
on would either be unenforceable or would make the item responsible for
something it cannot see. `BenchEntry` pairs the two, and the item is left as the
thing it is.

**An item has an ID as well as a label.** The label is what a log row, a tab
and a wire call name an item by, but it changes on `rename`, and an undo across
a rename changes it back. A caller that holds on to an item between frames (a
selection, a list of recent items, a cached evaluation) holds its `ItemId`
instead, and reads the label it has now with `label_of`. `put` mints the ID;
`replace` and `rename` keep it; `discard` takes it off with the item. `split`
and `duplicate` go through `put`, so the new item gets a new ID and the original
keeps its own. IDs come from one counter for the whole process rather than one
per bench, so no two items ever share one: a caller that keeps benches as
versions can undo past a put and make a new put that drops the redo versions,
and the new item still does not take the ID an item in those dropped versions
had. The ID is part of a bench's equality, so two benches built separately with
the same labels and items are not equal.

**Every operation returns a new bench.** There is no `&mut`, so a refusal cannot
leave a half-applied change behind, and a caller holding the bench from before
an operation still holds exactly that. The cost is one `Vec` clone of pointer
pairs plus the IDs and label strings, and nothing at all of the items themselves, which
are behind `Arc`.

**`put` mints and `replace` does not.** Putting an item on is where a label is
chosen; installing the result of a step on an item that is already on the bench
must not change it. Splitting them into two
functions is what keeps a hundred verdicts from renaming anything.

**Every refusal names its subject.** The caller is a menu entry or a wire tool
that has to say in one sentence why nothing happened, so `BenchError`'s
`Display` writes that sentence: *"nothing on the bench is called `bull-nose`"*.

### Example

```rust
use sfmtool_core::bench::{create_cluster, Bench, ClusterSeed};

let bench = Bench::new();
let seed = ClusterSeed::from_pixel(4, "IMG_0042", [142.0, 197.5], 7.5);
let (bench, report) = create_cluster(&bench, &seed)?;
assert_eq!(report.label, "IMG_0042@142,198");

let bench = bench.rename(&report.label, "bull-nose")?;
let track = bench.track("bull-nose").expect("just renamed");
```

## Labels

A label is minted from **what the item was made from**, so a log line says what
the thing is without a lookup. The minting is the creating step's, because only
it knows the origin; the bench's part is the collision suffix and the
uniqueness.

| Made from | Label | Minted by |
|---|---|---|
| A committed point | the portable point id, `pt3d_a1b2c3d4_1207` | `create_track` |
| A pixel | the image stem and the rounded pixel, `IMG_0042@142,198` | `ClusterSeed::label` |
| A `.sift` feature | the image stem and the feature index, `IMG_0042#847` | `ClusterSeed::label` |
| A split | the parent's label with `-split` appended | `split` |
| A stored measurement | its kind and row, `distance #2` | `put_measurement` |
| A new measurement at a pixel | `distance from ` and the pixel's label, `distance from IMG_0042@142,198` | `start_measurement` |
| A stored annotation | its kind and row, `edge #2` | `put_annotation` |
| A new edge at a pixel | `edge from ` and the pixel's label, `edge from IMG_0042@142,198` | `start_edge` |

A collision takes ` (2)`, ` (3)`, the same disambiguation a scene node's label
takes, so a reader who knows one knows the other. A label is stable until
renamed, and **a discarded item's label is free to be minted again**, because it
names nothing then: the minting reads the bench as it stands and nothing else.

A caller can name the label instead, through `CreateTrackOptions::label` for a
track and `ClusterSeed::label` for a cluster; the name it gives is a base like
any minted one, so a taken label still takes the collision suffix. For a track
put on from a point, the viewer gives the point's portable id unless its caller
named a label: that id names the content a point is a
row of and the version graph that content sits in, and core has neither. What
core does when a caller names none is fall back to what it can see: the first
eight hex digits of the base's own content hash and the point's index there for
a point that is a row of that base, and `point_<index>` for a point an edit
added, which is a row of no content at all.

**A label a caller names is checked, and one that is not a label is refused.**
`check_label` refuses a label that is empty or all whitespace
(`BenchError::EmptyLabel`) and one that holds a control character, such as a
newline, a tab or a NUL (`BenchError::ControlCharacter`, by `char::is_control`).
A label is something a person reads in the Scene tree and an agent types on the
wire, and it is carried into the Action Log and version labels: a newline draws
one item on two rows, and a NUL or a tab cannot be typed back. Every step that
takes a label from its caller checks it in this one function: `rename`, and
`create_track`, `create_cluster` and `find_nearby_tracks` for a caller-named
label, which each refuse with a `Label(BenchError)` of their own error type
before doing any work. `put` stays infallible and checks nothing: a label a
step mints itself, from an image stem, a portable id or a label already on the
bench, is not a caller's, and the suffixes it appends hold no control
character. The viewer's wire tools check a `label` argument with the
same function before a create call starts.

## Deleting an image

An item names its reconstruction's images by index, and deleting an image from
the reconstruction moves every later image down by one. So whatever deletes an
image has to give the bench the same renumbering, or every observation past the
deleted image would name the photograph after the one it was sighted in.
`Bench::delete_image(edited, image)` is the bench as it reads after the delete,
`edited` being the reconstruction as it was before it: each
track goes through `EditableTrack::delete_image`
([editable-track.md](editable-track.md) § "When an image is deleted"), which
drops its observations in `image` and moves those in later images down by one,
and each measurement through `EditableMeasurement::delete_image`
([editable-measurement.md](editable-measurement.md) § "When an image is
deleted"), which moves an endpoint in `image` to another image that sees the same
place, or clears it where there is none, and moves one in a later image down by
one. **A measurement left with neither endpoint is discarded** for the
reason a track left with no observation is, and one with no endpoint placed to
begin with is left alone. Each annotation goes through
`EditableAnnotation::delete_image`
([editable-annotation.md](editable-annotation.md) § "When an image is
deleted"), which moves a vertex in `image` to another image that sees the same
place, or removes it where there is none, and moves one in a later image
down by one, and **an annotation left with no vertex is discarded**.

**A track left with no observations is discarded.** When every observation a
track had was in the deleted image, nothing it was made of is left in the
reconstruction, and a track with no observations cannot be evaluated, fitted or
committed; keeping it would leave an item on the bench that names nothing and
can only be discarded by hand. So it goes with the image, and the report names
it. A caller that keeps benches as versions, as the viewer does, gets it back
by undoing the delete, which brings back the image too. A track that had no
observations before the delete, such as an empty cluster, observed nothing in
the deleted image and is left alone.

The alternative, refusing the delete while the bench holds an observation in
the image or after it, was not taken: it would make a bench item a lock on the
reconstruction, and a person deleting an image has usually decided that image
is wrong, which is a decision about the tracks that sighted it too.

Every item the delete does not reach (one whose observations, endpoints or
vertices are all in earlier images) is the same `Arc` in both benches, and every item keeps
its `ItemId`. The report carries, per track it renumbered, where each
observation went, so a caller holding observation indexes can follow them; how
many observations were dropped; the measurements whose endpoints changed, and how
many endpoints moved to another image and how many were cleared; the annotations
whose vertices changed, where each vertex is now, and how many moved to another
image and how many were removed; and the labels it discarded. `changed()` is false when no item reached the
deleted image or any after it.

## Putting the images in another order

Sorting a reconstruction's images by name
([../reconstruction/sort-images.md](../reconstruction/sort-images.md)) gives
each image another index and drops none. `Bench::renumber_images(new_indexes)`,
`new_indexes[i]` being the index image `i` takes, is the bench as it reads
after it: each track goes through `EditableTrack::renumber_images`
([editable-track.md](editable-track.md) § "When the images are put in another
order"), each measurement through `EditableMeasurement::renumber_images`
([editable-measurement.md](editable-measurement.md) § "When the images are put
in another order") and each annotation through
`EditableAnnotation::renumber_images`
([editable-annotation.md](editable-annotation.md) § "When the images are put
in another order"), so every observation, endpoint and vertex names the
photograph it was placed in. Nothing is dropped or discarded, and no observation changes
its place in its item's list, so an index into an item's observations means
what it meant and there is no map to report. An item that names no image whose
index changes is the same `Arc`, every item keeps its `ItemId`, and the second
value says whether any item changed.

## Implementation notes

**A rename that changes nothing is not a collision.** Renaming an item to the
label it already holds is allowed, because the label it collides with is itself;
`rename` compares positions rather than strings for exactly that case.

## Python bindings

`sfmtool.bench.Bench`. Construct one with `Bench()`; read it with
`len(bench)`, `bench.labels`, `bench.track(label)`, `bench.measurement(label)`,
`bench.annotation(label)`, `bench.kind(label)` (`"track"`, `"measurement"`,
`"annotation"`, or `None`), `bench.id(label)`
(the item's ID as an `int`, or `None` when nothing has that label); change it
with `bench.discard`, `bench.rename` and `bench.replace` (which takes an
`EditableTrack`, an `EditableMeasurement` or an `EditableAnnotation`), each of
which returns the next
bench and leaves the object it was called on as it was. A refusal is a
`ValueError` carrying the core sentence.

The `bench` submodule is deliberately **not** re-exported into the flat
`sfmtool.*` namespace the way the others are: its steps are named for what they
do to a track (`add_observation`, `commit`, `split`), which are words that
surface already spends on other things. Import the module and read the calls
through it.

```python
from sfmtool import bench as bench_module

bench = bench_module.Bench()
bench, track = bench_module.create_cluster(
    bench, 4, "IMG_0042", (142.0, 197.5), radius_px=7.5
)
assert bench.labels == ["IMG_0042@142,198"]
bench = bench.rename("IMG_0042@142,198", "bull-nose")
```

## Testing

[bench/tests.rs](../../../crates/sfmtool-core/src/bench/tests.rs) covers the
labels (each origin's form, the collision suffix, a rename freeing the old
label, `check_label` refusing an empty or whitespace label and one holding a
control character, and `rename`, `create_track` and `create_cluster` refusing
such a label), the item IDs (each put minting a distinct one, on the same bench or
another; `replace` and `rename` keeping it; a put after a discard of the same
label getting a new one; `duplicate` and `split` giving the new item a new ID
and leaving the original's; `id` and `label_of` answering each other and giving
`None` for a label or an ID the bench does not hold), that the bench is only
its list (a put adds exactly one entry at the end, and a put followed by its
discard, or a rename followed by its reverse, gives back an equal bench), and
the sharing: a step on one item leaves every other item the same `Arc`, which is
the property the viewer's per-version budget rests on.
[bench/tests/delete_image.rs](../../../crates/sfmtool-core/src/bench/tests/delete_image.rs)
covers `Bench::delete_image`: a track whose observations were all in the
deleted image discarded and named in the report, an empty track and a track
in earlier images kept as the same `Arc`, every kept item keeping its ID, the
dropped count and the per-item observation map, and a delete no item reaches
changing nothing.
[bench/tests/measurement.rs](../../../crates/sfmtool-core/src/bench/tests/measurement.rs)
covers the measurement item on the bench: its label and the collision suffix,
`Bench::measurement` and the item's kind, and `Bench::delete_image` on it (an
endpoint moved to another image, one cleared, one moved down, an item left with
none discarded, an item the delete does not reach keeping its `Arc`).
[bench/tests/annotation.rs](../../../crates/sfmtool-core/src/bench/tests/annotation.rs)
covers the annotation item on the bench: its label and the collision suffix,
`Bench::annotation` and the item's kind, and `Bench::delete_image` and
`Bench::renumber_images` on it (a vertex removed, one moved down, an item left
with none discarded, an item neither reaches keeping its `Arc`).
[tests/rust_bindings/bench/test_bench_rust_bindings.py](../../../tests/rust_bindings/bench/test_bench_rust_bindings.py)
covers the same through the bindings, `bench.id` (an `int`, kept by a rename,
`None` for an unknown label), a discard taking off only its item, and the
refusal of a label that names nothing, and that a step leaves the Python object it was called
on unchanged.

## Non-goals

- **A fourth kind of item.** The bench holds tracks, measurements and
  annotations; a pose
  being re-fitted or a set of images judged together is proposed in
  [`../../drafts/sfm-explorer-track-editing.md`](../../drafts/sfm-explorer-track-editing.md).
- **A bench across reconstructions.** A bench belongs to one reconstruction, and
  an item names that reconstruction's images.
- **Persisting the bench.** A save writes the reconstruction; a commit is how
  bench work reaches a file. A patch file exports one track, or one point, at a
  time ([patch-file.md](patch-file.md)); it does not persist the bench's items,
  their labels or order, or which item is focused.
- **A history.** The bench is a value; the version list that walks a run of them
  is the viewer's, in [`../../gui/bench.md`](../../gui/bench.md).
